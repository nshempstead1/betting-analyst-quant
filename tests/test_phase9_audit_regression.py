"""Phase 9 Automated Regression & Synthetic Adversarial Integrity Tests.

Tests every failure mode identified in the 10-phase infrastructure audit:
  1. Late prediction & late persistence (scheduled & verified actual start)
  2. Live in-game Polymarket US event (`active=True, closed=False, startTime < now`)
  3. Future information (`feature_availability_utc > prediction_utc`, training cutoff >= start)
  4. Duplicate `(agent, model_version, event_id, market_type)` record
  5. Stale market quote (`quote_age_seconds > 300`)
  6. Incompatible spread/total line (`model_line != market_line`)
  7. Incorrect taker fee detection & canonical fee recomputation
  8. Silent forecast overwrite block + REVISED event flood deduplication
  9. Retrospective multi-horizon max-EV vs causal `CHRONO_FIRST_QUALIFYING`
 10. Conservative maker fill rejecting price touch without cross-through / queue clear
 11. Strict `1/3 + 1/3 + 1/3` Combined rule (no weight redistribution when 1 agent missing)
 12. Six-category record separation & 1:1 ledger count reconciliation
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd

from betting_analyst import paper_tracking as pt
from betting_analyst import pm_us_paper
from betting_analyst.agent_views import (
    build_four_agent_games_board,
    build_six_category_records,
)
from betting_analyst.forecast_integrity import (
    append_with_immutability_guard,
    build_append_only_forecast_record,
    canonical_pm_taker_fee,
    conservative_maker_fill_check,
    make_strict_combined_prob,
)


def _load_remediated_v7_module():
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "v7_vig_lab" / "run_blind_2026_validation.py"
    spec = importlib.util.spec_from_file_location("v7_remediated", str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _base_valid_record() -> dict:
    return {
        "agent": "antigravity",
        "provider": "antigravity",
        "model_version": "ncaab_6yr",
        "code_commit": "abc1234",
        "training_data_cutoff_utc": "2026-12-30T00:00:00Z",
        "feature_availability_utc": "2026-12-31T14:00:00Z",
        "prediction_created_utc": "2026-12-31T14:05:00Z",
        "prediction_utc": "2026-12-31T14:05:00Z",
        "issue_utc": "2026-12-31T14:05:00Z",
        "first_persisted_utc": "2026-12-31T14:05:02Z",
        "durable_write_utc": "2026-12-31T14:05:02Z",
        "scheduled_start_utc": "2026-12-31T20:00:00Z",
        "verified_actual_start_utc": "2026-12-31T20:02:00Z",
        "market_quote_utc": "2026-12-31T14:04:00Z",
        "quote_utc": "2026-12-31T14:04:00Z",
        "event_id": "cbb-duke-unc-2026-12-31",
        "event_slug": "cbb-duke-unc-2026-12-31",
        "market_id": "cbb-duke-unc-2026-12-31-spread",
        "market_slug": "cbb-duke-unc-2026-12-31-spread",
        "market_type": "SPREAD",
        "market": "SPREAD",
        "sport": "NCAAB",
        "side": "YES",
        "selection": "Duke -3.5 (YES)",
        "line": -3.5,
        "model_prob": 0.58,
        "probability": 0.58,
        "market_prob": 0.51,
        "executable_price": 0.52,
        "displayed_price": 0.52,
        "fee": canonical_pm_taker_fee(0.52),
        "available_liquidity": 250.0,
    }


class TestPhase9AuditRegression(unittest.TestCase):
    def test_01_late_prediction_and_late_persistence_quarantined(self) -> None:
        raw = _base_valid_record()
        raw["prediction_created_utc"] = "2026-12-31T20:10:00Z"
        raw["issue_utc"] = "2026-12-31T20:10:00Z"
        raw["first_persisted_utc"] = "2026-12-31T20:10:05Z"
        rec = build_append_only_forecast_record(raw)
        self.assertEqual(rec["qualification_status"], "QUARANTINED")
        self.assertIn("LATE_PREDICTION", rec["exclusion_reasons"])
        self.assertIn("LATE_PERSISTENCE", rec["exclusion_reasons"])

        # Also catch tipoff moved EARLIER via verified_actual_start_utc
        raw2 = _base_valid_record()
        raw2["verified_actual_start_utc"] = "2026-12-31T14:04:30Z"
        rec2 = build_append_only_forecast_record(raw2)
        self.assertEqual(rec2["qualification_status"], "QUARANTINED")
        self.assertIn("LATE_PREDICTION", rec2["exclusion_reasons"])
        self.assertIn("LATE_PERSISTENCE", rec2["exclusion_reasons"])

    def test_02_ingame_pm_us_event_blocked_and_quarantined(self) -> None:
        now = datetime.now(timezone.utc)
        past_start = (now - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
        fut_start = (now + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        date_s = now.strftime("%Y-%m-%d")

        fake_events = [
            {
                "slug": f"nba-lal-bos-{date_s}",
                "active": True,
                "closed": False,
                "startTime": past_start,
                "title": "LAL vs BOS",
                "markets": [{"slug": "m1"}],
            },
            {
                "slug": f"nba-nyk-mia-{date_s}",
                "active": True,
                "closed": False,
                "startTime": None,
                "title": "NYK vs MIA",
                "markets": [{"slug": "m2"}],
            },
            {
                "slug": f"nba-den-phx-{date_s}",
                "active": True,
                "closed": False,
                "startTime": fut_start,
                "title": "DEN vs PHX",
                "markets": [{"slug": "m3"}],
            },
        ]

        class _FakeEventsClient:
            def retrieve_by_slug(self, slug):
                for e in fake_events:
                    if e["slug"] == slug:
                        return {"event": e}
                return {"event": {}}

        class _FakeClient:
            events = _FakeEventsClient()

        class _FakeResp:
            status_code = 200
            def json(self):
                return {"events": fake_events}
            def raise_for_status(self):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            with (
                patch.object(pm_us_paper, "DEFAULT_LEDGER_DIR", tmp_dir),
                patch.object(pm_us_paper, "PolymarketUS", return_value=_FakeClient()),
                patch("requests.get", return_value=_FakeResp()),
            ):
                out = pm_us_paper.fetch_live_pm_us_events("NBA", max_events=10)

            self.assertEqual([e["slug"] for e in out], [f"nba-den-phx-{date_s}"])
            q_path = tmp_dir / "quarantined_predictions.jsonl"
            self.assertTrue(q_path.exists())
            q_rows = [json.loads(line) for line in q_path.read_text().splitlines() if line.strip()]
            reasons_by_slug = {r["event_slug"]: r["exclusion_reasons"] for r in q_rows}
            self.assertEqual(reasons_by_slug[f"nba-lal-bos-{date_s}"], ["POST_START_MARKET"])
            self.assertEqual(reasons_by_slug[f"nba-nyk-mia-{date_s}"], ["MISSING_START_TIME"])

    def test_03_future_information_cutoff_quarantined(self) -> None:
        raw = _base_valid_record()
        raw["feature_availability_utc"] = "2026-12-31T14:06:00Z"  # 60s AFTER prediction
        rec = build_append_only_forecast_record(raw)
        self.assertEqual(rec["qualification_status"], "QUARANTINED")
        self.assertIn("FUTURE_INFORMATION", rec["exclusion_reasons"])

        raw2 = _base_valid_record()
        raw2["training_data_cutoff_utc"] = "2026-12-31T21:00:00Z"  # AFTER game start
        rec2 = build_append_only_forecast_record(raw2)
        self.assertEqual(rec2["qualification_status"], "QUARANTINED")
        self.assertIn("FUTURE_INFORMATION", rec2["exclusion_reasons"])

    def test_04_duplicate_event_market_quarantined(self) -> None:
        raw = _base_valid_record()
        existing = {("antigravity", "ncaab_6yr", "cbb-duke-unc-2026-12-31", "SPREAD")}
        rec = build_append_only_forecast_record(raw, existing_event_market_keys=existing)
        self.assertEqual(rec["qualification_status"], "QUARANTINED")
        self.assertIn("DUPLICATE_RECORD", rec["exclusion_reasons"])

    def test_05_stale_quote_quarantined(self) -> None:
        raw = _base_valid_record()
        raw["market_quote_utc"] = "2026-12-31T13:45:00Z"  # 20m old (> 300s)
        raw["quote_utc"] = "2026-12-31T13:45:00Z"
        rec = build_append_only_forecast_record(raw)
        self.assertEqual(rec["qualification_status"], "QUARANTINED")
        self.assertIn("STALE_PRICE", rec["exclusion_reasons"])
        self.assertGreater(rec["quote_age_seconds"], 300.0)

    def test_06_incompatible_market_line_quarantined(self) -> None:
        raw = _base_valid_record()
        rec = build_append_only_forecast_record(raw, model_line=-4.5)  # Market line is -3.5
        self.assertEqual(rec["qualification_status"], "QUARANTINED")
        self.assertIn("INCOMPATIBLE_LINE", rec["exclusion_reasons"])

    def test_07_incorrect_fee_detected_and_canonical_fee_computed(self) -> None:
        raw = _base_valid_record()
        raw["fee"] = 0.0
        rec = build_append_only_forecast_record(raw, is_taker=True)
        expected = round(0.0695 * 0.52 * 0.48, 4)
        self.assertEqual(rec["qualification_status"], "QUARANTINED")
        self.assertIn("INVALID_FEE", rec["exclusion_reasons"])
        self.assertEqual(rec["canonical_fee"], expected)

    def test_08_immutability_guard_blocks_silent_overwrite_and_revised_flood(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = pathlib.Path(tmp)
            ldg = pdir / "forecasts.jsonl"
            blk = pdir / "regeneration_blocked_events.jsonl"
            r1 = build_append_only_forecast_record(_base_valid_record())
            r2_raw = _base_valid_record()
            r2_raw["model_prob"] = 0.63
            r2_raw["probability"] = 0.63
            r2 = build_append_only_forecast_record(r2_raw)

            res1 = append_with_immutability_guard(ledger_path=ldg, blocked_log_path=blk, candidates=[r1])
            res2 = append_with_immutability_guard(ledger_path=ldg, blocked_log_path=blk, candidates=[r2])
            self.assertEqual(res1["appended"], 1)
            self.assertEqual(res2["appended"], 0)
            self.assertEqual(res2["overwrite_blocked"], 1)
            saved = [json.loads(ln) for ln in ldg.read_text().splitlines() if ln.strip()]
            self.assertEqual(len(saved), 1)
            self.assertAlmostEqual(saved[0]["model_prob"], 0.58)

            # Verify REVISED flood fix in record_durable_issues:
            play_base = {
                "provider": "antigravity",
                "model_version": "ncaab_6yr",
                "sport": "NCAAB",
                "event_id": "cbb-a-b-2026-12-31",
                "event_slug": "cbb-a-b-2026-12-31",
                "market": "ML",
                "market_slug": "cbb-a-b-ml",
                "side": "YES",
                "selection": "A ML",
                "displayed_price": 0.50,
                "probability": 0.56,
                "edge": 0.04,
                "quote_utc": "2026-12-31T14:04:00Z",
                "feature_availability_utc": "2026-12-31T14:00:00Z",
                "prediction_utc": "2026-12-31T14:04:30Z",
                "issue_utc": "2026-12-31T14:05:00Z",
                "scheduled_start_utc": "2026-12-31T20:00:00Z",
            }
            pt.record_durable_issues(paper_dir=pdir, plays=[play_base], durable_write_utc="2026-12-31T14:05:02Z")
            play_rev = dict(play_base, displayed_price=0.52, edge=0.02)
            # Run revised quote 3 identical times -> REVISED must only be emitted ONCE!
            for ts in ("2026-12-31T14:10:02Z", "2026-12-31T14:15:02Z", "2026-12-31T14:20:02Z"):
                pt.record_durable_issues(paper_dir=pdir, plays=[play_rev], durable_write_utc=ts)
            evs = [json.loads(ln) for ln in (pdir / "play_events.jsonl").read_text().splitlines() if ln.strip()]
            types = [e["event_type"] for e in evs]
            self.assertEqual(types.count("ISSUED"), 1)
            self.assertEqual(types.count("REVISED"), 1)

    def test_09_causal_chronological_horizon_rule_blocks_retrospective_cherry_pick(self) -> None:
        mod = _load_remediated_v7_module()
        df = pd.DataFrame([
            {"event_id": "g1", "mkt": "ML", "horizon": "24h", "ev": 0.035, "game_date": "2026-05-01"},
            {"event_id": "g1", "mkt": "ML", "horizon": "6h", "ev": 0.060, "game_date": "2026-05-01"},
            {"event_id": "g1", "mkt": "ML", "horizon": "5m", "ev": 0.110, "game_date": "2026-05-01"},
        ])
        retro = mod.select_executable_bets(df, selection_rule="RETROSPECTIVE_MAX_EV_BEFORE")
        chrono = mod.select_executable_bets(df, selection_rule="CHRONO_FIRST_QUALIFYING")
        self.assertEqual(retro.iloc[0]["horizon"], "5m")
        self.assertEqual(chrono.iloc[0]["horizon"], "24h")

    def test_10_conservative_maker_fill_rejects_price_touch(self) -> None:
        res_touch = conservative_maker_fill_check(
            maker_bid=0.48,
            post_time_utc="2026-12-31T14:00:00Z",
            start_time_utc="2026-12-31T20:00:00Z",
            subsequent_tape=[{"quote_utc": "2026-12-31T15:00:00Z", "best_ask": 0.48}],
        )
        self.assertFalse(res_touch["filled"])
        self.assertEqual(res_touch["reason"], "TOUCH_ONLY_UNFILLED")

        res_cross = conservative_maker_fill_check(
            maker_bid=0.48,
            post_time_utc="2026-12-31T14:00:00Z",
            start_time_utc="2026-12-31T20:00:00Z",
            subsequent_tape=[{"quote_utc": "2026-12-31T15:00:00Z", "best_ask": 0.47}],
        )
        self.assertTrue(res_cross["filled"])
        self.assertEqual(res_cross["reason"], "STRICT_CROSS_THROUGH")

        res_q = conservative_maker_fill_check(
            maker_bid=0.48,
            post_time_utc="2026-12-31T14:00:00Z",
            start_time_utc="2026-12-31T20:00:00Z",
            queue_ahead_qty=50.0,
            subsequent_tape=[{"quote_utc": "2026-12-31T15:00:00Z", "trade_px": 0.48, "trade_qty": 75.0}],
        )
        self.assertTrue(res_q["filled"])
        self.assertEqual(res_q["reason"], "QUEUE_CLEARED_BY_TRADE_VOLUME")

    def test_11_strict_combined_view_never_redistributes_weights(self) -> None:
        miss = make_strict_combined_prob(0.55, None, 0.59)
        self.assertFalse(miss["available"])
        self.assertIsNone(miss["combined_prob"])
        self.assertEqual(miss["missing_agents"], ["claude"])

        ok = make_strict_combined_prob(0.51, 0.54, 0.57)
        self.assertTrue(ok["available"])
        self.assertAlmostEqual(ok["combined_prob"], 0.54, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = pathlib.Path(tmp)
            comp = tdir / "comp.json"
            cdir = tdir / "cache"
            cdir.mkdir()
            comp.write_text(json.dumps({
                "generated": "2026-12-31T15:00:00Z",
                "games": [{
                    "slug": "nba-a-b-2026-12-31",
                    "sport": "NBA",
                    "start": "2026-12-31T23:00:00Z",
                    "date": "2026-12-31",
                    "away": "A",
                    "home": "B",
                    "checked": "2026-12-31T15:00:00Z",
                    "versions": {"original": "nba_6yr", "claude": "claude_v2", "codex": "cx_v2"},
                    "markets": [{
                        "market_type": "ML",
                        "slug": "nba-a-b-ml",
                        "line": None,
                        "bid": 0.49,
                        "ask": 0.51,
                        "main": "posted",
                        "probabilities": {"original": 0.52, "claude": None, "codex": 0.56},
                    }],
                }],
            }))
            board = build_four_agent_games_board(agent="combined", comparison_path=comp, cache_dir=cdir)
            self.assertEqual(board["combined_summary"]["markets_3_of_3_available"], 0)
            self.assertEqual(board["combined_summary"]["markets_unavailable_missing_agent"], 1)
            self.assertEqual(board["games"][0]["markets"][0]["combined_available"], False)
            self.assertIsNone(board["games"][0]["markets"][0]["probabilities"]["combined"])

    def test_12_six_category_separation_and_ledger_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            droot = pathlib.Path(tmp)
            payload = {
                "counts": {"total_forecasts_recorded": 42},
                "prospective_challengers": [],
                "plays": [
                    {
                        "provider": "antigravity",
                        "sport": "NBA",
                        "model_version": "nba_6yr",
                        "pregame_valid": True,
                        "flags": [],
                        "scheduled_start_utc": "2026-12-31T23:00:00Z",
                        "issue_utc": "2026-12-31T17:00:00Z",
                        "durable_write_utc": "2026-12-31T17:00:05Z",
                        "quote_utc": "2026-12-31T16:59:30Z",
                        "current_status": "WON",
                        "units_pnl": 0.9,
                    },
                    {
                        "provider": "claude",
                        "sport": "NHL",
                        "model_version": "claude_nhl_players_v3.2",
                        "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                        "pregame_valid": True,
                        "flags": [],
                        "scheduled_start_utc": "2026-12-31T23:00:00Z",
                        "issue_utc": "2026-12-31T17:00:00Z",
                        "durable_write_utc": "2026-12-31T17:00:05Z",
                        "quote_utc": "2026-12-31T16:59:30Z",
                        "current_status": "OPEN",
                    },
                    {
                        "provider": "codex",
                        "sport": "NBA",
                        "model_version": "codex_v1",
                        "pregame_valid": False,
                        "flags": ["LATE_PERSISTENCE"],
                        "scheduled_start_utc": "2026-12-31T23:00:00Z",
                        "issue_utc": "2026-12-31T22:55:00Z",
                        "durable_write_utc": "2026-12-31T23:02:00Z",
                        "quote_utc": "2026-12-31T22:54:30Z",
                        "current_status": "LOST",
                        "units_pnl": -1.0,
                    },
                ],
            }
            six = build_six_category_records(paper_payload=payload, data_root=droot, agent_filter="all")
            self.assertEqual(six["qualified_paper_plays"]["summary"]["total"], 1)
            self.assertEqual(six["qualified_paper_plays"]["frozen_6yr_prospective_summary"]["total"], 1)
            self.assertEqual(six["experimental_models"]["summary"]["total"], 1)
            self.assertEqual(six["quarantined_predictions"]["summary"]["total"], 1)
            self.assertEqual(
                six["qualified_paper_plays"]["summary"]["total"]
                + six["experimental_models"]["summary"]["total"]
                + six["quarantined_predictions"]["summary"]["total"],
                len(payload["plays"]),
            )
            self.assertEqual(six["prospective_predictions"]["total_forecasts_recorded"], 42)
            self.assertEqual(six["quarantined_predictions"]["exclusion_reason_counts"]["LATE_PERSISTENCE"], 1)


if __name__ == "__main__":
    unittest.main()
