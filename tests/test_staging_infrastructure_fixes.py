"""Regression tests for full-ledger (>10,000 records) accounting, canonical 0.0695 fees,
Codex INVALID_FEE non-mutating revalidation, strict-movement challengers, and retired-model routing.
"""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from decimal import Decimal

from betting_analyst.agent_views import (
    build_six_category_records,
    load_full_enriched_plays,
)
from betting_analyst.exchange_fees import (
    PM_US_API_TAKER_THETA,
    pm_us_taker_fee_per_contract,
    pm_us_taker_fee_usd,
    revalidate_fee_quarantined_record,
)
from betting_analyst.forecast_integrity import canonical_pm_taker_fee
from betting_analyst.paper_tracking import (
    _ACTIVE_WINNING_MODEL_VERSIONS,
    pm_taker_fee,
    record_durable_issues,
)
from betting_analyst.pm_us_bot import gross_taker_fee_usd
from betting_analyst.strict_movement import (
    compute_strict_observed_movement,
    evaluate_strict_movement_challenger_play,
)
from betting_analyst.winning_games_board import QUALIFIED_PRODUCTION_MODEL_BY_SPORT


class TestStagingInfrastructureFixes(unittest.TestCase):
    def test_01_single_authoritative_fee_schedule_0695_everywhere(self) -> None:
        self.assertEqual(PM_US_API_TAKER_THETA, 0.0695)
        for px in (0.10, 0.25, 0.50, 0.65, 0.80):
            expected = round(0.0695 * px * (1.0 - px), 4)
            self.assertEqual(pm_us_taker_fee_per_contract(px), expected)
            self.assertEqual(canonical_pm_taker_fee(px), expected)
            self.assertEqual(pm_taker_fee(px), expected)
        # 100 contracts at $0.50 = $1.7375 -> $1.74 rounded up to cent (matches docs.polymarket.us/fees.md)
        self.assertEqual(pm_us_taker_fee_usd(100, Decimal("0.50")), Decimal("1.74"))
        self.assertEqual(gross_taker_fee_usd(100, Decimal("0.50")), Decimal("1.74"))
        # Maker fee on standard straight market = 0.0
        self.assertEqual(pm_us_taker_fee_per_contract(0.50, is_maker=True), 0.0)
        self.assertEqual(pm_us_taker_fee_usd(100, Decimal("0.50"), is_maker=True), Decimal("0.00"))

    def test_02_full_ledger_accounting_exceeding_10000_records_zero_truncation(self) -> None:
        """Synthetic immutable ledger of 10,500 records (> 10,000) must reconcile 100% with zero 5k truncation."""
        n_total = 10_500
        with tempfile.TemporaryDirectory() as tmp:
            data_root = pathlib.Path(tmp)
            pt_dir = data_root / "paper_tracking"
            pt_dir.mkdir(parents=True)
            issues_path = pt_dir / "issued_plays.jsonl"
            events_path = pt_dir / "play_events.jsonl"

            # First 6,000 records (oldest) are LOST (-1.0u each); newest 4,500 records are WON (+0.90u each).
            # A broken 5,000-cap system would evict 5,500 oldest losses and falsely show positive profit!
            expected_wins = 4_500
            expected_losses = 6_000
            expected_units = round(expected_wins * 0.90 - expected_losses * 1.0, 2)  # 4050 - 6000 = -1950.0

            with issues_path.open("w", encoding="utf-8") as fi, events_path.open("w", encoding="utf-8") as fe:
                for i in range(n_total):
                    day = 1 + (i // 500)
                    hh = (i % 20)
                    is_win = i >= 6_000
                    iid = f"syn-{i:06d}"
                    rec = {
                        "issuance_id": iid,
                        "provider": "antigravity",
                        "sport": "NBA",
                        "model_version": "nba_6yr",
                        "game_id": f"g-{i // 2}",
                        "matchup": f"A{i // 2} @ B{i // 2}",
                        "market": "SPREAD",
                        "selection": "A -2.5",
                        "displayed_price": 0.50,
                        "fee": 0.0174,
                        "probability": 0.58,
                        "edge": 0.0626,
                        "pregame_valid": True,
                        "flags": [],
                        "exclusion_reasons": [],
                        "scheduled_start_utc": f"2026-12-{day:02d}T23:00:00Z",
                        "issue_utc": f"2026-12-{day:02d}T{hh:02d}:00:00Z",
                        "durable_write_utc": f"2026-12-{day:02d}T{hh:02d}:00:05Z",
                        "quote_utc": f"2026-12-{day:02d}T{hh:02d}:00:00Z",
                        "quote_age_seconds": 5.0,
                    }
                    fi.write(json.dumps(rec) + "\n")
                    ev = {
                        "event_type": "SETTLED",
                        "issuance_id": iid,
                        "result": "WON" if is_win else "LOST",
                        "units_pnl": 0.90 if is_win else -1.0,
                        "event_utc": f"2026-12-{day:02d}T23:59:00Z",
                    }
                    fe.write(json.dumps(ev) + "\n")

            loaded, src = load_full_enriched_plays(data_root=data_root)
            self.assertEqual(src, "full_immutable_jsonl")
            self.assertEqual(len(loaded), n_total)

            # Paginate display to 50 rows while verifying all-time KPIs reconcile against ALL 10,500 records!
            six = build_six_category_records(
                paper_payload={"counts": {"total_forecasts_recorded": n_total}, "plays": []},
                data_root=data_root,
                agent_filter="antigravity",
                offset=0,
                limit=50,
            )
            self.assertEqual(six["ledger_accounting"]["total_records_evaluated"], n_total)
            self.assertFalse(six["ledger_accounting"]["truncated"])
            q_sum = six["qualified_paper_plays"]["summary"]
            self.assertEqual(q_sum["total"], n_total)
            self.assertEqual(q_sum["wins"], expected_wins)
            self.assertEqual(q_sum["losses"], expected_losses)
            self.assertAlmostEqual(q_sum["units_pnl"], expected_units, places=2)
            self.assertEqual(six["qualified_paper_plays"]["total_available"], n_total)
            # Pagination strictly affects display slice ONLY!
            self.assertEqual(len(six["qualified_paper_plays"]["sample"]), 50)
            # 7-slice chronological dedup (2 plays per game -> 5,250 unique games)
            s_game = six["seven_slice_evaluation"]["4_one_per_game_chrono"]
            self.assertEqual(s_game["total"], n_total // 2)
            self.assertEqual(s_game["unique_games"], n_total // 2)
            self.assertIsNotNone(q_sum["brier"])
            self.assertIsNotNone(q_sum["log_loss"])
            self.assertIsNotNone(q_sum["calibration_ece"])
            self.assertGreater(q_sum["max_drawdown_units"], 0.0)
            self.assertIsNotNone(q_sum["roi_ci95_game_clustered"])

    def test_03_codex_invalid_fee_revalidation_preserves_original_and_never_auto_qualifies(self) -> None:
        base = {
            "issuance_id": "cx-1",
            "provider": "codex",
            "sport": "NBA",
            "model_version": "codex_nba_informed_paper_v4.1",
            "displayed_price": 0.50,
            "fee": 0.02,
            "probability": 0.56,
            "edge": 0.04,
            "flags": ["INVALID_FEE"],
            "scheduled_start_utc": "2026-12-31T23:00:00Z",
            "issue_utc": "2026-12-31T17:00:00Z",
            "durable_write_utc": "2026-12-31T17:00:05Z",
            "quote_utc": "2026-12-31T16:59:30Z",
            "quote_age_seconds": 30.0,
            "current_status": "WON",
        }
        res_ok = revalidate_fee_quarantined_record(base)
        self.assertTrue(res_ok["revalidation_passed"])
        self.assertEqual(res_ok["canonical_fee"], 0.0174)
        self.assertAlmostEqual(res_ok["recalculated_edge"], 0.0426, places=4)
        # Original record untouched!
        self.assertEqual(base["fee"], 0.02)
        self.assertEqual(base["flags"], ["INVALID_FEE"])

        # Must FAIL revalidation if edge after canonical fee is < 2%
        low_edge = dict(base, probability=0.525)
        res_low = revalidate_fee_quarantined_record(low_edge)
        self.assertFalse(res_low["revalidation_passed"])
        self.assertIn("INSUFFICIENT_RECALCULATED_EDGE", res_low["revalidation_failures"])

        # Must FAIL revalidation if ALSO has LATE_PERSISTENCE
        late = dict(base, flags=["INVALID_FEE", "LATE_PERSISTENCE"], durable_write_utc="2026-12-31T23:05:00Z")
        res_late = revalidate_fee_quarantined_record(late)
        self.assertFalse(res_late["revalidation_passed"])
        self.assertIn("LATE_PERSISTENCE", res_late["revalidation_failures"])

    def test_04_strict_movement_never_defaults_missing_24h_quote_to_zero(self) -> None:
        stm, valid, reason = compute_strict_observed_movement(
            market="SPREAD",
            side_is_a=True,
            early_prob_a=None,
            now_prob_a=0.52,
            early_quote_utc=None,
            now_quote_utc="2026-12-31T17:00:00Z",
            scheduled_start_utc="2026-12-31T23:00:00Z",
            early_line=None,
            now_line=-3.5,
        )
        self.assertIsNone(stm)
        self.assertFalse(valid)
        self.assertEqual(reason, "MISSING_EARLY_24H_QUOTE_UTC")

        ctrl = {
            "issuance_id": "ctrl-nba-1",
            "provider": "antigravity",
            "sport": "NBA",
            "model_version": "nba_6yr",
            "market": "SPREAD",
            "side": "YES",
            "scheduled_start_utc": "2026-12-31T23:00:00Z",
        }
        # Missing 24h quote -> challenger does NOT fire; control untouched
        chal_none, r_miss = evaluate_strict_movement_challenger_play(
            ctrl,
            early_prob_a=None,
            now_prob_a=0.52,
            early_quote_utc=None,
            now_quote_utc="2026-12-31T17:00:00Z",
            early_line=None,
            now_line=-3.5,
        )
        self.assertIsNone(chal_none)
        self.assertEqual(ctrl["model_version"], "nba_6yr")

        # Valid 24h quote showing line move from -2.5 to -3.5 (+2.5% movement toward home) -> fires nba_6yr_strict_move!
        chal_ok, r_ok = evaluate_strict_movement_challenger_play(
            ctrl,
            early_prob_a=0.50,
            now_prob_a=0.51,
            early_quote_utc="2026-12-30T23:00:00Z",
            now_quote_utc="2026-12-31T17:00:00Z",
            early_line=-2.5,
            now_line=-3.5,
        )
        self.assertIsNotNone(chal_ok)
        self.assertEqual(chal_ok["model_version"], "nba_6yr_strict_move")
        self.assertEqual(chal_ok["control_model_version"], "nba_6yr")
        self.assertNotEqual(chal_ok["issuance_id"], ctrl["issuance_id"])
        self.assertGreaterEqual(chal_ok["strict_observed_movement"], 0.005)

    def test_05_retired_models_routed_out_of_primary_ledger_and_no_hardcoded_active_lists(self) -> None:
        # Registry-driven sets exclude failed nhl_6yr & ncaaf_6yr
        self.assertEqual(_ACTIVE_WINNING_MODEL_VERSIONS, frozenset({"nba_6yr", "ncaab_6yr", "nfl_6yr"}))
        self.assertEqual(QUALIFIED_PRODUCTION_MODEL_BY_SPORT, {"NBA": "nba_6yr", "NCAAB": "ncaab_6yr", "NFL": "nfl_6yr"})

        with tempfile.TemporaryDirectory() as tmp:
            pdir = pathlib.Path(tmp)
            retired_play = {
                "provider": "antigravity",
                "model_version": "ag_v4_1_fundamental_v4.1",
                "sport": "NBA",
                "event_id": "nba-a-b-2026-12-31",
                "market": "ML",
                "market_slug": "nba-a-b-ml",
                "side": "YES",
                "selection": "A ML",
                "displayed_price": 0.50,
                "fee": 0.0174,
                "probability": 0.58,
                "edge": 0.0626,
                "quote_utc": "2026-12-31T17:00:00Z",
                "issue_utc": "2026-12-31T17:00:10Z",
                "scheduled_start_utc": "2026-12-31T23:00:00Z",
            }
            active_play = dict(retired_play, model_version="nba_6yr")
            res = record_durable_issues(
                paper_dir=pdir,
                plays=[retired_play, active_play],
                durable_write_utc="2026-12-31T17:00:15Z",
            )
            self.assertEqual(res["new_unique_writes"], 1)
            self.assertEqual(res["retired_research_routed"], 1)
            primary_rows = [json.loads(ln) for ln in (pdir / "issued_plays.jsonl").read_text().splitlines() if ln.strip()]
            retired_rows = [json.loads(ln) for ln in (pdir / "retired_research_plays.jsonl").read_text().splitlines() if ln.strip()]
            self.assertEqual([r["model_version"] for r in primary_rows], ["nba_6yr"])
            self.assertEqual([r["model_version"] for r in retired_rows], ["ag_v4_1_fundamental_v4.1"])

    def test_6_simultaneous_strict_movement_challenger_emission_in_collectors(self) -> None:
        from betting_analyst.paper_tracking import _derive_strict_movement_challenger_plays

        ctrl_with_24h = {
            "provider": "antigravity",
            "model_version": "nba_6yr",
            "sport": "NBA",
            "event_slug": "nba-bos-lal-2027-01-05",
            "market": "ML",
            "market_slug": "nba-bos-lal-ml",
            "side": "NO",  # Home (LAL)
            "best_ask": 0.54,
            "best_bid": 0.53,
            "displayed_price": 0.54,
            "fee": pm_us_taker_fee_per_contract(0.54),
            "probability": 0.61,
            "edge": 0.0528,
            "quote_utc": "2027-01-05T19:00:00Z",
            "issue_utc": "2027-01-05T19:00:05Z",
            "scheduled_start_utc": "2027-01-06T00:30:00Z",
            "_strict_p_mkt_no": 0.54,  # Home moved up +0.02 from 0.52 (24h prior)
        }
        ctrl_missing_24h = dict(
            ctrl_with_24h,
            event_slug="nba-den-phx-2027-01-05",
            market_slug="nba-den-phx-ml",
            _strict_p_mkt_no=0.54,
        )
        open_ledger = {
            "NBA|nba-bos-lal-2027-01-05|ML": {
                "first_seen_utc": "2027-01-05T00:30:00Z",  # 24h before tipoff
                "open_p_mkt_no": 0.52,
                "open_line": None,
            }
        }
        chals, sm_meta = _derive_strict_movement_challenger_plays(
            control_plays=[ctrl_with_24h, ctrl_missing_24h],
            open_ledger=open_ledger,
            sport="NBA",
            now_str="2027-01-05T19:00:05Z",
            existing_ids=set(),
            locked_event_markets=set(),
        )
        # Frozen control plays stay untouched (and internal _strict_p_mkt_no popped cleanly)
        self.assertEqual(ctrl_with_24h["model_version"], "nba_6yr")
        self.assertNotIn("_strict_p_mkt_no", ctrl_with_24h)
        # Only the play with genuinely observed 24h quote emits a strict-move challenger
        self.assertEqual(len(chals), 1)
        self.assertEqual(chals[0]["model_version"], "nba_6yr_strict_move")
        self.assertEqual(chals[0]["control_model_version"], "nba_6yr")
        self.assertEqual(chals[0]["qualification_tier"], "PROSPECTIVE_CHALLENGER_STRICT_MOVEMENT")
        self.assertAlmostEqual(chals[0]["strict_observed_movement"], 0.02, places=6)
        self.assertEqual(sm_meta["strict_move_challengers_emitted"], 1)
        self.assertEqual(sm_meta["strict_move_skip_reasons"].get("MISSING_EARLY_24H_QUOTE"), 1)


if __name__ == "__main__":
    unittest.main()
