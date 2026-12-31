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

    def test_07_strict_24h_horizon_rejects_7h_quote_and_enforces_exact_window(self) -> None:
        from betting_analyst.strict_movement import (
            STRICT_24H_HORIZON_CONTRACT,
            select_24h_reference_quote,
            validate_24h_horizon_timestamps,
        )
        from betting_analyst.paper_tracking import _derive_strict_movement_challenger_plays

        # Exact user-reported failure case: early quote only 7h before start (16:00Z vs 23:00Z)
        ctrl_repro = {
            "issuance_id": "repro-nba-ml-7h",
            "provider": "antigravity",
            "sport": "NBA",
            "model_version": "nba_6yr",
            "market": "ML",
            "side": "YES",
            "scheduled_start_utc": "2026-12-31T23:00:00Z",
        }
        chal_7h, reason_7h = evaluate_strict_movement_challenger_play(
            ctrl_repro,
            early_prob_a=0.45,
            now_prob_a=0.48,
            early_quote_utc="2026-12-31T16:00:00Z",  # 7h before start -> MUST FAIL!
            now_quote_utc="2026-12-31T17:00:00Z",    # 6h before start
        )
        self.assertIsNone(chal_7h)
        self.assertTrue(reason_7h.startswith("EARLY_QUOTE_OUTSIDE_24H_HORIZON"), reason_7h)
        self.assertEqual(ctrl_repro["model_version"], "nba_6yr")

        # Direct compute_strict_observed_movement also rejects 7h quote
        stm_7h, ok_7h, r_stm_7h = compute_strict_observed_movement(
            market="ML",
            side_is_a=True,
            early_prob_a=0.45,
            now_prob_a=0.48,
            early_quote_utc="2026-12-31T16:00:00Z",
            now_quote_utc="2026-12-31T17:00:00Z",
            scheduled_start_utc="2026-12-31T23:00:00Z",
        )
        self.assertIsNone(stm_7h)
        self.assertFalse(ok_7h)
        self.assertTrue(r_stm_7h.startswith("EARLY_QUOTE_OUTSIDE_24H_HORIZON"), r_stm_7h)

        # Boundary checks: 17.9h rejected, 30.1h rejected, 18.0h accepted, 24.0h accepted, 30.0h accepted
        ok_179, r_179, _ = validate_24h_horizon_timestamps(
            early_quote_utc="2026-12-31T05:06:00Z",  # 17.9h before 23:00Z
            now_quote_utc="2026-12-31T17:00:00Z",
            scheduled_start_utc="2026-12-31T23:00:00Z",
        )
        self.assertFalse(ok_179)
        self.assertTrue(r_179.startswith("EARLY_QUOTE_OUTSIDE_24H_HORIZON"))

        ok_301, r_301, _ = validate_24h_horizon_timestamps(
            early_quote_utc="2026-12-30T16:54:00Z",  # 30.1h before 23:00Z
            now_quote_utc="2026-12-31T17:00:00Z",
            scheduled_start_utc="2026-12-31T23:00:00Z",
        )
        self.assertFalse(ok_301)
        self.assertTrue(r_301.startswith("EARLY_QUOTE_OUTSIDE_24H_HORIZON"))

        # Current quote outside execution window (>8h before start) rejected
        ok_cur_late, r_cur_late, _ = validate_24h_horizon_timestamps(
            early_quote_utc="2026-12-30T23:00:00Z",  # 24.0h before
            now_quote_utc="2026-12-31T14:00:00Z",    # 9.0h before (>8.0h max)
            scheduled_start_utc="2026-12-31T23:00:00Z",
        )
        self.assertFalse(ok_cur_late)
        self.assertTrue(r_cur_late.startswith("CURRENT_QUOTE_OUTSIDE_EXECUTION_WINDOW"))

        # Valid 24h->6h pair qualifies cleanly with full horizon audit metadata
        chal_24h, reason_24h = evaluate_strict_movement_challenger_play(
            ctrl_repro,
            early_prob_a=0.45,
            now_prob_a=0.48,
            early_quote_utc="2026-12-30T23:00:00Z",  # exactly 24h before start
            now_quote_utc="2026-12-31T17:00:00Z",    # exactly 6h before start
        )
        self.assertIsNotNone(chal_24h)
        self.assertEqual(reason_24h, "QUALIFIED_STRICT_MOVEMENT_CHALLENGER")
        self.assertEqual(chal_24h["strict_movement_horizon_contract"], STRICT_24H_HORIZON_CONTRACT.contract_version)
        self.assertAlmostEqual(chal_24h["strict_movement_early_lead_hours"], 24.0, places=2)
        self.assertAlmostEqual(chal_24h["strict_movement_current_lead_hours"], 6.0, places=2)
        self.assertAlmostEqual(chal_24h["strict_movement_elapsed_hours"], 18.0, places=2)

        # Quote-selection rule picks closest-to-24h inside [18h, 30h] and ignores 7h & 35h
        chosen = select_24h_reference_quote(
            [
                {"quote_utc": "2026-12-31T16:00:00Z", "p": 0.45},  # 7h -> excluded
                {"quote_utc": "2026-12-30T12:00:00Z", "p": 0.41},  # 35h -> excluded
                {"quote_utc": "2026-12-31T03:00:00Z", "p": 0.44},  # 20h -> valid (dist 4h)
                {"quote_utc": "2026-12-30T23:30:00Z", "p": 0.43},  # 23.5h -> closest (dist 0.5h)
            ],
            scheduled_start_utc="2026-12-31T23:00:00Z",
        )
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["quote_utc"], "2026-12-30T23:30:00Z")

        # Collector helper rejects open_ledger containing ONLY a 7h-before-start quote!
        ctrl_7h_live = {
            "provider": "antigravity",
            "model_version": "nba_6yr",
            "sport": "NBA",
            "event_slug": "nba-7h-only-2026-12-31",
            "market": "ML",
            "market_slug": "nba-7h-only-ml",
            "side": "YES",
            "quote_utc": "2026-12-31T17:00:00Z",
            "scheduled_start_utc": "2026-12-31T23:00:00Z",
            "_strict_p_mkt_no": 0.52,  # P(YES) = 0.48
        }
        open_ledger_7h = {
            "NBA|nba-7h-only-2026-12-31|ML": {
                "first_seen_utc": "2026-12-31T16:00:00Z",  # 7h before start!
                "open_p_mkt_no": 0.55,                     # P(YES) = 0.45
                "open_line": None,
            }
        }
        chals_7h, meta_7h = _derive_strict_movement_challenger_plays(
            control_plays=[ctrl_7h_live],
            open_ledger=open_ledger_7h,
            sport="NBA",
            now_str="2026-12-31T17:00:05Z",
            existing_ids=set(),
            locked_event_markets=set(),
        )
        self.assertEqual(len(chals_7h), 0)
        self.assertEqual(meta_7h["strict_move_skip_reasons"].get("EARLY_QUOTE_OUTSIDE_24H_HORIZON"), 1)
        self.assertEqual(ctrl_7h_live["model_version"], "nba_6yr")

    def test_08_missing_or_corrupt_ledger_files_fail_closed_never_labeled_complete(self) -> None:
        from betting_analyst.agent_views import load_full_enriched_plays_with_status
        from betting_analyst.paper_tracking import compute_paper_scoreboard

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pt = root / "paper_tracking"
            pt.mkdir(parents=True, exist_ok=True)

            # Case A: Both files missing -> MUST report ledger_complete=False, truncated=None
            rows_a, st_a = load_full_enriched_plays_with_status(data_root=root, paper_payload={"plays": []})
            self.assertEqual(rows_a, [])
            self.assertFalse(st_a["ledger_complete"])
            self.assertIsNone(st_a["truncated"])
            self.assertIn("issued_plays.jsonl", st_a["missing_ledger_files"])
            self.assertIn("play_events.jsonl", st_a["missing_ledger_files"])
            rec_a = build_six_category_records(paper_payload={}, data_root=root, agent_filter="all")
            self.assertFalse(rec_a["ledger_accounting"]["ledger_complete"])
            self.assertIsNone(rec_a["ledger_accounting"]["truncated"])
            sb_a = compute_paper_scoreboard(paper_dir=pt, prod_data_dir=root, winning_models_only=False)
            self.assertFalse(sb_a["reconciliation_audit"]["ledger_complete"])
            self.assertIsNone(sb_a["reconciliation_audit"]["plays_payload_truncated"])

            # Case B: issued_plays.jsonl present, play_events.jsonl missing -> MUST fail closed
            (pt / "issued_plays.jsonl").write_text(
                json.dumps({"issuance_id": "p1", "provider": "antigravity", "model_version": "nba_6yr"}) + "\n",
                encoding="utf-8",
            )
            rows_b, st_b = load_full_enriched_plays_with_status(data_root=root, paper_payload={})
            self.assertEqual(len(rows_b), 1)
            self.assertFalse(st_b["ledger_complete"])
            self.assertIsNone(st_b["truncated"])
            self.assertEqual(st_b["missing_ledger_files"], ["play_events.jsonl"])

            # Case C: both present, 1 corrupt JSONL line -> MUST flag incomplete
            (pt / "play_events.jsonl").write_text("", encoding="utf-8")
            with (pt / "issued_plays.jsonl").open("a", encoding="utf-8") as fh:
                fh.write("{CORRUPT_JSON\n")
            rows_c, st_c = load_full_enriched_plays_with_status(data_root=root, paper_payload={})
            self.assertEqual(len(rows_c), 1)
            self.assertFalse(st_c["ledger_complete"])
            self.assertEqual(st_c["corrupt_jsonl_lines"], 1)
            self.assertEqual(st_c["completeness_status"], "INCOMPLETE_CORRUPT_LEDGER_LINES")

            # Case D: clean valid files -> ledger_complete=True, truncated=False
            (pt / "issued_plays.jsonl").write_text(
                json.dumps({"issuance_id": "p1", "provider": "antigravity", "model_version": "nba_6yr"}) + "\n",
                encoding="utf-8",
            )
            rows_d, st_d = load_full_enriched_plays_with_status(data_root=root, paper_payload={})
            self.assertEqual(len(rows_d), 1)
            self.assertTrue(st_d["ledger_complete"])
            self.assertFalse(st_d["truncated"])
            self.assertEqual(st_d["completeness_status"], "COMPLETE_FULL_IMMUTABLE_LEDGER")

    def test_09_csv_export_fails_closed_on_every_incomplete_ledger_condition(self) -> None:
        from betting_analyst.agent_views import export_paper_tracking_csv

        sample_play = {
            "issuance_id": "p-csv-1",
            "provider": "antigravity",
            "model_version": "nba_6yr",
            "sport": "NBA",
            "event_slug": "nba-a-b-2026-12-31",
            "market": "ML",
            "side": "YES",
            "selection": "A ML",
            "displayed_price": 0.50,
            "best_ask": 0.50,
            "fee": 0.0174,
            "probability": 0.58,
            "edge": 0.0626,
            "quote_utc": "2026-12-31T17:00:00Z",
            "issue_utc": "2026-12-31T17:00:05Z",
            "durable_write_utc": "2026-12-31T17:00:10Z",
            "scheduled_start_utc": "2026-12-31T23:00:00Z",
            "pregame_valid": True,
            "flags": [],
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pt = root / "paper_tracking"
            pt.mkdir(parents=True, exist_ok=True)

            # 1. Missing both issued_plays.jsonl and play_events.jsonl -> HTTP 503
            st1, raw1, err1, ls1 = export_paper_tracking_csv(data_root=root, agent_filter="all")
            self.assertEqual(st1, 503)
            self.assertIsNone(raw1)
            self.assertFalse(err1["ok"])
            self.assertFalse(ls1["ledger_complete"])

            # 2. Missing play_events.jsonl ONLY (issued_plays.jsonl exists!) -> MUST STILL fail closed with HTTP 503
            (pt / "issued_plays.jsonl").write_text(json.dumps(sample_play) + "\n", encoding="utf-8")
            st2, raw2, err2, ls2 = export_paper_tracking_csv(data_root=root, agent_filter="all")
            self.assertEqual(st2, 503)
            self.assertIsNone(raw2)
            self.assertEqual(ls2["missing_ledger_files"], ["play_events.jsonl"])

            # 3. Corrupt JSONL record in play_events.jsonl -> MUST fail closed with HTTP 503
            (pt / "play_events.jsonl").write_text("{BROKEN_EVENT_JSON\n", encoding="utf-8")
            st3, raw3, err3, ls3 = export_paper_tracking_csv(data_root=root, agent_filter="all")
            self.assertEqual(st3, 503)
            self.assertIsNone(raw3)
            self.assertEqual(ls3["corrupt_jsonl_lines"], 1)

            # 4. Corrupt JSONL record in issued_plays.jsonl -> MUST fail closed with HTTP 503
            (pt / "play_events.jsonl").write_text("", encoding="utf-8")
            with (pt / "issued_plays.jsonl").open("a", encoding="utf-8") as fh:
                fh.write("NOT_JSON\n")
            st4, raw4, err4, ls4 = export_paper_tracking_csv(data_root=root, agent_filter="all")
            self.assertEqual(st4, 503)
            self.assertIsNone(raw4)
            self.assertEqual(ls4["corrupt_jsonl_lines"], 1)

            # 5. Unreadable play_events.jsonl (directory instead of file -> OSError) -> MUST fail closed with HTTP 503
            (pt / "issued_plays.jsonl").write_text(json.dumps(sample_play) + "\n", encoding="utf-8")
            (pt / "play_events.jsonl").unlink()
            (pt / "play_events.jsonl").mkdir()
            st5, raw5, err5, ls5 = export_paper_tracking_csv(data_root=root, agent_filter="all")
            self.assertEqual(st5, 503)
            self.assertIsNone(raw5)
            self.assertTrue(len(ls5["io_errors"]) >= 1)
            (pt / "play_events.jsonl").rmdir()

            # 6. Clean complete ledger -> HTTP 200 with valid CSV containing the play
            (pt / "play_events.jsonl").write_text("", encoding="utf-8")
            st6, raw6, err6, ls6 = export_paper_tracking_csv(data_root=root, agent_filter="all")
            self.assertEqual(st6, 200)
            self.assertIsNone(err6)
            self.assertTrue(ls6["ledger_complete"])
            self.assertEqual(ls6["exported_row_count"], 1)
            csv_txt = raw6.decode("utf-8")
            self.assertIn("nba_6yr", csv_txt)
            self.assertIn("durable_write_utc", csv_txt.splitlines()[0])

    def test_10_dashboard_ui_ledger_complete_warning_and_kpi_suppression(self) -> None:
        import shutil
        import subprocess
        from betting_analyst.dashboard_ui import DASHBOARD_HTML

        self.assertIn('id="rec-ledger-warning"', DASHBOARD_HTML)
        self.assertIn("ledger_complete", DASHBOARD_HTML)
        if not shutil.which("node"):
            return

        # Extract renderRecords() and run directly in Node against a minimal DOM harness
        start = DASHBOARD_HTML.index("function renderRecords()")
        end = DASHBOARD_HTML.index("function setHistYear(", start)
        render_src = DASHBOARD_HTML[start:end]

        harness = r"""
const assert = require('node:assert/strict');
const els = {};
function mkEl(id) {
  const attrs = {};
  return {
    id, innerHTML: '', textContent: '', href: '', download: '', title: '',
    style: {},
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return attrs[k]; },
    removeAttribute(k) { delete attrs[k]; },
  };
}
for (const id of ['rec-cat-banner','rec-ledger-warning','btn-live-csv','rec-kpis','rec-models-body','rec-sports','rec-model','rec-plays-body']) {
  els[id] = mkEl(id);
}
const document = { getElementById(id) { return els[id] || null; } };
const window = { __STATIC_OVERVIEW__: true };
const SPORT_ORDER = ['NBA', 'NCAAB', 'NFL'];
const MODELS = {
  NBA: { ver: 'nba_6yr', label: 'NBA 6yr', bt: '+9.6%' },
  NCAAB: { ver: 'ncaab_6yr', label: 'NCAAB 6yr', bt: '+15.1%' },
  NFL: { ver: 'nfl_6yr', label: 'NFL 6yr', bt: '+9.7%' },
};
function esc(s) { return String(s ?? ''); }
function filterByWindow(rows) { return rows || []; }
function getActivePlays() { return []; }
function summarizePlays(rows) { return { w: 0, l: 0, push: 0, open: (rows||[]).length, unitsPnl: 0, unitsStaked: 0, roi: null, clv: null, clvN: 0 }; }
function playStatus(p) { return p.current_status || 'OPEN'; }
function isSettledStatus(s) { return ['WON','LOST','PUSH','VOID'].includes(s); }
function fmtLocalShort(s) { return String(s || ''); }
function fmtPct(x) { return String(x ?? ''); }
function fmtCents(x) { return String(x ?? ''); }
function renderHistoricalBacktest() {}
function loadHistoricalBacktest() {}

""" + render_src + r"""

// Case 1: Incomplete ledger -> prominent warning shown, all-time profitability SUPPRESSED, CSV disabled
let state = {
  agentView: 'antigravity',
  recCategory: 'qualified_paper_plays',
  recWindow: 'all_time',
  recSport: 'ALL',
  recModel: 'ALL',
  recStatus: 'ALL',
  paper: {
    ledger_complete: false,
    six_categories: {
      ledger_accounting: {
        ledger_complete: false,
        completeness_status: 'INCOMPLETE_MISSING_LEDGER_FILES',
        missing_ledger_files: ['play_events.jsonl'],
        corrupt_jsonl_lines: 0,
        io_errors: [],
      },
      qualified_paper_plays: {
        summary: { total: 12, wins: 10, losses: 2, pushes: 0, open: 0, units_pnl: 8.5, roi_pct: 70.8, avg_clv_cents: 1.2, clv_n: 12 },
        sample: [],
      },
    },
  },
};
renderRecords();
assert.equal(els['rec-ledger-warning'].style.display, 'block');
assert.ok(els['rec-ledger-warning'].textContent.includes('INCOMPLETE_MISSING_LEDGER_FILES'));
assert.ok(els['rec-ledger-warning'].textContent.includes('play_events.jsonl'));
assert.ok(els['rec-kpis'].innerHTML.includes('SUPPRESSED'));
assert.ok(els['rec-kpis'].innerHTML.includes('UNAVAILABLE'));
assert.ok(!els['rec-kpis'].innerHTML.includes('+8.50u'));
assert.ok(!els['rec-kpis'].innerHTML.includes('+70.8%'));
assert.equal(els['btn-live-csv'].getAttribute('aria-disabled'), 'true');
assert.equal(els['btn-live-csv'].href, '#');

// Case 2: Complete ledger on Combined view -> warning hidden, full summary rendered, CSV uses agent=combined (NOT agent=all)
state.agentView = 'combined';
state.paper.ledger_complete = true;
state.paper.six_categories.ledger_accounting.ledger_complete = true;
state.paper.six_categories.ledger_accounting.completeness_status = 'COMPLETE_FULL_IMMUTABLE_LEDGER';
state.paper.six_categories.ledger_accounting.missing_ledger_files = [];
renderRecords();
assert.equal(els['rec-ledger-warning'].style.display, 'none');
assert.ok(els['rec-kpis'].innerHTML.includes('+8.50u'));
assert.ok(els['rec-kpis'].innerHTML.includes('+70.8%'));
assert.equal(els['btn-live-csv'].href, '/api/paper-tracking.csv?agent=combined');
assert.equal(els['btn-live-csv'].getAttribute('aria-disabled'), undefined);
"""
        proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"Node UI verification failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")

    def test_11_combined_equal_third_prospective_tracking_and_independent_reporting(self) -> None:
        from betting_analyst.agent_views import export_paper_tracking_csv
        from betting_analyst.paper_tracking import collect_combined_equal_third_plays

        mock_board = {
            "games": [
                {
                    "sport": "NBA",
                    "slug": "nba-bos-lal-2027-01-10",
                    "away": "BOS",
                    "home": "LAL",
                    "start": "2027-01-11T00:00:00Z",
                    "checked": "2027-01-10T18:00:00Z",
                    "model_updated": "2027-01-10T17:55:00Z",
                    "versions": {"antigravity": "nba_6yr", "claude": "claude_v2", "codex": "codex_nba_informed_paper_v4.1"},
                    "markets": [
                        {
                            "market_type": "ML",
                            "slug": "nba-bos-lal-ml",
                            "line": None,
                            "ask": 0.52,
                            "bid": 0.50,
                            "combined_available": True,
                            "probabilities": {"antigravity": 0.60, "claude": 0.57, "codex": 0.63, "combined": 0.60},
                            "quote_utc": "2027-01-10T18:00:00Z",
                        },
                        {
                            "market_type": "SPREAD",
                            "slug": "nba-bos-lal-sp",
                            "line": -3.5,
                            "ask": 0.51,
                            "bid": 0.49,
                            "combined_available": False,  # Codex missing -> MUST NOT emit!
                            "probabilities": {"antigravity": 0.62, "claude": 0.60, "codex": None, "combined": None},
                            "quote_utc": "2027-01-10T18:00:00Z",
                        },
                    ],
                }
            ]
        }
        c_plays, c_fc, c_meta = collect_combined_equal_third_plays(
            combined_board=mock_board,
            now_iso="2027-01-10T18:00:05Z",
        )
        self.assertEqual(c_meta["combined_3of3_markets"], 1)
        self.assertEqual(c_meta["combined_unavailable_markets"], 1)
        self.assertEqual(len(c_plays), 1)
        self.assertEqual(len(c_fc), 1)
        cp = c_plays[0]
        self.assertEqual(cp["provider"], "combined")
        self.assertEqual(cp["model_version"], "combined_equal_1_3_strict")
        self.assertAlmostEqual(cp["probability"], 0.60, places=6)
        self.assertAlmostEqual(cp["fee"], pm_us_taker_fee_per_contract(0.52), places=6)
        self.assertEqual(cp["component_weights"], {"antigravity": 1.0 / 3.0, "claude": 1.0 / 3.0, "codex": 1.0 / 3.0})

        # Persist Combined play alongside individual-agent plays and verify strict separation in API & CSV
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pt = root / "paper_tracking"
            pt.mkdir(parents=True)
            ag_play = {
                "issuance_id": "ag-1",
                "provider": "antigravity",
                "model_version": "nba_6yr",
                "sport": "NBA",
                "event_slug": "nba-bos-lal-2027-01-10",
                "market": "ML",
                "side": "YES",
                "displayed_price": 0.52,
                "best_ask": 0.52,
                "fee": pm_us_taker_fee_per_contract(0.52),
                "probability": 0.60,
                "edge": 0.0627,
                "quote_utc": "2027-01-10T18:00:00Z",
                "issue_utc": "2027-01-10T18:00:05Z",
                "durable_write_utc": "2027-01-10T18:00:10Z",
                "scheduled_start_utc": "2027-01-11T00:00:00Z",
                "pregame_valid": True,
                "flags": [],
            }
            cx_play = dict(ag_play, issuance_id="cx-1", provider="codex", model_version="codex_nba_informed_paper_v4.1")
            cb_play = dict(cp, issuance_id="cb-1", durable_write_utc="2027-01-10T18:00:10Z", pregame_valid=True, flags=[])
            (pt / "issued_plays.jsonl").write_text(
                "\n".join(json.dumps(x) for x in (ag_play, cx_play, cb_play)) + "\n",
                encoding="utf-8",
            )
            events = [
                {"issuance_id": "ag-1", "event_type": "SETTLED", "result": "WON", "units_pnl": 0.86, "event_utc": "2027-01-11T03:00:00Z"},
                {"issuance_id": "cx-1", "event_type": "SETTLED", "result": "LOST", "units_pnl": -1.0, "event_utc": "2027-01-11T03:00:00Z"},
                {"issuance_id": "cb-1", "event_type": "SETTLED", "result": "WON", "units_pnl": 0.86, "event_utc": "2027-01-11T03:00:00Z"},
            ]
            (pt / "play_events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

            # Combined view reports ONLY Combined's independent 1-0 (+0.86u) record
            rec_comb = build_six_category_records(paper_payload={}, data_root=root, agent_filter="combined")
            self.assertTrue(rec_comb["ledger_accounting"]["ledger_complete"])
            self.assertEqual(rec_comb["ledger_accounting"]["total_records_evaluated"], 1)
            self.assertEqual(rec_comb["seven_slice_evaluation"]["1_every_qualifying_prediction"]["wins"], 1)
            self.assertAlmostEqual(rec_comb["seven_slice_evaluation"]["1_every_qualifying_prediction"]["units_pnl"], 0.86, places=2)

            # Individual-agent aggregate ("all") evaluates ONLY the 2 individual-agent rows (1-1, -0.14u)
            # and reports Combined separately in `combined_equal_third_prospective`!
            rec_all = build_six_category_records(paper_payload={}, data_root=root, agent_filter="all")
            self.assertEqual(rec_all["ledger_accounting"]["total_records_evaluated"], 2)
            self.assertEqual(rec_all["ledger_accounting"]["combined_records_tracked_separately"], 1)
            self.assertEqual(rec_all["seven_slice_evaluation"]["1_every_qualifying_prediction"]["wins"], 1)
            self.assertEqual(rec_all["seven_slice_evaluation"]["1_every_qualifying_prediction"]["losses"], 1)
            self.assertAlmostEqual(rec_all["seven_slice_evaluation"]["1_every_qualifying_prediction"]["units_pnl"], -0.14, places=2)
            comb_sep = rec_all["combined_equal_third_prospective"]
            self.assertTrue(comb_sep["isolated_from_individual_agents"])
            self.assertEqual(comb_sep["total_records"], 1)
            self.assertEqual(comb_sep["qualified_summary"]["wins"], 1)
            self.assertAlmostEqual(comb_sep["qualified_summary"]["units_pnl"], 0.86, places=2)

            # CSV exports preserve identical strict separation
            st_c, raw_c, _, ls_c = export_paper_tracking_csv(data_root=root, agent_filter="combined")
            st_a, raw_a, _, ls_a = export_paper_tracking_csv(data_root=root, agent_filter="all")
            self.assertEqual(st_c, 200)
            self.assertEqual(ls_c["exported_row_count"], 1)
            self.assertIn("combined_equal_1_3_strict", raw_c.decode("utf-8"))
            self.assertEqual(st_a, 200)
            self.assertEqual(ls_a["exported_row_count"], 2)
            self.assertNotIn("combined_equal_1_3_strict", raw_a.decode("utf-8"))

    def test_combined_default_board_import_and_main_line_selection(self):
        """collect_combined_equal_third_plays must import build_four_agent_games_board cleanly
        when combined_board=None and select ONLY the main balanced line for SPREAD/TOTAL (never extreme alt lines)."""
        from unittest.mock import patch
        from betting_analyst.paper_tracking import collect_combined_equal_third_plays

        fake_board = {
            "games": [
                {
                    "sport": "NFL",
                    "slug": "nfl-bal-cin-2027-01-10",
                    "away": "BAL",
                    "home": "CIN",
                    "start": "2027-01-11T01:15:00Z",
                    "quote_utc": "2027-01-10T20:00:00Z",
                    "prediction_utc": "2027-01-10T19:55:00Z",
                    "versions": {"antigravity": "nfl_6yr", "claude": "nfl_v3.1", "codex": "codex_nfl_v4.1"},
                    "markets": [
                        # Extreme alt-line TOTAL 33.5 (94c/93.5c) with huge synthetic edge on NO (6.5c) -> MUST BE IGNORED
                        {
                            "market_type": "TOTAL",
                            "slug": "atc-nfl-bal-cin-33pt5",
                            "line": 33.5,
                            "ask": 0.94,
                            "bid": 0.935,
                            "combined_available": True,
                            "probabilities": {"antigravity": 0.58, "claude": 0.92, "codex": 0.58},
                        },
                        # Main balanced TOTAL 51.5 (51c/50.5c) with no edge -> MUST BE SELECTED over alt-line
                        {
                            "market_type": "TOTAL",
                            "slug": "atc-nfl-bal-cin-51pt5",
                            "line": 51.5,
                            "ask": 0.51,
                            "bid": 0.505,
                            "combined_available": True,
                            "probabilities": {"antigravity": 0.49, "claude": 0.50, "codex": 0.49},
                        },
                        # Main balanced SPREAD +10.5 (49.5c/49c) with genuine +4.7% edge -> MUST BE EMITTED
                        {
                            "market_type": "SPREAD",
                            "slug": "asc-nfl-bal-cin-10pt5",
                            "line": 10.5,
                            "ask": 0.495,
                            "bid": 0.49,
                            "combined_available": True,
                            "probabilities": {"antigravity": 0.55, "claude": 0.58, "codex": 0.55},
                        },
                    ],
                }
            ]
        }

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            with patch(
                "betting_analyst.agent_views.build_four_agent_games_board",
                return_value=fake_board,
            ) as mock_board:
                plays, fcs, meta = collect_combined_equal_third_plays(
                    prod_data_dir=root,
                    now_iso="2027-01-10T20:05:00Z",
                    combined_board=None,
                )
            mock_board.assert_called_once_with(agent="combined", cache_dir=root / "cache")
            self.assertEqual(meta["status"], "ok")
            self.assertEqual(meta["combined_3of3_markets"], 2)  # 1 main TOTAL + 1 main SPREAD
            self.assertEqual(len(fcs), 2)
            # Only the main SPREAD +10.5 qualifies; extreme alt-line TOTAL 33.5 MUST NOT be emitted!
            self.assertEqual(len(plays), 1)
            self.assertEqual(plays[0]["market"], "SPREAD")
            self.assertEqual(plays[0]["line"], 10.5)
            self.assertEqual(plays[0]["provider"], "combined")
            self.assertEqual(plays[0]["model_version"], "combined_equal_1_3_strict")


if __name__ == "__main__":
    unittest.main()
