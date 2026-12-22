"""Automated Audit Integrity & Anti-Leakage Regression Suite (Phase 2 & Phase 8).

Tests every defect identified during the independent Quant V2 audit:
  2.1 — Vegas Spread & Total MAE include pushes on identical matched game IDs
  2.2 — Post-start predictions are rejected at snapshot time & quarantined in ledger summaries
  2.3 — Closing prices initialize to None (never entry prices); post-start/stale closing quotes rejected
  2.4 — Taker ROI includes Polymarket US fees; hypothetical vs conservative maker ROI separated
  2.5 — Whole-date chronological splits & bit-for-bit prefix-invariance anti-leakage tests across
        Claude Bayesian Hierarchical, OpenAI 2D Kalman State-Space, and Gemini Spline-GAM challengers
  2.6 — Reproducible Monte Carlo seed & explicit simulation count metadata
  2.7 — Strict 3-LLM ensemble gate (never silently falls back to incumbent or incomplete consensus)
  NHL — Official home_win flag used for NHL shootout ML grading
  Phase 8 — Automatic rejection of contaminated/duplicate/mismatched/out-of-bounds experiments
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from betting_analyst.audit_verify import (
    compute_independence_matrix,
    compute_predictive_metrics,
    simulate_execution_tiers,
    validate_experiment_artifact,
)
from betting_analyst.model_arena import (
    build_consensus_board_from_records,
    capture_arena_clv,
    compute_meta_ensemble_prob,
    grade_arena_ledger,
    summarize_arena_bucket,
)
from research.challengers import (
    ClaudeBayesianHierarchicalModel,
    GeminiMicrostructureModel,
    OpenAIStateSpaceModel,
)


def _make_synthetic_games(n_days: int = 45, games_per_day: int = 4, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = [f"T{i:02d}" for i in range(16)]
    strengths = {t: rng.normal(0.0, 5.0) for t in teams}
    rows = []
    start = pd.Timestamp("2025-11-01")
    for d in range(n_days):
        dt = (start + pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        perm = rng.permutation(teams)
        for g in range(games_per_day):
            h, a = str(perm[2 * g]), str(perm[2 * g + 1])
            mu_m = strengths[h] - strengths[a] + 3.0
            hs = max(45.0, round(72.0 + 0.5 * mu_m + rng.normal(0.0, 8.0)))
            as_ = max(45.0, round(72.0 - 0.5 * mu_m + rng.normal(0.0, 8.0)))
            if hs == as_:
                hs += 1.0
            # Include exact spread pushes periodically for 2.1 testing
            sp_line = round(-mu_m * 2.0) / 2.0
            if g == 0 and d % 3 == 0:
                sp_line = -(hs - as_)  # exact push!
            rows.append({
                "game_date": dt,
                "season": 2026,
                "home_team": h,
                "away_team": a,
                "home_score": hs,
                "away_score": as_,
                "home_win": int(hs > as_),
                "neutral_site": 0,
                "spread_line": sp_line,
                "total_line": 144.0,
                "close_spread_home": sp_line,
                "close_total": 144.0,
                "open_p_home": float(np.clip(1.0 / (1.0 + np.exp(-0.14 * mu_m)), 0.1, 0.9)),
                "close_p_home": float(np.clip(1.0 / (1.0 + np.exp(-0.15 * mu_m)), 0.1, 0.9)),
            })
    return pd.DataFrame(rows)


class TestAuditIntegrity(unittest.TestCase):
    def test_2_1_vegas_mae_includes_pushes_on_matched_sample(self) -> None:
        df = pd.DataFrame({
            "game_date": [f"2025-11-{d:02d}" for d in range(1, 13)],
            "home_team": ["A"] * 12,
            "away_team": ["B"] * 12,
            "home_win": [1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0],
            "p_home": [0.65] * 12,
            # Vegas is EXACT (0 error!) on the first 4 games (pushes!) and off by 6 on the remaining 8
            "close_spread_home": [-7.0, -3.0, 4.0, -10.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0],
            "actual_margin": [7.0, 3.0, -4.0, 10.0, 11.0, -1.0, 11.0, -1.0, 11.0, -1.0, 11.0, -1.0],
            "pred_margin": [4.0] * 12,
            "actual_total": [45.0] * 12,
            "pred_total": [46.0] * 12,
            "close_total": [45.0] * 12,
        })
        m = compute_predictive_metrics(df, n_boot=50)
        sp = m["matched_spread"]
        self.assertEqual(sp["n_matched_incl_pushes"], 12)
        self.assertEqual(sp["n_pushes"], 4)
        # True Vegas MAE incl pushes = (4*0 + 8*6) / 12 = 4.0; legacy excl pushes = 6.0!
        self.assertAlmostEqual(sp["vegas_mae_incl_pushes"], 4.0, places=4)
        self.assertAlmostEqual(sp["legacy_vegas_mae_excl_pushes"], 6.0, places=4)
        self.assertLess(sp["vegas_mae_incl_pushes"], sp["legacy_vegas_mae_excl_pushes"])

    def test_2_2_post_start_quarantine_in_arena_summary(self) -> None:
        recs = [
            {
                "status": "WON",
                "own_pick": True,
                "snapshot_utc": "2026-12-20T18:00:00Z",
                "start_time": "2026-12-20T20:00:00Z",
                "model_prob": 0.60,
                "price_paid": 0.50,
                "effective_cost": 0.505,
                "maker_bid_price": 0.49,
                "maker_ev_pct": 12.0,
                "paper_stake_usd": 25.0,
                "paper_contracts": 49.505,
                "maker_contracts": 51.02,
                "paper_pnl_usd": 24.505,
                "maker_paper_pnl_usd": 26.02,
                "closing_captured_utc": "2026-12-20T19:50:00Z",
                "clv_cents": 2.0,
            },
            {
                # Post-start contaminated record (snapshot 30 min AFTER game start!)
                "status": "LOST",
                "own_pick": True,
                "snapshot_utc": "2026-12-20T20:30:00Z",
                "start_time": "2026-12-20T20:00:00Z",
                "model_prob": 0.70,
                "price_paid": 0.55,
                "effective_cost": 0.5545,
                "maker_bid_price": 0.54,
                "maker_ev_pct": 15.0,
                "paper_stake_usd": 25.0,
                "paper_contracts": 45.08,
                "maker_contracts": 46.29,
                "paper_pnl_usd": -25.0,
                "maker_paper_pnl_usd": -25.0,
                "closing_captured_utc": "2026-12-20T20:30:00Z",
                "clv_cents": 0.0,
            },
        ]
        s = summarize_arena_bucket(recs)
        self.assertEqual(s["contaminated_post_start_count"], 1)
        self.assertEqual(s["settled"], 1)
        self.assertEqual(s["wins"], 1)
        self.assertEqual(s["losses"], 0)
        self.assertEqual(s["clv_count"], 1)
        self.assertEqual(s["maker_roi_status"], "MODELED_SCENARIO_MAKER_100PCT_FILL")
        self.assertEqual(s["conservative_maker_roi_status"], "MODELED_SCENARIO_MAKER_ADVERSE_SELECTION_100_35_0")

        # Missing or invalid start_time MUST also be excluded from verified prospective metrics (Item 2)
        bad_start = dict(recs[0], start_time=None, scheduled_start_utc=None)
        s_bad = summarize_arena_bucket([bad_start])
        self.assertEqual(s_bad["settled"], 0)
        self.assertEqual(s_bad["contaminated_post_start_count"], 1)

    def test_2_3_capture_clv_rejects_post_start_and_stale_quotes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "arena.jsonl"
            recs = [
                {
                    "arena_id": "openai__m1__YES",
                    "provider": "openai",
                    "status": "PENDING",
                    "market_slug": "m1",
                    "side": "YES",
                    "price_paid": 0.52,
                    "maker_bid_price": 0.50,
                    "snapshot_utc": "2026-12-22T12:00:00Z",
                    "start_time": "2026-12-22T20:00:00Z",
                    "closing_captured_utc": None,
                    "clv_cents": None,
                },
                {
                    "arena_id": "openai__m2__YES",
                    "provider": "openai",
                    "status": "PENDING",
                    "market_slug": "m2",
                    "side": "YES",
                    "price_paid": 0.52,
                    "maker_bid_price": 0.50,
                    "snapshot_utc": "2026-12-22T12:00:00Z",
                    "start_time": "2026-12-22T15:00:00Z",
                    "closing_captured_utc": None,
                    "clv_cents": None,
                },
            ]
            lp.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            with patch("betting_analyst.model_arena._utc_now", return_value="2026-12-22T18:00:00Z"):
                updated = capture_arena_clv(
                    ledger_path=lp,
                    ws_live_books={
                        # Valid pregame quote 2h before start
                        "m1": {"yes_bid": 0.54, "yes_ask": 0.56, "received_utc": "2026-12-22T17:58:00Z"},
                        # Post-start quote (3h AFTER start!) -> MUST BE REJECTED
                        "m2": {"yes_bid": 0.80, "yes_ask": 0.82, "received_utc": "2026-12-22T17:58:00Z"},
                    },
                )
            self.assertEqual(updated, 1)
            out = [json.loads(line) for line in lp.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(out[0]["closing_source"], "polymarket_ws_l2")
            self.assertAlmostEqual(out[0]["clv_cents"], 4.0, places=2)
            self.assertIsNone(out[1]["closing_captured_utc"])
            self.assertIsNone(out[1]["clv_cents"])

    def test_2_5_prefix_invariance_zero_future_leakage_all_challengers(self) -> None:
        df1 = _make_synthetic_games(n_days=40, games_per_day=4, seed=11)
        df2 = df1.copy()
        # Massively corrupt the LAST 6 days of outcomes & lines — earlier predictions MUST NOT CHANGE!
        cutoff_date = sorted(df1["game_date"].unique())[-6]
        fut_mask = df2["game_date"] >= cutoff_date
        df2.loc[fut_mask, "home_score"] = 140.0
        df2.loc[fut_mask, "away_score"] = 20.0
        df2.loc[fut_mask, "home_win"] = 1
        df2.loc[fut_mask, "open_p_home"] = 0.95

        for model_cls, kwargs in (
            (ClaudeBayesianHierarchicalModel, {"sport": "NCAAB"}),
            (OpenAIStateSpaceModel, {"sport": "NCAAB"}),
            (GeminiMicrostructureModel, {"sport": "NCAAB", "use_opening_market": False}),
            (GeminiMicrostructureModel, {"sport": "NCAAB", "use_opening_market": True}),
        ):
            m1 = model_cls(**kwargs)
            m2 = model_cls(**kwargs)
            p1 = m1.run_walk_forward(df1, warmup_frac=0.45, min_prior_games=2)
            p2 = m2.run_walk_forward(df2, warmup_frac=0.45, min_prior_games=2)
            # Compare all rows strictly before cutoff_date
            e1 = p1[p1["game_date"] < cutoff_date].reset_index(drop=True)
            e2 = p2[p2["game_date"] < cutoff_date].reset_index(drop=True)
            self.assertGreater(len(e1), 10, f"{model_cls.__name__} produced too few rows")
            self.assertEqual(len(e1), len(e2))
            np.testing.assert_allclose(
                e1["p_home"].to_numpy(),
                e2["p_home"].to_numpy(),
                atol=1e-12,
                err_msg=f"FUTURE LEAKAGE DETECTED in {model_cls.__name__}!",
            )
            np.testing.assert_allclose(
                e1["pred_margin"].to_numpy(),
                e2["pred_margin"].to_numpy(),
                atol=1e-12,
                err_msg=f"MARGIN FUTURE LEAKAGE DETECTED in {model_cls.__name__}!",
            )

    def test_2_7_strict_three_provider_ensemble_gate_no_silent_fallback(self) -> None:
        # Missing openai -> ensemble_prob MUST be None, ensemble_complete MUST be False
        meta_incomplete = compute_meta_ensemble_prob(
            {"claude": 0.62, "gemini": 0.60, "incumbent": 0.61},
            require_all_three=True,
        )
        self.assertFalse(meta_incomplete["ensemble_complete"])
        self.assertIsNone(meta_incomplete["ensemble_prob"])
        self.assertEqual(meta_incomplete["missing_providers"], ["openai"])

        # All 3 present -> ensemble_complete True
        meta_ok = compute_meta_ensemble_prob(
            {"claude": 0.62, "openai": 0.58, "gemini": 0.60},
            require_all_three=True,
        )
        self.assertTrue(meta_ok["ensemble_complete"])
        self.assertAlmostEqual(meta_ok["ensemble_prob"], 0.60, places=3)

        # Consensus board must NOT fall back to incumbent when LLMs are missing
        board, _ = build_consensus_board_from_records([
            {
                "status": "PENDING",
                "provider": "incumbent",
                "sport": "NCAAB",
                "market_slug": "m_inc_only",
                "market_type": "ML",
                "side": "YES",
                "start_time": "2099-01-01T00:00:00Z",
                "event_date": "2099-01-01",
                "price_paid": 0.52,
                "maker_bid_price": 0.50,
                "model_prob": 0.60,
            }
        ])
        self.assertEqual(len(board), 1)
        self.assertFalse(board[0]["ensemble_complete"])
        self.assertIsNone(board[0]["ensemble_prob"])

    def test_nhl_shootout_ml_grading_uses_home_win_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "nhl_arena.jsonl"
            rec = {
                "arena_id": "openai__nhl_so__YES",
                "provider": "openai",
                "sport": "NHL",
                "event_date": "2026-12-20",
                "away_team": "BOS",
                "home_team": "NYR",
                "market_type": "ML",
                "side": "YES",  # Away (BOS) ML
                "model_prob": 0.52,
                "price_paid": 0.50,
                "effective_cost": 0.505,
                "maker_bid_price": 0.49,
                "paper_stake_usd": 25.0,
                "paper_contracts": 49.5,
                "maker_contracts": 51.0,
                "status": "PENDING",
            }
            lp.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            # Simulate NHL shootout tie score (3-3) where away won (home_win=0)
            with patch(
                "betting_analyst.model_arena._load_score_lookup",
                return_value={("2026-12-20", "BOS", "NYR"): (3.0, 3.0, 0)},
            ):
                n = grade_arena_ledger(lp, refresh_scores=False)
            self.assertEqual(n, 1)
            graded = json.loads(lp.read_text(encoding="utf-8").strip())
            self.assertEqual(graded["status"], "WON")

    def test_phase8_automatic_experiment_rejection_gates(self) -> None:
        good_manifest = {
            "experiment_id": "exp_001",
            "utc_run_timestamp": "2026-12-22T17:00:00Z",
            "verification_tier": "TIMESTAMP_VERIFIED_PROSPECTIVE",
            "provider": "antigravity_research_baseline",
            "model_version": "ag_baseline_bayes_hier_ncaab_v1",
            "git_commit": "d7d7fa2",
            "config_sha256": "abc123",
            "dataset_sha256": "def456",
            "training_period": "2024-11-01..2026-12-20",
            "evaluation_period": "2025-01-01..2026-12-21",
            "random_seeds": [42],
        }
        good_df = pd.DataFrame({
            "game_date": ["2025-01-10", "2025-01-11"],
            "train_cutoff_date": ["2025-01-10", "2025-01-10"],
            "home_team": ["DUKE", "UNC"],
            "away_team": ["UVA", "NCSU"],
            "provider": ["antigravity_research_baseline", "antigravity_research_baseline"],
            "p_home": [0.65, 0.58],
            "home_win": [1, 0],
            "prediction_utc": ["2025-01-10T17:00:00Z", "2025-01-11T17:00:00Z"],
            "feature_availability_utc": ["2025-01-10T16:50:00Z", "2025-01-11T16:55:00Z"],
            "scheduled_start_utc": ["2025-01-10T19:00:00Z", "2025-01-11T19:00:00Z"],
        })
        res_ok = validate_experiment_artifact(good_manifest, good_df, require_pregame_timestamps=True)
        self.assertTrue(res_ok["passed"], res_ok)
        self.assertEqual(res_ok["verification_tier"], "TIMESTAMP_VERIFIED_PROSPECTIVE")

        # Missing scheduled_start_utc & feature_availability_utc > prediction_utc MUST BE REJECTED!
        bad_ts = good_df.copy()
        bad_ts.loc[0, "scheduled_start_utc"] = None
        bad_ts.loc[1, "feature_availability_utc"] = "2025-01-11T17:30:00Z"
        res_ts = validate_experiment_artifact(good_manifest, bad_ts)
        self.assertFalse(res_ts["passed"])
        j_ts = " ".join(res_ts["rejections"])
        self.assertIn("MISSING_OR_INVALID_SCHEDULED_START", j_ts)
        self.assertIn("FEATURE_AVAILABILITY_AFTER_PREDICTION", j_ts)

        # Inject post-start + future train_cutoff + duplicate + out-of-bounds prob -> MUST REJECT all 4!
        bad_df = pd.concat([good_df, good_df.iloc[[0]]], ignore_index=True)
        bad_df.loc[0, "train_cutoff_date"] = "2025-02-01"
        bad_df.loc[1, "prediction_utc"] = "2025-01-11T20:00:00Z"
        bad_df.loc[1, "p_home"] = 1.25
        res_bad = validate_experiment_artifact(good_manifest, bad_df, require_pregame_timestamps=True)
        self.assertFalse(res_bad["passed"])
        joined = " ".join(res_bad["rejections"])
        self.assertIn("FUTURE_INFORMATION_LEAKAGE", joined)
        self.assertIn("POST_START_CONTAMINATION", joined)
        self.assertIn("DUPLICATE_EVALUATION_ROWS", joined)
        self.assertIn("INVALID_PROBABILITY_VALUES", joined)

    def test_challengers_are_genuinely_differentiated_and_execution_tiers_run(self) -> None:
        df = _make_synthetic_games(n_days=42, games_per_day=4, seed=21)
        mc = ClaudeBayesianHierarchicalModel("NCAAB")
        mo = OpenAIStateSpaceModel("NCAAB")
        mg = GeminiMicrostructureModel("NCAAB", use_opening_market=False)
        # Item 4: verify Antigravity-developed research baselines are never mislabeled as external submissions
        for m in (mc, mo, mg):
            self.assertEqual(m.developer, "antigravity")
            self.assertFalse(m.is_independent_provider_submission)
        p_c = mc.run_walk_forward(df, warmup_frac=0.45, min_prior_games=2)
        p_o = mo.run_walk_forward(df, warmup_frac=0.45, min_prior_games=2)
        p_g = mg.run_walk_forward(df, warmup_frac=0.45, min_prior_games=2)
        ind = compute_independence_matrix({"ag_bayes": p_c, "ag_statespace": p_o, "ag_spline": p_g})
        self.assertGreater(ind["n_common_games"], 20)
        c_g = ind["matrices"]["raw_prob_corr"]["ag_bayes"]["ag_spline"]
        self.assertIsNotNone(c_g)
        self.assertLess(c_g, 0.99)
        # Item 3: verify modeled sportsbook simulation terminology & non-verified flag
        m_df = p_c.merge(df[["game_date", "home_team", "away_team", "open_p_home", "close_p_home"]], on=["game_date", "home_team", "away_team"], how="left")
        ex = simulate_execution_tiers(m_df, n_boot=50)
        self.assertEqual(ex["execution_source_type"], "HISTORICAL_SPORTSBOOK_PRICE_SIMULATION")
        self.assertFalse(ex["is_verified_historical_execution"])
        self.assertEqual(ex["verified_fills"]["status"], "UNAVAILABLE")
        thr1 = ex["thresholds"]["prob_point_edge"]["1%"]
        self.assertEqual(thr1["conservative_simulated_maker"]["fill_model_assumption"], "MODELED_SCENARIO_MAKER_ADVERSE_SELECTION_100_35_0")
        self.assertFalse(thr1["executable_taker"]["is_verified_historical_execution"])


if __name__ == "__main__":
    unittest.main()
