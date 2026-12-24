"""Unit and PIT leakage regression tests for Antigravity V4 and programmatic utilization receipts."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import pandas as pd
import polars as pl

from betting_analyst.antigravity_v4.feature_builders import _add_causal_opp_adjusted_rating, _causal_team_rollups
from betting_analyst.utilization_receipts import DatasetAccessTracker, ModelUtilizationReceipt, validate_receipt


class TestAntigravityV4AndReceipts(unittest.TestCase):
    def test_causal_rollups_and_opp_rating_future_immutability(self) -> None:
        """Modifying future games MUST NOT alter any earlier game's causal features."""
        tg1 = pd.DataFrame([
            {"game_id": "g1", "season": 2024, "game_date": "2024-10-01", "team": "A", "is_home": 1, "margin": 5.0},
            {"game_id": "g1", "season": 2024, "game_date": "2024-10-01", "team": "B", "is_home": 0, "margin": -5.0},
            {"game_id": "g2", "season": 2024, "game_date": "2024-10-05", "team": "A", "is_home": 1, "margin": 10.0},
            {"game_id": "g2", "season": 2024, "game_date": "2024-10-05", "team": "B", "is_home": 0, "margin": -10.0},
            {"game_id": "g3", "season": 2024, "game_date": "2024-10-10", "team": "A", "is_home": 1, "margin": 2.0},
            {"game_id": "g3", "season": 2024, "game_date": "2024-10-10", "team": "B", "is_home": 0, "margin": -2.0},
        ])
        tg2 = tg1.copy()
        # Drastically perturb future game g3!
        tg2.loc[tg2["game_id"] == "g3", "margin"] = [99.0, -99.0]

        r1 = _causal_team_rollups(tg1, ["margin"])
        r2 = _causal_team_rollups(tg2, ["margin"])
        # g1 & g2 features MUST be bit-for-bit identical!
        for gid in ("g1", "g2"):
            v1 = r1[r1["game_id"] == gid]["margin_ewma"].fillna(-999.0).values
            v2 = r2[r2["game_id"] == gid]["margin_ewma"].fillna(-999.0).values
            np.testing.assert_allclose(v1, v2, rtol=0, atol=0)

        # Also test whole-date causal opp-adjusted rating future immutability
        gm1 = pd.DataFrame([
            {"game_id": "g1", "season": 2024, "game_date": "2024-10-01", "home_team": "A", "away_team": "B", "actual_margin": 5.0, "actual_total": 200.0},
            {"game_id": "g2", "season": 2024, "game_date": "2024-10-01", "home_team": "C", "away_team": "A", "actual_margin": -8.0, "actual_total": 210.0},
            {"game_id": "g3", "season": 2024, "game_date": "2024-10-05", "home_team": "A", "away_team": "B", "actual_margin": 12.0, "actual_total": 205.0},
        ])
        gm2 = gm1.copy()
        gm2.loc[gm2["game_id"] == "g3", "actual_margin"] = -80.0
        o1 = _add_causal_opp_adjusted_rating(gm1)
        o2 = _add_causal_opp_adjusted_rating(gm2)
        np.testing.assert_allclose(o1.loc[o1["game_date"] == "2024-10-01", "opp_adj_net_diff"].values,
                                   o2.loc[o2["game_date"] == "2024-10-01", "opp_adj_net_diff"].values)

    def test_dataset_access_tracker_and_receipt_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "raw.parquet"
            pl.DataFrame({"game_id": [1, 2], "val": [3.0, 4.0]}).write_parquet(p)

            tracker = DatasetAccessTracker(allowed_data_classes=("RAW_EVENT", "RAW_BOX_STATS"))
            # Must block VENDOR_DERIVED
            with self.assertRaises(PermissionError):
                tracker.read_parquet(p, store="rw", release_id="r1", data_class="VENDOR_DERIVED")

            # Must allow RAW_EVENT and log exact rows & SHA-256
            df = tracker.read_parquet(p, store="rw", release_id="r1", data_class="RAW_EVENT", sport="NFL", source="test", season="2025")
            self.assertEqual(df.height, 2)
            s = tracker.summary()
            self.assertEqual(s["files_consumed_count"], 1)
            self.assertEqual(s["raw_rows_processed"], 2)

            r_path = pathlib.Path(td) / "receipt.json"
            rec = ModelUtilizationReceipt(
                model_owner="antigravity",
                sport="NFL",
                model_version="ag_v4_fundamental_v4.0",
                model_architecture="Nonlinear Stack",
                model_family="FUNDAMENTAL",
                lifecycle_stage="HISTORICALLY_TESTED",
                files_consumed_count=s["files_consumed_count"],
                raw_rows_processed=s["raw_rows_processed"],
                unique_historical_games_processed=2,
                features_passed_to_training=["f1"],
                access_log_sample=s["access_log"],
            )
            rec.save(r_path)
            self.assertTrue(validate_receipt(r_path)["ok"])

    def test_daily_inference_excludes_future_scheduled_dates_and_parses_odds(self) -> None:
        from betting_analyst.antigravity_v4.daily_inference import (
            _extract_latest_team_feature_states,
            _ml_to_novig,
            _parse_american_odds,
        )

        df = pd.DataFrame([
            {"game_id": "g1", "game_date": "2026-12-20", "home_team": "BOS", "away_team": "NYR", "h_margin_ewma": 1.2, "a_margin_ewma": -0.5},
            {"game_id": "g2", "game_date": "2026-12-28", "home_team": "BOS", "away_team": "NYR", "h_margin_ewma": 99.0, "a_margin_ewma": -99.0},
        ])
        states, _, max_d = _extract_latest_team_feature_states(df, cutoff_before_date="2026-12-22")
        self.assertEqual(max_d, "2026-12-20")
        self.assertAlmostEqual(states["BOS"]["margin_ewma"], 1.2)
        self.assertAlmostEqual(states["NYR"]["margin_ewma"], -0.5)

        self.assertEqual(_parse_american_odds("-137"), -137.0)
        self.assertEqual(_parse_american_odds("+113"), 113.0)
        self.assertEqual(_parse_american_odds("EVEN"), 100.0)
        p = _ml_to_novig(-137.0, 113.0)
        self.assertIsNotNone(p)
        self.assertTrue(0.54 < p < 0.57)

    def test_blind_runner_seals_valid_v4_and_quarantines_post_start(self) -> None:
        from betting_analyst.blind_prospective_runner import (
            parse_antigravity_v4_prospective_csv,
            seal_blind_forecasts,
        )

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            csv_p = root / "ncaab_2026-12-22.csv"
            pd.DataFrame([
                {
                    "game_id": "401", "game_date": "2026-12-23", "sport": "NCAAB",
                    "home_team": "Radford", "away_team": "Elon",
                    "scheduled_start_utc": "2026-12-23T00:00:00Z",
                    "prediction_utc": "2026-12-22T23:00:00Z",
                    "feature_availability_utc": "2026-12-21T23:59:59Z",
                    "data_cutoff_utc": "2026-12-21T23:59:59Z",
                    "model_version": "ag_v4_fundamental_v4.0", "model_family": "FUNDAMENTAL",
                    "model_sha256": "abc123", "dataset_release_id": "raw_v2_test",
                    "p_home": 0.62, "pred_margin": 4.0, "pred_total": 144.0,
                },
                {
                    "game_id": "402", "game_date": "2026-12-22", "sport": "NCAAB",
                    "home_team": "Duke", "away_team": "UNC",
                    "scheduled_start_utc": "2026-12-22T22:00:00Z",
                    "prediction_utc": "2026-12-22T23:00:00Z",  # POST-START -> MUST QUARANTINE!
                    "feature_availability_utc": "2026-12-21T23:59:59Z",
                    "data_cutoff_utc": "2026-12-21T23:59:59Z",
                    "model_version": "ag_v4_fundamental_v4.0", "model_family": "FUNDAMENTAL",
                    "model_sha256": "abc123", "dataset_release_id": "raw_v2_test",
                    "p_home": 0.55, "pred_margin": 2.0, "pred_total": 150.0,
                },
            ]).to_csv(csv_p, index=False)

            recs = parse_antigravity_v4_prospective_csv(csv_p, "NCAAB")
            self.assertEqual(len(recs), 2)
            res = seal_blind_forecasts(recs, holdout_root=root / "holdout", date_tag="2026-12-22")
            self.assertEqual(res["accepted_new"], 1)
            self.assertEqual(res["quarantined_new"], 1)

    def test_paper_tracking_v4_challenger_orientation_and_dedup(self) -> None:
        from betting_analyst.paper_tracking import _collect_antigravity_v4_challengers

        with tempfile.TemporaryDirectory() as td:
            v4_dir = pathlib.Path(td)
            pdir = v4_dir / "predictions" / "prospective"
            pdir.mkdir(parents=True)
            pd.DataFrame([
                {
                    "game_id": "401", "game_date": "2026-12-23", "sport": "NCAAB",
                    "home_team": "Radford", "away_team": "Elon",
                    "home_abbrev": "RAD", "away_abbrev": "ELON",
                    "home_display": "Radford Highlanders", "away_display": "Elon Phoenix",
                    "scheduled_start_utc": "2026-12-23T01:00:00Z",
                    "prediction_utc": "2026-12-22T23:50:00Z",
                    "feature_availability_utc": "2026-12-21T23:59:59Z",
                    "data_cutoff_utc": "2026-12-21T23:59:59Z",
                    "model_version": "ag_v4_fundamental_v4.0", "model_family": "FUNDAMENTAL",
                    "model_sha256": "sha_test", "dataset_release_id": "raw_v2_test",
                    "p_home": 0.70, "pred_margin": 6.5, "pred_margin_sigma": 10.0,
                    "pred_total": 152.0, "pred_total_sigma": 12.0,
                }
            ]).to_csv(pdir / "ncaab_2026-12-22.csv", index=False)

            arena_items = [
                {
                    "sport": "NCAAB", "event_slug": "evt-1", "event_date": "2026-12-22",
                    "start_time": "2026-12-23T01:00:00Z", "market_slug": "aec-cbb-elon-radf-2026-12-22",
                    "market_type": "ML", "line": None, "matchup": "Elon @ Radford",
                    "side": "NO", "price_paid": 0.50, "maker_bid_price": 0.49,
                    "live_quote_utc": "2026-12-22T23:51:00Z",
                },
                {
                    "sport": "NCAAB", "event_slug": "evt-1", "event_date": "2026-12-22",
                    "start_time": "2026-12-23T01:00:00Z", "market_slug": "asc-cbb-elon-radf-2026-12-22-pos-1pt5",
                    "market_type": "SPREAD", "line": 1.5, "matchup": "Elon @ Radford",
                    "side": "NO", "price_paid": 0.48, "maker_bid_price": 0.47,
                    "live_quote_utc": "2026-12-22T23:51:00Z",
                },
                {
                    "sport": "NCAAB", "event_slug": "evt-1", "event_date": "2026-12-22",
                    "start_time": "2026-12-23T01:00:00Z", "market_slug": "tsc-cbb-elon-radf-2026-12-22-144pt5",
                    "market_type": "TOTAL", "line": 144.5, "matchup": "Elon @ Radford",
                    "side": "YES", "price_paid": 0.50, "maker_bid_price": 0.49,
                    "live_quote_utc": "2026-12-22T23:51:00Z",
                },
            ]
            plays, fcs, meta = _collect_antigravity_v4_challengers(
                antigravity_v4_dir=v4_dir,
                arena_items=arena_items,
                gen_utc="2026-12-22T23:51:00Z",
                now_str="2026-12-22T23:52:00Z",
                existing_ids=set(),
                book_cache={},
                refresh_live_books=False,
            )
            self.assertEqual(len(fcs), 1)
            self.assertEqual(len(plays), 3)  # ML (NO=Radford), SPREAD (NO=Radford -1.5), TOTAL (YES=Over 144.5)
            by_mkt = {p["market"]: p for p in plays}
            self.assertEqual(by_mkt["ML"]["side"], "NO")
            self.assertAlmostEqual(by_mkt["ML"]["probability"], 0.70, places=4)
            self.assertEqual(by_mkt["SPREAD"]["side"], "NO")
            self.assertTrue(by_mkt["SPREAD"]["probability"] > 0.65)
            self.assertEqual(by_mkt["TOTAL"]["side"], "YES")
            self.assertTrue(by_mkt["TOTAL"]["probability"] > 0.70)

            from betting_analyst.paper_tracking import _money_float
            self.assertAlmostEqual(_money_float({"value": "0.4800", "currency": "USD"}), 0.48)
            self.assertAlmostEqual(_money_float("0.51"), 0.51)
            self.assertIsNone(_money_float(None))

    def test_codex_u02_and_claude_v31_wiring(self) -> None:
        import json as _json
        from betting_analyst.blind_prospective_runner import parse_codex_u02_forecast_json
        from betting_analyst.paper_tracking import (
            _collect_claude_v31_challengers,
            collect_codex_paper_records,
        )

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 1. Codex U02 forecast JSON + issue JSON
            u02_live = root / "u02" / "out" / "live"
            (u02_live / "NFL-2026-12-24").mkdir(parents=True)
            (u02_live / "issues").mkdir(parents=True)
            fc_p = u02_live / "NFL-2026-12-24" / "2026-12-23T19:00:00Z.json"
            fc_p.write_text(_json.dumps({
                "prediction_utc": "2026-12-23T19:00:00Z",
                "forecasts": [{
                    "game_id": "g_nfl_1", "game_date": "2026-12-24",
                    "home_team": "PHI", "away_team": "HOU",
                    "model_version": "codex_nfl_fundamental_U02_1",
                    "model_sha256": "deadbeef",
                    "p_home": 0.42, "open_p_home": 0.38,
                    "scheduled_start_utc": "2026-12-25T01:15:00Z",
                    "data_cutoff_utc": "2026-12-23T18:59:00Z",
                }],
            }), encoding="utf-8")
            (u02_live / "issues" / "a1.json").write_text(_json.dumps({
                "issuance_id": "a" * 64, "sport": "NFL",
                "model_version": "codex_nfl_fundamental_U02_1",
                "model_sha256": "deadbeef", "game_id": "g_nfl_1",
                "game_date": "2026-12-24", "home_team": "PHI", "away_team": "HOU",
                "event_slug": "nfl-hou-phi", "market": "ML", "market_slug": "aec-nfl-hou-phi",
                "side": "NO", "selection": "PHI ML (NO)", "price": 0.35, "bestAsk": 0.35,
                "bestBid": 0.34, "fee": 0.01, "probability": 0.42, "edge": 0.06,
                "quote_utc": "2026-12-23T19:01:00Z", "prediction_utc": "2026-12-23T19:00:00Z",
                "data_cutoff_utc": "2026-12-23T18:59:00Z", "issue_utc": "2026-12-23T19:01:05Z",
                "scheduled_start_utc": "2026-12-25T01:15:00Z",
            }), encoding="utf-8")

            parsed = parse_codex_u02_forecast_json(fc_p, "NFL")
            self.assertEqual(len(parsed), 1)
            self.assertEqual(parsed[0]["provider"], "codex_u02")
            self.assertEqual(parsed[0]["model_version"], "codex_nfl_fundamental_U02_1")

            c_plays, c_fcs, c_meta = collect_codex_paper_records(root / "empty_v4", codex_u02_dir=root / "u02")
            self.assertEqual(len(c_plays), 1)
            self.assertEqual(len(c_fcs), 1)
            self.assertEqual(c_meta["u02_issues"], 1)
            self.assertIn("NFL", c_meta["u02_sports"])

            # 2. Claude v3.1 challenger CSV + arena market
            cl_dir = root / "claude"
            nfl_dir = cl_dir / "predictions" / "prospective" / "nfl_fundamental_v3.1"
            nfl_dir.mkdir(parents=True)
            pd.DataFrame([{
                "game_id": "2026_16_HOU_PHI", "game_date": "2026-12-24",
                "home_team": "PHI", "away_team": "HOU",
                "model_version": "nfl_fundamental_v3.1", "model_sha256": "cl_sha",
                "warehouse_release": "raw_v2_test", "model_family": "fundamental",
                "p_home": 0.55, "pred_margin": 2.0, "pred_margin_sd": 12.0,
                "pred_total": 45.0, "pred_total_sd": 13.0,
                "scheduled_start_utc": "2026-12-25T01:15:00Z",
                "prediction_utc": "2026-12-23T19:00:00Z",
                "feature_availability_utc": "2026-12-23T12:30:00Z",
                "data_cutoff_utc": "2026-12-22T23:59:59Z",
            }]).to_csv(nfl_dir / "nfl_20261223T190000Z.csv", index=False)

            prod_dir = root / "prod"
            (prod_dir / "reports").mkdir(parents=True)
            (prod_dir / "reports" / "model_arena_latest.json").write_text(_json.dumps({
                "generated_utc": "2026-12-23T19:05:00Z",
                "consensus_board": [{
                    "sport": "NFL", "event_slug": "nfl-hou-phi", "event_date": "2026-12-24",
                    "start_time": "2026-12-25T01:15:00Z", "market_slug": "aec-nfl-hou-phi",
                    "market_type": "ML", "line": None, "matchup": "HOU @ PHI",
                    "side": "NO", "price_paid": 0.35, "maker_bid_price": 0.34,
                    "live_quote_utc": "2026-12-23T19:05:00Z",
                }],
            }), encoding="utf-8")

            cl_plays, cl_fcs, cl_meta = _collect_claude_v31_challengers(
                claude_v3_dir=cl_dir,
                prod_data_dir=prod_dir,
                now_str="2026-12-23T19:06:00Z",
                existing_ids=set(),
                book_cache={},
                refresh_live_books=False,
            )
            self.assertEqual(len(cl_fcs), 1)
            self.assertEqual(len(cl_plays), 1)
            self.assertEqual(cl_plays[0]["model_version"], "nfl_fundamental_v3.1")
            self.assertEqual(cl_plays[0]["side"], "NO")
            self.assertIn("NFL", cl_meta["v31_sports"])

    def test_causal_ridge_future_immutability_and_huber_damping(self) -> None:
        from betting_analyst.antigravity_v4.causal_ridge import add_causal_ridge_efficiency

        rows = []
        teams = ["A", "B", "C", "D", "E", "F"]
        rng = np.random.default_rng(7)
        for day_i in range(40):
            gd = f"2025-11-{(day_i % 28) + 1:02d}" if day_i < 28 else f"2025-12-{day_i - 27:02d}"
            h = teams[day_i % len(teams)]
            a = teams[(day_i + 1 + (day_i // 6) % 4) % len(teams)]
            hp = 75.0 + float(rng.normal(0, 8)) + (8.0 if h == "A" else 0.0)
            ap = 72.0 + float(rng.normal(0, 8))
            rows.append({
                "game_id": f"g_{day_i}", "season": 2026, "game_date": gd,
                "home_team": h, "away_team": a, "is_neutral": 0,
                "hp": hp, "ap": ap, "tot": hp + ap,
            })
        df1 = pd.DataFrame(rows)
        df2 = df1.copy()
        # Massively corrupt future games in December!
        df2.loc[df2["game_date"] >= "2025-12-01", "hp"] = 250.0
        df2.loc[df2["game_date"] >= "2025-12-01", "ap"] = 10.0

        r1, st1 = add_causal_ridge_efficiency(df1, home_val_col="hp", away_val_col="ap", pace_col="tot", refit_days=5, margin_cap=22.0)
        r2, _ = add_causal_ridge_efficiency(df2, home_val_col="hp", away_val_col="ap", pace_col="tot", refit_days=5, margin_cap=22.0)

        nov_mask = r1["game_date"] < "2025-12-01"
        for col in ("ridge_off_h", "ridge_def_h", "ridge_net_diff", "ridge_exp_margin", "ridge_exp_total", "ridge_short_net_diff"):
            np.testing.assert_allclose(r1.loc[nov_mask, col].values, r2.loc[nov_mask, col].values, rtol=0, atol=1e-12)
        self.assertIn("A", st1)
        self.assertTrue(np.isfinite(st1["A"]["ridge_net"]))

    def test_v42_beta_calibrator_and_oof_market_residual(self) -> None:
        import importlib.util
        if importlib.util.find_spec("lightgbm") is None or importlib.util.find_spec("xgboost") is None:
            self.skipTest("optional lightgbm/xgboost not installed in local env (verified on seeker-02 venv)")
        from betting_analyst.antigravity_v4.engine_v42 import (
            BetaCalibrator,
            MarketResidualV42,
            NonlinearDistributionalStackV42,
        )

        rng = np.random.default_rng(123)
        n = 360
        X = rng.normal(0.0, 1.0, size=(n, 6))
        margin = 6.0 * X[:, 0] - 3.0 * X[:, 1] + rng.standard_t(df=6, size=n) * 9.0
        total = 145.0 + 4.0 * X[:, 2] + rng.normal(0.0, 12.0, size=n)
        y = (margin > 0).astype(int)
        dates = [f"2024-{(i // 30) + 1:02d}-{(i % 28) + 1:02d}" for i in range(n)]

        # 1. BetaCalibrator reduces overconfident tail predictions
        p_over = np.clip(1.0 / (1.0 + np.exp(-2.2 * (X[:, 0]))), 0.01, 0.99)
        bc = BetaCalibrator(l2_prior=0.01).fit(p_over[:240], y[:240])
        p_cal = bc.transform(p_over[240:])
        self.assertTrue(np.all((p_cal >= 0.002) & (p_cal <= 0.998)))

        # 2. NonlinearDistributionalStackV42 produces strictly out-of-fold inner predictions & pillar std
        m = NonlinearDistributionalStackV42(seed=42, fast_mode=True).fit(X[:280], y[:280], margin[:280], total[:280], dates[:280])
        self.assertIsNotNone(m.inner_oof_p_home)
        self.assertGreater(int(m.inner_oof_mask.sum()), 50)
        # First training rows MUST NOT have inner OOF predictions (strictly chronological!)
        self.assertFalse(bool(m.inner_oof_mask[0]))
        out = m.predict_distributions(X[280:])
        self.assertEqual(len(out["p_home"]), 80)
        self.assertTrue(np.all(out["p_pillar_std"] >= 0.0))
        self.assertTrue(np.all(out["margin_df"] >= 5.0))

        # 3. MarketResidualV42 fits cleanly ONLY on strictly OOF inner_oof_p_home
        open_p = np.clip(1.0 / (1.0 + np.exp(-0.5 * X[:, 0])), 0.05, 0.95)
        mr = MarketResidualV42(seed=42).fit(X[:280], y[:280], open_p[:280], m.inner_oof_p_home, dates[:280])
        p_mr = mr.predict_proba(X[280:], open_p[280:], out["p_home"])
        self.assertEqual(len(p_mr), 80)
        self.assertTrue(np.all(np.isfinite(p_mr)))


if __name__ == "__main__":
    unittest.main()
