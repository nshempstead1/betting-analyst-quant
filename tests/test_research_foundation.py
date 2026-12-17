"""Comprehensive Offline Integration & Anti-Lookahead Regression Tests for Shared Research Foundation.

Tests Phases 2–6 strictly offline with zero network calls, zero paid API credits, and zero trading credentials:
  - Phase 2: All 17 DuckDB + Hive-partitioned Parquet tables, provenance validation, idempotency,
             strict as_of_query anti-lookahead, and license-gated raw archival
  - Phase 3: All 10 prioritized data provider adapters (offline fixtures, paid-credit gate, Kalshi bid-only book)
  - Phase 4: All 6 historical odds horizons, no-vig normalization, strict no-close-substitution, credit estimator
  - Phase 5: Future-row perturbation invariance, chronological walk-forward folds, frozen holdout split,
             all 10 metrics (Log-Loss, Brier, Calibration/ECE, MAE, CLV, ROI, Drawdown, Paired Block-Bootstrap CIs),
             all 8 bias reports, and all 4 benchmarks
  - Phase 6: Isolated multi-agent registry, standardized prediction parquet output, and log-odds ensemble blending
  - Safety: Static audit confirming zero live-trading/order-placement code or secret reads in new research modules
"""

from __future__ import annotations

import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.ensemble.blender import blend_provider_predictions
from research.evaluation.bias_reports import generate_bias_reports
from research.evaluation.features import build_point_in_time_game_features
from research.evaluation.framework import (
    chronological_walk_forward_predict,
    create_frozen_holdout_split,
    default_logistic_ridge_model,
    evaluate_model_predictions,
)
from research.evaluation.metrics import (
    compute_brier_score,
    compute_calibration_curve_and_ece,
    compute_clv,
    compute_log_loss,
    compute_paper_roi_and_drawdown,
    paired_block_bootstrap_ci,
)
from research.shared.adapters import (
    ALL_ADAPTER_CLASSES,
    KalshiPublicAdapter,
    KenPomOfficialApiAdapter,
    ProviderUnavailableError,
    TheOddsApiHistoricalAdapter,
    get_provider_coverage_matrix,
)
from research.shared.db import ResearchDatabase
from research.shared.odds import (
    HORIZON_BUCKETS,
    compute_contemporaneous_consensus,
    decimal_from_american,
    estimate_odds_api_historical_credits,
    normalize_two_way_novig,
    select_as_of_odds,
)
from research.shared.registry import ResearchExperimentRegistry, write_provider_predictions
from research.shared.schema import (
    ALL_TABLES,
    canonical_hash,
    make_game_id,
    make_record_id,
    make_team_id,
    validate_record,
)


def _seed_synthetic_ncaab_lake(db: ResearchDatabase, *, n_games: int = 160, include_future_game: bool = False) -> None:
    """Populate a realistic offline synthetic NCAAB season in DuckDB/Parquet for deterministic testing."""
    rng = np.random.default_rng(12345)
    teams = [f"Team{i:02d}" for i in range(16)]
    confs = {t: ("ACC" if i < 8 else "B12") for i, t in enumerate(teams)}
    strength = {t: (i - 7.5) * 2.1 for i, t in enumerate(teams)}

    base_dt = datetime(2026, 11, 10, 23, 0, tzinfo=timezone.utc)
    now_utc = datetime.now(timezone.utc)
    games_rows, res_rows, stat_rows, odds_rows, rating_rows = [], [], [], [], []

    total = n_games + (1 if include_future_game else 0)
    for idx in range(total):
        day_off = idx // 4
        ev_ts = base_dt + timedelta(days=day_off)
        gdate = ev_ts.strftime("%Y-%m-%d")
        h_idx = int(rng.integers(0, len(teams)))
        a_idx = int((h_idx + int(rng.integers(1, len(teams)))) % len(teams))
        ht, at = teams[h_idx], teams[a_idx]
        hid, aid = make_team_id("NCAAB", ht), make_team_id("NCAAB", at)
        gid = make_game_id("NCAAB", gdate, at, ht, doubleheader_seq=idx)
        neutral = (idx % 7 == 0)
        is_conf = (confs[ht] == confs[at])

        true_margin = (strength[ht] - strength[at]) + (0.0 if neutral else 3.4) + float(rng.normal(0.0, 9.5))
        if include_future_game and idx == total - 1:
            true_margin = 95.0  # Extreme future perturbation to verify zero backward leakage!
        tot_pts = 144.0 + float(rng.normal(0.0, 10.0))
        h_score = round(max(45.0, 0.5 * (tot_pts + true_margin)), 1)
        a_score = round(max(40.0, 0.5 * (tot_pts - true_margin)), 1)
        margin_h = round(h_score - a_score, 1)
        tot_real = round(h_score + a_score, 1)
        h_win = 1 if margin_h > 0 else 0

        sched_avail = ev_ts - timedelta(days=7)
        final_avail = ev_ts + timedelta(hours=4)

        games_rows.append(
            {
                "record_id": make_record_id("games", gid),
                "sport": "NCAAB",
                "season": 2027,
                "source": "synthetic_fixture",
                "event_ts": ev_ts,
                "published_ts": sched_avail,
                "ingested_ts": now_utc,
                "available_at_ts": sched_avail,
                "data_version": "v1",
                "quality_flags": ["offline_fixture"],
                "game_id": gid,
                "source_game_id": f"syn_{idx}",
                "game_date": gdate,
                "home_team_id": hid,
                "away_team_id": aid,
                "home_team_name": ht,
                "away_team_name": at,
                "home_conference": confs[ht],
                "away_conference": confs[at],
                "is_conference_game": is_conf,
                "neutral_site": neutral,
                "venue_name": "Arena",
                "venue_lat": None,
                "venue_lon": None,
                "roof_type": "indoor",
                "status": "FINAL",
            }
        )
        res_rows.append(
            {
                "record_id": make_record_id("official_results", gid),
                "sport": "NCAAB",
                "season": 2027,
                "source": "synthetic_fixture",
                "event_ts": ev_ts,
                "published_ts": final_avail,
                "ingested_ts": now_utc,
                "available_at_ts": final_avail,
                "data_version": "v1",
                "quality_flags": ["offline_fixture"],
                "game_id": gid,
                "home_team_id": hid,
                "away_team_id": aid,
                "home_score": h_score,
                "away_score": a_score,
                "margin_home": margin_h,
                "total_points": tot_real,
                "home_win": h_win,
                "went_to_ot": False,
                "settlement_status": "FINAL",
                "rules_version": "ncaab_v1",
                "is_final": True,
            }
        )
        poss = 69.0
        for is_h, tid, oid, pf, pa_v in ((True, hid, aid, h_score, a_score), (False, aid, hid, a_score, h_score)):
            stat_rows.append(
                {
                    "record_id": make_record_id("team_statistics", gid, tid),
                    "sport": "NCAAB",
                    "season": 2027,
                    "source": "synthetic_fixture",
                    "event_ts": ev_ts,
                    "published_ts": final_avail,
                    "ingested_ts": now_utc,
                    "available_at_ts": final_avail,
                    "data_version": "v1",
                    "quality_flags": ["offline_fixture"],
                    "game_id": gid,
                    "team_id": tid,
                    "opponent_team_id": oid,
                    "is_home": is_h,
                    "points_for": pf,
                    "points_against": pa_v,
                    "possessions": poss,
                    "off_rating": round(100.0 * pf / poss, 2),
                    "def_rating": round(100.0 * pa_v / poss, 2),
                    "efg_pct": 0.51 if pf > pa_v else 0.46,
                    "tov_pct": 15.5 if pf > pa_v else 18.5,
                    "orb_pct": 30.0,
                    "ftr": 0.32,
                    "epa_per_play": None,
                    "xg_for": None,
                    "xg_against": None,
                    "hdxg_for": None,
                    "hdxg_against": None,
                    "extra_metrics_json": None,
                }
            )

        # Add contemporaneous T-6h odds + retrospective closing odds on 70% of games
        if idx % 10 < 7:
            p_true = 1.0 / (1.0 + math.exp(-((strength[ht] - strength[at]) + (0.0 if neutral else 3.2)) / 6.5))
            p_t6 = float(np.clip(p_true + rng.normal(0.0, 0.03), 0.08, 0.92))
            p_cl = float(np.clip(p_true + rng.normal(0.0, 0.015), 0.08, 0.92))
            for hb, ts_o, px, is_cl in (
                ("T-6h", ev_ts - timedelta(hours=6), p_t6, False),
                ("last_valid_pregame_close", ev_ts - timedelta(minutes=5), p_cl, True),
            ):
                da = round(1.0 / (px * 1.02), 4)
                db_o = round(1.0 / ((1.0 - px) * 1.02), 4)
                nv = normalize_two_way_novig(da, db_o)
                odds_rows.append(
                    {
                        "record_id": make_record_id("historical_sportsbook_odds", gid, "pinnacle", "ML", hb),
                        "sport": "NCAAB",
                        "season": 2027,
                        "source": "the_odds_api_historical",
                        "event_ts": ev_ts,
                        "published_ts": ts_o,
                        "ingested_ts": now_utc,
                        "available_at_ts": ts_o,
                        "data_version": "v1",
                        "quality_flags": ["offline_fixture"],
                        "game_id": gid,
                        "bookmaker": "pinnacle",
                        "market_type": "ML",
                        "horizon_bucket": hb,
                        "minutes_before_start": 360.0 if not is_cl else 5.0,
                        "line": None,
                        "side_a_label": "HOME",
                        "side_b_label": "AWAY",
                        "side_a_decimal_odds": da,
                        "side_b_decimal_odds": db_o,
                        "side_a_novig_prob": nv["prob_a"],
                        "side_b_novig_prob": nv["prob_b"],
                        "overround": nv["overround"],
                        "settlement_rules": "regulation_plus_ot",
                        "is_closing_line": is_cl,
                    }
                )

    db.write_records("games", games_rows, refresh_catalog=False)
    db.write_records("official_results", res_rows, refresh_catalog=False)
    db.write_records("team_statistics", stat_rows, refresh_catalog=False)
    db.write_records("historical_sportsbook_odds", odds_rows, refresh_catalog=True)


class TestResearchFoundation(unittest.TestCase):
    def test_phase2_all_17_tables_idempotency_and_pit_guards(self) -> None:
        self.assertEqual(len(ALL_TABLES), 17)
        with tempfile.TemporaryDirectory() as td:
            db = ResearchDatabase(td)
            manifest = db.snapshot_manifest()
            self.assertEqual(set(manifest["table_counts"].keys()), set(ALL_TABLES))

            # Point-in-time validation rejects available_at_ts < published_ts
            with self.assertRaises(ValueError):
                validate_record(
                    "team_ratings",
                    {
                        "record_id": "bad_pit",
                        "sport": "NCAAB",
                        "season": 2027,
                        "source": "kenpom_official_api",
                        "event_ts": "2026-12-17T12:00:00Z",
                        "published_ts": "2026-12-17T18:00:00Z",
                        "available_at_ts": "2026-12-17T12:00:00Z",
                        "team_id": "NCAAB:team:duke",
                        "team_name": "Duke",
                        "rating_system": "kenpom",
                        "as_of_date": "2026-12-17",
                    },
                )

            # Model prediction rejects features_available_at_ts > decision_cutoff_ts
            with self.assertRaises(ValueError):
                validate_record(
                    "model_predictions",
                    {
                        "record_id": "bad_pred",
                        "prediction_id": "bad_pred",
                        "experiment_id": "exp1",
                        "provider": "gemini",
                        "model_version": "v1",
                        "config_hash": "abc",
                        "data_snapshot_hash": "def",
                        "sport": "NCAAB",
                        "season": 2027,
                        "source": "model:gemini:v1",
                        "event_ts": "2026-12-18T00:00:00Z",
                        "published_ts": "2026-12-17T18:00:00Z",
                        "available_at_ts": "2026-12-17T18:00:00Z",
                        "game_id": "NCAAB:2026-12-17:unc@duke",
                        "market_type": "ML",
                        "side": "HOME",
                        "decision_cutoff_ts": "2026-12-17T18:00:00Z",
                        "horizon_bucket": "T-6h",
                        "raw_prob": 0.62,
                        "calibrated_prob": 0.62,
                        "is_holdout": False,
                        "features_available_at_ts": "2026-12-17T23:55:00Z",  # LEAK!
                    },
                )

            # Ingest KenPom fixture twice -> second write MUST be idempotent no-op AND zero raw archive (license guard)
            kp = KenPomOfficialApiAdapter()
            w1 = kp.ingest_into_db(db, offline=True, as_of_date="2026-12-17")
            w2 = kp.ingest_into_db(db, offline=True, as_of_date="2026-12-17")
            self.assertEqual(w1["writes"]["team_ratings"]["written"], 2)
            self.assertTrue(w2["writes"]["team_ratings"]["skipped"])
            self.assertEqual(w1["raw_archived"], 0)
            self.assertFalse(w1["allow_raw_retention"])

            # Strict as_of_query: querying before 12:00Z returns 0 rows; at 12:00Z returns 2 rows
            before = db.as_of_query("team_ratings", as_of_ts="2026-12-17T11:59:59Z", sport="NCAAB")
            after = db.as_of_query("team_ratings", as_of_ts="2026-12-17T12:00:00Z", sport="NCAAB")
            self.assertEqual(len(before), 0)
            self.assertEqual(len(after), 2)

    def test_phase3_all_10_adapters_offline_fixtures_and_safety_gates(self) -> None:
        self.assertEqual(len(ALL_ADAPTER_CLASSES), 10)
        matrix = get_provider_coverage_matrix()
        self.assertEqual(len(matrix), 10)

        with tempfile.TemporaryDirectory() as td:
            db = ResearchDatabase(td)
            for cls in ALL_ADAPTER_CLASSES:
                adapter = cls()
                out = adapter.ingest_into_db(db, offline=True)
                self.assertEqual(out["mode"], "offline_fixture")
                total_w = sum(v["written"] for v in out["writes"].values())
                self.assertGreater(total_w, 0, f"Adapter {cls.spec.provider_id} emitted 0 fixture rows")

            # Verify Kalshi bid-only orderbook normalization: best yes_bid=0.36, best no_bid=0.62 -> yes_ask=0.38, no_ask=0.64
            kalshi_df = db.query_df("SELECT * FROM exchange_order_book_snapshots WHERE venue = 'kalshi'")
            self.assertEqual(len(kalshi_df), 1)
            self.assertAlmostEqual(float(kalshi_df.iloc[0]["yes_bid"]), 0.36, places=4)
            self.assertAlmostEqual(float(kalshi_df.iloc[0]["yes_ask"]), 0.38, places=4)
            self.assertAlmostEqual(float(kalshi_df.iloc[0]["no_bid"]), 0.62, places=4)
            self.assertAlmostEqual(float(kalshi_df.iloc[0]["no_ask"]), 0.64, places=4)

            # Paid credit gate: TheOddsApiHistoricalAdapter refuses live call unless allow_paid_credits=True
            odds_adapter = TheOddsApiHistoricalAdapter(allow_paid_credits=False)
            with self.assertRaises(ProviderUnavailableError):
                odds_adapter.fetch_live(sport="NCAAB", date_iso="2026-12-17T18:00:00Z")

    def test_phase4_historical_odds_6_horizons_novig_no_close_substitution_and_credits(self) -> None:
        # 1. American -> Decimal & No-Vig normalization (proportional & power)
        self.assertAlmostEqual(decimal_from_american(-110), 1.909091, places=5)
        self.assertAlmostEqual(decimal_from_american(150), 2.5, places=5)
        nv_prop = normalize_two_way_novig(1.91, 1.91, method="proportional")
        nv_pow = normalize_two_way_novig(1.50, 2.70, method="power")
        self.assertAlmostEqual(nv_prop["prob_a"] + nv_prop["prob_b"], 1.0, places=6)
        self.assertAlmostEqual(nv_pow["prob_a"] + nv_pow["prob_b"], 1.0, places=6)
        self.assertGreater(nv_prop["overround"], 0.04)

        # 2. All 6 horizons stored + strict no-close-substitution
        with tempfile.TemporaryDirectory() as td:
            db = ResearchDatabase(td)
            TheOddsApiHistoricalAdapter().ingest_into_db(db, offline=True)
            df = db.query_df("SELECT * FROM historical_sportsbook_odds")
            self.assertEqual(set(df["horizon_bucket"].unique()), set(HORIZON_BUCKETS))
            gid = str(df.iloc[0]["game_id"])

            # Policy violation if caller tries to allow closing substitution
            with self.assertRaises(ValueError):
                select_as_of_odds(df, game_id=gid, market_type="ML", as_of_ts="2026-12-17T23:59:00Z", horizon_bucket="T-6h", allow_closing_for_earlier_horizon=True)

            # If only closing line exists, querying T-6h MUST return None (never substitute close!)
            close_only = df[df["is_closing_line"]].copy()
            self.assertIsNone(
                select_as_of_odds(close_only, game_id=gid, market_type="ML", as_of_ts="2026-12-17T23:58:00Z", horizon_bucket="T-6h")
            )
            self.assertIsNotNone(
                select_as_of_odds(close_only, game_id=gid, market_type="ML", as_of_ts="2026-12-17T23:58:00Z", horizon_bucket="last_valid_pregame_close")
            )

        # 3. Credit consumption estimator
        est = estimate_odds_api_historical_credits(sports=("NCAAB",), seasons_by_sport={"NCAAB": 2}, regions=("eu",), markets=("h2h", "spreads", "totals"))
        self.assertEqual(est["by_sport"][0]["credits_per_snapshot"], 30)
        self.assertEqual(est["by_sport"][0]["total_snapshots"], 2 * 150 * 6)
        self.assertEqual(est["grand_total_credits"], 2 * 150 * 6 * 30)

    def test_phase5_pit_perturbation_invariance_walk_forward_benchmarks_and_8_bias_reports(self) -> None:
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            db1 = ResearchDatabase(td1)
            db2 = ResearchDatabase(td2)
            _seed_synthetic_ncaab_lake(db1, n_games=160, include_future_game=False)
            _seed_synthetic_ncaab_lake(db2, n_games=160, include_future_game=True)

            f1 = build_point_in_time_game_features(db1, "NCAAB", horizon_hours=6.0)
            f2 = build_point_in_time_game_features(db2, "NCAAB", horizon_hours=6.0)

            # Future-row perturbation test: all first 160 rows MUST be bit-for-bit identical!
            f2_prefix = f2.iloc[: len(f1)].reset_index(drop=True)
            for col in ("elo_home_pre", "elo_away_pre", "simple_elo_prob_home", "net_rtg_diff_home", "exp_total_ewma"):
                np.testing.assert_allclose(f1[col].to_numpy(dtype=float), f2_prefix[col].to_numpy(dtype=float), rtol=0.0, atol=1e-12)

            # Frozen holdout + chronological walk-forward + 4 benchmarks + 8 bias reports
            split = create_frozen_holdout_split(f1, sport="NCAAB", holdout_fraction=0.20, save_path=Path(td1) / "holdout.json")
            self.assertGreater(len(split.dev_game_ids), 80)
            self.assertGreater(len(split.holdout_game_ids), 15)
            self.assertTrue(set(split.dev_game_ids).isdisjoint(set(split.holdout_game_ids)))

            dev_df = f1[f1["game_id"].isin(set(split.dev_game_ids))].copy()
            wf_preds = chronological_walk_forward_predict(
                dev_df, default_logistic_ridge_model, warmup_frac=0.45, min_train_rows=40, n_folds=4
            )
            self.assertGreater(len(wf_preds), 30)

            report = evaluate_model_predictions(
                db1,
                sport="NCAAB",
                experiment_id="test_ncaab_exp01",
                provider="gemini",
                model_version="pit_logreg_v1",
                config_hash="cfg_test_hash",
                predictions_df=wf_preds,
                features_df=dev_df,
                production_preds_df=wf_preds.assign(calibrated_prob=0.5 * wf_preds["calibrated_prob"] + 0.25),
                horizon_bucket="T-6h",
                n_bootstrap=200,
                persist_to_db=True,
            )
            # Core metrics populated
            cand = report["candidate"]
            self.assertIsNotNone(cand["log_loss"])
            self.assertIsNotNone(cand["brier_score"])
            self.assertIsNotNone(cand["ece"])
            self.assertIsNotNone(cand["margin_mae"])
            self.assertIsNotNone(cand["total_mae"])
            self.assertIsNotNone(cand["clv"]["mean_clv"])
            self.assertEqual(len(cand["calibration_bins"]), 10)

            # All 4 benchmarks present with paired block-bootstrap CIs
            for bk in ("simple_elo", "existing_production_model", "contemporaneous_novig_market", "closing_market_retrospective"):
                self.assertIn(bk, report["benchmarks"])
                self.assertIsNotNone(report["benchmarks"][bk]["paired_bootstrap_vs_candidate"]["delta_log_loss"])
            self.assertTrue(report["benchmarks"]["closing_market_retrospective"]["retrospective_only"])

            # All 8 bias reports present
            expected_bias = {
                "home_and_away",
                "favorites_and_underdogs",
                "overs_and_unders",
                "neutral_sites",
                "conference_games",
                "spread_ranges",
                "probability_ranges",
                "time_before_game",
            }
            self.assertEqual(set(report["bias_reports"].keys()), expected_bias)

            # Predictions & performance persisted to DuckDB
            self.assertEqual(len(db1.query_df("SELECT * FROM model_predictions")), len(wf_preds))
            self.assertEqual(len(db1.query_df("SELECT * FROM model_performance")), 1)

    def test_phase6_multi_agent_registry_predictions_and_ensemble_blending(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = ResearchDatabase(root / "lake")
            reg = ResearchExperimentRegistry(root / "shared" / "experiment_registry.jsonl")

            ev_ts = "2026-12-18T00:00:00Z"
            cut_ts = "2026-12-17T18:00:00Z"
            feat_ts = "2026-12-17T17:30:00Z"
            gid = make_game_id("NCAAB", "2026-12-17", "North Carolina", "Duke")

            provider_frames = {}
            for prov, prob in (("claude", 0.64), ("gemini", 0.68), ("openai", 0.66)):
                eid = f"{prov}_ncaab_001"
                reg.register_experiment(
                    experiment_id=eid,
                    provider=prov,
                    sport="NCAAB",
                    model_version=f"{prov}_v1",
                    hypothesis="Test multi-agent contract",
                    config={"p": prob},
                    data_snapshot_hash="snap_001",
                )
                w = write_provider_predictions(
                    provider=prov,
                    experiment_id=eid,
                    sport="NCAAB",
                    model_version=f"{prov}_v1",
                    config_hash=canonical_hash({"p": prob}),
                    data_snapshot_hash="snap_001",
                    predictions=[
                        {
                            "game_id": gid,
                            "season": 2027,
                            "event_ts": ev_ts,
                            "decision_cutoff_ts": cut_ts,
                            "features_available_at_ts": feat_ts,
                            "horizon_bucket": "T-6h",
                            "raw_prob": prob,
                            "calibrated_prob": prob,
                            "pred_margin_home": 6.5,
                            "pred_total": 146.0,
                        }
                    ],
                    research_root=root,
                    db=db,
                )
                self.assertEqual(w["rows_written"], 1)
                self.assertTrue(Path(w["parquet_path"]).exists())
                provider_frames[prov] = pd.read_parquet(w["parquet_path"])

            self.assertEqual(len(reg.list_experiments(sport="NCAAB")), 3)
            blended = blend_provider_predictions(provider_frames, method="log_odds", min_providers=3)
            self.assertEqual(len(blended), 1)
            self.assertEqual(int(blended.iloc[0]["n_providers"]), 3)
            self.assertGreater(float(blended.iloc[0]["calibrated_prob"]), 0.65)
            self.assertLess(float(blended.iloc[0]["calibrated_prob"]), 0.67)

    def test_zero_cost_pinnacle_tape_importer_and_nba_pdf_parser(self) -> None:
        import json
        from research.shared.adapters import OfficialNbaInjuryAdapter
        from research.shared.collect_free_data import (
            import_pinnacle_forward_tape_dir,
            parse_pinnacle_arcadia_snapshot,
        )

        # 1. Official NBA PDF text parser
        sample_pdf_text = (
            "Injury Report: 12/17/26 05:30 PM\n"
            "Game Date Game Time Matchup Team Player Name Current Status Reason\n"
            "12/17/2026 09:00 (ET) ATL@DEN Denver Nuggets\n"
            "Young, Trae Questionable Injury/Illness - Right Achilles; Tendinitis\n"
            "Gordon, Aaron Out Injury/Illness - Right Calf; Strain\n"
        )
        pub = datetime(2026, 12, 17, 22, 30, tzinfo=timezone.utc)
        inj_rows = OfficialNbaInjuryAdapter.parse_injury_report_text(
            sample_pdf_text, report_date="2026-12-17", published_ts=pub, season=2027
        )
        self.assertEqual(len(inj_rows), 2)
        self.assertEqual(inj_rows[0]["player_name"], "Trae Young")
        self.assertEqual(inj_rows[0]["status"], "QUESTIONABLE")
        self.assertEqual(inj_rows[1]["player_name"], "Aaron Gordon")
        self.assertEqual(inj_rows[1]["status"], "OUT")

        # 2. Pinnacle Direct Arcadia forward-tape importer ($0 cost) + strict pregame guard + idempotency
        snap = {
            "sport": "NCAAB",
            "fetched_utc": "2026-12-17T18:00:00Z",
            "matchups": [
                {
                    "id": 1001,
                    "type": "matchup",
                    "startTime": "2026-12-18T00:00:00Z",
                    "participants": [
                        {"alignment": "away", "name": "North Carolina"},
                        {"alignment": "home", "name": "Duke"},
                    ],
                },
                {
                    "id": 1002,
                    "type": "matchup",
                    "startTime": "2026-12-17T17:00:00Z",  # Already started -> MUST BE REJECTED!
                    "participants": [
                        {"alignment": "away", "name": "Kansas"},
                        {"alignment": "home", "name": "Baylor"},
                    ],
                },
            ],
            "markets": [
                {
                    "matchupId": 1001,
                    "period": 0,
                    "isAlternate": False,
                    "status": "open",
                    "type": "moneyline",
                    "prices": [{"designation": "home", "price": -180}, {"designation": "away", "price": 155}],
                },
                {
                    "matchupId": 1001,
                    "period": 0,
                    "isAlternate": False,
                    "status": "open",
                    "type": "spread",
                    "prices": [
                        {"designation": "home", "points": -4.5, "price": -108},
                        {"designation": "away", "points": 4.5, "price": -108},
                    ],
                },
                {
                    "matchupId": 1002,  # Already started -> MUST BE REJECTED!
                    "period": 0,
                    "isAlternate": False,
                    "status": "open",
                    "type": "moneyline",
                    "prices": [{"designation": "home", "price": -110}, {"designation": "away", "price": -110}],
                },
            ],
        }
        parsed = parse_pinnacle_arcadia_snapshot(snap)
        self.assertEqual(len(parsed), 2)
        self.assertTrue(all(r["bookmaker"] == "pinnacle" for r in parsed))
        self.assertTrue(all("duke" in r["game_id"] for r in parsed))

        with tempfile.TemporaryDirectory() as td:
            troot = Path(td)
            tape = troot / "tape" / "2026-12-17"
            tape.mkdir(parents=True)
            (tape / "pinnacle_direct_ncaab__180000Z.json").write_text(json.dumps(snap), encoding="utf-8")
            db = ResearchDatabase(troot / "lake")
            r1 = import_pinnacle_forward_tape_dir(db, troot / "tape")
            r2 = import_pinnacle_forward_tape_dir(db, troot / "tape")
            self.assertEqual(r1["written"], 2)
            self.assertEqual(r2["written"], 0)
            self.assertEqual(r2["status"], "up_to_date")

    def test_strict_readonly_safety_no_trading_or_secrets_in_new_modules(self) -> None:
        forbidden = (
            "POLYMARKET_LIVE_TRADING",
            "POLYMARKET_SECRET_KEY",
            "POLYMARKET_KEY_ID",
            "X-PM-Access-Key",
            "place_order",
            "cancel_order",
            "pm_us_bot",
            "pm_us_trade",
        )
        repo = Path(__file__).resolve().parents[1]
        for sub in ("research/shared", "research/evaluation", "research/ensemble"):
            for pyf in (repo / sub).rglob("*.py"):
                txt = pyf.read_text(encoding="utf-8")
                for tok in forbidden:
                    self.assertNotIn(tok, txt, f"Forbidden trading/secret token '{tok}' found in {pyf}")


if __name__ == "__main__":
    unittest.main()
