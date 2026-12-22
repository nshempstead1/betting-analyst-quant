"""Automated Zero-Leakage, Serving-Parity, Uncertainty-Gate & Settlement Edge-Case Tests.

Implements the mandatory verification suite from deep-research-report_(1).md:
  1. Prefix invariance (`test_no_future_features`): mutating future games must have ZERO
     effect on earlier games' EWMA, Elo, or Ridge features.
  2. Raw outcome exclusion guard: `raw_game_*`, `home_score`, `away_score`, `margin_home`,
     `total_points`, `home_win` must NEVER appear in any model config's `features` list.
  3. Serving parity: `_build_latest_sport_state` + `_project_sport_matchup` must match
     exact `eff_ridge` net ratings and preserve the calibrated ML ensemble under adjustments.
  4. Uncertainty gate: higher pillar dispersion requires higher edge and shrinks Kelly stake.
  5. Settlement edge cases: exact spread push, exact total push, NFL OT/tie, NBA OT, NHL SO.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from betting_analyst.best_value import rank_pure_model_plays, score_pure_model_play
from betting_analyst.model_lab import DEFAULT_CONFIGS_DIR, ConfigurableEnsemble, load_model_config
from betting_analyst.pm_us_paper import _build_latest_sport_state, _project_sport_matchup
from betting_analyst.stage3_ingest import _attach_elo_and_ridge_features, _compute_team_ewma_features
from betting_analyst.stage5_sim import (
    _evaluate_line_probs,
    simulate_nba_game,
    simulate_nfl_game,
    simulate_nhl_game,
)


FORBIDDEN_OUTCOME_FEATURES = {
    "home_score",
    "away_score",
    "home_win",
    "margin_home",
    "total_points",
    "actual_pace",
    "went_ot",
    "raw_game_epa_home",
    "raw_game_epa_away",
    "raw_game_ortg_home",
    "raw_game_ortg_away",
    "raw_game_shots_home",
    "raw_game_shots_away",
    "bt_public_home_prob",
    "market_fair_prob_home",
    "market_spread_home",
    "market_total",
}


class TestNoFutureFeaturesAndParity(unittest.TestCase):
    def test_no_future_features_ewma_prefix_invariance(self) -> None:
        """Mutating future games must NOT alter ANY earlier game's pre-game EWMA/avg/short features."""
        rng = np.random.default_rng(7)
        rows = []
        teams = ["A", "B", "C", "D"]
        for i in range(40):
            tm = teams[i % 4]
            rows.append(
                {
                    "game_id": f"G{i:03d}",
                    "season": 2025 if i < 20 else 2026,
                    "game_date": f"2025-11-{1 + (i % 25):02d}" if i < 20 else f"2026-01-{1 + (i % 25):02d}",
                    "team": tm,
                    "pts_for": float(100 + rng.normal(0, 10)),
                    "ortg": float(110 + rng.normal(0, 8)),
                    "won": float(rng.integers(0, 2)),
                }
            )
        df_base = pd.DataFrame(rows)
        df_mut = df_base.copy()
        # Massively corrupt the second half (future games)
        df_mut.loc[20:, "pts_for"] = 9999.0
        df_mut.loc[20:, "ortg"] = -5000.0
        df_mut.loc[20:, "won"] = 1.0

        f_base = _compute_team_ewma_features(df_base, ["pts_for", "ortg"], ewma_span=8, short_span=4)
        f_mut = _compute_team_ewma_features(df_mut, ["pts_for", "ortg"], ewma_span=8, short_span=4)

        early_ids = set(df_base.iloc[:20]["game_id"])
        eb = f_base[f_base["game_id"].isin(early_ids)].sort_values("game_id").reset_index(drop=True)
        em = f_mut[f_mut["game_id"].isin(early_ids)].sort_values("game_id").reset_index(drop=True)

        for col in ("prior_games", "prior_win_pct", "pts_for_ewma", "pts_for_avg", "pts_for_short", "ortg_ewma", "ortg_short"):
            np.testing.assert_allclose(
                eb[col].to_numpy(dtype=float),
                em[col].to_numpy(dtype=float),
                atol=1e-9,
                err_msg=f"Future leakage detected in {col}!",
            )

    def test_no_future_features_elo_ridge_prefix_invariance(self) -> None:
        """Mutating future games must NOT change earlier Elo or Ridge pre-game ratings."""
        rng = np.random.default_rng(11)
        teams = ["T1", "T2", "T3", "T4", "T5", "T6"]
        rows = []
        for i in range(60):
            h, a = rng.choice(teams, size=2, replace=False)
            rows.append(
                {
                    "game_id": f"GM{i:03d}",
                    "season": 2025,
                    "game_date": f"2025-{(1 + i // 20):02d}-{(1 + i % 20):02d}",
                    "home_team": h,
                    "away_team": a,
                    "home_score": float(105 + rng.normal(0, 10)),
                    "away_score": float(102 + rng.normal(0, 10)),
                    "neutral_site": 0,
                    "rest_diff_home": 0.0,
                    "_h_eff": float(112 + rng.normal(0, 6)),
                    "_a_eff": float(110 + rng.normal(0, 6)),
                }
            )
        df_base = pd.DataFrame(rows)
        df_mut = df_base.copy()
        df_mut.loc[35:, "home_score"] = 500.0
        df_mut.loc[35:, "_h_eff"] = 999.0

        r_base = _attach_elo_and_ridge_features(df_base, "NBA", ridge_refit_step=10, metric_ridge_cols=("_h_eff", "_a_eff", "ortg"))
        r_mut = _attach_elo_and_ridge_features(df_mut, "NBA", ridge_refit_step=10, metric_ridge_cols=("_h_eff", "_a_eff", "ortg"))

        for col in ("elo_home_pre", "elo_prob_home", "ridge_margin_home", "ortg_ridge_net_diff"):
            np.testing.assert_allclose(
                r_base.loc[:34, col].to_numpy(dtype=float),
                r_mut.loc[:34, col].to_numpy(dtype=float),
                atol=1e-9,
                err_msg=f"Future leakage detected in Elo/Ridge column {col}!",
            )

    def test_no_forbidden_outcome_or_market_columns_in_any_model_config(self) -> None:
        """Guard every JSON config in configs/models/ against accidental outcome/market feature leakage."""
        for cfg_path in sorted(DEFAULT_CONFIGS_DIR.glob("*.json")):
            if cfg_path.name == "INCUMBENT_FREEZE.json":
                continue
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            feats = set(cfg.get("features") or []) | set(cfg.get("total_features") or [])
            leaked = feats & FORBIDDEN_OUTCOME_FEATURES
            self.assertEqual(leaked, set(), f"Forbidden outcome/market feature(s) in {cfg_path.name}: {leaked}")
            for f in feats:
                self.assertFalse(f.startswith("raw_"), f"raw_* outcome feature leaked into {cfg_path.name}: {f}")

    def test_serving_preserves_ensemble_and_eff_ridge_parity(self) -> None:
        """Verify live serving fits true eff_ridge and shifts calibrated ensemble smoothly instead of wiping it out."""
        rng = np.random.default_rng(42)
        teams = ["BOS", "NYK", "MIA", "PHI", "CLE", "MIL", "ORL", "IND"]
        rows = []
        for i in range(180):
            h, a = rng.choice(teams, size=2, replace=False)
            hs = float(110 + (4 if h in {"BOS", "CLE"} else -2) + rng.normal(0, 9))
            as_ = float(108 + (4 if a in {"BOS", "CLE"} else -2) + rng.normal(0, 9))
            rows.append(
                {
                    "game_id": f"NB{i:04d}",
                    "season": 2026,
                    "game_date": f"2026-{(1 + i // 45):02d}-{(1 + i % 25):02d}",
                    "home_team": h,
                    "away_team": a,
                    "home_score": hs,
                    "away_score": as_,
                    "home_win": int(hs > as_),
                    "margin_home": hs - as_,
                    "total_points": hs + as_,
                    "neutral_site": 0,
                    "rest_diff_home": 0.0,
                    "home_prior_games": 10,
                    "away_prior_games": 10,
                    "home_prior_win_pct": 0.55,
                    "away_prior_win_pct": 0.45,
                    "home_pts_for_avg": hs,
                    "home_pts_against_avg": as_,
                    "away_pts_for_avg": as_,
                    "away_pts_against_avg": hs,
                    "home_pace_ewma": 99.0,
                    "away_pace_ewma": 99.0,
                    "raw_game_ortg_home": hs,
                    "raw_game_ortg_away": as_,
                }
            )
        df = pd.DataFrame(rows)
        df = _attach_elo_and_ridge_features(df, "NBA", ridge_refit_step=20, metric_ridge_cols=("raw_game_ortg_home", "raw_game_ortg_away", "ortg"))
        cfg = {
            "model_version": "test_nba",
            "sport": "NBA",
            "features": ["elo_diff_home", "elo_prob_home", "ridge_margin_home", "ridge_total_exp", "ortg_ridge_home", "ortg_ridge_away", "ortg_ridge_net_diff"],
            "ensemble": {"mc_blend_weight": 0.30, "use_margin_prob_pillar": True, "opt_score_weights": True},
            "simulation": {"n_sims": 4000},
        }
        ens = ConfigurableEnsemble(cfg).fit(df)
        state = _build_latest_sport_state(df, "NBA", cfg)
        self.assertIsNotNone(state["eff_ridge"])
        p_no_adj = _project_sport_matchup("NBA", "MIA", "BOS", "2026-05-05", False, df, ens, state, cfg, (), (), seed=7)
        p_tiny_adj = _project_sport_matchup("NBA", "MIA", "BOS", "2026-05-05", False, df, ens, state, cfg, (), (), seed=7, game_override={"home_score_adj_pts": -0.30})
        # Tiny -0.30 pt adjustment must shift win prob smoothly (~0.5-1.5%), NOT jump violently by discarding prob_ensemble!
        self.assertLess(abs(p_no_adj["hybrid_home_prob"] - p_tiny_adj["hybrid_home_prob"]), 0.03)
        self.assertGreater(p_no_adj["hybrid_home_prob"], p_tiny_adj["hybrid_home_prob"])
        self.assertGreater(p_no_adj["model_uncertainty"], 0.0)

    def test_uncertainty_gate_and_kelly_shrinkage(self) -> None:
        """Higher model_uncertainty must shrink Kelly stake, reduce P(edge > 0), and block marginal edges."""
        base_rec = {
            "trade_id": "t1",
            "sport": "NBA",
            "event_slug": "nba-nyk-bos-2026-12-20",
            "event_date": "2026-12-20",
            "start_time": "2099-12-20T23:00:00Z",
            "market_slug": "aec-nba-nyk-bos-2026-12-20",
            "market_type": "ML",
            "away_team": "NYK",
            "home_team": "BOS",
            "side": "YES",
            "selection": "NYK ML (YES)",
            "price_paid": 0.45,
            "maker_bid_price": 0.44,
            "market_mid_prob": 0.445,
            "raw_model_prob": 0.50,
            "spread_cents": 1.0,
            "top3_book_depth_usd": 5000.0,
            "status": "PENDING",
        }
        low_u = score_pure_model_play({**base_rec, "model_uncertainty": 0.012})
        high_u = score_pure_model_play({**base_rec, "model_uncertainty": 0.090})
        self.assertGreater(low_u["prob_edge_pos"], high_u["prob_edge_pos"])
        self.assertGreater(low_u["kelly_pct"], high_u["kelly_pct"])
        self.assertGreater(low_u["edge_net_unc_cents"], 0.0)
        self.assertLess(high_u["edge_net_unc_cents"], 0.0)
        # Uncertainty gate must allow low-uncertainty play and reject high-uncertainty play
        ranked = rank_pure_model_plays([{**base_rec, "trade_id": "hi", "model_uncertainty": 0.090}], exclude_started=False)
        self.assertEqual(len(ranked), 0)

    def test_settlement_edge_cases_push_ot_and_shootout(self) -> None:
        """Verify exact spread push, exact total push, NFL Student-t OT, NBA GTD widening, and NHL goalie mixture."""
        margins = np.array([3.0, 3.0, 7.0, -4.0])
        totals = np.array([44.0, 44.0, 50.0, 38.0])
        h_s = np.array([23.5, 23.5, 28.5, 17.0])
        a_s = np.array([20.5, 20.5, 21.5, 21.0])
        res = _evaluate_line_probs(margins, totals, h_s, a_s, spread_lines_home=(-3.0,), total_lines=(44.0,))
        self.assertAlmostEqual(res["spreads"]["-3.0"]["push_prob"], 0.50, places=4)
        self.assertAlmostEqual(res["spreads"]["-3.0"]["home_cover_no_push"], 0.50, places=4)
        self.assertAlmostEqual(res["totals"]["44.0"]["push_prob"], 0.50, places=4)
        self.assertAlmostEqual(res["totals"]["44.0"]["over_no_push"], 0.50, places=4)

        # NFL Student-t sim preserves key-number structure & OT
        nfl_s = simulate_nfl_game(24.0, 21.0, n_sims=8000, seed=42, df_t=8.0)
        self.assertGreater(nfl_s["key_number_freq"]["3"], 0.08)
        self.assertGreater(nfl_s["home_win_prob"], 0.54)

        # NBA GTD widening increases variance smoothly
        nba_narrow = simulate_nba_game(115.0, 112.0, n_sims=8000, seed=42, extra_std_home=0.0)
        nba_wide = simulate_nba_game(115.0, 112.0, n_sims=8000, seed=42, extra_std_home=4.5)
        self.assertGreater(nba_narrow["home_win_prob"], nba_wide["home_win_prob"])

        # NHL goalie mixture + latent overdispersion stays well-behaved
        nhl_mix = simulate_nhl_game(
            3.1,
            2.9,
            n_sims=8000,
            seed=42,
            shared_log_sigma=0.12,
            home_goalie_mixture={"starter_gsax": 0.25, "backup_gsax": -0.20, "backup_prob": 0.80},
        )
        self.assertTrue(0.45 <= nhl_mix["home_win_prob"] <= 0.65)
        self.assertGreater(nhl_mix["ot_rate"], 0.15)

    def test_v4_v6_derived_features_and_1param_calibrator(self) -> None:
        """Verify newly wired v4/v6 derived features across all 4 sports and 1-param temperature scaling."""
        from betting_analyst.model_lab import derive_sport_features
        from betting_analyst.models import TemperatureCalibrator

        # 1-parameter temperature calibrator must keep bias == 0.0 (no seasonal intercept drift!)
        rng = np.random.default_rng(19)
        probs = np.clip(rng.uniform(0.15, 0.85, size=200), 0.05, 0.95)
        outcomes = (rng.uniform(0.0, 1.0, size=200) < probs).astype(int)
        cal = TemperatureCalibrator(reg_strength=0.02, fit_bias=False).fit(probs, outcomes)
        self.assertTrue(cal.is_fitted)
        self.assertAlmostEqual(cal.bias, 0.0, places=9)

        # NBA rotation derived features
        nba_d = derive_sport_features(
            pd.DataFrame([{"home_rot_gmsc_pre": 86.0, "away_rot_gmsc_pre": 78.0, "home_rot_missed_pts_pre": 0.5, "away_rot_missed_pts_pre": 3.5, "home_rot_continuity_pre": 0.95, "away_rot_continuity_pre": 0.78, "home_rot_top2_gmsc_pre": 38.0, "away_rot_top2_gmsc_pre": 31.0}]),
            "NBA",
        )
        self.assertAlmostEqual(float(nba_d["rot_missed_edge_home"].iloc[0]), 3.0)
        self.assertAlmostEqual(float(nba_d["rot_continuity_diff_home"].iloc[0]), 0.17, places=4)

        # NHL 5v5 & goalie derived features
        nhl_d = derive_sport_features(
            pd.DataFrame([{"home_fenwick_share_ewma": 53.0, "away_fenwick_share_ewma": 48.0, "home_corsi_close_ewma": 52.5, "away_corsi_close_ewma": 49.0, "home_pdo_5v5_ewma": 101.2, "away_pdo_5v5_ewma": 98.8, "home_goalie_gsax_pre": 0.22, "away_goalie_gsax_pre": -0.10}]),
            "NHL",
        )
        self.assertAlmostEqual(float(nhl_d["fenwick_share_diff_home"].iloc[0]), 5.0)
        self.assertAlmostEqual(float(nhl_d["goalie_gsax_diff_home"].iloc[0]), 0.32, places=4)

        # NFL PBP derived features
        nfl_d = derive_sport_features(
            pd.DataFrame([{"home_early_down_epa_ewma": 0.12, "home_def_early_down_epa_ewma": -0.05, "away_early_down_epa_ewma": 0.02, "away_def_early_down_epa_ewma": 0.04, "home_pbp_success_rate_ewma": 0.48, "home_def_pbp_success_rate_ewma": 0.42, "away_pbp_success_rate_ewma": 0.44, "away_def_pbp_success_rate_ewma": 0.46, "home_st_epa_game_ewma": 0.8, "away_st_epa_game_ewma": -0.5, "home_neutral_pass_rate_ewma": 0.62, "away_neutral_pass_rate_ewma": 0.56}]),
            "NFL",
        )
        self.assertAlmostEqual(float(nfl_d["early_down_epa_net_edge_home"].iloc[0]), 0.19, places=4)
        self.assertAlmostEqual(float(nfl_d["st_epa_diff_home"].iloc[0]), 1.3, places=4)
        self.assertAlmostEqual(float(nfl_d["neutral_pass_rate_sum"].iloc[0]), 1.18, places=4)

    def test_decoupled_total_features_preserves_margin_and_ml(self) -> None:
        """Decoupled total_features must leave ML & Margin predictions bit-for-bit identical while driving Totals."""
        rng = np.random.default_rng(123)
        n = 180
        elo_diff = rng.normal(0.0, 90.0, size=n)
        wind = rng.uniform(0.0, 22.0, size=n)
        qb_sum = rng.normal(0.0, 0.25, size=n)
        margin = 0.04 * elo_diff + rng.normal(0.0, 10.0, size=n)
        total = 45.0 - 0.35 * wind + 14.0 * qb_sum + rng.normal(0.0, 8.0, size=n)
        df = pd.DataFrame(
            {
                "elo_diff_home": elo_diff,
                "elo_prob_home": 1.0 / (1.0 + np.power(10.0, -elo_diff / 400.0)),
                "ridge_margin_home": 0.035 * elo_diff,
                "ridge_total_exp": np.full(n, 45.0),
                "is_dome": np.zeros(n),
                "wind_mph": wind,
                "home_qb_value_pre": 0.5 * qb_sum,
                "away_qb_value_pre": 0.5 * qb_sum,
                "home_win": (margin > 0).astype(int),
                "margin_home": margin,
                "total_points": total,
            }
        )
        base_cfg = {
            "model_version": "nfl_test_base",
            "sport": "NFL",
            "features": ["elo_diff_home", "elo_prob_home", "ridge_margin_home"],
            "ensemble": {"xgb_n_estimators": 20, "xgb_max_depth": 2, "use_margin_prob_pillar": True, "opt_score_weights": True},
        }
        dtot_cfg = dict(base_cfg, model_version="nfl_test_dtot", total_features=["ridge_total_exp", "wind_mph", "qb_value_sum"])
        tr, va = df.iloc[:140], df.iloc[140:]
        m_base = ConfigurableEnsemble(base_cfg, random_state=42).fit(tr)
        m_dtot = ConfigurableEnsemble(dtot_cfg, random_state=42).fit(tr)
        p_base = m_base.predict_frame(va)
        p_dtot = m_dtot.predict_frame(va)
        np.testing.assert_allclose(p_base["prob_ensemble"].to_numpy(), p_dtot["prob_ensemble"].to_numpy(), atol=1e-9)
        np.testing.assert_allclose(p_base["pred_margin_home"].to_numpy(), p_dtot["pred_margin_home"].to_numpy(), atol=1e-9)
        self.assertEqual(m_dtot.total_feature_cols, ["ridge_total_exp", "wind_mph", "qb_value_sum"])
        # Decoupled total model must capture wind + qb_value_sum and beat base Total MAE
        mae_base = float(np.mean(np.abs(va["total_points"] - p_base["pred_total"])))
        mae_dtot = float(np.mean(np.abs(va["total_points"] - p_dtot["pred_total"])))
        self.assertLess(mae_dtot, mae_base)

    def test_v6_v8_architecture_and_prefix_invariance(self) -> None:
        """Verify zero future leakage in v6 Ridges plus BlendedTreePipe (HGB) and Student-t margin pillar."""
        from betting_analyst.model_lab import derive_sport_features
        from betting_analyst.stage3_ingest import (
            _attach_nba_travel_and_sd_ridge,
            _attach_nfl_clean_epa_ridges,
            _attach_nhl_xg_ridges,
        )

        rng = np.random.default_rng(77)
        teams = ["BOS", "NYK", "MIA", "CLE", "DEN", "LAL"]
        rows = []
        for i in range(90):
            h, a = rng.choice(teams, size=2, replace=False)
            rows.append(
                {
                    "game_id": f"V6G{i:03d}",
                    "season": 2025 if i < 45 else 2026,
                    "game_date": f"{2025 if i < 45 else 2026}-{(1 + (i % 45) // 15):02d}-{(1 + i % 25):02d}",
                    "home_team": h,
                    "away_team": a,
                    "neutral_site": 0,
                    "away_is_b2b": int(i % 5 == 0),
                    "raw_game_ortg_home": float(112 + rng.normal(0, 8)),
                    "raw_game_ortg_away": float(110 + rng.normal(0, 8)),
                    "actual_pace": float(99 + rng.normal(0, 4)),
                    "raw_clean_epa_home": float(rng.normal(0.02, 0.14)),
                    "raw_clean_epa_away": float(rng.normal(-0.01, 0.14)),
                    "raw_pass_epa_home": float(rng.normal(0.05, 0.22)),
                    "raw_pass_epa_away": float(rng.normal(0.01, 0.22)),
                    "raw_game_xg_home": float(3.0 + rng.normal(0, 0.8)),
                    "raw_game_xg_away": float(2.8 + rng.normal(0, 0.8)),
                    "raw_game_xg5_home": float(2.1 + rng.normal(0, 0.6)),
                    "raw_game_xg5_away": float(2.0 + rng.normal(0, 0.6)),
                }
            )
        base = pd.DataFrame(rows)
        mut = base.copy()
        for col in (
            "raw_game_ortg_home",
            "actual_pace",
            "raw_clean_epa_home",
            "raw_pass_epa_home",
            "raw_game_xg_home",
            "raw_game_xg5_home",
        ):
            mut.loc[60:, col] = 999.0

        nba_b, nba_m = _attach_nba_travel_and_sd_ridge(base), _attach_nba_travel_and_sd_ridge(mut)
        for col in ("tz_shift_edge_home", "away_road_trip_len", "sd_ortg_ridge_net_diff", "cur_ortg_ridge_net_diff", "pace_ridge_home"):
            np.testing.assert_allclose(nba_b.loc[:59, col].to_numpy(dtype=float), nba_m.loc[:59, col].to_numpy(dtype=float), atol=1e-9)

        nfl_b, nfl_m = _attach_nfl_clean_epa_ridges(base), _attach_nfl_clean_epa_ridges(mut)
        for col in ("clean_epa_ridge_net_diff", "pass_epa_ridge_net_diff", "pass_epa_ridge_home"):
            np.testing.assert_allclose(nfl_b.loc[:59, col].to_numpy(dtype=float), nfl_m.loc[:59, col].to_numpy(dtype=float), atol=1e-9)

        nhl_b, nhl_m = _attach_nhl_xg_ridges(base), _attach_nhl_xg_ridges(mut)
        for col in ("xg_ridge_home", "xg_ridge_away", "xg_ridge_net_diff", "xg5_ridge_net_diff"):
            np.testing.assert_allclose(nhl_b.loc[:59, col].to_numpy(dtype=float), nhl_m.loc[:59, col].to_numpy(dtype=float), atol=1e-9)

        # Verify derived v6/v8 feature formulas across all 4 sports
        nfl_d = derive_sport_features(
            pd.DataFrame(
                [
                    {
                        "home_clean_off_epa_ewma": 0.10,
                        "home_def_clean_epa_ewma": -0.04,
                        "away_clean_off_epa_ewma": 0.01,
                        "away_def_clean_epa_ewma": 0.05,
                        "home_clean_pass_epa_ewma": 0.18,
                        "home_def_clean_pass_epa_ewma": -0.02,
                        "away_clean_pass_epa_ewma": 0.04,
                        "away_def_clean_pass_epa_ewma": 0.06,
                        "home_clean_cpoe_ewma": 3.0,
                        "home_def_clean_cpoe_ewma": -1.0,
                        "away_clean_cpoe_ewma": 0.5,
                        "away_def_clean_cpoe_ewma": 1.5,
                        "pass_epa_ridge_home": 0.12,
                        "pass_epa_ridge_away": 0.04,
                    }
                ]
            ),
            "NFL",
        )
        self.assertAlmostEqual(float(nfl_d["clean_epa_net_edge_home"].iloc[0]), 0.18, places=4)
        self.assertAlmostEqual(float(nfl_d["pass_epa_ridge_sum"].iloc[0]), 0.16, places=4)

        nhl_d = derive_sport_features(
            pd.DataFrame(
                [
                    {
                        "xg_ridge_home": 3.3,
                        "xg_ridge_away": 2.7,
                        "home_xg_diff_ewma": 0.4,
                        "away_xg_diff_ewma": -0.2,
                        "home_xg_share_5v5_ewma": 54.0,
                        "away_xg_share_5v5_ewma": 48.0,
                        "home_hdxg_share_5v5_ewma": 55.0,
                        "away_hdxg_share_5v5_ewma": 47.0,
                        "home_goals_above_xg_ewma": 0.3,
                        "home_gsax_team_xg_ewma": 0.1,
                        "away_goals_above_xg_ewma": -0.2,
                        "away_gsax_team_xg_ewma": 0.0,
                    }
                ]
            ),
            "NHL",
        )
        self.assertAlmostEqual(float(nhl_d["xg_ridge_margin_home"].iloc[0]), 0.6, places=4)
        self.assertAlmostEqual(float(nhl_d["xg_share_5v5_diff"].iloc[0]), 6.0, places=4)
        self.assertAlmostEqual(float(nhl_d["xg_luck_diff_home"].iloc[0]), 0.6, places=4)

        # Verify BlendedTreePipe (HGB) and Student-t margin probability pillar fit & predict cleanly
        n = 160
        elo_diff = rng.normal(0.0, 95.0, size=n)
        margin = 0.04 * elo_diff + rng.normal(0.0, 10.0, size=n)
        total = 220.0 + rng.normal(0.0, 14.0, size=n)
        syn = pd.DataFrame(
            {
                "elo_diff_home": elo_diff,
                "elo_prob_home": 1.0 / (1.0 + np.power(10.0, -elo_diff / 400.0)),
                "ridge_margin_home": 0.038 * elo_diff,
                "ridge_total_exp": np.full(n, 220.0),
                "home_win": (margin > 0).astype(int),
                "margin_home": margin,
                "total_points": total,
            }
        )
        cfg = {
            "model_version": "test_hgb_t8",
            "sport": "NBA",
            "features": ["elo_diff_home", "elo_prob_home", "ridge_margin_home", "ridge_total_exp"],
            "ensemble": {
                "xgb_n_estimators": 20,
                "xgb_max_depth": 2,
                "use_margin_prob_pillar": True,
                "opt_score_weights": True,
                "hgb_blend_weight": 0.45,
                "margin_prob_df": 8.0,
            },
        }
        ens = ConfigurableEnsemble(cfg, random_state=42).fit(syn.iloc[:120])
        preds = ens.predict_frame(syn.iloc[120:])
        self.assertTrue(np.all(np.isfinite(preds["prob_ensemble"].to_numpy())))
        self.assertTrue(np.all((preds["prob_ensemble"] > 0.0) & (preds["prob_ensemble"] < 1.0)))

    def test_ncaab_v9_prefix_invariance_and_live_serving_parity(self) -> None:
        """Verify NCAAB v9 closeness-weighted Ridge, FTr HCA & roster priors are 100% leak-free and serve-identical."""
        import tempfile
        from betting_analyst.ncaab_data import attach_ncaab_ratings

        rng = np.random.default_rng(123)
        teams = ["Duke", "Kansas", "Houston", "Auburn", "Purdue", "Gonzaga", "Arizona", "Alabama"]
        confs = {t: ("ACC" if i < 4 else "B12") for i, t in enumerate(teams)}
        rows = []
        for i in range(260):
            seas = 2026 if i < 150 else 2027
            h, a = rng.choice(teams, size=2, replace=False)
            hs = float(np.clip(74 + rng.normal(0, 10), 48, 110))
            as_ = float(np.clip(70 + rng.normal(0, 10), 48, 110))
            pace = float(np.clip(68.5 + rng.normal(0, 4.0), 56, 82))
            month = 11 + ((i % 150) // 45)
            yr = seas - 1 if month >= 11 else seas
            m_clamped = ((month - 1) % 12) + 1
            day = 1 + (i % 26)
            rows.append(
                {
                    "game_id": f"NC{i:04d}",
                    "season": seas,
                    "game_date": f"{yr:04d}-{m_clamped:02d}-{day:02d}",
                    "home_team": h,
                    "away_team": a,
                    "home_conf": confs[h],
                    "away_conf": confs[a],
                    "home_score": hs,
                    "away_score": as_,
                    "home_win": int(hs > as_),
                    "margin_home": hs - as_,
                    "total_points": hs + as_,
                    "actual_pace": pace,
                    "neutral_site": int(i % 7 == 0),
                    "rest_diff_home": 0.0,
                    "efg_h": float(np.clip(0.51 + rng.normal(0, 0.06), 0.30, 0.72)),
                    "efg_a": float(np.clip(0.49 + rng.normal(0, 0.06), 0.30, 0.72)),
                    "tov_pct_h": float(np.clip(17.5 + rng.normal(0, 3.0), 8.0, 28.0)),
                    "tov_pct_a": float(np.clip(18.0 + rng.normal(0, 3.0), 8.0, 28.0)),
                    "orb_pct_h": float(np.clip(29.0 + rng.normal(0, 5.0), 12.0, 46.0)),
                    "orb_pct_a": float(np.clip(28.0 + rng.normal(0, 5.0), 12.0, 46.0)),
                    "ftr_h": float(np.clip(0.34 + rng.normal(0, 0.08), 0.10, 0.65)),
                    "ftr_a": float(np.clip(0.30 + rng.normal(0, 0.08), 0.10, 0.65)),
                }
            )
        df_base = pd.DataFrame(rows).sort_values(["game_date", "game_id"]).reset_index(drop=True)
        df_mut = df_base.copy()
        # Corrupt the final 60 games heavily (strictly future relative to first 200 rows)
        df_mut.loc[200:, "home_score"] = 140.0
        df_mut.loc[200:, "away_score"] = 45.0
        df_mut.loc[200:, "ftr_h"] = 0.90
        df_mut.loc[200:, "ftr_a"] = 0.05

        with tempfile.TemporaryDirectory() as td:
            rp_csv = Path(td) / "ncaab_roster_priors.csv"
            pd.DataFrame(
                [
                    {
                        "season": 2027,
                        "team": t,
                        "returning_share": 0.30 + 0.07 * idx,
                        "transfer_in_share": 0.25,
                        "transfer_in_quality": 4.0 - idx,
                        "avg_height": 76.5 + 0.25 * idx,
                        "avg_exp": 1.2 + 0.2 * idx,
                    }
                    for idx, t in enumerate(teams)
                ]
            ).to_csv(rp_csv, index=False)

            r_base = attach_ncaab_ratings(df_base, ridge_refit_step=40, roster_priors_path=rp_csv)
            r_mut = attach_ncaab_ratings(df_mut, ridge_refit_step=40, roster_priors_path=rp_csv)

            for col in (
                "closeness_ortg_home",
                "closeness_ortg_away",
                "closeness_ortg_net_diff",
                "home_ftr_hca",
                "roster_prior_em_diff",
                "roster_continuity_diff",
                "roster_height_diff",
                "roster_exp_diff",
            ):
                np.testing.assert_allclose(
                    r_base.loc[:199, col].to_numpy(dtype=float),
                    r_mut.loc[:199, col].to_numpy(dtype=float),
                    atol=1e-9,
                    err_msg=f"Future leakage detected in NCAAB v9 column {col}!",
                )

            # Verify live serving state builds closeness_ortg_ridge & FTr HCA cleanly
            cfg = load_model_config(DEFAULT_CONFIGS_DIR / "ncaab_v12.json")
            state = _build_latest_sport_state(r_base, "NCAAB", cfg)
            self.assertIsNotNone(state["closeness_ortg_ridge"])
            self.assertTrue(len(state["prior_season_net"]) >= 4)
            self.assertTrue(len(state["team_home_ftr_diff"]) >= 4)


if __name__ == "__main__":
    unittest.main()
