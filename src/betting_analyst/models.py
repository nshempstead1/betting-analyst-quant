"""Stage 6+ Core: Multi-Sport Stacked ML + Monte Carlo Ensemble & Walk-Forward Backtester."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV, Ridge, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from betting_analyst.stage1_odds import (
    american_to_decimal,
    expected_value,
    kelly_fraction,
    remove_vig_multiway,
)
from betting_analyst.stage5_sim import simulate_nba_game, simulate_nfl_game, simulate_nhl_game
from betting_analyst.stage6_calibrate import (
    GradedPrediction,
    blend_with_market,
    brier_score,
    expected_calibration_error,
    log_loss,
    optimize_blend_weight,
)

DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[2] / "data" / "models"


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    c = np.clip(p, eps, 1.0 - eps)
    return np.log(c / (1.0 - c))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def engineer_matchup_features(df: pd.DataFrame, sport: str) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly pre-game engineered differential & matchup feature matrix for a sport."""
    s = sport.strip().upper()
    work = df.copy()

    if s == "NFL":
        base_cols = [
            "elo_diff_home",
            "elo_prob_home",
            "ridge_margin_home",
            "ridge_total_exp",
            "ridge_net_diff",
            "epa_ridge_home",
            "epa_ridge_away",
            "epa_ridge_net_diff",
            "home_qb_value_pre",
            "away_qb_value_pre",
            "qb_value_diff_home",
            "home_qb_injury_delta",
            "away_qb_injury_delta",
            "qb_elo_adj_home",
            "home_pts_diff_ewma",
            "away_pts_diff_ewma",
            "home_pts_for_ewma",
            "away_pts_for_ewma",
            "home_pts_against_ewma",
            "away_pts_against_ewma",
            "rest_diff_home",
            "is_dome",
            "neutral_site",
            "is_divisional",
            "wind_mph",
            "temp_f",
        ]
        optional_epa = [
            "home_off_epa_play_ewma",
            "away_off_epa_play_ewma",
            "home_def_epa_allowed_ewma",
            "away_def_epa_allowed_ewma",
            "home_pass_epa_play_ewma",
            "away_pass_epa_play_ewma",
            "home_rush_epa_play_ewma",
            "away_rush_epa_play_ewma",
            "home_def_pass_epa_allowed_ewma",
            "away_def_pass_epa_allowed_ewma",
            "home_def_rush_epa_allowed_ewma",
            "away_def_rush_epa_allowed_ewma",
            "home_def_sack_rate_for_ewma",
            "away_def_sack_rate_for_ewma",
            "home_sack_rate_allowed_ewma",
            "away_sack_rate_allowed_ewma",
            "home_turnover_margin_ewma",
            "away_turnover_margin_ewma",
            "home_yards_per_play_ewma",
            "away_yards_per_play_ewma",
            "home_success_proxy_ewma",
            "away_success_proxy_ewma",
            "home_plays_pg_ewma",
            "away_plays_pg_ewma",
            "home_off_epa_play_short",
            "away_off_epa_play_short",
            "home_pass_epa_play_short",
            "away_pass_epa_play_short",
        ]
        cols = [c for c in base_cols + optional_epa if c in work.columns]
        if {"home_off_epa_play_ewma", "home_def_epa_allowed_ewma", "away_off_epa_play_ewma", "away_def_epa_allowed_ewma"}.issubset(work.columns):
            work["epa_net_edge_home"] = (
                work["home_off_epa_play_ewma"] - work["home_def_epa_allowed_ewma"]
            ) - (work["away_off_epa_play_ewma"] - work["away_def_epa_allowed_ewma"])
            cols.append("epa_net_edge_home")
        if {"home_pass_epa_play_ewma", "home_def_pass_epa_allowed_ewma", "away_pass_epa_play_ewma", "away_def_pass_epa_allowed_ewma"}.issubset(work.columns):
            work["pass_epa_net_edge_home"] = (
                work["home_pass_epa_play_ewma"] - work["home_def_pass_epa_allowed_ewma"]
            ) - (work["away_pass_epa_play_ewma"] - work["away_def_pass_epa_allowed_ewma"])
            cols.append("pass_epa_net_edge_home")
        if {"home_def_sack_rate_for_ewma", "away_sack_rate_allowed_ewma", "away_def_sack_rate_for_ewma", "home_sack_rate_allowed_ewma"}.issubset(work.columns):
            work["trench_sack_edge_home"] = (
                work["home_def_sack_rate_for_ewma"] - work["away_sack_rate_allowed_ewma"]
            ) - (work["away_def_sack_rate_for_ewma"] - work["home_sack_rate_allowed_ewma"])
            cols.append("trench_sack_edge_home")
        if {"home_turnover_margin_ewma", "away_turnover_margin_ewma"}.issubset(work.columns):
            work["turnover_diff_home"] = work["home_turnover_margin_ewma"] - work["away_turnover_margin_ewma"]
            cols.append("turnover_diff_home")
        if {"home_qb_injury_delta", "away_qb_injury_delta"}.issubset(work.columns):
            work["qb_delta_edge_home"] = work["home_qb_injury_delta"] - work["away_qb_injury_delta"]
            cols.append("qb_delta_edge_home")
        work["pts_diff_edge_home"] = work["home_pts_diff_ewma"] - work["away_pts_diff_ewma"]
        cols.append("pts_diff_edge_home")

    elif s == "NBA":
        base_cols = [
            "elo_diff_home",
            "elo_prob_home",
            "ridge_margin_home",
            "ridge_total_exp",
            "ridge_net_diff",
            "ortg_ridge_home",
            "ortg_ridge_away",
            "ortg_ridge_net_diff",
            "home_ortg_ewma",
            "away_ortg_ewma",
            "home_drtg_ewma",
            "away_drtg_ewma",
            "home_net_rtg_ewma",
            "away_net_rtg_ewma",
            "home_net_rtg_short",
            "away_net_rtg_short",
            "home_pace_ewma",
            "away_pace_ewma",
            "home_pace_short",
            "away_pace_short",
            "home_efg_pct_ewma",
            "away_efg_pct_ewma",
            "home_opp_efg_pct_ewma",
            "away_opp_efg_pct_ewma",
            "home_tov_pct_ewma",
            "away_tov_pct_ewma",
            "home_orb_pct_ewma",
            "away_orb_pct_ewma",
            "home_ftr_ewma",
            "away_ftr_ewma",
            "home_fg3a_rate_ewma",
            "away_fg3a_rate_ewma",
            "home_opp_3p_pct_ewma",
            "away_opp_3p_pct_ewma",
            "rest_diff_home",
            "home_is_b2b",
            "away_is_b2b",
            "home_is_3_in_4",
            "away_is_3_in_4",
            "home_is_4_in_6",
            "away_is_4_in_6",
            "altitude_home",
        ]
        cols = [c for c in base_cols if c in work.columns]
        work["net_rtg_diff_home"] = work["home_net_rtg_ewma"] - work["away_net_rtg_ewma"]
        work["efg_matchup_edge"] = (work["home_efg_pct_ewma"] - work["home_opp_efg_pct_ewma"]) - (
            work["away_efg_pct_ewma"] - work["away_opp_efg_pct_ewma"]
        )
        work["expected_pace"] = 0.5 * (work["home_pace_ewma"] + work["away_pace_ewma"])
        work["three_pt_luck_diff"] = work["home_opp_3p_pct_ewma"] - work["away_opp_3p_pct_ewma"]
        work["fatigue_edge_home"] = (work["away_is_b2b"] - work["home_is_b2b"]) + 0.5 * (
            work["away_is_3_in_4"] - work["home_is_3_in_4"]
        )
        cols.extend(["net_rtg_diff_home", "efg_matchup_edge", "expected_pace", "three_pt_luck_diff", "fatigue_edge_home"])
        if {"home_net_rtg_short", "away_net_rtg_short"}.issubset(work.columns):
            work["short_form_diff_home"] = work["home_net_rtg_short"] - work["away_net_rtg_short"]
            cols.append("short_form_diff_home")

    elif s == "NHL":
        base_cols = [
            "elo_diff_home",
            "elo_prob_home",
            "ridge_margin_home",
            "ridge_total_exp",
            "ridge_net_diff",
            "shots_ridge_home",
            "shots_ridge_away",
            "shots_ridge_net_diff",
            "home_goals_for_ewma",
            "away_goals_for_ewma",
            "home_goals_against_ewma",
            "away_goals_against_ewma",
            "home_goal_diff_ewma",
            "away_goal_diff_ewma",
            "home_shots_for_ewma",
            "away_shots_for_ewma",
            "home_shots_against_ewma",
            "away_shots_against_ewma",
            "home_shot_share_ewma",
            "away_shot_share_ewma",
            "home_shot_share_short",
            "away_shot_share_short",
            "home_sh_pct_ewma",
            "away_sh_pct_ewma",
            "home_sv_pct_ewma",
            "away_sv_pct_ewma",
            "home_sv_pct_short",
            "away_sv_pct_short",
            "home_pdo_ewma",
            "away_pdo_ewma",
            "home_pp_pct_ewma",
            "away_pp_pct_ewma",
            "home_pk_pct_ewma",
            "away_pk_pct_ewma",
            "home_faceoff_pct_ewma",
            "away_faceoff_pct_ewma",
            "rest_diff_home",
            "home_is_b2b",
            "away_is_b2b",
            "home_is_3_in_4",
            "away_is_3_in_4",
            "home_is_4_in_6",
            "away_is_4_in_6",
        ]
        cols = [c for c in base_cols if c in work.columns]
        work["shot_share_diff_home"] = work["home_shot_share_ewma"] - work["away_shot_share_ewma"]
        work["goal_diff_edge_home"] = work["home_goal_diff_ewma"] - work["away_goal_diff_ewma"]
        work["pdo_luck_diff_home"] = work["home_pdo_ewma"] - work["away_pdo_ewma"]
        work["special_teams_edge_home"] = (work["home_pp_pct_ewma"] + work["home_pk_pct_ewma"]) - (
            work["away_pp_pct_ewma"] + work["away_pk_pct_ewma"]
        )
        work["fatigue_edge_home"] = (work["away_is_b2b"] - work["home_is_b2b"]) + 0.5 * (
            work["away_is_3_in_4"] - work["home_is_3_in_4"]
        )
        cols.extend(
            [
                "shot_share_diff_home",
                "goal_diff_edge_home",
                "pdo_luck_diff_home",
                "special_teams_edge_home",
                "fatigue_edge_home",
            ]
        )
    else:
        raise ValueError(f"Unsupported sport '{sport}'.")

    unique_cols = list(dict.fromkeys(cols))
    return work, unique_cols


class TemperatureCalibrator:
    """Low-variance temperature scaling on log-odds with shrinkage toward 1.0.

    Defaults to pure 1-parameter temperature scaling (`fit_bias=False`) so chronological
    calibration folds (e.g. Jan/Feb vs Nov/Dec NCAAB) calibrate probability sharpness
    without injecting seasonal home-win-rate intercept drift.
    """

    def __init__(self, reg_strength: float = 0.015, fit_bias: bool = False) -> None:
        self.temperature: float = 1.0
        self.bias: float = 0.0
        self.reg_strength = reg_strength
        self.fit_bias = fit_bias
        self.is_fitted: bool = False

    def fit(self, probs: Sequence[float], outcomes: Sequence[int]) -> "TemperatureCalibrator":
        p = np.asarray(probs, dtype=np.float64)
        y = np.asarray(outcomes, dtype=np.float64)
        if len(p) < 40 or len(np.unique(y)) < 2:
            self.temperature, self.bias, self.is_fitted = 1.0, 0.0, False
            return self
        logits = _logit(p)

        if not self.fit_bias:
            def loss_1p(params: np.ndarray) -> float:
                scale = float(params[0])
                q = np.clip(_sigmoid(scale * logits), 1e-6, 1.0 - 1e-6)
                nll = -float(np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))
                return nll + self.reg_strength * ((scale - 1.0) ** 2)

            res = minimize(loss_1p, x0=np.array([1.0]), bounds=[(0.65, 1.35)], method="L-BFGS-B")
            self.temperature = float(res.x[0])
            self.bias = 0.0
            self.is_fitted = True
            return self

        def loss_fn(params: np.ndarray) -> float:
            scale, b = float(params[0]), float(params[1])
            q = np.clip(_sigmoid(scale * logits + b), 1e-6, 1.0 - 1e-6)
            nll = -float(np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))
            penalty = self.reg_strength * ((scale - 1.0) ** 2 + 2.0 * (b ** 2))
            return nll + penalty

        res = minimize(loss_fn, x0=np.array([1.0, 0.0]), bounds=[(0.65, 1.35), (-0.25, 0.25)], method="L-BFGS-B")
        self.temperature = float(res.x[0])
        self.bias = float(res.x[1])
        self.is_fitted = True
        return self

    def transform(self, probs: Sequence[float]) -> np.ndarray:
        p = np.asarray(probs, dtype=np.float64)
        if not self.is_fitted:
            return np.clip(p, 1e-4, 1.0 - 1e-4)
        return np.clip(_sigmoid(self.temperature * _logit(p) + self.bias), 1e-4, 1.0 - 1e-4)


class MultiSportEnsemble:
    """Stacked 3-pillar quantitative betting model with TimeSeriesSplit CV & log-odds stacking."""

    def __init__(self, sport: str, random_state: int = 42) -> None:
        self.sport = sport.strip().upper()
        self.random_state = random_state
        self.feature_cols: list[str] = []

        xgb_depth = 2 if self.sport == "NFL" else 3
        xgb_min_child = 14 if self.sport == "NFL" else 16
        xgb_lambda = 14.0 if self.sport == "NFL" else 12.0

        self.win_linear = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegressionCV(
                        Cs=[0.005, 0.015, 0.04, 0.1, 0.25, 0.6],
                        cv=TimeSeriesSplit(n_splits=4),
                        scoring="neg_log_loss",
                        l1_ratios=(0.0,),
                        use_legacy_attributes=False,
                        max_iter=1000,
                    ),
                ),
            ]
        )
        self.win_xgb = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=180,
                        max_depth=xgb_depth,
                        learning_rate=0.02,
                        subsample=0.78,
                        colsample_bytree=0.70,
                        reg_lambda=xgb_lambda,
                        reg_alpha=1.5,
                        min_child_weight=xgb_min_child,
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        self.margin_ridge = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("reg", RidgeCV(alphas=[20.0, 60.0, 150.0, 350.0, 750.0])),
            ]
        )
        self.margin_xgb = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "reg",
                    XGBRegressor(
                        n_estimators=150,
                        max_depth=xgb_depth,
                        learning_rate=0.025,
                        subsample=0.78,
                        colsample_bytree=0.70,
                        reg_lambda=xgb_lambda,
                        min_child_weight=xgb_min_child,
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        self.total_ridge = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("reg", RidgeCV(alphas=[20.0, 60.0, 150.0, 350.0, 750.0])),
            ]
        )
        self.total_xgb = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "reg",
                    XGBRegressor(
                        n_estimators=150,
                        max_depth=xgb_depth,
                        learning_rate=0.025,
                        subsample=0.78,
                        colsample_bytree=0.70,
                        reg_lambda=xgb_lambda,
                        min_child_weight=xgb_min_child,
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        self.prob_weights: tuple[float, float, float] = (0.35, 0.40, 0.25)
        self.calibrator = TemperatureCalibrator(reg_strength=0.015)
        self.margin_std: float = 13.5 if self.sport == "NFL" else (12.0 if self.sport == "NBA" else 2.2)

    def fit(self, df_train: pd.DataFrame) -> "MultiSportEnsemble":
        work, cols = engineer_matchup_features(df_train, self.sport)
        self.feature_cols = cols
        x = work[cols].to_numpy(dtype=np.float64)
        y_win = work["home_win"].to_numpy(dtype=np.int64)
        y_margin = work["margin_home"].to_numpy(dtype=np.float64)
        y_total = work["total_points"].to_numpy(dtype=np.float64)

        # Learn convex log-odds stack weights + shrunk temperature calibration using chronological OOF folds
        if len(work) >= 140:
            tscv = TimeSeriesSplit(n_splits=3)
            oof_s: list[np.ndarray] = []
            oof_l: list[np.ndarray] = []
            oof_x: list[np.ndarray] = []
            oof_y: list[np.ndarray] = []
            for tr_idx, va_idx in tscv.split(x):
                if len(tr_idx) < 50 or len(np.unique(y_win[tr_idx])) < 2:
                    continue
                self.win_linear.fit(x[tr_idx], y_win[tr_idx])
                self.win_xgb.fit(x[tr_idx], y_win[tr_idx])
                oof_s.append(np.clip(work["elo_prob_home"].to_numpy(dtype=np.float64)[va_idx], 0.02, 0.98))
                oof_l.append(np.clip(self.win_linear.predict_proba(x[va_idx])[:, 1], 0.02, 0.98))
                oof_x.append(np.clip(self.win_xgb.predict_proba(x[va_idx])[:, 1], 0.02, 0.98))
                oof_y.append(y_win[va_idx])

            if oof_y:
                ps = np.concatenate(oof_s)
                pl = np.concatenate(oof_l)
                px = np.concatenate(oof_x)
                yv = np.concatenate(oof_y).astype(np.float64)
                ls, ll, lx = _logit(ps), _logit(pl), _logit(px)

                def stack_loss(w: np.ndarray) -> float:
                    w_norm = w / np.sum(w)
                    comb = _sigmoid(w_norm[0] * ls + w_norm[1] * ll + w_norm[2] * lx)
                    comb = np.clip(comb, 1e-6, 1.0 - 1e-6)
                    nll = -float(np.mean(yv * np.log(comb) + (1.0 - yv) * np.log(1.0 - comb)))
                    # Mild L2 shrinkage toward balanced ensemble prevents winner-take-all variance
                    reg = 0.008 * float(np.sum((w_norm - np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])) ** 2))
                    return nll + reg

                res = minimize(
                    stack_loss,
                    x0=np.array([0.34, 0.38, 0.28]),
                    bounds=[(0.05, 0.80), (0.05, 0.80), (0.05, 0.80)],
                    method="L-BFGS-B",
                )
                w_opt = res.x / np.sum(res.x)
                self.prob_weights = (round(float(w_opt[0]), 4), round(float(w_opt[1]), 4), round(float(w_opt[2]), 4))
                oof_comb = _sigmoid(w_opt[0] * ls + w_opt[1] * ll + w_opt[2] * lx)
                self.calibrator.fit(oof_comb, yv.astype(int))

        # Refit all learners on 100% of df_train
        self.win_linear.fit(x, y_win)
        self.win_xgb.fit(x, y_win)
        self.margin_ridge.fit(x, y_margin)
        self.margin_xgb.fit(x, y_margin)
        self.total_ridge.fit(x, y_total)
        self.total_xgb.fit(x, y_total)

        pred_m = 0.65 * self.margin_ridge.predict(x) + 0.35 * self.margin_xgb.predict(x)
        resid_std = float(np.std(y_margin - pred_m))
        if math.isfinite(resid_std) and resid_std > 0.5:
            self.margin_std = resid_std
        return self

    def predict_frame(self, df_eval: pd.DataFrame) -> pd.DataFrame:
        """Produce component + log-odds stacked + calibrated ensemble predictions."""
        work, _ = engineer_matchup_features(df_eval, self.sport)
        x = work[self.feature_cols].to_numpy(dtype=np.float64)

        p_struct = np.clip(work["elo_prob_home"].to_numpy(dtype=np.float64), 0.02, 0.98)
        p_lin = np.clip(self.win_linear.predict_proba(x)[:, 1], 0.02, 0.98)
        p_xgb = np.clip(self.win_xgb.predict_proba(x)[:, 1], 0.02, 0.98)

        w_s, w_l, w_x = self.prob_weights
        raw_logit = w_s * _logit(p_struct) + w_l * _logit(p_lin) + w_x * _logit(p_xgb)
        raw_prob = np.clip(_sigmoid(raw_logit), 0.01, 0.99)
        cal_prob = self.calibrator.transform(raw_prob)

        m_ridge = self.margin_ridge.predict(x)
        m_xgb = self.margin_xgb.predict(x)
        m_struct = work["ridge_margin_home"].to_numpy(dtype=np.float64)
        pred_margin = 0.20 * m_struct + 0.55 * m_ridge + 0.25 * m_xgb

        t_ridge = self.total_ridge.predict(x)
        t_xgb = self.total_xgb.predict(x)
        t_struct = work["ridge_total_exp"].to_numpy(dtype=np.float64)
        pred_total = 0.20 * t_struct + 0.55 * t_ridge + 0.25 * t_xgb

        exp_home = 0.5 * (pred_total + pred_margin)
        exp_away = 0.5 * (pred_total - pred_margin)

        return pd.DataFrame(
            {
                "prob_structural": np.round(p_struct, 6),
                "prob_linear": np.round(p_lin, 6),
                "prob_xgb": np.round(p_xgb, 6),
                "prob_ensemble_raw": np.round(raw_prob, 6),
                "prob_ensemble": np.round(cal_prob, 6),
                "pred_margin_home": np.round(pred_margin, 3),
                "pred_total": np.round(pred_total, 3),
                "exp_home_score": np.round(exp_home, 3),
                "exp_away_score": np.round(exp_away, 3),
            },
            index=df_eval.index,
        )


def _eval_prob_metrics(probs: np.ndarray, outcomes: np.ndarray, sport: str) -> dict[str, float]:
    preds = [
        GradedPrediction(f"g{i}", sport, float(np.clip(p, 1e-4, 1.0 - 1e-4)), int(y), 1.0)
        for i, (p, y) in enumerate(zip(probs, outcomes))
    ]
    acc = float(np.mean((probs >= 0.5) == (outcomes == 1)))
    return {
        "log_loss": round(log_loss(preds), 5),
        "brier": round(brier_score(preds), 5),
        "ece": round(expected_calibration_error(preds, n_bins=8), 5),
        "accuracy_pct": round(acc * 100.0, 2),
    }


def _simulate_market_betting_roi(
    oos: pd.DataFrame,
    edge_thresholds: Sequence[float] = (0.02, 0.035, 0.05),
    max_disagreement: float = 0.11,
    kelly_mult: float = 0.25,
    max_bet_pct: float = 0.025,
) -> dict[str, Any]:
    """Evaluate ML, Spread (ATS), and Total (O/U) betting ROI against real closing lines.

    Applies a realistic `max_disagreement` guardrail (ignoring extreme >11% gaps against close,
    which typically indicate late unmodeled injury scratches).
    """
    out: dict[str, Any] = {"moneyline": {}, "spreads_ats": {}, "totals_ou": {}}

    # 1. Moneyline backtest (guarded against injury anomalies)
    for thresh in edge_thresholds:
        n_bets = wins = 0
        flat_pnl = 0.0
        bankroll = peak = 1000.0
        max_dd = 0.0
        for _, r in oos.iterrows():
            h_o, a_o = r.get("home_moneyline"), r.get("away_moneyline")
            if pd.isna(h_o) or pd.isna(a_o) or abs(h_o) < 100 or abs(a_o) < 100:
                continue
            h_int, a_int = int(h_o), int(a_o)
            fair_pair, _ = remove_vig_multiway([h_int, a_int], method="power")
            p_h = float(r["prob_final_hybrid"])
            edge_h = p_h - fair_pair[0]
            edge_a = (1.0 - p_h) - fair_pair[1]
            if abs(edge_h) > max_disagreement:
                continue

            bet = None
            if expected_value(p_h, h_int, 1.0) > 0 and edge_h >= thresh:
                bet = (p_h, h_int, int(r["home_win"]) == 1)
            elif expected_value(1.0 - p_h, a_int, 1.0) > 0 and edge_a >= thresh:
                bet = (1.0 - p_h, a_int, int(r["home_win"]) == 0)
            if bet is None:
                continue
            p_bet, o_bet, won = bet
            dec = american_to_decimal(o_bet)
            n_bets += 1
            wins += int(won)
            flat_pnl += (dec - 1.0) if won else -1.0
            k = min(max_bet_pct, kelly_fraction(p_bet, o_bet, fraction=kelly_mult))
            stake = bankroll * k
            bankroll += stake * (dec - 1.0) if won else -stake
            peak = max(peak, bankroll)
            max_dd = max(max_dd, (peak - bankroll) / peak if peak > 0 else 0.0)

        out["moneyline"][f"edge>={thresh*100:.1f}%"] = {
            "bets": float(n_bets),
            "win_rate_pct": round((wins / n_bets) * 100.0, 2) if n_bets else 0.0,
            "flat_roi_pct": round((flat_pnl / n_bets) * 100.0, 2) if n_bets else 0.0,
            "kelly_end_bankroll": round(bankroll, 2),
            "kelly_max_dd_pct": round(max_dd * 100.0, 2),
        }

    # 2. Spread (ATS) & 3. Totals (O/U) backtest via MC cover/over probabilities
    for market_key, prob_col, line_col, actual_col, o_a_col, o_b_col, is_spread in (
        ("spreads_ats", "sim_home_cover_prob", "market_spread_home", "margin_home", "home_spread_odds", "away_spread_odds", True),
        ("totals_ou", "sim_over_prob", "market_total", "total_points", "over_odds", "under_odds", False),
    ):
        if prob_col not in oos.columns or line_col not in oos.columns:
            continue
        for thresh in edge_thresholds:
            n_bets = wins = pushes = 0
            flat_pnl = 0.0
            for _, r in oos.iterrows():
                p_a = r.get(prob_col)
                line = r.get(line_col)
                if pd.isna(p_a) or pd.isna(line):
                    continue
                oa = int(r.get(o_a_col, -110)) if pd.notna(r.get(o_a_col)) else -110
                ob = int(r.get(o_b_col, -110)) if pd.notna(r.get(o_b_col)) else -110
                if abs(oa) < 100 or abs(ob) < 100:
                    oa, ob = -110, -110
                fair_pair, _ = remove_vig_multiway([oa, ob], method="power")
                pa_f = float(np.clip(p_a, 0.02, 0.98))
                edge_a = pa_f - fair_pair[0]
                edge_b = (1.0 - pa_f) - fair_pair[1]
                if abs(edge_a) > max_disagreement:
                    continue

                actual = float(r[actual_col])
                diff = (actual + float(line)) if is_spread else (actual - float(line))

                side = None
                if expected_value(pa_f, oa, 1.0) > 0 and edge_a >= thresh:
                    side = ("A", oa)
                elif expected_value(1.0 - pa_f, ob, 1.0) > 0 and edge_b >= thresh:
                    side = ("B", ob)
                if side is None:
                    continue

                if abs(diff) <= 1e-9:
                    pushes += 1
                    continue
                n_bets += 1
                won = (diff > 0) if side[0] == "A" else (diff < 0)
                wins += int(won)
                dec = american_to_decimal(side[1])
                flat_pnl += (dec - 1.0) if won else -1.0

            out[market_key][f"edge>={thresh*100:.1f}%"] = {
                "bets": float(n_bets),
                "pushes": float(pushes),
                "win_rate_pct": round((wins / n_bets) * 100.0, 2) if n_bets else 0.0,
                "flat_roi_pct": round((flat_pnl / n_bets) * 100.0, 2) if n_bets else 0.0,
            }
    return out


def run_walk_forward_backtest(
    df: pd.DataFrame,
    sport: str,
    warmup_frac: float = 0.40,
    n_refits: int = 8,
    run_mc_sim_eval: bool = True,
    mc_sims_per_game: int = 4_000,
) -> dict[str, Any]:
    """Run strict chronological expanding-window walk-forward validation against public baselines."""
    s = sport.strip().upper()
    work = df.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()
    if "home_prior_games" in work.columns and "away_prior_games" in work.columns:
        min_gp = 2 if s == "NFL" else 5
        eval_eligible = (work["home_prior_games"] >= min_gp) & (work["away_prior_games"] >= min_gp)
    else:
        eval_eligible = pd.Series(True, index=work.index)

    n = len(work)
    start_idx = max(120, int(n * warmup_frac))
    if start_idx >= n - 30:
        raise ValueError(f"Not enough games ({n}) to run walk-forward backtest for {s}.")

    step = max(25, (n - start_idx) // n_refits)
    eval_chunks: list[pd.DataFrame] = []

    pub_win_cols = [c for c in ("home_prior_win_pct", "away_prior_win_pct") if c in work.columns]
    avg_candidates = (
        ("home_pts_for_avg", "home_pts_against_avg", "away_pts_for_avg", "away_pts_against_avg")
        if s != "NHL"
        else ("home_goals_for_avg", "home_goals_against_avg", "away_goals_for_avg", "away_goals_against_avg")
    )
    pub_avg_cols = [c for c in avg_candidates if c in work.columns]

    from sklearn.linear_model import LogisticRegression

    for cut in range(start_idx, n, step):
        end = min(n, cut + step)
        train_df = work.iloc[:cut]
        test_df = work.iloc[cut:end]
        if test_df.empty:
            continue

        ens = MultiSportEnsemble(s)
        ens.fit(train_df)
        preds = ens.predict_frame(test_df)

        # Public Baseline 1: Naive standings win-rate logistic
        pub1 = Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", LogisticRegression(C=1.0))])
        pub1.fit(train_df[pub_win_cols], train_df["home_win"])
        preds["prob_public_winrate"] = np.clip(pub1.predict_proba(test_df[pub_win_cols])[:, 1], 0.02, 0.98)

        # Public Baseline 2: Simple unadjusted season scoring averages
        pub2_clf = Pipeline(
            [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=1.0))]
        )
        pub2_clf.fit(train_df[pub_avg_cols], train_df["home_win"])
        preds["prob_public_simple_avg"] = np.clip(pub2_clf.predict_proba(test_df[pub_avg_cols])[:, 1], 0.02, 0.98)

        pub2_margin = Pipeline(
            [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))]
        )
        pub2_margin.fit(train_df[pub_avg_cols], train_df["margin_home"])
        preds["pred_margin_public_avg"] = pub2_margin.predict(test_df[pub_avg_cols])

        pub2_total = Pipeline(
            [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))]
        )
        pub2_total.fit(train_df[pub_avg_cols], train_df["total_points"])
        preds["pred_total_public_avg"] = pub2_total.predict(test_df[pub_avg_cols])

        if run_mc_sim_eval:
            mc_probs: list[float] = []
            sim_cover_probs: list[float] = []
            sim_over_probs: list[float] = []
            for idx_row, prow in preds.iterrows():
                eh = max(1.0, float(prow["exp_home_score"]))
                ea = max(1.0, float(prow["exp_away_score"]))
                sp_l = test_df.loc[idx_row, "market_spread_home"] if "market_spread_home" in test_df.columns else np.nan
                tot_l = test_df.loc[idx_row, "market_total"] if "market_total" in test_df.columns else np.nan
                sp_arg = [float(sp_l)] if pd.notna(sp_l) else ()
                tot_arg = [float(tot_l)] if pd.notna(tot_l) else ()

                if s == "NFL":
                    sim = simulate_nfl_game(
                        eh, ea, spread_lines_home=sp_arg, total_lines=tot_arg, n_sims=mc_sims_per_game, seed=int(idx_row) + 7
                    )
                elif s == "NBA":
                    pace = (
                        float(test_df.loc[idx_row, "home_pace_ewma"] + test_df.loc[idx_row, "away_pace_ewma"]) * 0.5
                        if "home_pace_ewma" in test_df.columns
                        else 99.0
                    )
                    sim = simulate_nba_game(
                        eh, ea, projected_pace=pace, spread_lines_home=sp_arg, total_lines=tot_arg, n_sims=mc_sims_per_game, seed=int(idx_row) + 7
                    )
                else:
                    sim = simulate_nhl_game(
                        max(1.3, eh - 0.13),
                        max(1.3, ea - 0.13),
                        total_lines=tot_arg,
                        puck_lines_home=sp_arg,
                        n_sims=mc_sims_per_game,
                        seed=int(idx_row) + 7,
                    )
                mc_probs.append(float(sim["home_win_prob"]))
                if sp_arg:
                    sim_cover_probs.append(float(sim["spreads"][f"{float(sp_l):+.1f}"]["home_cover_no_push"]))
                else:
                    sim_cover_probs.append(np.nan)
                if tot_arg:
                    sim_over_probs.append(float(sim["totals"][f"{float(tot_l):.1f}"]["over_no_push"]))
                else:
                    sim_over_probs.append(np.nan)

            preds["prob_mc_sim"] = mc_probs
            preds["sim_home_cover_prob"] = sim_cover_probs
            preds["sim_over_prob"] = sim_over_probs
            # Log-odds blend of calibrated ML ensemble (65%) + sport-specific Monte Carlo (35%)
            hyb_logit = 0.65 * _logit(preds["prob_ensemble"].to_numpy()) + 0.35 * _logit(preds["prob_mc_sim"].to_numpy())
            preds["prob_final_hybrid"] = np.round(_sigmoid(hyb_logit), 6)
        else:
            preds["prob_final_hybrid"] = preds["prob_ensemble"]

        merged_chunk = pd.concat([test_df, preds], axis=1)
        eval_chunks.append(merged_chunk)

    oos = pd.concat(eval_chunks, axis=0)
    oos = oos[eval_eligible.loc[oos.index]].copy()
    y = oos["home_win"].to_numpy(dtype=np.int64)

    metrics: dict[str, Any] = {
        "sport": s,
        "total_games_dataset": int(n),
        "oos_eval_games": int(len(oos)),
        "oos_date_range": f"{oos['game_date'].min()} -> {oos['game_date'].max()}",
        "models": {
            "public_win_rate_baseline": _eval_prob_metrics(oos["prob_public_winrate"].to_numpy(), y, s),
            "public_simple_avg_baseline": _eval_prob_metrics(oos["prob_public_simple_avg"].to_numpy(), y, s),
            "structural_elo_ridge": _eval_prob_metrics(oos["prob_structural"].to_numpy(), y, s),
            "linear_model": _eval_prob_metrics(oos["prob_linear"].to_numpy(), y, s),
            "xgboost_model": _eval_prob_metrics(oos["prob_xgb"].to_numpy(), y, s),
            "stacked_calibrated_ensemble": _eval_prob_metrics(oos["prob_ensemble"].to_numpy(), y, s),
            "final_ml_plus_mc_hybrid": _eval_prob_metrics(oos["prob_final_hybrid"].to_numpy(), y, s),
        },
        "scoring_accuracy": {
            "public_avg_margin_mae": round(float(np.mean(np.abs(oos["margin_home"] - oos["pred_margin_public_avg"]))), 3),
            "ensemble_margin_mae": round(float(np.mean(np.abs(oos["margin_home"] - oos["pred_margin_home"]))), 3),
            "public_avg_total_mae": round(float(np.mean(np.abs(oos["total_points"] - oos["pred_total_public_avg"]))), 3),
            "ensemble_total_mae": round(float(np.mean(np.abs(oos["total_points"] - oos["pred_total"]))), 3),
        },
    }

    pub_ll = metrics["models"]["public_simple_avg_baseline"]["log_loss"]
    hyb_ll = metrics["models"]["final_ml_plus_mc_hybrid"]["log_loss"]
    pub_brier = metrics["models"]["public_simple_avg_baseline"]["brier"]
    hyb_brier = metrics["models"]["final_ml_plus_mc_hybrid"]["brier"]
    metrics["edge_vs_public"] = {
        "log_loss_improvement": round(pub_ll - hyb_ll, 5),
        "brier_improvement": round(pub_brier - hyb_brier, 5),
        "margin_mae_improvement": round(
            metrics["scoring_accuracy"]["public_avg_margin_mae"]
            - metrics["scoring_accuracy"]["ensemble_margin_mae"],
            3,
        ),
        "beats_public_baselines": bool(hyb_ll < pub_ll and hyb_brier < pub_brier),
    }

    if "market_fair_prob_home" in oos.columns and oos["market_fair_prob_home"].notna().sum() >= 50:
        m_sub = oos[oos["market_fair_prob_home"].notna()].copy()
        ym = m_sub["home_win"].to_numpy(dtype=np.int64)
        p_mkt = m_sub["market_fair_prob_home"].to_numpy(dtype=np.float64)
        p_hyb = m_sub["prob_final_hybrid"].to_numpy(dtype=np.float64)
        metrics["models"]["vegas_closing_line"] = _eval_prob_metrics(p_mkt, ym, s)

        half = len(m_sub) // 2
        if half >= 30:
            opt_w, _ = optimize_blend_weight(p_hyb[:half], p_mkt[:half], ym[:half])
            blended_second = np.array(
                [blend_with_market(pm, pk, model_weight=opt_w) for pm, pk in zip(p_hyb[half:], p_mkt[half:])]
            )
            metrics["market_benchmark"] = {
                "n_games_with_closing_lines": int(len(m_sub)),
                "optimal_model_blend_weight": opt_w,
                "vegas_2nd_half_log_loss": _eval_prob_metrics(p_mkt[half:], ym[half:], s)["log_loss"],
                "blended_2nd_half_log_loss": _eval_prob_metrics(blended_second, ym[half:], s)["log_loss"],
                "betting_backtest_vs_close": _simulate_market_betting_roi(m_sub),
            }
            if "market_spread_home" in m_sub.columns and m_sub["market_spread_home"].notna().any():
                sp_sub = m_sub[m_sub["market_spread_home"].notna()]
                metrics["scoring_accuracy"]["vegas_spread_mae"] = round(
                    float(np.mean(np.abs(sp_sub["margin_home"] - (-sp_sub["market_spread_home"])))), 3
                )
            if "market_total" in m_sub.columns and m_sub["market_total"].notna().any():
                tot_sub = m_sub[m_sub["market_total"].notna()]
                metrics["scoring_accuracy"]["vegas_total_mae"] = round(
                    float(np.mean(np.abs(tot_sub["total_points"] - tot_sub["market_total"]))), 3
                )

    return {"metrics": metrics, "oos_predictions": oos}


def save_backtest_summary(
    reports: dict[str, dict[str, Any]],
    out_path: str | Path = DEFAULT_MODELS_DIR / "backtest_report.json",
) -> Path:
    """Persist structured JSON backtest metrics across all sports."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {sport: rep["metrics"] for sport, rep in reports.items()}
    path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    return path
