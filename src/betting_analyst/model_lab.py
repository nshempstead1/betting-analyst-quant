"""Editable Versioned Model Lab: Config-Driven Training, Explainability & A/B Walk-Forward Backtesting.

Allows editing JSON configs in `configs/models/` (features, Elo/Ridge knobs, XGB hyperparameters,
simulation settings, market blend weight) and scientifically A/B testing v1 vs v2 out-of-sample
on identical chronological game splits before promoting changes.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm as scipy_norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, Ridge, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from betting_analyst.models import TemperatureCalibrator, _eval_prob_metrics, _logit, _sigmoid
from betting_analyst.stage3_ingest import DEFAULT_CACHE_DIR
from betting_analyst.stage5_sim import simulate_nba_game, simulate_ncaab_game, simulate_nfl_game, simulate_nhl_game

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIGS_DIR = PROJECT_ROOT / "configs" / "models"


def load_model_config(path: str | Path) -> dict[str, Any]:
    """Load an editable JSON model configuration."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model config not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def derive_sport_features(df: pd.DataFrame, sport: str) -> pd.DataFrame:
    """Attach standard derived matchup differential columns cleanly without mutating caller df."""
    s = sport.strip().upper()
    work = df.copy()
    if s in {"NBA", "NCAAB"}:
        if {"home_net_rtg_ewma", "away_net_rtg_ewma"}.issubset(work.columns):
            work["net_rtg_diff_home"] = work["home_net_rtg_ewma"] - work["away_net_rtg_ewma"]
        if {"home_efg_pct_ewma", "home_opp_efg_pct_ewma", "away_efg_pct_ewma", "away_opp_efg_pct_ewma"}.issubset(work.columns):
            work["efg_matchup_edge"] = (work["home_efg_pct_ewma"] - work["home_opp_efg_pct_ewma"]) - (
                work["away_efg_pct_ewma"] - work["away_opp_efg_pct_ewma"]
            )
        if {"home_pace_ewma", "away_pace_ewma"}.issubset(work.columns):
            work["expected_pace"] = 0.5 * (work["home_pace_ewma"] + work["away_pace_ewma"])
        if {"home_pace_short", "away_pace_short"}.issubset(work.columns):
            work["expected_pace_short"] = 0.5 * (work["home_pace_short"] + work["away_pace_short"])
        if {"home_opp_3p_pct_ewma", "away_opp_3p_pct_ewma"}.issubset(work.columns):
            work["three_pt_luck_diff"] = work["home_opp_3p_pct_ewma"] - work["away_opp_3p_pct_ewma"]
        if {"home_fg3_pct_ewma", "away_fg3_pct_ewma"}.issubset(work.columns):
            work["off_three_pt_luck_diff"] = work["home_fg3_pct_ewma"] - work["away_fg3_pct_ewma"]
        if {"home_net_rtg_short", "away_net_rtg_short"}.issubset(work.columns):
            work["short_form_diff_home"] = work["home_net_rtg_short"] - work["away_net_rtg_short"]
        if {"home_net_rtg_short", "home_net_rtg_ewma", "away_net_rtg_short", "away_net_rtg_ewma"}.issubset(work.columns):
            work["momentum_diff_home"] = (work["home_net_rtg_short"] - work["home_net_rtg_ewma"]) - (
                work["away_net_rtg_short"] - work["away_net_rtg_ewma"]
            )
        if {"home_ortg_short", "away_ortg_short"}.issubset(work.columns):
            work["ortg_short_diff_home"] = work["home_ortg_short"] - work["away_ortg_short"]
        if {"home_drtg_short", "away_drtg_short"}.issubset(work.columns):
            work["drtg_short_diff_home"] = work["away_drtg_short"] - work["home_drtg_short"]
        if {"home_efg_pct_short", "away_efg_pct_short"}.issubset(work.columns):
            work["efg_short_diff_home"] = work["home_efg_pct_short"] - work["away_efg_pct_short"]
        if {"home_opp_tov_pct_ewma", "away_opp_tov_pct_ewma"}.issubset(work.columns):
            work["opp_tov_edge_home"] = work["home_opp_tov_pct_ewma"] - work["away_opp_tov_pct_ewma"]
        if {"ridge_margin_home", "elo_margin_home"}.issubset(work.columns):
            work["ridge_vs_elo_gap"] = work["ridge_margin_home"] - work["elo_margin_home"]
        if {"away_is_b2b", "home_is_b2b"}.issubset(work.columns):
            b2b_diff = work["away_is_b2b"] - work["home_is_b2b"]
            if {"away_is_3_in_4", "home_is_3_in_4"}.issubset(work.columns):
                work["fatigue_edge_home"] = b2b_diff + 0.5 * (work["away_is_3_in_4"] - work["home_is_3_in_4"])
            else:
                work["fatigue_edge_home"] = b2b_diff
        if {"home_ortg_ewma", "away_drtg_ewma", "away_ortg_ewma", "home_drtg_ewma"}.issubset(work.columns):
            work["ortg_vs_drtg_edge_home"] = (work["home_ortg_ewma"] - work["away_drtg_ewma"]) - (
                work["away_ortg_ewma"] - work["home_drtg_ewma"]
            )
        if {"ortg_ridge_net_diff", "expected_pace"}.issubset(work.columns):
            work["adj_net_pace_margin_home"] = work["ortg_ridge_net_diff"] * (work["expected_pace"] / 100.0)
        if {"cur_ortg_ridge_net_diff", "expected_pace"}.issubset(work.columns):
            work["cur_adj_net_pace_margin_home"] = work["cur_ortg_ridge_net_diff"] * (work["expected_pace"] / 100.0)
        if {"efg_ridge_net_diff", "tov_ridge_net_diff", "orb_ridge_net_diff", "ftr_ridge_net_diff"}.issubset(work.columns):
            work["four_factors_ridge_composite"] = (
                0.40 * work["efg_ridge_net_diff"]
                + 0.25 * work["tov_ridge_net_diff"]
                + 0.20 * work["orb_ridge_net_diff"]
                + 0.15 * work["ftr_ridge_net_diff"]
            )
        if {"away_tov_pct_ewma", "home_tov_pct_ewma"}.issubset(work.columns):
            work["tov_matchup_edge_home"] = work["away_tov_pct_ewma"] - work["home_tov_pct_ewma"]
        if {"home_orb_pct_ewma", "away_orb_pct_ewma", "home_ftr_ewma", "away_ftr_ewma"}.issubset(work.columns):
            work["orb_ftr_edge_home"] = 0.4 * (work["home_orb_pct_ewma"] - work["away_orb_pct_ewma"]) + 20.0 * (
                work["home_ftr_ewma"] - work["away_ftr_ewma"]
            )
    elif s == "NFL":
        if {"home_off_epa_play_ewma", "home_def_epa_allowed_ewma", "away_off_epa_play_ewma", "away_def_epa_allowed_ewma"}.issubset(work.columns):
            work["epa_net_edge_home"] = (work["home_off_epa_play_ewma"] - work["home_def_epa_allowed_ewma"]) - (
                work["away_off_epa_play_ewma"] - work["away_def_epa_allowed_ewma"]
            )
        if {"home_pass_epa_play_ewma", "home_def_pass_epa_allowed_ewma", "away_pass_epa_play_ewma", "away_def_pass_epa_allowed_ewma"}.issubset(work.columns):
            work["pass_epa_net_edge_home"] = (work["home_pass_epa_play_ewma"] - work["home_def_pass_epa_allowed_ewma"]) - (
                work["away_pass_epa_play_ewma"] - work["away_def_pass_epa_allowed_ewma"]
            )
        if {"home_rush_epa_play_ewma", "home_def_rush_epa_allowed_ewma", "away_rush_epa_play_ewma", "away_def_rush_epa_allowed_ewma"}.issubset(work.columns):
            work["rush_epa_net_edge_home"] = (work["home_rush_epa_play_ewma"] - work["home_def_rush_epa_allowed_ewma"]) - (
                work["away_rush_epa_play_ewma"] - work["away_def_rush_epa_allowed_ewma"]
            )
        if {"home_yards_per_play_ewma", "home_def_ypp_allowed_ewma", "away_yards_per_play_ewma", "away_def_ypp_allowed_ewma"}.issubset(work.columns):
            work["ypp_net_edge_home"] = (work["home_yards_per_play_ewma"] - work["home_def_ypp_allowed_ewma"]) - (
                work["away_yards_per_play_ewma"] - work["away_def_ypp_allowed_ewma"]
            )
        if {"home_success_proxy_ewma", "away_success_proxy_ewma"}.issubset(work.columns):
            work["success_rate_diff_home"] = work["home_success_proxy_ewma"] - work["away_success_proxy_ewma"]
        if {"home_off_epa_play_short", "home_def_epa_allowed_short", "away_off_epa_play_short", "away_def_epa_allowed_short"}.issubset(work.columns):
            work["epa_short_net_edge_home"] = (work["home_off_epa_play_short"] - work["home_def_epa_allowed_short"]) - (
                work["away_off_epa_play_short"] - work["away_def_epa_allowed_short"]
            )
        if {"home_pass_epa_play_short", "away_pass_epa_play_short"}.issubset(work.columns):
            work["pass_epa_short_diff_home"] = work["home_pass_epa_play_short"] - work["away_pass_epa_play_short"]
        if {"home_pts_diff_short", "away_pts_diff_short"}.issubset(work.columns):
            work["pts_diff_short_edge_home"] = work["home_pts_diff_short"] - work["away_pts_diff_short"]
        if {"home_plays_pg_ewma", "away_plays_pg_ewma"}.issubset(work.columns):
            work["expected_plays_pg"] = 0.5 * (work["home_plays_pg_ewma"] + work["away_plays_pg_ewma"])
        if {"is_dome", "wind_mph"}.issubset(work.columns):
            work["weather_pass_drag"] = (1.0 - work["is_dome"]) * np.maximum(0.0, work["wind_mph"] - 10.0)
        if {"is_dome", "temp_f"}.issubset(work.columns):
            work["cold_weather_drag"] = (1.0 - work["is_dome"]) * np.maximum(0.0, 40.0 - work["temp_f"]) / 20.0
        if {"home_def_sack_rate_for_ewma", "away_sack_rate_allowed_ewma", "away_def_sack_rate_for_ewma", "home_sack_rate_allowed_ewma"}.issubset(work.columns):
            work["trench_sack_edge_home"] = (work["home_def_sack_rate_for_ewma"] - work["away_sack_rate_allowed_ewma"]) - (
                work["away_def_sack_rate_for_ewma"] - work["home_sack_rate_allowed_ewma"]
            )
        if {"home_turnover_margin_ewma", "away_turnover_margin_ewma"}.issubset(work.columns):
            work["turnover_diff_home"] = work["home_turnover_margin_ewma"] - work["away_turnover_margin_ewma"]
        if {"home_qb_injury_delta", "away_qb_injury_delta"}.issubset(work.columns):
            work["qb_delta_edge_home"] = work["home_qb_injury_delta"] - work["away_qb_injury_delta"]
        if {"home_pts_diff_ewma", "away_pts_diff_ewma"}.issubset(work.columns):
            work["pts_diff_edge_home"] = work["home_pts_diff_ewma"] - work["away_pts_diff_ewma"]
        if {"mkt_power_margin_home", "elo_margin_home"}.issubset(work.columns):
            work["mkt_power_vs_elo_home"] = work["mkt_power_margin_home"] - work["elo_margin_home"]
    elif s == "NHL":
        if {"home_shot_share_ewma", "away_shot_share_ewma"}.issubset(work.columns):
            work["shot_share_diff_home"] = work["home_shot_share_ewma"] - work["away_shot_share_ewma"]
        if {"home_shot_share_short", "away_shot_share_short"}.issubset(work.columns):
            work["shot_share_short_diff"] = work["home_shot_share_short"] - work["away_shot_share_short"]
        if {"home_goal_diff_ewma", "away_goal_diff_ewma"}.issubset(work.columns):
            work["goal_diff_edge_home"] = work["home_goal_diff_ewma"] - work["away_goal_diff_ewma"]
        if {"home_goal_diff_short", "away_goal_diff_short"}.issubset(work.columns):
            work["goal_diff_short_edge"] = work["home_goal_diff_short"] - work["away_goal_diff_short"]
        if {"home_sv_pct_short", "away_sv_pct_short"}.issubset(work.columns):
            work["sv_pct_short_diff"] = work["home_sv_pct_short"] - work["away_sv_pct_short"]
        if {"home_pdo_ewma", "away_pdo_ewma"}.issubset(work.columns):
            work["pdo_luck_diff_home"] = work["home_pdo_ewma"] - work["away_pdo_ewma"]
        if {"home_pdo_short", "away_pdo_short"}.issubset(work.columns):
            work["pdo_short_diff"] = work["home_pdo_short"] - work["away_pdo_short"]
        if {"shots_ridge_home", "shots_ridge_away"}.issubset(work.columns):
            work["shots_expected_total"] = work["shots_ridge_home"] + work["shots_ridge_away"]
        if {"home_goals_for_ewma", "away_goals_against_ewma", "away_goals_for_ewma", "home_goals_against_ewma"}.issubset(work.columns):
            work["goals_matchup_edge"] = (work["home_goals_for_ewma"] + work["away_goals_against_ewma"]) - (
                work["away_goals_for_ewma"] + work["home_goals_against_ewma"]
            )
            work["expected_goals_total_ewma"] = 0.5 * (
                work["home_goals_for_ewma"]
                + work["away_goals_against_ewma"]
                + work["away_goals_for_ewma"]
                + work["home_goals_against_ewma"]
            )
        if {"home_pp_pct_ewma", "home_pk_pct_ewma", "away_pp_pct_ewma", "away_pk_pct_ewma"}.issubset(work.columns):
            work["special_teams_edge_home"] = (work["home_pp_pct_ewma"] + work["home_pk_pct_ewma"]) - (
                work["away_pp_pct_ewma"] + work["away_pk_pct_ewma"]
            )
        if {"away_is_b2b", "home_is_b2b"}.issubset(work.columns):
            b2b_diff = work["away_is_b2b"] - work["home_is_b2b"]
            work["fatigue_b2b_away_only"] = work["away_is_b2b"] * (1.0 - work["home_is_b2b"])
            if {"away_is_3_in_4", "home_is_3_in_4"}.issubset(work.columns):
                work["fatigue_edge_home"] = b2b_diff + 0.5 * (work["away_is_3_in_4"] - work["home_is_3_in_4"])
            else:
                work["fatigue_edge_home"] = b2b_diff
    return work


class ConfigurableEnsemble:
    """Config-driven 3/4-pillar stacked ensemble (Structural Elo/Ridge + Linear/RidgeCV + XGBoost + optional Margin-Implied Prob)."""

    def __init__(self, config: dict[str, Any], random_state: int = 42) -> None:
        self.config = config
        self.model_version = str(config["model_version"])
        self.sport = str(config["sport"]).strip().upper()
        self.random_state = random_state

        ens_cfg = config.get("ensemble", {})
        self.feature_cols: list[str] = []
        self.mc_blend_weight: float = float(ens_cfg.get("mc_blend_weight", 0.35))
        self.use_margin_prob_pillar: bool = bool(ens_cfg.get("use_margin_prob_pillar", False))
        self.sample_decay_half_life: float = float(ens_cfg.get("sample_decay_half_life", 0.0))
        self.margin_clip_sigma: float = float(ens_cfg.get("margin_clip_sigma", 0.0))
        self.opt_score_weights: bool = bool(ens_cfg.get("opt_score_weights", False))
        # market_label_weight (0..1): train win/margin/total learners on targets pulled toward the
        # closing line (denoised labels). score_blend: fixed (structural, ridge, xgb) score weights.
        self.market_label_weight: float = float(np.clip(ens_cfg.get("market_label_weight", 0.0), 0.0, 1.0))
        self.score_blend: tuple[float, float, float] | None = None
        if ens_cfg.get("score_blend") is not None:
            sb = [float(v) for v in ens_cfg["score_blend"]]
            if len(sb) != 3 or min(sb) < 0.0 or sum(sb) <= 0.0:
                raise ValueError("ensemble.score_blend must be 3 non-negative weights (structural, ridge, xgb).")
            self.score_blend = (sb[0] / sum(sb), sb[1] / sum(sb), sb[2] / sum(sb))

        cs = list(ens_cfg.get("logistic_cs", [0.005, 0.015, 0.04, 0.1, 0.25]))
        alphas = list(ens_cfg.get("ridge_alphas", [30.0, 100.0, 300.0, 750.0]))

        self.win_linear = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegressionCV(
                        Cs=cs,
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
                        n_estimators=int(ens_cfg.get("xgb_n_estimators", 180)),
                        max_depth=int(ens_cfg.get("xgb_max_depth", 3)),
                        learning_rate=float(ens_cfg.get("xgb_learning_rate", 0.025)),
                        subsample=float(ens_cfg.get("xgb_subsample", 0.78)),
                        colsample_bytree=float(ens_cfg.get("xgb_colsample_bytree", 0.70)),
                        reg_lambda=float(ens_cfg.get("xgb_reg_lambda", 14.0)),
                        reg_alpha=float(ens_cfg.get("xgb_reg_alpha", 1.5)),
                        min_child_weight=int(ens_cfg.get("xgb_min_child_weight", 18)),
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
                ("reg", RidgeCV(alphas=alphas)),
            ]
        )
        self.margin_xgb = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "reg",
                    XGBRegressor(
                        n_estimators=int(ens_cfg.get("xgb_n_estimators", 150)),
                        max_depth=int(ens_cfg.get("xgb_max_depth", 3)),
                        learning_rate=float(ens_cfg.get("xgb_learning_rate", 0.025)),
                        subsample=float(ens_cfg.get("xgb_subsample", 0.78)),
                        colsample_bytree=float(ens_cfg.get("xgb_colsample_bytree", 0.70)),
                        reg_lambda=float(ens_cfg.get("xgb_reg_lambda", 14.0)),
                        reg_alpha=float(ens_cfg.get("xgb_reg_alpha", 1.5)),
                        min_child_weight=int(ens_cfg.get("xgb_min_child_weight", 18)),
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
                ("reg", RidgeCV(alphas=alphas)),
            ]
        )
        self.total_xgb = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "reg",
                    XGBRegressor(
                        n_estimators=int(ens_cfg.get("xgb_n_estimators", 150)),
                        max_depth=int(ens_cfg.get("xgb_max_depth", 3)),
                        learning_rate=float(ens_cfg.get("xgb_learning_rate", 0.025)),
                        subsample=float(ens_cfg.get("xgb_subsample", 0.78)),
                        colsample_bytree=float(ens_cfg.get("xgb_colsample_bytree", 0.70)),
                        reg_lambda=float(ens_cfg.get("xgb_reg_lambda", 14.0)),
                        reg_alpha=float(ens_cfg.get("xgb_reg_alpha", 1.5)),
                        min_child_weight=int(ens_cfg.get("xgb_min_child_weight", 18)),
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        self.prob_weights: tuple[float, ...] = (0.25, 0.25, 0.20, 0.30) if self.use_margin_prob_pillar else (0.34, 0.38, 0.28)
        self.margin_weights: tuple[float, float, float] = (0.20, 0.55, 0.25)
        self.total_weights: tuple[float, float, float] = (0.20, 0.55, 0.25)
        if self.score_blend is not None:
            self.margin_weights = self.score_blend
            self.total_weights = self.score_blend
        self.calibrator = TemperatureCalibrator(reg_strength=float(ens_cfg.get("cal_reg_strength", 0.015)))
        self.margin_std: float = float(config.get("simulation", {}).get("team_std_base", 10.6)) * 1.25

    def _select_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        work = derive_sport_features(df, self.sport)
        requested = list(self.config.get("features", []))
        cols = [c for c in requested if c in work.columns]
        missing = [c for c in requested if c not in work.columns]
        if missing and not getattr(self, "_warned_missing", False):
            print(f"[{self.model_version}] WARNING: {len(missing)} configured features missing from dataset (stale cache?): {missing[:6]}")
            self._warned_missing = True
        if not cols:
            raise ValueError(f"None of the configured features for {self.model_version} exist in dataset.")
        return work, cols

    def _compute_sample_weights(self, n_rows: int) -> np.ndarray | None:
        if self.sample_decay_half_life <= 0.0 or n_rows <= 1:
            return None
        ages = np.arange(n_rows - 1, -1, -1, dtype=np.float64)
        w = np.power(0.5, ages / self.sample_decay_half_life)
        # Keep mean weight = 1.0 so regularization penalties stay well-scaled
        return w * (n_rows / np.sum(w))

    def _damp_margin_target(self, y_margin: np.ndarray) -> np.ndarray:
        if self.margin_clip_sigma <= 0.0:
            return y_margin
        sd = float(np.std(y_margin))
        if not math.isfinite(sd) or sd <= 1e-6:
            return y_margin
        cap = self.margin_clip_sigma * sd
        return cap * np.tanh(y_margin / cap)

    @staticmethod
    def _fit_pipe(pipe: Pipeline, step_name: str, x: np.ndarray, y: np.ndarray, sw: np.ndarray | None) -> None:
        if sw is None:
            pipe.fit(x, y)
        else:
            pipe.fit(x, y, **{f"{step_name}__sample_weight": sw})

    @classmethod
    def _fit_win_model(cls, pipe: Pipeline, x: np.ndarray, y: np.ndarray, sw: np.ndarray | None, soft: np.ndarray | None) -> None:
        """Fit a win classifier on hard outcomes, or on soft targets via weighted row duplication.

        Row i is emitted as (x_i, 1, weight=q_i) and (x_i, 0, weight=1-q_i), kept in chronological
        order so the inner TimeSeriesSplit stays leak-free. This is exact soft-label cross-entropy.
        """
        if soft is None:
            cls._fit_pipe(pipe, "clf", x, y, sw)
            return
        base = np.ones(len(x), dtype=np.float64) if sw is None else np.asarray(sw, dtype=np.float64)
        x2 = np.repeat(x, 2, axis=0)
        y2 = np.tile(np.array([1, 0], dtype=np.int64), len(x))
        w2 = np.column_stack([soft * base, (1.0 - soft) * base]).reshape(-1)
        pipe.fit(x2, y2, clf__sample_weight=w2)

    @staticmethod
    def _optimize_convex_reg(preds_mat: np.ndarray, y_true: np.ndarray, prior: tuple[float, float, float]) -> tuple[float, float, float]:
        p0 = np.array(prior, dtype=np.float64)

        def loss(w: np.ndarray) -> float:
            wn = w / np.sum(w)
            err = preds_mat @ wn - y_true
            return float(np.mean(err ** 2)) + 0.02 * float(np.var(y_true)) * float(np.sum((wn - p0) ** 2))

        res = minimize(loss, x0=p0, bounds=[(0.0, 0.90)] * 3, method="L-BFGS-B")
        w_opt = res.x / np.sum(res.x)
        return (round(float(w_opt[0]), 4), round(float(w_opt[1]), 4), round(float(w_opt[2]), 4))

    def fit(self, df_train: pd.DataFrame) -> "ConfigurableEnsemble":
        work, cols = self._select_features(df_train)
        self.feature_cols = cols
        x = work[cols].to_numpy(dtype=np.float64)
        y_win = work["home_win"].to_numpy(dtype=np.int64)
        y_margin = work["margin_home"].to_numpy(dtype=np.float64)
        y_total = work["total_points"].to_numpy(dtype=np.float64)
        r_margin_struct = work["ridge_margin_home"].to_numpy(dtype=np.float64)
        r_total_struct = work["ridge_total_exp"].to_numpy(dtype=np.float64)
        y_margin_fit, y_total_fit = y_margin, y_total
        soft_win: np.ndarray | None = None
        lam = self.market_label_weight
        if lam > 0.0:
            if "market_spread_home" in work.columns:
                mk_margin = -pd.to_numeric(work["market_spread_home"], errors="coerce").to_numpy(dtype=np.float64)
                y_margin_fit = np.where(np.isfinite(mk_margin), (1.0 - lam) * y_margin + lam * mk_margin, y_margin)
            if "market_total" in work.columns:
                mk_total = pd.to_numeric(work["market_total"], errors="coerce").to_numpy(dtype=np.float64)
                y_total_fit = np.where(np.isfinite(mk_total), (1.0 - lam) * y_total + lam * mk_total, y_total)
            if "market_fair_prob_home" in work.columns:
                mk_prob = pd.to_numeric(work["market_fair_prob_home"], errors="coerce").to_numpy(dtype=np.float64)
                soft_win = np.clip(np.where(np.isfinite(mk_prob), (1.0 - lam) * y_win + lam * mk_prob, y_win.astype(np.float64)), 0.0, 1.0)

        need_reg_oof = self.use_margin_prob_pillar or self.opt_score_weights
        oof_margin_std: float | None = None

        if len(work) >= 160:
            tscv = TimeSeriesSplit(n_splits=3)
            oof_s, oof_l, oof_x, oof_y = [], [], [], []
            oof_ms, oof_mr, oof_mx, oof_my = [], [], [], []
            oof_ts, oof_tr, oof_tx, oof_ty = [], [], [], []
            for tr_idx, va_idx in tscv.split(x):
                if len(tr_idx) < 60 or len(np.unique(y_win[tr_idx])) < 2:
                    continue
                sw_tr = self._compute_sample_weights(len(tr_idx))
                soft_tr = soft_win[tr_idx] if soft_win is not None else None
                self._fit_win_model(self.win_linear, x[tr_idx], y_win[tr_idx], sw_tr, soft_tr)
                self._fit_win_model(self.win_xgb, x[tr_idx], y_win[tr_idx], sw_tr, soft_tr)
                oof_s.append(np.clip(work["elo_prob_home"].to_numpy(dtype=np.float64)[va_idx], 0.02, 0.98))
                oof_l.append(np.clip(self.win_linear.predict_proba(x[va_idx])[:, 1], 0.02, 0.98))
                oof_x.append(np.clip(self.win_xgb.predict_proba(x[va_idx])[:, 1], 0.02, 0.98))
                oof_y.append(y_win[va_idx])

                if need_reg_oof:
                    ym_tr = self._damp_margin_target(y_margin_fit[tr_idx])
                    self._fit_pipe(self.margin_ridge, "reg", x[tr_idx], ym_tr, sw_tr)
                    self._fit_pipe(self.margin_xgb, "reg", x[tr_idx], ym_tr, sw_tr)
                    oof_ms.append(r_margin_struct[va_idx])
                    oof_mr.append(self.margin_ridge.predict(x[va_idx]))
                    oof_mx.append(self.margin_xgb.predict(x[va_idx]))
                    oof_my.append(y_margin[va_idx])
                    if self.opt_score_weights:
                        self._fit_pipe(self.total_ridge, "reg", x[tr_idx], y_total_fit[tr_idx], sw_tr)
                        self._fit_pipe(self.total_xgb, "reg", x[tr_idx], y_total_fit[tr_idx], sw_tr)
                        oof_ts.append(r_total_struct[va_idx])
                        oof_tr.append(self.total_ridge.predict(x[va_idx]))
                        oof_tx.append(self.total_xgb.predict(x[va_idx]))
                        oof_ty.append(y_total[va_idx])

            if oof_y:
                ps, pl, px = np.concatenate(oof_s), np.concatenate(oof_l), np.concatenate(oof_x)
                yv = np.concatenate(oof_y).astype(np.float64)
                ls, ll, lx = _logit(ps), _logit(pl), _logit(px)

                if need_reg_oof and oof_my:
                    m_mat = np.column_stack([np.concatenate(oof_ms), np.concatenate(oof_mr), np.concatenate(oof_mx)])
                    my_v = np.concatenate(oof_my)
                    if self.opt_score_weights and self.score_blend is None:
                        self.margin_weights = self._optimize_convex_reg(m_mat, my_v, (0.20, 0.55, 0.25))
                    oof_m_pred = m_mat @ np.array(self.margin_weights, dtype=np.float64)
                    sd_oof = float(np.std(my_v - oof_m_pred))
                    if math.isfinite(sd_oof) and sd_oof > 1.0:
                        oof_margin_std = sd_oof
                    if self.opt_score_weights and self.score_blend is None and oof_ty:
                        t_mat = np.column_stack([np.concatenate(oof_ts), np.concatenate(oof_tr), np.concatenate(oof_tx)])
                        self.total_weights = self._optimize_convex_reg(t_mat, np.concatenate(oof_ty), (0.20, 0.55, 0.25))

                if self.use_margin_prob_pillar and oof_my and oof_margin_std is not None:
                    pm = np.clip(scipy_norm.cdf(oof_m_pred / oof_margin_std), 0.02, 0.98)
                    lm = _logit(pm)

                    def stack_loss4(w: np.ndarray) -> float:
                        wn = w / np.sum(w)
                        comb = np.clip(_sigmoid(wn[0] * ls + wn[1] * ll + wn[2] * lx + wn[3] * lm), 1e-6, 1.0 - 1e-6)
                        nll = -float(np.mean(yv * np.log(comb) + (1.0 - yv) * np.log(1.0 - comb)))
                        return nll + 0.008 * float(np.sum((wn - np.array([0.25, 0.25, 0.20, 0.30])) ** 2))

                    res = minimize(stack_loss4, x0=np.array([0.25, 0.25, 0.20, 0.30]), bounds=[(0.02, 0.80)] * 4, method="L-BFGS-B")
                    w_opt = res.x / np.sum(res.x)
                    self.prob_weights = tuple(round(float(v), 4) for v in w_opt)
                    self.calibrator.fit(_sigmoid(w_opt[0] * ls + w_opt[1] * ll + w_opt[2] * lx + w_opt[3] * lm), yv.astype(int))
                else:
                    def stack_loss(w: np.ndarray) -> float:
                        wn = w / np.sum(w)
                        comb = np.clip(_sigmoid(wn[0] * ls + wn[1] * ll + wn[2] * lx), 1e-6, 1.0 - 1e-6)
                        nll = -float(np.mean(yv * np.log(comb) + (1.0 - yv) * np.log(1.0 - comb)))
                        return nll + 0.008 * float(np.sum((wn - np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])) ** 2))

                    res = minimize(stack_loss, x0=np.array([0.34, 0.38, 0.28]), bounds=[(0.05, 0.80)] * 3, method="L-BFGS-B")
                    w_opt = res.x / np.sum(res.x)
                    self.prob_weights = (round(float(w_opt[0]), 4), round(float(w_opt[1]), 4), round(float(w_opt[2]), 4))
                    self.calibrator.fit(_sigmoid(w_opt[0] * ls + w_opt[1] * ll + w_opt[2] * lx), yv.astype(int))

        sw_full = self._compute_sample_weights(len(work))
        ym_full = self._damp_margin_target(y_margin_fit)
        self._fit_win_model(self.win_linear, x, y_win, sw_full, soft_win)
        self._fit_win_model(self.win_xgb, x, y_win, sw_full, soft_win)
        self._fit_pipe(self.margin_ridge, "reg", x, ym_full, sw_full)
        self._fit_pipe(self.margin_xgb, "reg", x, ym_full, sw_full)
        self._fit_pipe(self.total_ridge, "reg", x, y_total_fit, sw_full)
        self._fit_pipe(self.total_xgb, "reg", x, y_total_fit, sw_full)

        if oof_margin_std is not None:
            self.margin_std = oof_margin_std
        else:
            w_r, w_x = (0.60, 0.40)
            if self.score_blend is not None and (self.score_blend[1] + self.score_blend[2]) > 1e-9:
                w_r = self.score_blend[1] / (self.score_blend[1] + self.score_blend[2])
                w_x = 1.0 - w_r
            pred_m = w_r * self.margin_ridge.predict(x) + w_x * self.margin_xgb.predict(x)
            resid_std = float(np.std(y_margin - pred_m))
            if math.isfinite(resid_std) and resid_std > 1.0:
                self.margin_std = resid_std
        return self

    def predict_frame(self, df_eval: pd.DataFrame) -> pd.DataFrame:
        work = derive_sport_features(df_eval, self.sport)
        x = work[self.feature_cols].to_numpy(dtype=np.float64)

        p_struct = np.clip(work["elo_prob_home"].to_numpy(dtype=np.float64), 0.02, 0.98)
        p_lin = np.clip(self.win_linear.predict_proba(x)[:, 1], 0.02, 0.98)
        p_xgb = np.clip(self.win_xgb.predict_proba(x)[:, 1], 0.02, 0.98)

        wm0, wm1, wm2 = self.margin_weights
        wt0, wt1, wt2 = self.total_weights
        pred_margin = wm0 * work["ridge_margin_home"].to_numpy(dtype=np.float64) + wm1 * self.margin_ridge.predict(x) + wm2 * self.margin_xgb.predict(x)
        pred_total = wt0 * work["ridge_total_exp"].to_numpy(dtype=np.float64) + wt1 * self.total_ridge.predict(x) + wt2 * self.total_xgb.predict(x)
        exp_home = 0.5 * (pred_total + pred_margin)
        exp_away = 0.5 * (pred_total - pred_margin)

        if self.use_margin_prob_pillar and len(self.prob_weights) == 4:
            p_margin = np.clip(scipy_norm.cdf(pred_margin / max(1.0, self.margin_std)), 0.02, 0.98)
            ws, wl, wx, wm = self.prob_weights
            raw_prob = np.clip(_sigmoid(ws * _logit(p_struct) + wl * _logit(p_lin) + wx * _logit(p_xgb) + wm * _logit(p_margin)), 0.01, 0.99)
        else:
            ws, wl, wx = self.prob_weights[:3]
            raw_prob = np.clip(_sigmoid(ws * _logit(p_struct) + wl * _logit(p_lin) + wx * _logit(p_xgb)), 0.01, 0.99)
        cal_prob = self.calibrator.transform(raw_prob)

        return pd.DataFrame(
            {
                "prob_structural": np.round(p_struct, 6),
                "prob_linear": np.round(p_lin, 6),
                "prob_xgb": np.round(p_xgb, 6),
                "prob_ensemble": np.round(cal_prob, 6),
                "pred_margin_home": np.round(pred_margin, 3),
                "pred_total": np.round(pred_total, 3),
                "exp_home_score": np.round(exp_home, 3),
                "exp_away_score": np.round(exp_away, 3),
            },
            index=df_eval.index,
        )

    def top_feature_weights(self, top_k: int = 10) -> list[tuple[str, float]]:
        """Return top standardized logistic feature weights for model interpretability."""
        coefs = self.win_linear.named_steps["clf"].coef_[0]
        pairs = sorted(zip(self.feature_cols, coefs), key=lambda kv: abs(kv[1]), reverse=True)
        return [(name, round(float(val), 4)) for name, val in pairs[:top_k]]

    def explain_single_row(self, row_df: pd.DataFrame, top_k: int = 5) -> list[dict[str, float | str]]:
        """Explain top standardized feature contributions pushing a single game's win probability."""
        work = derive_sport_features(row_df, self.sport)
        x = work[self.feature_cols].to_numpy(dtype=np.float64)
        x_imp = self.win_linear.named_steps["imputer"].transform(x)
        x_std = self.win_linear.named_steps["scaler"].transform(x_imp)[0]
        coefs = self.win_linear.named_steps["clf"].coef_[0]
        contribs = x_std * coefs
        order = np.argsort(np.abs(contribs))[::-1][:top_k]
        return [
            {
                "feature": self.feature_cols[i],
                "raw_value": round(float(x_imp[0, i]), 4),
                "logit_contribution_home": round(float(contribs[i]), 4),
            }
            for i in order
        ]


def evaluate_config_walk_forward(
    df: pd.DataFrame,
    config: dict[str, Any],
    warmup_frac: float = 0.45,
    n_refits: int = 6,
    mc_sims_per_game: int = 3_000,
) -> dict[str, Any]:
    """Run strict chronological walk-forward validation for an editable JSON model config."""
    sport = str(config["sport"]).strip().upper()
    work = df.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()
    if "home_prior_games" in work.columns and "away_prior_games" in work.columns:
        eval_eligible = (work["home_prior_games"] >= 4) & (work["away_prior_games"] >= 4)
    else:
        eval_eligible = pd.Series(True, index=work.index)

    n = len(work)
    start_idx = max(300, int(n * warmup_frac))
    step = max(100, (n - start_idx) // n_refits)

    pub_win_cols = [c for c in ("home_prior_win_pct", "away_prior_win_pct") if c in work.columns]
    pub_avg_cols = [
        c
        for c in (
            "home_pts_for_avg",
            "home_pts_against_avg",
            "away_pts_for_avg",
            "away_pts_against_avg",
            "home_goals_for_avg",
            "home_goals_against_avg",
            "away_goals_for_avg",
            "away_goals_against_avg",
        )
        if c in work.columns
    ]
    sim_cfg = config.get("simulation", {})
    mc_w = float(config.get("ensemble", {}).get("mc_blend_weight", 0.35))
    min_score_floor = 1.4 if sport == "NHL" else (6.0 if sport == "NFL" else (35.0 if sport == "NCAAB" else 75.0))

    chunks: list[pd.DataFrame] = []
    last_ens: ConfigurableEnsemble | None = None
    for cut in range(start_idx, n, step):
        end = min(n, cut + step)
        tr, te = work.iloc[:cut], work.iloc[cut:end]
        if te.empty:
            continue
        ens = ConfigurableEnsemble(config).fit(tr)
        last_ens = ens
        preds = ens.predict_frame(te)

        # Public Baselines (strictly fitted on past data only)
        pub1 = Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", LogisticRegression(C=1.0))])
        pub1.fit(tr[pub_win_cols], tr["home_win"])
        preds["prob_public_winrate"] = np.clip(pub1.predict_proba(te[pub_win_cols])[:, 1], 0.02, 0.98)

        pub2 = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=1.0))])
        pub2.fit(tr[pub_avg_cols], tr["home_win"])
        preds["prob_public_simple_avg"] = np.clip(pub2.predict_proba(te[pub_avg_cols])[:, 1], 0.02, 0.98)

        pub2_m = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))])
        pub2_m.fit(tr[pub_avg_cols], tr["margin_home"])
        preds["pred_margin_public_avg"] = pub2_m.predict(te[pub_avg_cols])

        pub2_t = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))])
        pub2_t.fit(tr[pub_avg_cols], tr["total_points"])
        preds["pred_total_public_avg"] = pub2_t.predict(te[pub_avg_cols])

        # Sport-specific Monte Carlo fusion
        mc_probs: list[float] = []
        mc_home_cover: list[float] = []
        mc_over: list[float] = []
        for idx_r, pr in preds.iterrows():
            eh = max(min_score_floor, float(pr["exp_home_score"]))
            ea = max(min_score_floor, float(pr["exp_away_score"]))
            pace = (
                0.5 * (float(te.loc[idx_r, "home_pace_ewma"]) + float(te.loc[idx_r, "away_pace_ewma"]))
                if "home_pace_ewma" in te.columns
                else 68.5
            )
            if sport == "NCAAB":
                sim = simulate_ncaab_game(
                    eh,
                    ea,
                    projected_pace=pace,
                    std_home=float(sim_cfg.get("team_std_base", 10.6)),
                    std_away=float(sim_cfg.get("team_std_base", 10.6)),
                    pace_std=float(sim_cfg.get("pace_std", 3.4)),
                    corr=float(sim_cfg.get("score_corr", 0.22)),
                    ot_scale=float(sim_cfg.get("ot_scale", 0.125)),
                    spread_lines_home=(),
                    total_lines=(),
                    n_sims=mc_sims_per_game,
                    seed=int(idx_r) + 11,
                )
            elif sport == "NBA":
                sim = simulate_nba_game(eh, ea, projected_pace=pace, spread_lines_home=(), total_lines=(), n_sims=mc_sims_per_game, seed=int(idx_r) + 11)
            elif sport == "NFL":
                mk_sp = float(te.loc[idx_r, "market_spread_home"]) if "market_spread_home" in te.columns else float("nan")
                mk_tt = float(te.loc[idx_r, "market_total"]) if "market_total" in te.columns else float("nan")
                sim = simulate_nfl_game(
                    eh,
                    ea,
                    std_home=float(sim_cfg.get("team_std", 9.9)),
                    std_away=float(sim_cfg.get("team_std", 9.9)),
                    corr=float(sim_cfg.get("score_corr", 0.12)),
                    spread_lines_home=(mk_sp,) if math.isfinite(mk_sp) else (),
                    total_lines=(mk_tt,) if math.isfinite(mk_tt) else (),
                    n_sims=mc_sims_per_game,
                    seed=int(idx_r) + 11,
                )
                sp_info = next(iter(sim["spreads"].values()), None)
                tt_info = next(iter(sim["totals"].values()), None)
                mc_home_cover.append(float(sp_info["home_cover_no_push"]) if sp_info else float("nan"))
                mc_over.append(float(tt_info["over_no_push"]) if tt_info else float("nan"))
            else:
                sim = simulate_nhl_game(max(1.3, eh - 0.13), max(1.3, ea - 0.13), total_lines=(), puck_lines_home=(), n_sims=mc_sims_per_game, seed=int(idx_r) + 11)
            mc_probs.append(float(sim["home_win_prob"]))

        preds["prob_mc_sim"] = mc_probs
        if len(mc_home_cover) == len(preds):
            preds["prob_home_cover_close"] = mc_home_cover
            preds["prob_over_close"] = mc_over
        hyb_logit = (1.0 - mc_w) * _logit(preds["prob_ensemble"].to_numpy()) + mc_w * _logit(preds["prob_mc_sim"].to_numpy())
        preds["prob_final_hybrid"] = np.round(_sigmoid(hyb_logit), 6)
        chunks.append(pd.concat([te, preds], axis=1))

    oos = pd.concat(chunks, axis=0)
    oos = oos[eval_eligible.loc[oos.index]].copy()
    y = oos["home_win"].to_numpy(dtype=np.int64)

    models_eval = {
        "public_win_rate_baseline": _eval_prob_metrics(oos["prob_public_winrate"].to_numpy(), y, sport),
        "public_simple_avg_baseline": _eval_prob_metrics(oos["prob_public_simple_avg"].to_numpy(), y, sport),
        "structural_elo_ridge": _eval_prob_metrics(oos["prob_structural"].to_numpy(), y, sport),
        "linear_model": _eval_prob_metrics(oos["prob_linear"].to_numpy(), y, sport),
        "xgboost_model": _eval_prob_metrics(oos["prob_xgb"].to_numpy(), y, sport),
        "stacked_calibrated_ensemble": _eval_prob_metrics(oos["prob_ensemble"].to_numpy(), y, sport),
        "final_ml_plus_mc_hybrid": _eval_prob_metrics(oos["prob_final_hybrid"].to_numpy(), y, sport),
    }

    # Benchmark against BartTorvik public pre-game win probability if present!
    if "bt_public_home_prob" in oos.columns and oos["bt_public_home_prob"].notna().sum() >= 100:
        bt_sub = oos[oos["bt_public_home_prob"].notna()]
        models_eval["barttorvik_public_benchmark"] = _eval_prob_metrics(
            bt_sub["bt_public_home_prob"].to_numpy(dtype=np.float64),
            bt_sub["home_win"].to_numpy(dtype=np.int64),
            sport,
        )

    market_benchmark = _market_benchmark(oos, config)
    per_game = pd.DataFrame(
        {
            "game_id": oos["game_id"].astype(str).to_numpy(),
            "log_loss": -(y * np.log(np.clip(oos["prob_final_hybrid"].to_numpy(), 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1.0 - oos["prob_final_hybrid"].to_numpy(), 1e-6, 1 - 1e-6))),
            "brier": (oos["prob_final_hybrid"].to_numpy() - y) ** 2,
            "abs_margin_err": np.abs(oos["margin_home"].to_numpy() - oos["pred_margin_home"].to_numpy()),
            "abs_total_err": np.abs(oos["total_points"].to_numpy() - oos["pred_total"].to_numpy()),
        }
    )
    if {"market_spread_home", "market_total"}.issubset(oos.columns):
        per_game["abs_margin_gap_to_close"] = np.abs(oos["pred_margin_home"].to_numpy() + oos["market_spread_home"].to_numpy())
        per_game["abs_total_gap_to_close"] = np.abs(oos["pred_total"].to_numpy() - oos["market_total"].to_numpy())

    return {
        "model_version": config["model_version"],
        "sport": sport,
        "market_benchmark": market_benchmark,
        "per_game": per_game,
        "oos_eval_games": int(len(oos)),
        "oos_date_range": f"{oos['game_date'].min()} -> {oos['game_date'].max()}",
        "n_features": len(last_ens.feature_cols) if last_ens else 0,
        "prob_weights": last_ens.prob_weights if last_ens else (0.34, 0.38, 0.28),
        "top_features": last_ens.top_feature_weights(8) if last_ens else [],
        "models": models_eval,
        "scoring_accuracy": {
            "public_avg_margin_mae": round(float(np.mean(np.abs(oos["margin_home"] - oos["pred_margin_public_avg"]))), 3),
            "ensemble_margin_mae": round(float(np.mean(np.abs(oos["margin_home"] - oos["pred_margin_home"]))), 3),
            "public_avg_total_mae": round(float(np.mean(np.abs(oos["total_points"] - oos["pred_total_public_avg"]))), 3),
            "ensemble_total_mae": round(float(np.mean(np.abs(oos["total_points"] - oos["pred_total"]))), 3),
        },
    }


def _binary_log_loss(p: np.ndarray, y: np.ndarray) -> float:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    yv = np.asarray(y, dtype=np.float64)
    return float(-np.mean(yv * np.log(pc) + (1.0 - yv) * np.log(1.0 - pc)))


def _best_model_weight(model_p: np.ndarray, market_p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Grid-search the log-odds model weight (0 = pure market) that minimises OOS log-loss."""
    lm, lk = _logit(np.asarray(model_p, dtype=np.float64)), _logit(np.asarray(market_p, dtype=np.float64))
    best_w, best_ll = 0.0, float("inf")
    for w in np.linspace(0.0, 1.0, 41):
        cur = _binary_log_loss(_sigmoid(w * lm + (1.0 - w) * lk), y)
        if cur < best_ll - 1e-9:
            best_w, best_ll = float(w), cur
    return round(best_w, 3), round(best_ll, 5)


def _market_benchmark(oos: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Score the model against the closing market on the same OOS games.

    Beating naive baselines says nothing about betting edge; the closing line is the bar. For each
    market type this reports the market's own accuracy, the model's, and the model weight that
    would have minimised log-loss when shrunk toward the market (0 = the model adds nothing).
    """
    out: dict[str, Any] = {}
    cfg_w = config.get("paper_trading", {}).get("market_blend_weights", {})
    default_w = float(config.get("paper_trading", {}).get("market_blend_weight", 0.0))

    if "market_fair_prob_home" in oos.columns and oos["market_fair_prob_home"].notna().sum() >= 100:
        sub = oos[oos["market_fair_prob_home"].notna()]
        y = sub["home_win"].to_numpy(dtype=np.float64)
        mp_, kp_ = sub["prob_final_hybrid"].to_numpy(), sub["market_fair_prob_home"].to_numpy()
        w, ll_w = _best_model_weight(mp_, kp_, y)
        used = float(cfg_w.get("ML", default_w))
        out["ML"] = {
            "n": int(len(sub)),
            "market_log_loss": round(_binary_log_loss(kp_, y), 5),
            "model_log_loss": round(_binary_log_loss(mp_, y), 5),
            "best_model_weight": w,
            "log_loss_at_best_weight": ll_w,
            "configured_model_weight": used,
            "log_loss_at_configured_weight": round(_binary_log_loss(_sigmoid(used * _logit(mp_) + (1 - used) * _logit(kp_)), y), 5),
        }

    for key, prob_col, line_col, result in (
        ("SPREAD", "prob_home_cover_close", "market_spread_home", lambda d: d["margin_home"] + d["market_spread_home"]),
        ("TOTAL", "prob_over_close", "market_total", lambda d: d["total_points"] - d["market_total"]),
    ):
        if prob_col not in oos.columns or line_col not in oos.columns:
            continue
        sub = oos[oos[prob_col].notna() & oos[line_col].notna()].copy()
        res = result(sub)
        sub = sub[res != 0]
        res = res[res != 0]
        if len(sub) < 100:
            continue
        y = (res > 0).to_numpy(dtype=np.float64)
        p = sub[prob_col].to_numpy(dtype=np.float64)
        w, ll_w = _best_model_weight(p, np.full(len(p), 0.5), y)
        used = float(cfg_w.get(key, default_w))
        picks = np.abs(p - 0.5) >= 0.03
        hit = float(np.mean((p[picks] > 0.5) == (y[picks] > 0.5))) if picks.any() else float("nan")
        pred_col = "pred_margin_home" if key == "SPREAD" else "pred_total"
        actual_col = "margin_home" if key == "SPREAD" else "total_points"
        mkt_pred = -sub[line_col] if key == "SPREAD" else sub[line_col]
        out[key] = {
            "n": int(len(sub)),
            "market_log_loss": round(float(np.log(2.0)), 5),
            "model_log_loss": round(_binary_log_loss(p, y), 5),
            "best_model_weight": w,
            "log_loss_at_best_weight": ll_w,
            "configured_model_weight": used,
            "log_loss_at_configured_weight": round(_binary_log_loss(_sigmoid(used * _logit(p)), y), 5),
            "picks_3pct_plus": int(picks.sum()),
            "picks_hit_rate_pct": round(100.0 * hit, 2),
            "breakeven_hit_rate_pct": 52.38,
            "market_mae": round(float(np.mean(np.abs(sub[actual_col] - mkt_pred))), 3),
            "model_mae": round(float(np.mean(np.abs(sub[actual_col] - sub[pred_col]))), 3),
            "model_mean_abs_gap_to_close": round(float(np.mean(np.abs(sub[pred_col] - mkt_pred))), 3),
        }
    return out


def paired_bootstrap_delta(
    per_game_a: pd.DataFrame,
    per_game_b: pd.DataFrame,
    metric: str = "log_loss",
    n_boot: int = 4000,
    seed: int = 7,
) -> dict[str, float]:
    """Paired game-level bootstrap of (A - B) for a per-game loss; positive = B is better."""
    m = per_game_a[["game_id", metric]].merge(per_game_b[["game_id", metric]], on="game_id", suffixes=("_a", "_b"))
    d = (m[f"{metric}_a"] - m[f"{metric}_b"]).to_numpy(dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"n": 0, "delta": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_b_better": float("nan")}
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return {
        "n": int(len(d)),
        "delta": round(float(d.mean()), 5),
        "ci_lo": round(float(np.percentile(boots, 5)), 5),
        "ci_hi": round(float(np.percentile(boots, 95)), 5),
        "p_b_better": round(float(np.mean(boots > 0)), 3),
    }


def format_lab_report(res: dict[str, Any]) -> str:
    lines = [
        f"\n{'=' * 78}",
        f"  MODEL LAB WALK-FORWARD AUDIT: {res['model_version']} ({res['sport']} | {res['oos_eval_games']} OOS games | {res['oos_date_range']})",
        f"{'=' * 78}",
        f"Active features: {res['n_features']} | Ensemble weights (Elo/Lin/XGB): {res['prob_weights']}",
        f"{'MODEL':<32} {'LOG-LOSS':>10} {'BRIER':>10} {'ECE':>9} {'ACC%':>8}",
        "-" * 74,
    ]
    for name, m in res["models"].items():
        lines.append(f"{name:<32} {m['log_loss']:>10.5f} {m['brier']:>10.5f} {m['ece']:>9.5f} {m['accuracy_pct']:>7.2f}%")
    sc = res["scoring_accuracy"]
    lines.append("-" * 74)
    lines.append(f"Margin MAE: Public Avg = {sc['public_avg_margin_mae']:.3f} | Ensemble = {sc['ensemble_margin_mae']:.3f}")
    lines.append(f"Total  MAE: Public Avg = {sc['public_avg_total_mae']:.3f} | Ensemble = {sc['ensemble_total_mae']:.3f}")
    mb = res.get("market_benchmark") or {}
    if mb:
        lines.append("-" * 74)
        lines.append("VS CLOSING MARKET (the real bar; model weight 0 = model adds nothing to the market)")
        lines.append(f"{'MARKET':<8} {'N':>5} {'MKT LL':>9} {'MODEL LL':>9} {'BEST W':>7} {'LL@BEST':>9} {'CFG W':>6} {'LL@CFG':>9}")
        for key in ("ML", "SPREAD", "TOTAL"):
            if key not in mb:
                continue
            b = mb[key]
            lines.append(
                f"{key:<8} {b['n']:>5} {b['market_log_loss']:>9.5f} {b['model_log_loss']:>9.5f} {b['best_model_weight']:>7.3f} "
                f"{b['log_loss_at_best_weight']:>9.5f} {b['configured_model_weight']:>6.2f} {b['log_loss_at_configured_weight']:>9.5f}"
            )
        for key in ("SPREAD", "TOTAL"):
            if key in mb:
                b = mb[key]
                lines.append(
                    f"{key}: MAE market={b['market_mae']:.3f} model={b['model_mae']:.3f} | mean |model - close|={b['model_mean_abs_gap_to_close']:.3f} | "
                    f"picks(|p-0.5|>=3%)={b['picks_3pct_plus']} hit={b['picks_hit_rate_pct']:.1f}% (breakeven {b['breakeven_hit_rate_pct']:.1f}% at -110)"
                )
    if res["top_features"]:
        lines.append("Top Standardized Linear Feature Drivers:")
        lines.append("  " + ", ".join(f"{k}={v:+.3f}" for k, v in res["top_features"]))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Lab: Walk-Forward Evaluate or A/B Compare Model Configs.")
    parser.add_argument("--config", type=str, required=True, help="Path to JSON model config (e.g. configs/models/ncaab_v1.json).")
    parser.add_argument("--compare", type=str, default=None, help="Optional second JSON config for side-by-side A/B comparison.")
    parser.add_argument("--mc-sims", type=int, default=2_500)
    args = parser.parse_args()

    cfg_a = load_model_config(args.config)
    sport = str(cfg_a["sport"]).lower()
    df = pd.read_csv(DEFAULT_CACHE_DIR / f"{sport}_games.csv")
    res_a = evaluate_config_walk_forward(df, cfg_a, mc_sims_per_game=args.mc_sims)
    print(format_lab_report(res_a))

    if args.compare:
        cfg_b = load_model_config(args.compare)
        res_b = evaluate_config_walk_forward(df, cfg_b, mc_sims_per_game=args.mc_sims)
        print(format_lab_report(res_b))
        ll_a = res_a["models"]["final_ml_plus_mc_hybrid"]["log_loss"]
        ll_b = res_b["models"]["final_ml_plus_mc_hybrid"]["log_loss"]
        br_a = res_a["models"]["final_ml_plus_mc_hybrid"]["brier"]
        br_b = res_b["models"]["final_ml_plus_mc_hybrid"]["brier"]
        winner = cfg_b["model_version"] if ll_b < ll_a else cfg_a["model_version"]
        print(
            f"\nA/B COMPARISON ({cfg_a['model_version']} vs {cfg_b['model_version']}): "
            f"LogLoss delta = {ll_a - ll_b:+.5f} | Brier delta = {br_a - br_b:+.5f} | WINNER = {winner}"
        )
        print("Paired game-level bootstrap (positive delta = second config better; 90% CI):")
        n_sig = 0
        for metric in ("log_loss", "brier", "abs_margin_err", "abs_total_err", "abs_margin_gap_to_close", "abs_total_gap_to_close"):
            if metric not in res_a["per_game"].columns or metric not in res_b["per_game"].columns:
                continue
            bs = paired_bootstrap_delta(res_a["per_game"], res_b["per_game"], metric=metric)
            sig = bs["ci_lo"] > 0 or bs["ci_hi"] < 0
            n_sig += int(bs["ci_lo"] > 0)
            print(
                f"  {metric:<24} delta={bs['delta']:+.5f}  CI=[{bs['ci_lo']:+.5f}, {bs['ci_hi']:+.5f}]  "
                f"P(second better)={bs['p_b_better']:.3f}  {'SIGNIFICANT' if sig else 'within noise'}"
            )
        if n_sig == 0:
            print("  NOTE: no metric clears its 90% interval; treat the headline WINNER as unproven.")
