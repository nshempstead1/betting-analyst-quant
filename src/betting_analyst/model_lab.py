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
        if {"home_opp_3p_pct_ewma", "away_opp_3p_pct_ewma"}.issubset(work.columns):
            work["three_pt_luck_diff"] = work["home_opp_3p_pct_ewma"] - work["away_opp_3p_pct_ewma"]
        if {"home_net_rtg_short", "away_net_rtg_short"}.issubset(work.columns):
            work["short_form_diff_home"] = work["home_net_rtg_short"] - work["away_net_rtg_short"]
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
    elif s == "NHL":
        if {"home_shot_share_ewma", "away_shot_share_ewma"}.issubset(work.columns):
            work["shot_share_diff_home"] = work["home_shot_share_ewma"] - work["away_shot_share_ewma"]
        if {"home_goal_diff_ewma", "away_goal_diff_ewma"}.issubset(work.columns):
            work["goal_diff_edge_home"] = work["home_goal_diff_ewma"] - work["away_goal_diff_ewma"]
        if {"home_pdo_ewma", "away_pdo_ewma"}.issubset(work.columns):
            work["pdo_luck_diff_home"] = work["home_pdo_ewma"] - work["away_pdo_ewma"]
        if {"home_pp_pct_ewma", "home_pk_pct_ewma", "away_pp_pct_ewma", "away_pk_pct_ewma"}.issubset(work.columns):
            work["special_teams_edge_home"] = (work["home_pp_pct_ewma"] + work["home_pk_pct_ewma"]) - (
                work["away_pp_pct_ewma"] + work["away_pk_pct_ewma"]
            )
        if {"away_is_b2b", "home_is_b2b"}.issubset(work.columns):
            b2b_diff = work["away_is_b2b"] - work["home_is_b2b"]
            if {"away_is_3_in_4", "home_is_3_in_4"}.issubset(work.columns):
                work["fatigue_edge_home"] = b2b_diff + 0.5 * (work["away_is_3_in_4"] - work["home_is_3_in_4"])
            else:
                work["fatigue_edge_home"] = b2b_diff
    return work


class ConfigurableEnsemble:
    """Config-driven 3-pillar stacked ensemble (Structural Elo/Ridge + Linear/RidgeCV + XGBoost)."""

    def __init__(self, config: dict[str, Any], random_state: int = 42) -> None:
        self.config = config
        self.model_version = str(config["model_version"])
        self.sport = str(config["sport"]).strip().upper()
        self.random_state = random_state

        ens_cfg = config.get("ensemble", {})
        self.feature_cols: list[str] = []
        self.mc_blend_weight: float = float(ens_cfg.get("mc_blend_weight", 0.35))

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
                        reg_alpha=1.5,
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
                        min_child_weight=int(ens_cfg.get("xgb_min_child_weight", 18)),
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        self.prob_weights: tuple[float, float, float] = (0.34, 0.38, 0.28)
        self.calibrator = TemperatureCalibrator(reg_strength=0.015)
        self.margin_std: float = float(config.get("simulation", {}).get("team_std_base", 10.6)) * 1.25

    def _select_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        work = derive_sport_features(df, self.sport)
        requested = list(self.config.get("features", []))
        cols = [c for c in requested if c in work.columns]
        if not cols:
            raise ValueError(f"None of the configured features for {self.model_version} exist in dataset.")
        return work, cols

    def fit(self, df_train: pd.DataFrame) -> "ConfigurableEnsemble":
        work, cols = self._select_features(df_train)
        self.feature_cols = cols
        x = work[cols].to_numpy(dtype=np.float64)
        y_win = work["home_win"].to_numpy(dtype=np.int64)
        y_margin = work["margin_home"].to_numpy(dtype=np.float64)
        y_total = work["total_points"].to_numpy(dtype=np.float64)

        if len(work) >= 160:
            tscv = TimeSeriesSplit(n_splits=3)
            oof_s, oof_l, oof_x, oof_y = [], [], [], []
            for tr_idx, va_idx in tscv.split(x):
                if len(tr_idx) < 60 or len(np.unique(y_win[tr_idx])) < 2:
                    continue
                self.win_linear.fit(x[tr_idx], y_win[tr_idx])
                self.win_xgb.fit(x[tr_idx], y_win[tr_idx])
                oof_s.append(np.clip(work["elo_prob_home"].to_numpy(dtype=np.float64)[va_idx], 0.02, 0.98))
                oof_l.append(np.clip(self.win_linear.predict_proba(x[va_idx])[:, 1], 0.02, 0.98))
                oof_x.append(np.clip(self.win_xgb.predict_proba(x[va_idx])[:, 1], 0.02, 0.98))
                oof_y.append(y_win[va_idx])

            if oof_y:
                ps, pl, px = np.concatenate(oof_s), np.concatenate(oof_l), np.concatenate(oof_x)
                yv = np.concatenate(oof_y).astype(np.float64)
                ls, ll, lx = _logit(ps), _logit(pl), _logit(px)

                def stack_loss(w: np.ndarray) -> float:
                    wn = w / np.sum(w)
                    comb = np.clip(_sigmoid(wn[0] * ls + wn[1] * ll + wn[2] * lx), 1e-6, 1.0 - 1e-6)
                    nll = -float(np.mean(yv * np.log(comb) + (1.0 - yv) * np.log(1.0 - comb)))
                    return nll + 0.008 * float(np.sum((wn - np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])) ** 2))

                res = minimize(stack_loss, x0=np.array([0.34, 0.38, 0.28]), bounds=[(0.05, 0.80)] * 3, method="L-BFGS-B")
                w_opt = res.x / np.sum(res.x)
                self.prob_weights = (round(float(w_opt[0]), 4), round(float(w_opt[1]), 4), round(float(w_opt[2]), 4))
                self.calibrator.fit(_sigmoid(w_opt[0] * ls + w_opt[1] * ll + w_opt[2] * lx), yv.astype(int))

        self.win_linear.fit(x, y_win)
        self.win_xgb.fit(x, y_win)
        self.margin_ridge.fit(x, y_margin)
        self.margin_xgb.fit(x, y_margin)
        self.total_ridge.fit(x, y_total)
        self.total_xgb.fit(x, y_total)

        pred_m = 0.60 * self.margin_ridge.predict(x) + 0.40 * self.margin_xgb.predict(x)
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

        ws, wl, wx = self.prob_weights
        raw_prob = np.clip(_sigmoid(ws * _logit(p_struct) + wl * _logit(p_lin) + wx * _logit(p_xgb)), 0.01, 0.99)
        cal_prob = self.calibrator.transform(raw_prob)

        pred_margin = 0.20 * work["ridge_margin_home"].to_numpy(dtype=np.float64) + 0.55 * self.margin_ridge.predict(x) + 0.25 * self.margin_xgb.predict(x)
        pred_total = 0.20 * work["ridge_total_exp"].to_numpy(dtype=np.float64) + 0.55 * self.total_ridge.predict(x) + 0.25 * self.total_xgb.predict(x)
        exp_home = 0.5 * (pred_total + pred_margin)
        exp_away = 0.5 * (pred_total - pred_margin)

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
                sim = simulate_nfl_game(eh, ea, spread_lines_home=(), total_lines=(), n_sims=mc_sims_per_game, seed=int(idx_r) + 11)
            else:
                sim = simulate_nhl_game(max(1.3, eh - 0.13), max(1.3, ea - 0.13), total_lines=(), puck_lines_home=(), n_sims=mc_sims_per_game, seed=int(idx_r) + 11)
            mc_probs.append(float(sim["home_win_prob"]))

        preds["prob_mc_sim"] = mc_probs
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

    return {
        "model_version": config["model_version"],
        "sport": sport,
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
