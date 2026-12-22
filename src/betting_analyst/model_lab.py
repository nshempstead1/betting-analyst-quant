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
from scipy.stats import norm as scipy_norm, t as scipy_t
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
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
        if {"pace_ridge_home", "pace_ridge_away", "ortg_ridge_home", "ortg_ridge_away"}.issubset(work.columns):
            exp_p_r = 0.5 * (work["pace_ridge_home"] + work["pace_ridge_away"])
            work["pace_ridge_expected"] = exp_p_r
            work["pace_x_ortg_home_exp"] = exp_p_r * (work["ortg_ridge_home"] / 100.0)
            work["pace_x_ortg_away_exp"] = exp_p_r * (work["ortg_ridge_away"] / 100.0)
            work["pace_x_ortg_total_exp"] = work["pace_x_ortg_home_exp"] + work["pace_x_ortg_away_exp"]
            work["pace_x_ortg_margin_exp"] = work["pace_x_ortg_home_exp"] - work["pace_x_ortg_away_exp"]
            if {"cur_ortg_ridge_home", "cur_ortg_ridge_away"}.issubset(work.columns):
                work["cur_pace_x_ortg_margin_exp"] = exp_p_r * ((work["cur_ortg_ridge_home"] - work["cur_ortg_ridge_away"]) / 100.0)
            if {"closeness_ortg_home", "closeness_ortg_away"}.issubset(work.columns):
                work["closeness_pace_x_ortg_margin_exp"] = exp_p_r * ((work["closeness_ortg_home"] - work["closeness_ortg_away"]) / 100.0)
        if {"home_venue_hca", "neutral_site"}.issubset(work.columns):
            work["venue_hca_active"] = (1.0 - work["neutral_site"]) * work["home_venue_hca"]
        if {"home_ftr_hca", "neutral_site"}.issubset(work.columns):
            work["ftr_hca_active"] = (1.0 - work["neutral_site"]) * work["home_ftr_hca"]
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
        if {"home_rot_gmsc_pre", "away_rot_gmsc_pre"}.issubset(work.columns):
            work["rot_gmsc_diff_home"] = work["home_rot_gmsc_pre"] - work["away_rot_gmsc_pre"]
        if {"home_rot_missed_pts_pre", "away_rot_missed_pts_pre"}.issubset(work.columns):
            # Positive = away team missing more rotation impact than home team
            work["rot_missed_edge_home"] = work["away_rot_missed_pts_pre"] - work["home_rot_missed_pts_pre"]
            work["rot_missed_pts_sum"] = work["home_rot_missed_pts_pre"] + work["away_rot_missed_pts_pre"]
        if {"home_rot_continuity_pre", "away_rot_continuity_pre"}.issubset(work.columns):
            work["rot_continuity_diff_home"] = work["home_rot_continuity_pre"] - work["away_rot_continuity_pre"]
        if {"home_rot_top2_gmsc_pre", "away_rot_top2_gmsc_pre"}.issubset(work.columns):
            work["rot_top2_diff_home"] = work["home_rot_top2_gmsc_pre"] - work["away_rot_top2_gmsc_pre"]
        if {"ortg_ridge_home", "ortg_ridge_away"}.issubset(work.columns):
            work["ortg_ridge_sum"] = work["ortg_ridge_home"] + work["ortg_ridge_away"]
            if "expected_pace" in work.columns and "pace_x_ortg_total_exp" not in work.columns:
                work["pace_x_ortg_total_exp"] = (work["ortg_ridge_home"] + work["ortg_ridge_away"]) * work["expected_pace"] / 100.0
        if {"home_pace_short", "away_pace_short"}.issubset(work.columns):
            work["pace_short_expected"] = 0.5 * (work["home_pace_short"] + work["away_pace_short"])
        if {"home_fg3a_rate_ewma", "away_fg3a_rate_ewma"}.issubset(work.columns):
            work["fg3a_rate_sum"] = work["home_fg3a_rate_ewma"] + work["away_fg3a_rate_ewma"]
        if {"home_ftr_ewma", "away_ftr_ewma"}.issubset(work.columns):
            work["ftr_sum"] = work["home_ftr_ewma"] + work["away_ftr_ewma"]
        if {"home_ortg_short", "away_ortg_short", "home_drtg_short", "away_drtg_short"}.issubset(work.columns):
            work["ortg_drtg_short_sum"] = (
                work["home_ortg_short"] + work["away_ortg_short"] + work["home_drtg_short"] + work["away_drtg_short"]
            )
        if {"cur_ortg_ridge_home", "cur_ortg_ridge_away"}.issubset(work.columns):
            work["cur_ortg_ridge_sum"] = work["cur_ortg_ridge_home"] + work["cur_ortg_ridge_away"]
            if "pace_ridge_expected" in work.columns:
                work["cur_pace_x_ortg_total_exp"] = work["pace_ridge_expected"] * work["cur_ortg_ridge_sum"] / 100.0
        if {"pace_ridge_home", "pace_ridge_away"}.issubset(work.columns) and "pace_ridge_expected" not in work.columns:
            work["pace_ridge_expected"] = 0.5 * (work["pace_ridge_home"] + work["pace_ridge_away"])
        if {"sd_ortg_ridge_home", "sd_ortg_ridge_away", "pace_ridge_expected"}.issubset(work.columns):
            work["sd_pace_x_ortg_total"] = (
                work["pace_ridge_expected"] * (work["sd_ortg_ridge_home"] + work["sd_ortg_ridge_away"]) / 100.0
            )
            work["sd_pace_x_ortg_margin"] = (
                work["pace_ridge_expected"] * (work["sd_ortg_ridge_home"] - work["sd_ortg_ridge_away"]) / 100.0
            )
        if {"home_efg_pct_ewma", "away_efg_pct_ewma", "home_opp_efg_pct_ewma", "away_opp_efg_pct_ewma"}.issubset(work.columns):
            work["efg_sum"] = (
                work["home_efg_pct_ewma"]
                + work["away_efg_pct_ewma"]
                + work["home_opp_efg_pct_ewma"]
                + work["away_opp_efg_pct_ewma"]
            )
        if {"home_tov_pct_ewma", "away_tov_pct_ewma", "home_opp_tov_pct_ewma", "away_opp_tov_pct_ewma"}.issubset(work.columns):
            work["tov_sum"] = (
                work["home_tov_pct_ewma"]
                + work["away_tov_pct_ewma"]
                + work["home_opp_tov_pct_ewma"]
                + work["away_opp_tov_pct_ewma"]
            )
        if {"home_orb_pct_ewma", "away_orb_pct_ewma"}.issubset(work.columns):
            work["orb_sum"] = work["home_orb_pct_ewma"] + work["away_orb_pct_ewma"]
    elif s == "NFL":
        if {"home_off_epa_play_ewma", "home_def_epa_allowed_ewma", "away_off_epa_play_ewma", "away_def_epa_allowed_ewma"}.issubset(work.columns):
            work["epa_net_edge_home"] = (work["home_off_epa_play_ewma"] - work["home_def_epa_allowed_ewma"]) - (
                work["away_off_epa_play_ewma"] - work["away_def_epa_allowed_ewma"]
            )
            work["epa_scoring_env_sum"] = (
                work["home_off_epa_play_ewma"]
                + work["away_off_epa_play_ewma"]
                + work["home_def_epa_allowed_ewma"]
                + work["away_def_epa_allowed_ewma"]
            )
        if {"home_clean_off_epa_ewma", "home_def_clean_epa_ewma", "away_clean_off_epa_ewma", "away_def_clean_epa_ewma"}.issubset(work.columns):
            work["clean_epa_net_edge_home"] = (work["home_clean_off_epa_ewma"] - work["home_def_clean_epa_ewma"]) - (
                work["away_clean_off_epa_ewma"] - work["away_def_clean_epa_ewma"]
            )
        if {"home_clean_pass_epa_ewma", "home_def_clean_pass_epa_ewma", "away_clean_pass_epa_ewma", "away_def_clean_pass_epa_ewma"}.issubset(work.columns):
            work["clean_pass_epa_net_edge_home"] = (work["home_clean_pass_epa_ewma"] - work["home_def_clean_pass_epa_ewma"]) - (
                work["away_clean_pass_epa_ewma"] - work["away_def_clean_pass_epa_ewma"]
            )
            work["clean_pass_epa_sum"] = (
                work["home_clean_pass_epa_ewma"]
                + work["away_clean_pass_epa_ewma"]
                + work["home_def_clean_pass_epa_ewma"]
                + work["away_def_clean_pass_epa_ewma"]
            )
        if {"home_clean_cpoe_ewma", "home_def_clean_cpoe_ewma", "away_clean_cpoe_ewma", "away_def_clean_cpoe_ewma"}.issubset(work.columns):
            work["clean_cpoe_net_edge_home"] = (work["home_clean_cpoe_ewma"] - work["home_def_clean_cpoe_ewma"]) - (
                work["away_clean_cpoe_ewma"] - work["away_def_clean_cpoe_ewma"]
            )
        if {"pass_epa_ridge_home", "pass_epa_ridge_away"}.issubset(work.columns):
            work["pass_epa_ridge_sum"] = work["pass_epa_ridge_home"] + work["pass_epa_ridge_away"]
        if {"home_pass_epa_play_ewma", "home_def_pass_epa_allowed_ewma", "away_pass_epa_play_ewma", "away_def_pass_epa_allowed_ewma"}.issubset(work.columns):
            work["pass_epa_net_edge_home"] = (work["home_pass_epa_play_ewma"] - work["home_def_pass_epa_allowed_ewma"]) - (
                work["away_pass_epa_play_ewma"] - work["away_def_pass_epa_allowed_ewma"]
            )
        if {"home_rush_epa_play_ewma", "home_def_rush_epa_allowed_ewma", "away_rush_epa_play_ewma", "away_def_rush_epa_allowed_ewma"}.issubset(work.columns):
            work["rush_epa_net_edge_home"] = (work["home_rush_epa_play_ewma"] - work["home_def_rush_epa_allowed_ewma"]) - (
                work["away_rush_epa_play_ewma"] - work["away_def_rush_epa_allowed_ewma"]
            )
        if {"home_early_down_epa_ewma", "home_def_early_down_epa_ewma", "away_early_down_epa_ewma", "away_def_early_down_epa_ewma"}.issubset(work.columns):
            work["early_down_epa_net_edge_home"] = (work["home_early_down_epa_ewma"] - work["home_def_early_down_epa_ewma"]) - (
                work["away_early_down_epa_ewma"] - work["away_def_early_down_epa_ewma"]
            )
            work["early_down_epa_sum"] = (
                work["home_early_down_epa_ewma"]
                + work["away_early_down_epa_ewma"]
                + work["home_def_early_down_epa_ewma"]
                + work["away_def_early_down_epa_ewma"]
            )
        if {"home_pbp_success_rate_ewma", "home_def_pbp_success_rate_ewma", "away_pbp_success_rate_ewma", "away_def_pbp_success_rate_ewma"}.issubset(work.columns):
            work["pbp_success_net_edge_home"] = (work["home_pbp_success_rate_ewma"] - work["home_def_pbp_success_rate_ewma"]) - (
                work["away_pbp_success_rate_ewma"] - work["away_def_pbp_success_rate_ewma"]
            )
        if {"home_explosive_rate_ewma", "home_def_explosive_rate_ewma", "away_explosive_rate_ewma", "away_def_explosive_rate_ewma"}.issubset(work.columns):
            work["explosive_net_edge_home"] = (work["home_explosive_rate_ewma"] - work["home_def_explosive_rate_ewma"]) - (
                work["away_explosive_rate_ewma"] - work["away_def_explosive_rate_ewma"]
            )
            work["explosive_rate_sum"] = (
                work["home_explosive_rate_ewma"]
                + work["away_explosive_rate_ewma"]
                + work["home_def_explosive_rate_ewma"]
                + work["away_def_explosive_rate_ewma"]
            )
        if {"home_rz_td_rate_ewma", "away_rz_td_rate_ewma"}.issubset(work.columns):
            work["rz_td_diff_home"] = work["home_rz_td_rate_ewma"] - work["away_rz_td_rate_ewma"]
            work["rz_td_rate_sum"] = work["home_rz_td_rate_ewma"] + work["away_rz_td_rate_ewma"]
        if {"home_st_epa_game_ewma", "away_st_epa_game_ewma"}.issubset(work.columns):
            work["st_epa_diff_home"] = work["home_st_epa_game_ewma"] - work["away_st_epa_game_ewma"]
        if {"home_neutral_pass_rate_ewma", "away_neutral_pass_rate_ewma"}.issubset(work.columns):
            work["neutral_pass_rate_sum"] = work["home_neutral_pass_rate_ewma"] + work["away_neutral_pass_rate_ewma"]
        if {"home_qb_value_pre", "away_qb_value_pre"}.issubset(work.columns):
            work["qb_value_sum"] = work["home_qb_value_pre"] + work["away_qb_value_pre"]
        if {"epa_ridge_home", "epa_ridge_away"}.issubset(work.columns):
            work["epa_ridge_sum"] = work["epa_ridge_home"] + work["epa_ridge_away"]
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
            if "neutral_pass_rate_sum" in work.columns:
                work["wind_x_pass_rate"] = (1.0 - work["is_dome"]) * work["wind_mph"] * work["neutral_pass_rate_sum"]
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
    elif s == "NHL":
        if {"home_shot_share_ewma", "away_shot_share_ewma"}.issubset(work.columns):
            work["shot_share_diff_home"] = work["home_shot_share_ewma"] - work["away_shot_share_ewma"]
        if {"home_shot_share_short", "away_shot_share_short"}.issubset(work.columns):
            work["shot_share_short_diff"] = work["home_shot_share_short"] - work["away_shot_share_short"]
        if {"home_fenwick_share_ewma", "away_fenwick_share_ewma"}.issubset(work.columns):
            work["fenwick_share_diff_home"] = work["home_fenwick_share_ewma"] - work["away_fenwick_share_ewma"]
        if {"home_corsi_close_ewma", "away_corsi_close_ewma"}.issubset(work.columns):
            work["corsi_close_diff_home"] = work["home_corsi_close_ewma"] - work["away_corsi_close_ewma"]
        if {"home_pdo_5v5_ewma", "away_pdo_5v5_ewma"}.issubset(work.columns):
            work["pdo_5v5_diff_home"] = work["home_pdo_5v5_ewma"] - work["away_pdo_5v5_ewma"]
        if {"home_goalie_gsax_pre", "away_goalie_gsax_pre"}.issubset(work.columns):
            work["goalie_gsax_diff_home"] = work["home_goalie_gsax_pre"] - work["away_goalie_gsax_pre"]
            work["goalie_gsax_sum"] = work["home_goalie_gsax_pre"] + work["away_goalie_gsax_pre"]
        if {"home_goal_diff_ewma", "away_goal_diff_ewma"}.issubset(work.columns):
            work["goal_diff_edge_home"] = work["home_goal_diff_ewma"] - work["away_goal_diff_ewma"]
        if {"home_goal_diff_short", "away_goal_diff_short"}.issubset(work.columns):
            work["goal_diff_short_edge"] = work["home_goal_diff_short"] - work["away_goal_diff_short"]
        if {"home_sv_pct_short", "away_sv_pct_short"}.issubset(work.columns):
            work["sv_pct_short_diff"] = work["home_sv_pct_short"] - work["away_sv_pct_short"]
        if {"home_pdo_ewma", "away_pdo_ewma"}.issubset(work.columns):
            work["pdo_luck_diff_home"] = work["home_pdo_ewma"] - work["away_pdo_ewma"]
            work["pdo_sum"] = work["home_pdo_ewma"] + work["away_pdo_ewma"]
        if {"home_pdo_short", "away_pdo_short"}.issubset(work.columns):
            work["pdo_short_diff"] = work["home_pdo_short"] - work["away_pdo_short"]
        if {"home_pp_pct_ewma", "away_pp_pct_ewma", "home_pk_pct_ewma", "away_pk_pct_ewma"}.issubset(work.columns):
            work["pp_vs_pk_total"] = (work["home_pp_pct_ewma"] - work["away_pk_pct_ewma"]) + (
                work["away_pp_pct_ewma"] - work["home_pk_pct_ewma"]
            )
        if {"shots_ridge_home", "shots_ridge_away"}.issubset(work.columns):
            work["shots_expected_total"] = work["shots_ridge_home"] + work["shots_ridge_away"]
        if {"xg_ridge_home", "xg_ridge_away"}.issubset(work.columns):
            work["xg_ridge_margin_home"] = work["xg_ridge_home"] - work["xg_ridge_away"]
            work["xg_ridge_total_exp"] = work["xg_ridge_home"] + work["xg_ridge_away"]
        if {"home_xg_diff_ewma", "away_xg_diff_ewma"}.issubset(work.columns):
            work["xg_diff_edge_home"] = work["home_xg_diff_ewma"] - work["away_xg_diff_ewma"]
        if {"home_xg_share_5v5_ewma", "away_xg_share_5v5_ewma"}.issubset(work.columns):
            work["xg_share_5v5_diff"] = work["home_xg_share_5v5_ewma"] - work["away_xg_share_5v5_ewma"]
        if {"home_hdxg_share_5v5_ewma", "away_hdxg_share_5v5_ewma"}.issubset(work.columns):
            work["hdxg_share_5v5_diff"] = work["home_hdxg_share_5v5_ewma"] - work["away_hdxg_share_5v5_ewma"]
        if {"home_hdxg_diff_ewma", "away_hdxg_diff_ewma"}.issubset(work.columns):
            work["hdxg_diff_edge_home"] = work["home_hdxg_diff_ewma"] - work["away_hdxg_diff_ewma"]
        if {"home_xg_for_ewma", "away_xg_against_ewma", "away_xg_for_ewma", "home_xg_against_ewma"}.issubset(work.columns):
            work["xg_total_ewma"] = 0.5 * (
                work["home_xg_for_ewma"]
                + work["away_xg_against_ewma"]
                + work["away_xg_for_ewma"]
                + work["home_xg_against_ewma"]
            )
        if {"home_goals_above_xg_ewma", "home_gsax_team_xg_ewma", "away_goals_above_xg_ewma", "away_gsax_team_xg_ewma"}.issubset(work.columns):
            work["xg_luck_diff_home"] = (work["home_goals_above_xg_ewma"] + work["home_gsax_team_xg_ewma"]) - (
                work["away_goals_above_xg_ewma"] + work["away_gsax_team_xg_ewma"]
            )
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


class _BlendedTreePipe:
    """Blend an XGBoost Pipeline with a HistGradientBoosting Pipeline for tree-family ensemble diversity."""

    def __init__(self, primary: Pipeline, secondary: Pipeline, secondary_weight: float) -> None:
        self.primary = primary
        self.secondary = secondary
        self.w_sec = float(np.clip(secondary_weight, 0.0, 0.9))
        self.w_pri = 1.0 - self.w_sec
        self.named_steps = primary.named_steps

    def fit(self, x: np.ndarray, y: np.ndarray, **kwargs: Any) -> "_BlendedTreePipe":
        sw = None
        for k, v in kwargs.items():
            if k.endswith("__sample_weight"):
                sw = v
        self.primary.fit(x, y, **kwargs)
        if sw is not None:
            self.secondary.fit(x, y, est__sample_weight=sw)
        else:
            self.secondary.fit(x, y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.w_pri * self.primary.predict_proba(x) + self.w_sec * self.secondary.predict_proba(x)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.w_pri * self.primary.predict(x) + self.w_sec * self.secondary.predict(x)


class ConfigurableEnsemble:
    """Config-driven 3/4-pillar stacked ensemble (Structural Elo/Ridge + Linear/RidgeCV + XGBoost/HistGBT + optional Margin-Implied Prob)."""

    def __init__(self, config: dict[str, Any], random_state: int = 42) -> None:
        self.config = config
        self.model_version = str(config["model_version"])
        self.sport = str(config["sport"]).strip().upper()
        self.random_state = random_state

        ens_cfg = config.get("ensemble", {})
        self.feature_cols: list[str] = []
        self.total_feature_cols: list[str] = []
        self.mc_blend_weight: float = float(ens_cfg.get("mc_blend_weight", 0.35))
        self.use_margin_prob_pillar: bool = bool(ens_cfg.get("use_margin_prob_pillar", False))
        self.margin_prob_df: float | None = (
            float(ens_cfg["margin_prob_df"]) if ens_cfg.get("margin_prob_df") is not None else None
        )
        self.hgb_blend_weight: float = float(ens_cfg.get("hgb_blend_weight", 0.0))
        self.sample_decay_half_life: float = float(ens_cfg.get("sample_decay_half_life", 0.0))
        self.margin_clip_sigma: float = float(ens_cfg.get("margin_clip_sigma", 0.0))
        self.opt_score_weights: bool = bool(ens_cfg.get("opt_score_weights", False))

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
        self.win_xgb: Any = Pipeline(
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
                ("reg", RidgeCV(alphas=alphas, cv=TimeSeriesSplit(n_splits=4), scoring="neg_mean_squared_error")),
            ]
        )
        self.margin_xgb: Any = Pipeline(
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
                ("reg", RidgeCV(alphas=alphas, cv=TimeSeriesSplit(n_splits=4), scoring="neg_mean_squared_error")),
            ]
        )
        self.total_xgb: Any = Pipeline(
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
        if self.hgb_blend_weight > 0.0:
            hgb_depth = int(ens_cfg.get("hgb_max_depth", ens_cfg.get("xgb_max_depth", 2)))
            hgb_iter = int(ens_cfg.get("hgb_max_iter", 150))
            hgb_lr = float(ens_cfg.get("hgb_learning_rate", 0.025))
            hgb_l2 = float(ens_cfg.get("hgb_l2_regularization", 25.0))
            hgb_leaf = int(ens_cfg.get("hgb_min_samples_leaf", 30))
            hgb_clf = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "est",
                        HistGradientBoostingClassifier(
                            max_iter=hgb_iter,
                            max_depth=hgb_depth,
                            learning_rate=hgb_lr,
                            l2_regularization=hgb_l2,
                            min_samples_leaf=hgb_leaf,
                            random_state=random_state,
                        ),
                    ),
                ]
            )
            hgb_reg_m = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "est",
                        HistGradientBoostingRegressor(
                            max_iter=hgb_iter,
                            max_depth=hgb_depth,
                            learning_rate=hgb_lr,
                            l2_regularization=hgb_l2,
                            min_samples_leaf=hgb_leaf,
                            random_state=random_state,
                        ),
                    ),
                ]
            )
            hgb_reg_t = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "est",
                        HistGradientBoostingRegressor(
                            max_iter=hgb_iter,
                            max_depth=hgb_depth,
                            learning_rate=hgb_lr,
                            l2_regularization=hgb_l2,
                            min_samples_leaf=hgb_leaf,
                            random_state=random_state,
                        ),
                    ),
                ]
            )
            self.win_xgb = _BlendedTreePipe(self.win_xgb, hgb_clf, self.hgb_blend_weight)
            self.margin_xgb = _BlendedTreePipe(self.margin_xgb, hgb_reg_m, self.hgb_blend_weight)
            self.total_xgb = _BlendedTreePipe(self.total_xgb, hgb_reg_t, self.hgb_blend_weight)
        self.prob_weights: tuple[float, ...] = (0.25, 0.25, 0.20, 0.30) if self.use_margin_prob_pillar else (0.34, 0.38, 0.28)
        self.margin_weights: tuple[float, float, float] = (0.20, 0.55, 0.25)
        self.total_weights: tuple[float, float, float] = (0.20, 0.55, 0.25)
        self.calibrator = TemperatureCalibrator(reg_strength=float(ens_cfg.get("cal_reg_strength", 0.015)))
        sim_cfg = config.get("simulation", {})
        self.margin_std: float = float(sim_cfg.get("team_std_base", 10.6)) * 1.25
        self.total_std: float = float(sim_cfg.get("team_std_base", 10.6)) * 1.55
        self.sim_team_std: float | None = None
        self.sim_score_corr: float | None = None
        self.spread_cal_temp: float = float(sim_cfg.get("spread_cal_temp", 0.85))
        self.total_cal_temp: float = float(sim_cfg.get("total_cal_temp", 0.85))

    def _select_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
        work = derive_sport_features(df, self.sport)
        requested = list(self.config.get("features", []))
        req_tot = list(self.config.get("total_features") or [])
        all_req = requested + req_tot
        if (
            len(work) >= 2
            and any(str(c).startswith("kalman_") and c not in work.columns for c in all_req)
            and {"home_team", "away_team", "home_score", "away_score"}.issubset(work.columns)
        ):
            from betting_analyst.ncaab_challengers import compute_sport_kalman_features

            work, _ = compute_sport_kalman_features(work, self.sport, overrides=self.config.get("kalman"))
        if (
            len(work) >= 2
            and any(str(c).startswith("k3_") and c not in work.columns for c in all_req)
            and {"home_team", "away_team", "home_score", "away_score"}.issubset(work.columns)
        ):
            from betting_analyst.ncaab_challengers import compute_3sig_kalman_features

            work, _ = compute_3sig_kalman_features(work, self.sport, overrides=self.config.get("k3_kalman"))
        cols = [c for c in requested if c in work.columns]
        if not cols:
            raise ValueError(f"None of the configured features for {self.model_version} exist in dataset.")
        tot_cols = [c for c in req_tot if c in work.columns] if req_tot else list(cols)
        if not tot_cols:
            tot_cols = list(cols)
        return work, cols, tot_cols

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

    @staticmethod
    def _fit_line_temperature(raw_probs: np.ndarray, outcomes: np.ndarray, prior_temp: float = 0.65, reg: float = 0.02) -> float:
        """Fit 1-parameter temperature scaling on spread/total cover logits to curb overconfidence vs closing lines."""
        if len(raw_probs) < 40 or len(np.unique(outcomes)) < 2:
            return prior_temp
        logits = _logit(np.clip(raw_probs, 0.02, 0.98))
        y = outcomes.astype(np.float64)

        def nll_fn(params: np.ndarray) -> float:
            t = float(params[0])
            q = np.clip(_sigmoid(t * logits), 1e-6, 1.0 - 1e-6)
            nll = -float(np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))
            return nll + reg * ((t - prior_temp) ** 2)

        res = minimize(nll_fn, x0=np.array([prior_temp]), bounds=[(0.12, 1.10)], method="L-BFGS-B")
        return round(float(res.x[0]), 4)

    def fit(self, df_train: pd.DataFrame) -> "ConfigurableEnsemble":
        work, cols, tot_cols = self._select_features(df_train)
        self.feature_cols = cols
        self.total_feature_cols = tot_cols
        x = work[cols].to_numpy(dtype=np.float64)
        x_tot = x if tot_cols == cols else work[tot_cols].to_numpy(dtype=np.float64)
        y_win = work["home_win"].to_numpy(dtype=np.int64)
        y_margin = work["margin_home"].to_numpy(dtype=np.float64)
        y_total = work["total_points"].to_numpy(dtype=np.float64)
        r_margin_struct = work["ridge_margin_home"].to_numpy(dtype=np.float64)
        r_total_struct = work["ridge_total_exp"].to_numpy(dtype=np.float64)
        has_mkt_sp = "market_spread_home" in work.columns and work["market_spread_home"].notna().sum() >= 60
        has_mkt_tot = "market_total" in work.columns and work["market_total"].notna().sum() >= 60
        mkt_sp_arr = work["market_spread_home"].to_numpy(dtype=np.float64) if has_mkt_sp else None
        mkt_tot_arr = work["market_total"].to_numpy(dtype=np.float64) if has_mkt_tot else None

        oof_margin_std: float | None = None
        oof_total_std: float | None = None

        if len(work) >= 160:
            # Strict chronological 4-fold split: Folds 0-2 fit stacking weights; Fold 3 (strictly future) fits calibration!
            n_splits = 4 if len(work) >= 260 else 3
            tscv = TimeSeriesSplit(n_splits=n_splits)
            fold_records: list[dict[str, np.ndarray]] = []
            for tr_idx, va_idx in tscv.split(x):
                if len(tr_idx) < 60 or len(np.unique(y_win[tr_idx])) < 2:
                    continue
                sw_tr = self._compute_sample_weights(len(tr_idx))
                self._fit_pipe(self.win_linear, "clf", x[tr_idx], y_win[tr_idx], sw_tr)
                self._fit_pipe(self.win_xgb, "clf", x[tr_idx], y_win[tr_idx], sw_tr)
                ym_tr = self._damp_margin_target(y_margin[tr_idx])
                self._fit_pipe(self.margin_ridge, "reg", x[tr_idx], ym_tr, sw_tr)
                self._fit_pipe(self.margin_xgb, "reg", x[tr_idx], ym_tr, sw_tr)
                self._fit_pipe(self.total_ridge, "reg", x_tot[tr_idx], y_total[tr_idx], sw_tr)
                self._fit_pipe(self.total_xgb, "reg", x_tot[tr_idx], y_total[tr_idx], sw_tr)

                rec: dict[str, np.ndarray] = {
                    "ps": np.clip(work["elo_prob_home"].to_numpy(dtype=np.float64)[va_idx], 0.02, 0.98),
                    "pl": np.clip(self.win_linear.predict_proba(x[va_idx])[:, 1], 0.02, 0.98),
                    "px": np.clip(self.win_xgb.predict_proba(x[va_idx])[:, 1], 0.02, 0.98),
                    "y": y_win[va_idx],
                    "ms": r_margin_struct[va_idx],
                    "mr": self.margin_ridge.predict(x[va_idx]),
                    "mx": self.margin_xgb.predict(x[va_idx]),
                    "my": y_margin[va_idx],
                    "ts": r_total_struct[va_idx],
                    "tr": self.total_ridge.predict(x_tot[va_idx]),
                    "tx": self.total_xgb.predict(x_tot[va_idx]),
                    "ty": y_total[va_idx],
                }
                if mkt_sp_arr is not None:
                    rec["mkt_sp"] = mkt_sp_arr[va_idx]
                if mkt_tot_arr is not None:
                    rec["mkt_tot"] = mkt_tot_arr[va_idx]
                fold_records.append(rec)

            if fold_records:
                # Separate chronological blocks: earlier blocks for stacking, final future block for calibration
                if len(fold_records) >= 3:
                    stack_folds = fold_records[:-1]
                    cal_folds = [fold_records[-1]]
                else:
                    stack_folds = fold_records
                    cal_folds = fold_records

                def _cat(folds: list[dict[str, np.ndarray]], key: str) -> np.ndarray:
                    return np.concatenate([f[key] for f in folds])

                # 1. Fit margin/total stacking weights strictly on stack_folds
                m_mat_st = np.column_stack([_cat(stack_folds, "ms"), _cat(stack_folds, "mr"), _cat(stack_folds, "mx")])
                my_st = _cat(stack_folds, "my")
                t_mat_st = np.column_stack([_cat(stack_folds, "ts"), _cat(stack_folds, "tr"), _cat(stack_folds, "tx")])
                ty_st = _cat(stack_folds, "ty")

                if self.opt_score_weights:
                    self.margin_weights = self._optimize_convex_reg(m_mat_st, my_st, (0.20, 0.55, 0.25))
                    self.total_weights = self._optimize_convex_reg(t_mat_st, ty_st, (0.20, 0.55, 0.25))

                # Evaluate margin/total residuals across ALL OOF folds (low-variance covariance estimate)
                m_mat_all = np.column_stack([_cat(fold_records, "ms"), _cat(fold_records, "mr"), _cat(fold_records, "mx")])
                my_all = _cat(fold_records, "my")
                t_mat_all = np.column_stack([_cat(fold_records, "ts"), _cat(fold_records, "tr"), _cat(fold_records, "tx")])
                ty_all = _cat(fold_records, "ty")

                oof_m_st = m_mat_st @ np.array(self.margin_weights, dtype=np.float64)
                sd_m_st = float(np.std(my_st - oof_m_st))
                oof_m_all = m_mat_all @ np.array(self.margin_weights, dtype=np.float64)
                oof_t_all = t_mat_all @ np.array(self.total_weights, dtype=np.float64)
                sd_m_all = float(np.std(my_all - oof_m_all))
                sd_t_all = float(np.std(ty_all - oof_t_all))

                if math.isfinite(sd_m_all) and sd_m_all > 0.5:
                    oof_margin_std = sd_m_all
                if math.isfinite(sd_t_all) and sd_t_all > 0.5:
                    oof_total_std = sd_t_all

                # Exact OOS score-distribution variance & correlation for NBA/NFL/NCAAB MC simulator
                if self.sport in {"NFL", "NBA", "NCAAB"} and oof_margin_std and oof_total_std:
                    var_m = oof_margin_std ** 2
                    var_t = oof_total_std ** 2
                    t_std_est = math.sqrt(max(1.0, (var_m + var_t) / 4.0))
                    corr_est = float(np.clip((var_t - var_m) / max(1e-6, var_t + var_m), 0.04, 0.42))
                    # Bound within realistic sport priors to guard against tiny-sample noise
                    lo_s, hi_s = (7.5, 13.5) if self.sport == "NFL" else (8.5, 14.5)
                    self.sim_team_std = round(float(np.clip(t_std_est, lo_s, hi_s)), 3)
                    self.sim_score_corr = round(corr_est, 4)

                # 2. Fit probability stacking weights strictly on stack_folds
                ps_st, pl_st, px_st = _cat(stack_folds, "ps"), _cat(stack_folds, "pl"), _cat(stack_folds, "px")
                yv_st = _cat(stack_folds, "y").astype(np.float64)
                ls_st, ll_st, lx_st = _logit(ps_st), _logit(pl_st), _logit(px_st)

                ps_cal, pl_cal, px_cal = _cat(cal_folds, "ps"), _cat(cal_folds, "pl"), _cat(cal_folds, "px")
                yv_cal = _cat(cal_folds, "y").astype(np.int64)
                ls_cal, ll_cal, lx_cal = _logit(ps_cal), _logit(pl_cal), _logit(px_cal)

                stack_reg = 0.020 if len(yv_st) < 650 else 0.008
                cal_base_reg = float(self.config.get("ensemble", {}).get("cal_reg_strength", 0.015))
                self.calibrator.reg_strength = max(cal_base_reg, 12.0 / max(40, len(yv_cal))) if len(yv_cal) < 400 else cal_base_reg

                if self.use_margin_prob_pillar and math.isfinite(sd_m_st) and sd_m_st > 0.5:
                    pm_st = np.clip(self._margin_cdf(oof_m_st / sd_m_st), 0.02, 0.98)
                    lm_st = _logit(pm_st)

                    def stack_loss4(w: np.ndarray) -> float:
                        wn = w / np.sum(w)
                        comb = np.clip(_sigmoid(wn[0] * ls_st + wn[1] * ll_st + wn[2] * lx_st + wn[3] * lm_st), 1e-6, 1.0 - 1e-6)
                        nll = -float(np.mean(yv_st * np.log(comb) + (1.0 - yv_st) * np.log(1.0 - comb)))
                        return nll + stack_reg * float(np.sum((wn - np.array([0.25, 0.25, 0.20, 0.30])) ** 2))

                    res = minimize(stack_loss4, x0=np.array([0.25, 0.25, 0.20, 0.30]), bounds=[(0.02, 0.80)] * 4, method="L-BFGS-B")
                    w_opt = res.x / np.sum(res.x)
                    self.prob_weights = tuple(round(float(v), 4) for v in w_opt)

                    # 3. Fit TemperatureCalibrator strictly on future cal_folds!
                    m_mat_cal = np.column_stack([_cat(cal_folds, "ms"), _cat(cal_folds, "mr"), _cat(cal_folds, "mx")])
                    oof_m_cal = m_mat_cal @ np.array(self.margin_weights, dtype=np.float64)
                    pm_cal = np.clip(self._margin_cdf(oof_m_cal / sd_m_st), 0.02, 0.98)
                    lm_cal = _logit(pm_cal)
                    cal_in = _sigmoid(w_opt[0] * ls_cal + w_opt[1] * ll_cal + w_opt[2] * lx_cal + w_opt[3] * lm_cal)
                    self.calibrator.fit(cal_in, yv_cal)
                else:
                    def stack_loss(w: np.ndarray) -> float:
                        wn = w / np.sum(w)
                        comb = np.clip(_sigmoid(wn[0] * ls_st + wn[1] * ll_st + wn[2] * lx_st), 1e-6, 1.0 - 1e-6)
                        nll = -float(np.mean(yv_st * np.log(comb) + (1.0 - yv_st) * np.log(1.0 - comb)))
                        return nll + stack_reg * float(np.sum((wn - np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])) ** 2))

                    res = minimize(stack_loss, x0=np.array([0.34, 0.38, 0.28]), bounds=[(0.05, 0.80)] * 3, method="L-BFGS-B")
                    w_opt = res.x / np.sum(res.x)
                    self.prob_weights = (round(float(w_opt[0]), 4), round(float(w_opt[1]), 4), round(float(w_opt[2]), 4))
                    cal_in = _sigmoid(w_opt[0] * ls_cal + w_opt[1] * ll_cal + w_opt[2] * lx_cal)
                    self.calibrator.fit(cal_in, yv_cal)

                # 4. Calibrate Spread & Total cover temperatures against historical closing lines when available!
                if has_mkt_sp and oof_margin_std:
                    sp_all = _cat(fold_records, "mkt_sp")
                    valid_sp = np.isfinite(sp_all) & (np.abs(my_all + sp_all) > 1e-6)
                    if valid_sp.sum() >= 50:
                        raw_sp_p = scipy_norm.cdf((oof_m_all[valid_sp] + sp_all[valid_sp]) / oof_margin_std)
                        sp_y = (my_all[valid_sp] + sp_all[valid_sp] > 0).astype(np.int64)
                        self.spread_cal_temp = self._fit_line_temperature(raw_sp_p, sp_y, prior_temp=0.45, reg=0.015)
                if has_mkt_tot and oof_total_std:
                    tot_all = _cat(fold_records, "mkt_tot")
                    valid_tot = np.isfinite(tot_all) & (np.abs(ty_all - tot_all) > 1e-6)
                    if valid_tot.sum() >= 50:
                        raw_tot_p = scipy_norm.cdf((oof_t_all[valid_tot] - tot_all[valid_tot]) / oof_total_std)
                        tot_y = (ty_all[valid_tot] > tot_all[valid_tot]).astype(np.int64)
                        self.total_cal_temp = self._fit_line_temperature(raw_tot_p, tot_y, prior_temp=0.45, reg=0.015)

        sw_full = self._compute_sample_weights(len(work))
        ym_full = self._damp_margin_target(y_margin)
        self._fit_pipe(self.win_linear, "clf", x, y_win, sw_full)
        self._fit_pipe(self.win_xgb, "clf", x, y_win, sw_full)
        self._fit_pipe(self.margin_ridge, "reg", x, ym_full, sw_full)
        self._fit_pipe(self.margin_xgb, "reg", x, ym_full, sw_full)
        self._fit_pipe(self.total_ridge, "reg", x_tot, y_total, sw_full)
        self._fit_pipe(self.total_xgb, "reg", x_tot, y_total, sw_full)

        if oof_margin_std is not None:
            self.margin_std = oof_margin_std
        else:
            pred_m = 0.60 * self.margin_ridge.predict(x) + 0.40 * self.margin_xgb.predict(x)
            resid_std = float(np.std(y_margin - pred_m))
            if math.isfinite(resid_std) and resid_std > 0.5:
                self.margin_std = resid_std
        if oof_total_std is not None:
            self.total_std = oof_total_std
        return self

    def _margin_cdf(self, z: np.ndarray) -> np.ndarray:
        """Convert standardized margin z-score to win probability via Normal or unit-variance Student-t CDF."""
        if self.margin_prob_df is not None and self.margin_prob_df > 2.5:
            scale = math.sqrt(self.margin_prob_df / (self.margin_prob_df - 2.0))
            return scipy_t.cdf(z * scale, df=self.margin_prob_df)
        return scipy_norm.cdf(z)

    def predict_frame(self, df_eval: pd.DataFrame) -> pd.DataFrame:
        work = derive_sport_features(df_eval, self.sport)
        x = work.reindex(columns=self.feature_cols).to_numpy(dtype=np.float64)
        tot_cols = self.total_feature_cols or self.feature_cols
        x_tot = x if tot_cols == self.feature_cols else work.reindex(columns=tot_cols).to_numpy(dtype=np.float64)

        p_struct = np.clip(work["elo_prob_home"].to_numpy(dtype=np.float64), 0.02, 0.98)
        p_lin = np.clip(self.win_linear.predict_proba(x)[:, 1], 0.02, 0.98)
        p_xgb = np.clip(self.win_xgb.predict_proba(x)[:, 1], 0.02, 0.98)

        wm0, wm1, wm2 = self.margin_weights
        wt0, wt1, wt2 = self.total_weights
        pred_margin = wm0 * work["ridge_margin_home"].to_numpy(dtype=np.float64) + wm1 * self.margin_ridge.predict(x) + wm2 * self.margin_xgb.predict(x)
        pred_total = wt0 * work["ridge_total_exp"].to_numpy(dtype=np.float64) + wt1 * self.total_ridge.predict(x_tot) + wt2 * self.total_xgb.predict(x_tot)
        exp_home = 0.5 * (pred_total + pred_margin)
        exp_away = 0.5 * (pred_total - pred_margin)

        p_margin = np.clip(self._margin_cdf(pred_margin / max(0.5, self.margin_std)), 0.02, 0.98)
        if self.use_margin_prob_pillar and len(self.prob_weights) == 4:
            ws, wl, wx, wm = self.prob_weights
            raw_prob = np.clip(_sigmoid(ws * _logit(p_struct) + wl * _logit(p_lin) + wx * _logit(p_xgb) + wm * _logit(p_margin)), 0.01, 0.99)
        else:
            ws, wl, wx = self.prob_weights[:3]
            raw_prob = np.clip(_sigmoid(ws * _logit(p_struct) + wl * _logit(p_lin) + wx * _logit(p_xgb)), 0.01, 0.99)
        cal_prob = self.calibrator.transform(raw_prob)
        pillar_std = np.std(np.column_stack([p_struct, p_lin, p_xgb, p_margin]), axis=1)

        return pd.DataFrame(
            {
                "prob_structural": np.round(p_struct, 6),
                "prob_linear": np.round(p_lin, 6),
                "prob_xgb": np.round(p_xgb, 6),
                "prob_ensemble": np.round(cal_prob, 6),
                "model_uncertainty": np.round(pillar_std, 5),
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
        x = work.reindex(columns=self.feature_cols).to_numpy(dtype=np.float64)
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
    req_all = list(config.get("features") or []) + list(config.get("total_features") or [])
    if (
        len(work) >= 20
        and any(str(c).startswith("kalman_") and c not in work.columns for c in req_all)
        and {"home_team", "away_team", "home_score", "away_score"}.issubset(work.columns)
    ):
        from betting_analyst.ncaab_challengers import compute_sport_kalman_features

        work, _ = compute_sport_kalman_features(work, sport, overrides=config.get("kalman"))
    if (
        len(work) >= 20
        and any(str(c).startswith("k3_") and c not in work.columns for c in req_all)
        and {"home_team", "away_team", "home_score", "away_score"}.issubset(work.columns)
    ):
        from betting_analyst.ncaab_challengers import compute_3sig_kalman_features

        work, _ = compute_3sig_kalman_features(work, sport, overrides=config.get("k3_kalman"))
    if "home_prior_games" in work.columns and "away_prior_games" in work.columns:
        eval_eligible = (work["home_prior_games"] >= 4) & (work["away_prior_games"] >= 4)
    else:
        eval_eligible = pd.Series(True, index=work.index)

    work["_date_key"] = work["game_date"].astype(str).str[:10]
    u_dates = sorted(work["_date_key"].dropna().unique().tolist())
    n = len(work)
    start_idx = max(300, int(n * warmup_frac))
    # Snap start cutoff to a strict whole-date boundary so no single game_date straddles train & eval
    start_date = str(work.iloc[min(start_idx, n - 1)]["_date_key"])
    eval_dates = [d for d in u_dates if d >= start_date]
    if not eval_dates:
        eval_dates = u_dates[max(1, len(u_dates) // 2) :]
    dates_per_fold = max(1, math.ceil(len(eval_dates) / max(1, int(n_refits))))
    fold_bounds: list[tuple[str, str | None]] = []
    for f_i in range(0, len(eval_dates), dates_per_fold):
        d_start = eval_dates[f_i]
        d_end = eval_dates[f_i + dates_per_fold] if (f_i + dates_per_fold) < len(eval_dates) else None
        fold_bounds.append((d_start, d_end))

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
    for d_start, d_end in fold_bounds:
        tr = work[work["_date_key"] < d_start]
        if d_end is None:
            te = work[work["_date_key"] >= d_start]
        else:
            te = work[(work["_date_key"] >= d_start) & (work["_date_key"] < d_end)]
        if tr.empty or te.empty or len(tr) < 50:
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

        # Sport-specific Monte Carlo fusion (exact parity with pm_us_paper.py!)
        mc_probs: list[float] = []
        sp_probs_cal: list[float] = []
        tot_probs_cal: list[float] = []
        has_te_sp = "market_spread_home" in te.columns
        has_te_tot = "market_total" in te.columns
        fit_t_std = getattr(ens, "sim_team_std", None)
        fit_corr = getattr(ens, "sim_score_corr", None)
        sp_temp = float(getattr(ens, "spread_cal_temp", 1.0))
        tot_temp = float(getattr(ens, "total_cal_temp", 1.0))

        for idx_r, pr in preds.iterrows():
            eh = max(min_score_floor, float(pr["exp_home_score"]))
            ea = max(min_score_floor, float(pr["exp_away_score"]))
            pace = (
                0.5 * (float(te.loc[idx_r, "home_pace_ewma"]) + float(te.loc[idx_r, "away_pace_ewma"]))
                if "home_pace_ewma" in te.columns
                else 68.5
            )
            sp_line_v = float(te.loc[idx_r, "market_spread_home"]) if (has_te_sp and pd.notna(te.loc[idx_r, "market_spread_home"])) else None
            tot_line_v = float(te.loc[idx_r, "market_total"]) if (has_te_tot and pd.notna(te.loc[idx_r, "market_total"])) else None
            sp_arg = (sp_line_v,) if sp_line_v is not None else ()
            tot_arg = (tot_line_v,) if tot_line_v is not None else ()

            if sport == "NCAAB":
                t_std = float(fit_t_std) if fit_t_std else float(sim_cfg.get("team_std_base", 10.6))
                s_corr = float(fit_corr) if fit_corr is not None else float(sim_cfg.get("score_corr", 0.22))
                sim = simulate_ncaab_game(
                    eh,
                    ea,
                    projected_pace=pace,
                    std_home=t_std,
                    std_away=t_std,
                    pace_std=float(sim_cfg.get("pace_std", 3.4)),
                    corr=s_corr,
                    ot_scale=float(sim_cfg.get("ot_scale", 0.125)),
                    spread_lines_home=sp_arg,
                    total_lines=tot_arg,
                    n_sims=mc_sims_per_game,
                    seed=int(idx_r) + 11,
                )
            elif sport == "NBA":
                t_std = float(fit_t_std) if fit_t_std else float(sim_cfg.get("team_std_base", 11.97))
                s_corr = float(fit_corr) if fit_corr is not None else float(sim_cfg.get("score_corr", 0.26))
                sim = simulate_nba_game(
                    eh,
                    ea,
                    projected_pace=pace,
                    std_home=t_std,
                    std_away=t_std,
                    corr=s_corr,
                    spread_lines_home=sp_arg,
                    total_lines=tot_arg,
                    n_sims=mc_sims_per_game,
                    seed=int(idx_r) + 11,
                )
            elif sport == "NFL":
                t_std = float(fit_t_std) if fit_t_std else float(sim_cfg.get("team_std_base", 9.9))
                s_corr = float(fit_corr) if fit_corr is not None else float(sim_cfg.get("score_corr", 0.12))
                df_t_v = sim_cfg.get("student_t_df", 8.0)
                sim = simulate_nfl_game(
                    eh,
                    ea,
                    std_home=t_std,
                    std_away=t_std,
                    corr=s_corr,
                    spread_lines_home=sp_arg,
                    total_lines=tot_arg,
                    n_sims=mc_sims_per_game,
                    seed=int(idx_r) + 11,
                    df_t=float(df_t_v) if df_t_v else None,
                )
            else:
                sim = simulate_nhl_game(
                    max(1.3, eh - 0.13),
                    max(1.3, ea - 0.13),
                    total_lines=tot_arg,
                    puck_lines_home=sp_arg,
                    n_sims=mc_sims_per_game,
                    seed=int(idx_r) + 11,
                    shared_log_sigma=float(sim_cfg.get("shared_log_sigma", 0.12)),
                )
            mc_probs.append(float(sim["home_win_prob"]))
            if sp_line_v is not None and f"{sp_line_v:+.1f}" in sim.get("spreads", {}):
                raw_hc = float(sim["spreads"][f"{sp_line_v:+.1f}"]["home_cover_no_push"])
                sp_probs_cal.append(float(_sigmoid(sp_temp * _logit(np.array([raw_hc]))[0])))
            else:
                sp_probs_cal.append(np.nan)
            if tot_line_v is not None and f"{tot_line_v:.1f}" in sim.get("totals", {}):
                raw_ov = float(sim["totals"][f"{tot_line_v:.1f}"]["over_no_push"])
                tot_probs_cal.append(float(_sigmoid(tot_temp * _logit(np.array([raw_ov]))[0])))
            else:
                tot_probs_cal.append(np.nan)

        preds["prob_mc_sim"] = mc_probs
        preds["prob_spread_home_cal"] = sp_probs_cal
        preds["prob_over_cal"] = tot_probs_cal
        preds["fold_margin_std"] = float(ens.margin_std)
        preds["fold_total_std"] = float(ens.total_std)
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

    # Benchmark against Real Historical Closing Market Lines (Vegas ML / Spread / Total) on IDENTICAL matched game IDs!
    market_bench: dict[str, Any] = {}
    if "market_fair_prob_home" in oos.columns and oos["market_fair_prob_home"].notna().sum() >= 100:
        mkt_sub = oos[oos["market_fair_prob_home"].notna()]
        models_eval["vegas_closing_ml_benchmark"] = _eval_prob_metrics(
            mkt_sub["market_fair_prob_home"].to_numpy(dtype=np.float64),
            mkt_sub["home_win"].to_numpy(dtype=np.int64),
            sport,
        )
        matched_mod_ml = _eval_prob_metrics(
            mkt_sub["prob_final_hybrid"].to_numpy(dtype=np.float64),
            mkt_sub["home_win"].to_numpy(dtype=np.int64),
            sport,
        )
        vegas_ll = float(models_eval["vegas_closing_ml_benchmark"]["log_loss"])
        vegas_br = float(models_eval["vegas_closing_ml_benchmark"]["brier"])
        mod_ll = float(matched_mod_ml["log_loss"])
        mod_br = float(matched_mod_ml["brier"])
        market_bench["n_matched_ml"] = int(len(mkt_sub))
        market_bench["vegas_ml_log_loss"] = round(vegas_ll, 5)
        market_bench["vegas_ml_brier"] = round(vegas_br, 5)
        market_bench["model_ml_log_loss_matched"] = round(mod_ll, 5)
        market_bench["model_ml_brier_matched"] = round(mod_br, 5)
        market_bench["model_vs_vegas_ll_gap"] = round(mod_ll - vegas_ll, 5)
        market_bench["brier_skill_vs_market"] = round(1.0 - (mod_br / vegas_br), 5) if vegas_br > 1e-9 else None
    if "market_spread_home" in oos.columns and oos["market_spread_home"].notna().sum() >= 100:
        # Forecasting MAE MUST include pushes (0.0 market error) and evaluate model & Vegas on IDENTICAL game IDs!
        sp_all = oos[oos["market_spread_home"].notna() & oos["margin_home"].notna()]
        sp_push_mask = (sp_all["margin_home"] + sp_all["market_spread_home"]).abs() <= 1e-6
        sp_sub = sp_all[sp_all["prob_spread_home_cal"].notna() & (~sp_push_mask)]
        if len(sp_all) >= 50:
            vegas_sp_mae = round(float(np.mean(np.abs(sp_all["margin_home"] + sp_all["market_spread_home"]))), 3)
            model_sp_mae = round(float(np.mean(np.abs(sp_all["margin_home"] - sp_all["pred_margin_home"]))), 3)
            sp_entry: dict[str, Any] = {
                "n_games_all_incl_pushes": int(len(sp_all)),
                "n_pushes": int(sp_push_mask.sum()),
                "n_games": int(len(sp_sub)),
                "vegas_spread_mae": vegas_sp_mae,
                "model_margin_mae_matched": model_sp_mae,
                "model_minus_vegas_spread_mae": round(model_sp_mae - vegas_sp_mae, 3),
                "vegas_spread_mae_excl_pushes_legacy": (
                    round(float(np.mean(np.abs(sp_sub["margin_home"] + sp_sub["market_spread_home"]))), 3)
                    if len(sp_sub) > 0
                    else None
                ),
            }
            if len(sp_sub) >= 50:
                sp_y = (sp_sub["margin_home"] + sp_sub["market_spread_home"] > 0).astype(int).to_numpy()
                sp_m = _eval_prob_metrics(sp_sub["prob_spread_home_cal"].to_numpy(dtype=np.float64), sp_y, sport)
                sp_entry.update(
                    {
                        "log_loss": sp_m["log_loss"],
                        "brier": sp_m["brier"],
                        "ece": sp_m["ece"],
                    }
                )
            market_bench["spread_ats"] = sp_entry
    if "market_total" in oos.columns and oos["market_total"].notna().sum() >= 100:
        # Forecasting MAE MUST include pushes (0.0 market error) and evaluate model & Vegas on IDENTICAL game IDs!
        tot_all = oos[oos["market_total"].notna() & oos["total_points"].notna()]
        tot_push_mask = (tot_all["total_points"] - tot_all["market_total"]).abs() <= 1e-6
        tot_sub = tot_all[tot_all["prob_over_cal"].notna() & (~tot_push_mask)]
        if len(tot_all) >= 50:
            vegas_tot_mae = round(float(np.mean(np.abs(tot_all["total_points"] - tot_all["market_total"]))), 3)
            model_tot_mae = round(float(np.mean(np.abs(tot_all["total_points"] - tot_all["pred_total"]))), 3)
            tot_entry: dict[str, Any] = {
                "n_games_all_incl_pushes": int(len(tot_all)),
                "n_pushes": int(tot_push_mask.sum()),
                "n_games": int(len(tot_sub)),
                "vegas_total_mae": vegas_tot_mae,
                "model_total_mae_matched": model_tot_mae,
                "model_minus_vegas_total_mae": round(model_tot_mae - vegas_tot_mae, 3),
                "vegas_total_mae_excl_pushes_legacy": (
                    round(float(np.mean(np.abs(tot_sub["total_points"] - tot_sub["market_total"]))), 3)
                    if len(tot_sub) > 0
                    else None
                ),
            }
            if len(tot_sub) >= 50:
                tot_y = (tot_sub["total_points"] > tot_sub["market_total"]).astype(int).to_numpy()
                tot_m = _eval_prob_metrics(tot_sub["prob_over_cal"].to_numpy(dtype=np.float64), tot_y, sport)
                tot_entry.update(
                    {
                        "log_loss": tot_m["log_loss"],
                        "brier": tot_m["brier"],
                        "ece": tot_m["ece"],
                    }
                )
            market_bench["total_ou"] = tot_entry

    # Distribution / Quantile Coverage Diagnostics (50% and 90% Predictive Intervals)
    m_z = np.abs(oos["margin_home"].to_numpy() - oos["pred_margin_home"].to_numpy()) / np.maximum(0.5, oos["fold_margin_std"].to_numpy())
    t_z = np.abs(oos["total_points"].to_numpy() - oos["pred_total"].to_numpy()) / np.maximum(0.5, oos["fold_total_std"].to_numpy())
    dist_diag = {
        "margin_resid_std": round(float(np.std(oos["margin_home"] - oos["pred_margin_home"])), 3),
        "total_resid_std": round(float(np.std(oos["total_points"] - oos["pred_total"])), 3),
        "margin_pi50_cov_pct": round(100.0 * float(np.mean(m_z <= 0.6745)), 1),
        "margin_pi90_cov_pct": round(100.0 * float(np.mean(m_z <= 1.6449)), 1),
        "total_pi50_cov_pct": round(100.0 * float(np.mean(t_z <= 0.6745)), 1),
        "total_pi90_cov_pct": round(100.0 * float(np.mean(t_z <= 1.6449)), 1),
        "spread_cal_temp": round(float(last_ens.spread_cal_temp), 4) if last_ens else 1.0,
        "total_cal_temp": round(float(last_ens.total_cal_temp), 4) if last_ens else 1.0,
    }

    import hashlib

    cfg_sha256 = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    ens_margin_mae = round(float(np.mean(np.abs(oos["margin_home"] - oos["pred_margin_home"]))), 3)
    ens_total_mae = round(float(np.mean(np.abs(oos["total_points"] - oos["pred_total"]))), 3)
    return {
        "model_version": config["model_version"],
        "config_sha256": cfg_sha256,
        "sport": sport,
        "split_protocol": "expanding_whole_date_chronological",
        "mc_sims_per_game": int(mc_sims_per_game),
        "n_refits": int(n_refits),
        "warmup_frac": float(warmup_frac),
        "oos_eval_games": int(len(oos)),
        "oos_date_range": f"{oos['game_date'].min()} -> {oos['game_date'].max()}",
        "n_features": len(last_ens.feature_cols) if last_ens else 0,
        "prob_weights": last_ens.prob_weights if last_ens else (0.34, 0.38, 0.28),
        "top_features": last_ens.top_feature_weights(8) if last_ens else [],
        "models": models_eval,
        "market_benchmark": market_bench,
        "distribution_diagnostics": dist_diag,
        "margin_mae": ens_margin_mae,
        "total_mae": ens_total_mae,
        "spread_ats_ll": (market_bench.get("spread_ats") or {}).get("log_loss"),
        "total_ou_ll": (market_bench.get("total_ou") or {}).get("log_loss"),
        "brier_skill_vs_market": market_bench.get("brier_skill_vs_market"),
        "scoring_accuracy": {
            "public_avg_margin_mae": round(float(np.mean(np.abs(oos["margin_home"] - oos["pred_margin_public_avg"]))), 3),
            "ensemble_margin_mae": ens_margin_mae,
            "public_avg_total_mae": round(float(np.mean(np.abs(oos["total_points"] - oos["pred_total_public_avg"]))), 3),
            "ensemble_total_mae": ens_total_mae,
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
    dd = res.get("distribution_diagnostics") or {}
    if dd:
        lines.append(
            f"Dist Cov  : Margin PI50={dd['margin_pi50_cov_pct']:.1f}% PI90={dd['margin_pi90_cov_pct']:.1f}% (std={dd['margin_resid_std']:.2f}) | "
            f"Total PI50={dd['total_pi50_cov_pct']:.1f}% PI90={dd['total_pi90_cov_pct']:.1f}% (std={dd['total_resid_std']:.2f}) | "
            f"Temp(sp/tot)={dd['spread_cal_temp']:.2f}/{dd['total_cal_temp']:.2f}"
        )
    mb = res.get("market_benchmark") or {}
    if mb:
        if "spread_ats" in mb:
            s_b = mb["spread_ats"]
            lines.append(
                f"Spread ATS vs Close (N={s_b['n_games']}): LL={s_b['log_loss']:.5f} (50% coin=0.69315) | "
                f"Brier={s_b['brier']:.5f} | ECE={s_b['ece']:.5f} | Vegas Spread MAE={s_b['vegas_spread_mae']:.3f}"
            )
        if "total_ou" in mb:
            t_b = mb["total_ou"]
            lines.append(
                f"Total  O/U vs Close (N={t_b['n_games']}): LL={t_b['log_loss']:.5f} (50% coin=0.69315) | "
                f"Brier={t_b['brier']:.5f} | ECE={t_b['ece']:.5f} | Vegas Total  MAE={t_b['vegas_total_mae']:.3f}"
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
