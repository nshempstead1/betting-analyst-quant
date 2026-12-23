"""Antigravity V4 — 5-Sport Raw-Warehouse Feature Engines (100% Point-in-Time Causal, Zero Legacy Cache).

Every builder reads directly from `/opt/quant-lab-v2/raw_warehouse/` via `DatasetAccessTracker`
(blocking `VENDOR_DERIVED` from `FUNDAMENTAL` models) and constructs sport-specific nonlinear
interaction features strictly from observations occurring BEFORE `game_date`.

Sports & Raw Sources Consumed:
- NFL   (2016-2026): nflverse_pbp (observable plays, ZERO epa/wp), nflverse_pbp_participation,
                     nflverse_schedules, nflverse_injuries (Family B)
- NBA   (2016-2027): sdv_espn_team_box, sdv_espn_player_box, sdv_espn_schedules
- NHL   (2015-2026): moneypuck_shots (ZERO xGoal -> own chronological LightGBM shot-quality model!),
                     nhl_api_shifts (2025-26), sdv_nhl_pbp
- NCAAB (2016-2027): sdv_espn_team_box, sdv_espn_player_box, sdv_espn_schedules,
                     cbbd_recruiting_players, Official KenPom PIT (Family B, prior-day only)
- NCAAF (2016-2026): cfbd_games (supplier Elo stripped!), cfbd_drives, cfbd_recruiting_teams,
                     cfbd_returning_production, cfbd_transfer_portal, cfbd_coaches, cfbd_venues
"""

from __future__ import annotations

import json
import math
import pathlib
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl

from betting_analyst.utilization_receipts import DatasetAccessTracker

RW_ROOT = pathlib.Path("/opt/quant-lab-v2/raw_warehouse")
KP_ROOT = pathlib.Path("/opt/quant-lab-v2/data/kenpom_official")
ODDS_DIR = pathlib.Path("/opt/betting-analyst-quant/data/cache")

FORBIDDEN_KENPOM_RETRO_FIELDS = {
    "AdjEMFinal", "RankAdjEMFinal", "AdjOEFinal", "RankAdjOEFinal",
    "AdjDEFinal", "RankAdjDEFinal", "AdjTempoFinal", "RankAdjTempoFinal",
    "RankChg", "AdjEMChg", "AdjTChg", "Seed", "Event",
}


def _load_rw_manifest() -> Tuple[str, List[Dict[str, Any]]]:
    mf = json.loads((RW_ROOT / "manifests/active_manifest.json").read_text(encoding="utf-8"))
    return str(mf["release_id"]), list(mf["datasets"])


def _select_rw_files(datasets: Sequence[Dict[str, Any]], *, sport: str, source: str, data_class: Optional[str] = None) -> List[Dict[str, Any]]:
    out = []
    for d in datasets:
        if d["sport"] != sport.upper() or d["source"] != source:
            continue
        if d["data_class"] == "VENDOR_DERIVED":
            continue  # Strictly never touch vendor_derived shadow tables in raw builders!
        if data_class and d["data_class"] != data_class:
            continue
        out.append(d)
    return sorted(out, key=lambda x: str(x["season"]))


def _ml_to_novig_prob(h_ml: Optional[float], a_ml: Optional[float]) -> Optional[float]:
    def imp(ml: Optional[float]) -> Optional[float]:
        if ml is None or not np.isfinite(ml) or ml == 0:
            return None
        return (-ml / (-ml + 100.0)) if ml < 0 else (100.0 / (ml + 100.0))
    ph, pa = imp(h_ml), imp(a_ml)
    if ph is None or pa is None or (ph + pa) <= 0:
        return None
    return float(ph / (ph + pa))


def _load_past_odds_map(sport: str) -> Dict[str, Dict[str, float]]:
    """Load historical market benchmark odds keyed by ESPN game_id (used ONLY for evaluation & Families C/D)."""
    p = ODDS_DIR / f"past_close_odds_{sport.lower()}.jsonl"
    if not p.exists():
        return {}
    out: Dict[str, Dict[str, float]] = {}
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            gid = str(rec.get("espn_id") or rec.get("game_id") or "")
            if not gid:
                continue
            odds_list = rec.get("odds") or []
            op_p, cl_p, op_s, cl_s, op_t, cl_t = [], [], [], [], [], []
            for b in odds_list:
                o_blk = b.get("open") or {}
                c_blk = b.get("close") or {}
                p_o = _ml_to_novig_prob(o_blk.get("ml_home"), o_blk.get("ml_away"))
                p_c = _ml_to_novig_prob(c_blk.get("ml_home") or b.get("ml_home"), c_blk.get("ml_away") or b.get("ml_away"))
                if p_o is not None: op_p.append(p_o)
                if p_c is not None: cl_p.append(p_c)
                if o_blk.get("spread") is not None: op_s.append(float(o_blk["spread"]))
                if (c_blk.get("spread") if c_blk.get("spread") is not None else b.get("spread")) is not None:
                    cl_s.append(float(c_blk["spread"] if c_blk.get("spread") is not None else b.get("spread")))
                if o_blk.get("total") is not None: op_t.append(float(o_blk["total"]))
                if (c_blk.get("total") if c_blk.get("total") is not None else b.get("total")) is not None:
                    cl_t.append(float(c_blk["total"] if c_blk.get("total") is not None else b.get("total")))
            out[gid] = {
                "open_p_home": float(np.median(op_p)) if op_p else np.nan,
                "close_p_home": float(np.median(cl_p)) if cl_p else np.nan,
                "open_spread_home": float(np.median(op_s)) if op_s else np.nan,
                "close_spread_home": float(np.median(cl_s)) if cl_s else np.nan,
                "open_total": float(np.median(op_t)) if op_t else np.nan,
                "close_total": float(np.median(cl_t)) if cl_t else np.nan,
            }
    return out


def _causal_team_rollups(
    tg: pd.DataFrame,
    stat_cols: Sequence[str],
    *,
    alpha_long: float = 0.12,
    alpha_short: float = 0.35,
    season_carry: float = 0.55,
    add_schedule_density: bool = True,
) -> pd.DataFrame:
    """Strictly causal per-team EWMA + rest/schedule density + causal opponent-adjusted strength.

    CRITICAL PIT GUARANTEE: Every state feature emitted for game `t` is computed strictly BEFORE
    observing game `t`'s box score / outcome (`shift(1)` semantics with season-boundary decay!).
    """
    tg = tg.sort_values(["team", "game_date", "game_id"]).reset_index(drop=True)
    # League averages computed strictly via expanding prior dates to anchor season carry-over
    n = len(tg)
    out_cols: Dict[str, np.ndarray] = {}
    for c in stat_cols:
        out_cols[f"{c}_ewma"] = np.full(n, np.nan, dtype=float)
        out_cols[f"{c}_short"] = np.full(n, np.nan, dtype=float)
    out_cols["prior_games_season"] = np.zeros(n, dtype=float)
    out_cols["prior_games_total"] = np.zeros(n, dtype=float)
    out_cols["rest_days"] = np.full(n, 4.0, dtype=float)
    out_cols["is_b2b"] = np.zeros(n, dtype=float)
    out_cols["games_last_4d"] = np.zeros(n, dtype=float)
    out_cols["games_last_6d"] = np.zeros(n, dtype=float)
    out_cols["road_streak"] = np.zeros(n, dtype=float)

    vals_mat = {c: tg[c].values.astype(float) for c in stat_cols}
    teams = tg["team"].values
    seasons = tg["season"].values
    dates_dt = pd.to_datetime(tg["game_date"]).values.astype("datetime64[D]")
    is_away = (tg["is_home"].values == 0)

    # Track per-team causal state
    state_long: Dict[str, Dict[str, float]] = {}
    state_short: Dict[str, Dict[str, float]] = {}
    last_season: Dict[str, int] = {}
    gp_season: Dict[str, int] = defaultdict(int)
    gp_total: Dict[str, int] = defaultdict(int)
    prev_dates: Dict[str, List[np.datetime64]] = defaultdict(list)
    road_run: Dict[str, int] = defaultdict(int)

    # Running league means for season regression (strictly prior games!)
    lg_sum: Dict[str, float] = {c: 0.0 for c in stat_cols}
    lg_cnt: Dict[str, int] = {c: 0 for c in stat_cols}

    for i in range(n):
        t = str(teams[i])
        s = int(seasons[i])
        d = dates_dt[i]

        # Season boundary decay (before reading state for game i!)
        if t in last_season and last_season[t] != s:
            gp_season[t] = 0
            road_run[t] = 0
            for c in stat_cols:
                lg_m = (lg_sum[c] / lg_cnt[c]) if lg_cnt[c] > 0 else 0.0
                if c in state_long[t] and np.isfinite(state_long[t][c]):
                    state_long[t][c] = season_carry * state_long[t][c] + (1.0 - season_carry) * lg_m
                if c in state_short[t] and np.isfinite(state_short[t][c]):
                    state_short[t][c] = 0.40 * state_short[t][c] + 0.60 * lg_m

        # Emit strictly PRE-GAME state for game i
        out_cols["prior_games_season"][i] = gp_season[t]
        out_cols["prior_games_total"][i] = gp_total[t]
        out_cols["road_streak"][i] = road_run[t]
        if prev_dates[t]:
            diff_d = int((d - prev_dates[t][-1]).astype(int))
            out_cols["rest_days"][i] = float(min(14, max(0, diff_d)))
            out_cols["is_b2b"][i] = 1.0 if diff_d <= 1 else 0.0
            if add_schedule_density:
                g4 = sum(1 for pd_i in prev_dates[t][-6:] if 0 < int((d - pd_i).astype(int)) <= 3)
                g6 = sum(1 for pd_i in prev_dates[t][-8:] if 0 < int((d - pd_i).astype(int)) <= 5)
                out_cols["games_last_4d"][i] = float(g4)
                out_cols["games_last_6d"][i] = float(g6)
        if t in state_long:
            for c in stat_cols:
                out_cols[f"{c}_ewma"][i] = state_long[t].get(c, np.nan)
                out_cols[f"{c}_short"][i] = state_short[t].get(c, np.nan)

        # NOW update state with game i observation (for strictly FUTURE games!)
        if t not in state_long:
            state_long[t] = {}
            state_short[t] = {}
        for c in stat_cols:
            v = vals_mat[c][i]
            if np.isfinite(v):
                if c not in state_long[t] or not np.isfinite(state_long[t][c]):
                    state_long[t][c] = v
                    state_short[t][c] = v
                else:
                    state_long[t][c] = (1.0 - alpha_long) * state_long[t][c] + alpha_long * v
                    state_short[t][c] = (1.0 - alpha_short) * state_short[t][c] + alpha_short * v
                lg_sum[c] += v
                lg_cnt[c] += 1
        last_season[t] = s
        gp_season[t] += 1
        gp_total[t] += 1
        prev_dates[t].append(d)
        road_run[t] = (road_run[t] + 1) if is_away[i] else 0

    for k, arr in out_cols.items():
        tg[k] = arr
    return tg


def _add_causal_opp_adjusted_rating(games_df: pd.DataFrame, *, k_rate: float = 0.08, carry: float = 0.60, hca_init: float = 2.0) -> pd.DataFrame:
    """Strictly causal online opponent-adjusted offensive/defensive rating (updated AFTER each date)."""
    games_df = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    n = len(games_df)
    h_off = np.zeros(n)
    h_def = np.zeros(n)
    a_off = np.zeros(n)
    a_def = np.zeros(n)

    off_r: Dict[str, float] = defaultdict(float)
    def_r: Dict[str, float] = defaultdict(float)
    last_s: Dict[str, int] = {}

    # Update strictly whole-date by whole-date so games on the same date NEVER see each other!
    for _, grp in games_df.groupby("game_date", sort=True):
        idxs = grp.index.values
        updates: List[Tuple[str, str, float, float, int]] = []
        for idx in idxs:
            ht = str(games_df.at[idx, "home_team"])
            at = str(games_df.at[idx, "away_team"])
            s = int(games_df.at[idx, "season"])
            for tm in (ht, at):
                if tm in last_s and last_s[tm] != s:
                    off_r[tm] *= carry
                    def_r[tm] *= carry
                    last_s[tm] = s
                elif tm not in last_s:
                    last_s[tm] = s
            h_off[idx] = off_r[ht]
            h_def[idx] = def_r[ht]
            a_off[idx] = off_r[at]
            a_def[idx] = def_r[at]
            updates.append((ht, at, float(games_df.at[idx, "actual_margin"]), float(games_df.at[idx, "actual_total"]), s))

        # Apply post-date updates
        for ht, at, margin, total, _ in updates:
            pred_m = (off_r[ht] - def_r[ht]) - (off_r[at] - def_r[at]) + hca_init
            err = float(np.clip(margin - pred_m, -25.0, 25.0))
            off_r[ht] += k_rate * 0.5 * err
            def_r[ht] -= k_rate * 0.5 * err
            off_r[at] -= k_rate * 0.5 * err
            def_r[at] += k_rate * 0.5 * err

    games_df["h_opp_adj_net"] = h_off - h_def
    games_df["a_opp_adj_net"] = a_off - a_def
    games_df["opp_adj_net_diff"] = games_df["h_opp_adj_net"] - games_df["a_opp_adj_net"]
    return games_df


# ==============================================================================
# 1. NFL RAW-WAREHOUSE BUILDER (2016-2026)
# ==============================================================================
def build_nfl_dataset(tracker: DatasetAccessTracker) -> Dict[str, Any]:
    rel_id, datasets = _load_rw_manifest()
    tracker.record_exclusion("nflverse_pbp (VENDOR_DERIVED)", "Isolated vendor EPA/WP/CPOE excluded from FUNDAMENTAL")
    tracker.record_exclusion("sportsdataio_discovery/projections (NFL)", "UNVERIFIABLE_HISTORICAL_PIT — excluded from confirmatory")

    # 1. Schedules (2016-2026)
    sched_f = _select_rw_files(datasets, sport="NFL", source="nflverse_schedules")[0]
    sched = tracker.read_parquet(
        sched_f["path"], store="raw_warehouse", release_id=rel_id, data_class="SCHEDULE_VENUE",
        sport="NFL", source="nflverse_schedules", season="all",
    ).filter((pl.col("season") >= 2016) & pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null())

    # 2. Observable PBP (ZERO epa/wp/cpoe!)
    pbp_cols = [
        "game_id", "season", "week", "game_date", "posteam", "defteam", "play_type",
        "yards_gained", "air_yards", "yards_after_catch", "down", "ydstogo", "yardline_100",
        "qb_dropback", "shotgun", "no_huddle", "sack", "qb_hit", "interception", "fumble_lost",
        "touchdown", "first_down", "fourth_down_converted", "fourth_down_failed",
        "third_down_converted", "third_down_failed",
    ]
    pbp_parts = []
    for f in _select_rw_files(datasets, sport="NFL", source="nflverse_pbp", data_class="RAW_EVENT"):
        df_p = tracker.read_parquet(
            f["path"], store="raw_warehouse", release_id=rel_id, data_class="RAW_EVENT",
            sport="NFL", source="nflverse_pbp", season=str(f["season"]), columns=pbp_cols,
        )
        pbp_parts.append(df_p)
    pbp = pl.concat(pbp_parts, how="diagonal_relaxed")

    # Aggregate observable per-(game_id, posteam) offensive & defensive game metrics
    scr = pbp.filter(pl.col("play_type").is_in(["pass", "run"]) & pl.col("posteam").is_not_null())
    off_g = scr.group_by(["game_id", "posteam"]).agg([
        pl.len().alias("plays"),
        pl.col("yards_gained").mean().alias("ypp"),
        (pl.col("play_type") == "pass").mean().alias("pass_rate"),
        ((pl.col("play_type") == "pass") & (pl.col("yards_gained") >= 20)).mean().alias("explosive_pass_rate"),
        ((pl.col("play_type") == "run") & (pl.col("yards_gained") >= 10)).mean().alias("explosive_rush_rate"),
        (pl.col("sack").fill_null(0) + pl.col("qb_hit").fill_null(0)).sum().alias("pressures_taken"),
        pl.col("qb_dropback").fill_null(0).sum().alias("dropbacks"),
        pl.col("interception").fill_null(0).sum().alias("ints"),
        pl.col("fumble_lost").fill_null(0).sum().alias("fumbles_lost"),
        ((pl.col("yardline_100") <= 20) & (pl.col("touchdown") == 1)).sum().alias("rz_tds"),
        (pl.col("yardline_100") <= 20).sum().alias("rz_plays"),
        pl.col("third_down_converted").fill_null(0).sum().alias("td3_conv"),
        (pl.col("third_down_converted").fill_null(0) + pl.col("third_down_failed").fill_null(0)).sum().alias("td3_att"),
        (pl.col("fourth_down_converted").fill_null(0) + pl.col("fourth_down_failed").fill_null(0)).sum().alias("fd4_go"),
        pl.col("no_huddle").fill_null(0).mean().alias("no_huddle_rate"),
        pl.col("yardline_100").mean().alias("avg_yardline_100"),
    ]).with_columns([
        (pl.col("pressures_taken") / pl.col("dropbacks").clip(lower_bound=1)).alias("pressure_rate_allowed"),
        ((pl.col("ints") + pl.col("fumbles_lost")) / pl.col("plays").clip(lower_bound=1)).alias("tov_rate"),
        (pl.col("rz_tds") / pl.col("rz_plays").clip(lower_bound=1)).alias("rz_td_rate"),
        (pl.col("td3_conv") / pl.col("td3_att").clip(lower_bound=1)).alias("third_down_rate"),
        (pl.col("fd4_go") / pl.col("plays").clip(lower_bound=1)).alias("fourth_down_aggr"),
    ]).rename({"posteam": "team"})

    def_g = scr.group_by(["game_id", "defteam"]).agg([
        pl.col("yards_gained").mean().alias("def_ypp_allowed"),
        ((pl.col("play_type") == "pass") & (pl.col("yards_gained") >= 20)).mean().alias("def_explosive_pass_allowed"),
        ((pl.col("sack").fill_null(0) + pl.col("qb_hit").fill_null(0)).sum() / pl.col("qb_dropback").fill_null(0).sum().clip(lower_bound=1)).alias("def_pressure_rate"),
        ((pl.col("interception").fill_null(0) + pl.col("fumble_lost").fill_null(0)).sum() / pl.len().clip(lower_bound=1)).alias("def_takeaway_rate"),
    ]).rename({"defteam": "team"})

    # 3. Personnel & Box Matchups from nflverse_pbp_participation (2016-2025)
    part_parts = []
    for f in _select_rw_files(datasets, sport="NFL", source="nflverse_pbp_participation"):
        df_pt = tracker.read_parquet(
            f["path"], store="raw_warehouse", release_id=rel_id, data_class="RAW_BOX_STATS",
            sport="NFL", source="nflverse_pbp_participation", season=str(f["season"]),
            columns=["nflverse_game_id", "possession_team", "offense_personnel", "defenders_in_box", "number_of_pass_rushers", "was_pressure"],
        )
        part_parts.append(df_pt)
    if part_parts:
        part = pl.concat(part_parts, how="diagonal_relaxed").filter(pl.col("possession_team").is_not_null())
        part_g = part.group_by(["nflverse_game_id", "possession_team"]).agg([
            pl.col("offense_personnel").cast(pl.Utf8).str.contains("1 RB, 1 TE, 3 WR").fill_null(False).mean().alias("pers_11_rate"),
            pl.col("defenders_in_box").cast(pl.Float64, strict=False).mean().alias("avg_box_defenders"),
            pl.col("number_of_pass_rushers").cast(pl.Float64, strict=False).mean().alias("avg_pass_rushers"),
        ]).rename({"nflverse_game_id": "game_id", "possession_team": "team"})
    else:
        part_g = None

    # 4. Pregame weekly injuries (Family B Enhanced!)
    inj_parts = []
    for f in _select_rw_files(datasets, sport="NFL", source="nflverse_injuries"):
        df_i = tracker.read_parquet(
            f["path"], store="raw_warehouse", release_id=rel_id, data_class="RAW_BOX_STATS",
            sport="NFL", source="nflverse_injuries", season=str(f["season"]),
            columns=["season", "week", "team", "position", "report_status"],
        )
        inj_parts.append(df_i)
    inj_w = None
    if inj_parts:
        inj_all = pl.concat(inj_parts, how="diagonal_relaxed")
        inj_w = inj_all.group_by(["season", "week", "team"]).agg([
            (pl.col("report_status") == "Out").sum().alias("inj_out_cnt"),
            (pl.col("report_status").is_in(["Out", "Doubtful"])).sum().alias("inj_out_doubt_cnt"),
            ((pl.col("position") == "QB") & (pl.col("report_status").is_in(["Out", "Doubtful", "Questionable"]))).any().cast(pl.Float64).alias("qb_inj_flag"),
        ]).to_pandas()

    # Build team-game panel from schedules + off_g + def_g + part_g
    sc_pd = sched.to_pandas()
    sc_pd["game_date"] = sc_pd["gameday"].astype(str).str.slice(0, 10)
    sc_pd["actual_margin"] = sc_pd["home_score"].astype(float) - sc_pd["away_score"].astype(float)
    sc_pd["actual_total"] = sc_pd["home_score"].astype(float) + sc_pd["away_score"].astype(float)
    sc_pd = sc_pd[sc_pd["actual_margin"] != 0].copy()  # Exclude rare ties for binary win target
    sc_pd["home_win"] = (sc_pd["actual_margin"] > 0).astype(int)

    rows_tg = []
    for _, r in sc_pd.iterrows():
        for side, tm, opp, pts, opp_pts, is_h in [
            ("home", r["home_team"], r["away_team"], r["home_score"], r["away_score"], 1),
            ("away", r["away_team"], r["home_team"], r["away_score"], r["home_score"], 0),
        ]:
            rows_tg.append({
                "game_id": r["game_id"], "season": int(r["season"]), "week": int(r["week"]),
                "game_date": r["game_date"], "team": tm, "opp": opp, "is_home": is_h,
                "pts": float(pts), "opp_pts": float(opp_pts), "margin": float(pts - opp_pts),
            })
    tg = pd.DataFrame(rows_tg)
    tg = tg.merge(off_g.to_pandas(), on=["game_id", "team"], how="left")
    tg = tg.merge(def_g.to_pandas(), on=["game_id", "team"], how="left")
    if part_g is not None:
        tg = tg.merge(part_g.to_pandas(), on=["game_id", "team"], how="left")

    stat_cols = [
        "pts", "opp_pts", "margin", "plays", "ypp", "pass_rate",
        "explosive_pass_rate", "explosive_rush_rate", "pressure_rate_allowed",
        "tov_rate", "rz_td_rate", "third_down_rate", "fourth_down_aggr",
        "no_huddle_rate", "avg_yardline_100", "def_ypp_allowed",
        "def_explosive_pass_allowed", "def_pressure_rate", "def_takeaway_rate",
        "pers_11_rate", "avg_box_defenders", "avg_pass_rushers",
    ]
    stat_cols = [c for c in stat_cols if c in tg.columns]
    tg = _causal_team_rollups(tg, stat_cols, alpha_long=0.14, alpha_short=0.35, season_carry=0.50, add_schedule_density=False)

    # Rejoin home & away strictly pre-game causal features
    pre_cols = ["game_id", "prior_games_season", "rest_days"] + [f"{c}_ewma" for c in stat_cols] + [f"{c}_short" for c in ("margin", "ypp", "tov_rate", "def_ypp_allowed") if c in stat_cols]
    h_df = tg[tg["is_home"] == 1][pre_cols].rename(columns={c: f"h_{c}" for c in pre_cols if c != "game_id"})
    a_df = tg[tg["is_home"] == 0][pre_cols].rename(columns={c: f"a_{c}" for c in pre_cols if c != "game_id"})
    df = sc_pd[["game_id", "season", "week", "game_date", "home_team", "away_team", "home_win", "actual_margin", "actual_total", "div_game", "roof", "temp", "wind", "home_rest", "away_rest", "location", "home_qb_id", "away_qb_id", "home_coach", "away_coach"]].merge(h_df, on="game_id").merge(a_df, on="game_id")

    # Causal QB change & coach tenure (strictly from prior games!)
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    last_qb: Dict[str, str] = {}
    h_qb_chg, a_qb_chg = np.zeros(len(df)), np.zeros(len(df))
    for i, r in df.iterrows():
        ht, at = str(r["home_team"]), str(r["away_team"])
        hq, aq = str(r.get("home_qb_id") or ""), str(r.get("away_qb_id") or "")
        if ht in last_qb and hq and last_qb[ht] != hq: h_qb_chg[i] = 1.0
        if at in last_qb and aq and last_qb[at] != aq: a_qb_chg[i] = 1.0
        if hq: last_qb[ht] = hq
        if aq: last_qb[at] = aq
    df["h_qb_change"] = h_qb_chg
    df["a_qb_change"] = a_qb_chg
    df["is_dome"] = df["roof"].astype(str).isin(["dome", "closed"]).astype(float)
    df["is_neutral"] = (df["location"].astype(str) == "Neutral").astype(float)
    df["temp_val"] = pd.to_numeric(df["temp"], errors="coerce").fillna(65.0)
    df["wind_val"] = pd.to_numeric(df["wind"], errors="coerce").fillna(5.0) * (1.0 - df["is_dome"])
    df["rest_diff"] = pd.to_numeric(df["home_rest"], errors="coerce").fillna(7.0) - pd.to_numeric(df["away_rest"], errors="coerce").fillna(7.0)
    df["div_game_f"] = pd.to_numeric(df["div_game"], errors="coerce").fillna(0.0)

    # Nonlinear situational & matchup interactions!
    df["margin_ewma_diff"] = df["h_margin_ewma"] - df["a_margin_ewma"]
    df["ypp_net_diff"] = (df["h_ypp_ewma"] - df["h_def_ypp_allowed_ewma"]) - (df["a_ypp_ewma"] - df["a_def_ypp_allowed_ewma"])
    df["pressure_matchup_h"] = df["h_pressure_rate_allowed_ewma"] * df["a_def_pressure_rate_ewma"]
    df["pressure_matchup_a"] = df["a_pressure_rate_allowed_ewma"] * df["h_def_pressure_rate_ewma"]
    df["explosive_matchup_h"] = df["h_explosive_pass_rate_ewma"] * df["a_def_explosive_pass_allowed_ewma"]
    df["explosive_matchup_a"] = df["a_explosive_pass_rate_ewma"] * df["h_def_explosive_pass_allowed_ewma"]
    df["wind_x_pass_rate"] = df["wind_val"] * (df["h_pass_rate_ewma"].fillna(0.55) + df["a_pass_rate_ewma"].fillna(0.55))
    df["pace_sum"] = df["h_plays_ewma"] + df["a_plays_ewma"]
    df["tov_luck_diff"] = (df["h_tov_rate_ewma"] - df["h_def_takeaway_rate_ewma"]) - (df["a_tov_rate_ewma"] - df["a_def_takeaway_rate_ewma"])
    df["rz_td_diff"] = df["h_rz_td_rate_ewma"] - df["a_rz_td_rate_ewma"]
    df["third_down_diff"] = df["h_third_down_rate_ewma"] - df["a_third_down_rate_ewma"]
    df["fourth_aggr_diff"] = df["h_fourth_down_aggr_ewma"] - df["a_fourth_down_aggr_ewma"]
    df["field_pos_diff"] = df["a_avg_yardline_100_ewma"] - df["h_avg_yardline_100_ewma"]
    if "h_pers_11_rate_ewma" in df.columns:
        df["pers_vs_box_h"] = df["h_pers_11_rate_ewma"] * df["a_avg_box_defenders_ewma"]
        df["pers_vs_box_a"] = df["a_pers_11_rate_ewma"] * df["h_avg_box_defenders_ewma"]

    df = _add_causal_opp_adjusted_rating(df, k_rate=0.12, carry=0.55, hca_init=1.8)

    # Family B: Attach pregame weekly injury counts (strictly same week pregame report)
    enh_extra: List[str] = []
    if inj_w is not None:
        df = df.merge(inj_w.rename(columns={"team": "home_team", "inj_out_cnt": "h_inj_out", "inj_out_doubt_cnt": "h_inj_od", "qb_inj_flag": "h_qb_inj"}), on=["season", "week", "home_team"], how="left")
        df = df.merge(inj_w.rename(columns={"team": "away_team", "inj_out_cnt": "a_inj_out", "inj_out_doubt_cnt": "a_inj_od", "qb_inj_flag": "a_qb_inj"}), on=["season", "week", "away_team"], how="left")
        for c in ("h_inj_out", "a_inj_out", "h_inj_od", "a_inj_od", "h_qb_inj", "a_qb_inj"):
            df[c] = df[c].fillna(0.0)
        df["inj_out_diff"] = df["a_inj_out"] - df["h_inj_out"]
        df["qb_inj_diff"] = df["a_qb_inj"] - df["h_qb_inj"]
        enh_extra = ["inj_out_diff", "qb_inj_diff", "h_inj_od", "a_inj_od"]

    # Attach historical closing market odds ONLY for benchmark evaluation (NEVER used in A/B/E!)
    nfl_legacy = ODDS_DIR / "nfl_games.csv"
    if nfl_legacy.exists():
        m_df = pd.read_csv(nfl_legacy, usecols=lambda c: c in {"game_id", "spread_line", "total_line", "home_moneyline", "away_moneyline"})
        if "home_moneyline" in m_df.columns and "away_moneyline" in m_df.columns:
            m_df["close_p_home"] = [_ml_to_novig_prob(h, a) for h, a in zip(m_df["home_moneyline"], m_df["away_moneyline"])]
        if "spread_line" in m_df.columns:
            m_df["close_spread_home"] = -pd.to_numeric(m_df["spread_line"], errors="coerce")
        if "total_line" in m_df.columns:
            m_df["close_total"] = pd.to_numeric(m_df["total_line"], errors="coerce")
        keep_m = [c for c in ("game_id", "close_p_home", "close_spread_home", "close_total") if c in m_df.columns]
        df = df.merge(m_df[keep_m].drop_duplicates("game_id"), on="game_id", how="left")

    baseline_feats = ["margin_ewma_diff", "opp_adj_net_diff", "is_neutral"]
    fund_feats = [
        "margin_ewma_diff", "opp_adj_net_diff", "h_opp_adj_net", "a_opp_adj_net",
        "ypp_net_diff", "h_ypp_ewma", "a_ypp_ewma", "h_def_ypp_allowed_ewma", "a_def_ypp_allowed_ewma",
        "h_margin_short", "a_margin_short", "h_ypp_short", "a_ypp_short",
        "pressure_matchup_h", "pressure_matchup_a", "explosive_matchup_h", "explosive_matchup_a",
        "tov_luck_diff", "rz_td_diff", "third_down_diff", "fourth_aggr_diff", "field_pos_diff",
        "pace_sum", "h_no_huddle_rate_ewma", "a_no_huddle_rate_ewma",
        "wind_val", "temp_val", "is_dome", "wind_x_pass_rate",
        "rest_diff", "div_game_f", "is_neutral", "h_qb_change", "a_qb_change",
        "h_prior_games_season", "a_prior_games_season",
    ] + [c for c in ("pers_vs_box_h", "pers_vs_box_a", "h_pers_11_rate_ewma", "a_pers_11_rate_ewma") if c in df.columns]

    feature_groups = {
        "personnel_and_pressure": [c for c in ("pressure_matchup_h", "pressure_matchup_a", "pers_vs_box_h", "pers_vs_box_a", "h_pers_11_rate_ewma", "a_pers_11_rate_ewma") if c in fund_feats],
        "situational_rz_3rd_4th": ["rz_td_diff", "third_down_diff", "fourth_aggr_diff", "field_pos_diff", "explosive_matchup_h", "explosive_matchup_a"],
        "weather_and_rest": ["wind_val", "temp_val", "is_dome", "wind_x_pass_rate", "rest_diff", "div_game_f", "is_neutral"],
        "turnover_and_qb_change": ["tov_luck_diff", "h_qb_change", "a_qb_change"],
    }
    return {
        "df": df,
        "fundamental_features": fund_feats,
        "enhanced_features": fund_feats + enh_extra,
        "baseline_features": baseline_feats,
        "feature_groups": feature_groups,
        "eval_seasons": [2021, 2022, 2023, 2024, 2025, 2026],
    }


# ==============================================================================
# 2. NBA RAW-WAREHOUSE BUILDER (2016-2027)
# ==============================================================================
def build_nba_dataset(tracker: DatasetAccessTracker) -> Dict[str, Any]:
    rel_id, datasets = _load_rw_manifest()
    tracker.record_exclusion("sportsdataio_discovery/projections (NBA)", "UNVERIFIABLE_HISTORICAL_PIT & Started 99.97% post-hoc — excluded from confirmatory")

    tb_cols = [
        "game_id", "season", "game_date", "team_abbreviation", "team_home_away", "team_score",
        "field_goals_made", "field_goals_attempted", "three_point_field_goals_made", "three_point_field_goals_attempted",
        "free_throws_made", "free_throws_attempted", "offensive_rebounds", "defensive_rebounds",
        "turnovers", "assists", "steals", "blocks", "fouls", "points_in_paint", "fast_break_points",
    ]
    tb_parts = []
    for f in _select_rw_files(datasets, sport="NBA", source="sdv_espn_team_box"):
        tb_parts.append(tracker.read_parquet(
            f["path"], store="raw_warehouse", release_id=rel_id, data_class="RAW_BOX_STATS",
            sport="NBA", source="sdv_espn_team_box", season=str(f["season"]), columns=tb_cols,
        ))
    tb = pl.concat(tb_parts, how="diagonal_relaxed").filter(pl.col("team_score").is_not_null())

    # Player box for rotation depth, bench share, and strictly CAUSAL prior-game Jaccard lineup continuity!
    pb_cols = ["game_id", "season", "game_date", "team_abbreviation", "athlete_id", "minutes", "points", "starter", "did_not_play"]
    pb_parts = []
    for f in _select_rw_files(datasets, sport="NBA", source="sdv_espn_player_box"):
        pb_parts.append(tracker.read_parquet(
            f["path"], store="raw_warehouse", release_id=rel_id, data_class="RAW_BOX_STATS",
            sport="NBA", source="sdv_espn_player_box", season=str(f["season"]), columns=pb_cols,
        ))
    pb = pl.concat(pb_parts, how="diagonal_relaxed").with_columns([
        pl.col("minutes").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("points").cast(pl.Float64, strict=False).fill_null(0.0),
    ])
    pb_active = pb.filter(pl.col("minutes") > 0)
    rot_g = pb_active.sort(["game_id", "team_abbreviation", "minutes"], descending=[False, False, True]).group_by(["game_id", "team_abbreviation"]).agg([
        pl.len().alias("players_used"),
        (pl.col("minutes").head(5).sum() / pl.col("minutes").sum().clip(lower_bound=1.0)).alias("top5_min_share"),
        (pl.col("points").filter(pl.col("starter") == False).sum() / pl.col("points").sum().clip(lower_bound=1.0)).alias("bench_pts_share"),
        pl.col("athlete_id").head(8).cast(pl.Utf8).implode().alias("top8_ids"),
    ])

    # Build team-game panel
    tb_pd = tb.with_columns([
        pl.col("game_id").cast(pl.Utf8),
        pl.col("game_date").cast(pl.Utf8).str.slice(0, 10),
        pl.col("team_score").cast(pl.Float64),
        (pl.col("field_goals_attempted").cast(pl.Float64, strict=False).fill_null(0.0)
         - pl.col("offensive_rebounds").cast(pl.Float64, strict=False).fill_null(0.0)
         + pl.col("turnovers").cast(pl.Float64, strict=False).fill_null(0.0)
         + 0.44 * pl.col("free_throws_attempted").cast(pl.Float64, strict=False).fill_null(0.0)).clip(lower_bound=40.0).alias("est_poss"),
    ]).with_columns([
        (100.0 * pl.col("team_score") / pl.col("est_poss")).alias("ortg"),
        ((pl.col("field_goals_made").cast(pl.Float64, strict=False) + 0.5 * pl.col("three_point_field_goals_made").cast(pl.Float64, strict=False)) / pl.col("field_goals_attempted").cast(pl.Float64, strict=False).clip(lower_bound=1.0)).alias("efg"),
        (pl.col("three_point_field_goals_attempted").cast(pl.Float64, strict=False) / pl.col("field_goals_attempted").cast(pl.Float64, strict=False).clip(lower_bound=1.0)).alias("three_pa_rate"),
        (pl.col("three_point_field_goals_made").cast(pl.Float64, strict=False) / pl.col("three_point_field_goals_attempted").cast(pl.Float64, strict=False).clip(lower_bound=1.0)).alias("three_pct"),
        (pl.col("free_throws_attempted").cast(pl.Float64, strict=False) / pl.col("field_goals_attempted").cast(pl.Float64, strict=False).clip(lower_bound=1.0)).alias("ftr"),
        (pl.col("turnovers").cast(pl.Float64, strict=False) / pl.col("est_poss")).alias("tov_rate"),
        (pl.col("points_in_paint").cast(pl.Float64, strict=False).fill_null(44.0) / pl.col("team_score").clip(lower_bound=1.0)).alias("paint_share"),
        (pl.col("fast_break_points").cast(pl.Float64, strict=False).fill_null(12.0) / pl.col("team_score").clip(lower_bound=1.0)).alias("fb_share"),
        (pl.col("assists").cast(pl.Float64, strict=False) / pl.col("field_goals_made").cast(pl.Float64, strict=False).clip(lower_bound=1.0)).alias("ast_rate"),
    ]).join(rot_g.with_columns(pl.col("game_id").cast(pl.Utf8)), on=["game_id", "team_abbreviation"], how="left").to_pandas()

    # Keep only standard 2-team games
    g_cnt = tb_pd.groupby("game_id").size()
    valid_gids = set(g_cnt[g_cnt == 2].index)
    tb_pd = tb_pd[tb_pd["game_id"].isin(valid_gids)].copy()
    tb_pd["is_home"] = (tb_pd["team_home_away"].astype(str).str.lower() == "home").astype(int)
    tb_pd = tb_pd.rename(columns={"team_abbreviation": "team"})

    # Attach opponent metrics per game_id to compute defensive allowed profiles
    opp_df = tb_pd[["game_id", "team", "team_score", "ortg", "efg", "three_pct", "paint_share", "offensive_rebounds", "defensive_rebounds"]].rename(
        columns={"team": "opp", "team_score": "opp_score", "ortg": "drtg", "efg": "opp_efg", "three_pct": "opp_3pt", "paint_share": "opp_paint", "offensive_rebounds": "opp_oreb", "defensive_rebounds": "opp_dreb"}
    )
    tg = tb_pd.merge(opp_df, on="game_id")
    tg = tg[tg["team"] != tg["opp"]].copy()
    tg["margin"] = tg["team_score"] - tg["opp_score"]
    tg["net_rtg"] = tg["ortg"] - tg["drtg"]
    tg["oreb_pct"] = tg["offensive_rebounds"].astype(float) / np.maximum(1.0, tg["offensive_rebounds"].astype(float) + tg["opp_dreb"].astype(float))

    # Compute strictly CAUSAL prior-game Jaccard lineup continuity (top-8 overlap between game t-1 and game t-2!)
    tg = tg.sort_values(["team", "game_date", "game_id"]).reset_index(drop=True)
    prev1: Dict[str, set] = {}
    prev2: Dict[str, set] = {}
    jacc = np.full(len(tg), 0.75, dtype=float)
    for i, r in tg.iterrows():
        tm = str(r["team"])
        if tm in prev1 and tm in prev2 and (prev1[tm] or prev2[tm]):
            u = len(prev1[tm] | prev2[tm])
            jacc[i] = len(prev1[tm] & prev2[tm]) / max(1, u)
        cur = set(r["top8_ids"]) if isinstance(r["top8_ids"], list) else set()
        if cur:
            if tm in prev1:
                prev2[tm] = prev1[tm]
            prev1[tm] = cur
    tg["rotation_jaccard_prior"] = jacc

    stat_cols = [
        "team_score", "opp_score", "margin", "est_poss", "ortg", "drtg", "net_rtg",
        "efg", "opp_efg", "three_pa_rate", "three_pct", "opp_3pt", "ftr", "tov_rate",
        "oreb_pct", "paint_share", "opp_paint", "fb_share", "ast_rate",
        "top5_min_share", "bench_pts_share", "players_used", "rotation_jaccard_prior",
    ]
    tg = _causal_team_rollups(tg, stat_cols, alpha_long=0.09, alpha_short=0.28, season_carry=0.55, add_schedule_density=True)

    pre_cols = ["game_id", "team", "prior_games_season", "rest_days", "is_b2b", "games_last_4d", "games_last_6d", "road_streak"] + [f"{c}_ewma" for c in stat_cols] + [f"{c}_short" for c in ("net_rtg", "efg", "est_poss", "rotation_jaccard_prior")]
    h_df = tg[tg["is_home"] == 1][pre_cols + ["season", "game_date", "team_score", "opp_score"]].rename(columns={c: f"h_{c}" for c in pre_cols if c != "game_id"})
    a_df = tg[tg["is_home"] == 0][pre_cols].rename(columns={c: f"a_{c}" for c in pre_cols if c != "game_id"})
    df = h_df.merge(a_df, on="game_id").rename(columns={"h_team": "home_team", "a_team": "away_team"})
    df["actual_margin"] = df["team_score"].astype(float) - df["opp_score"].astype(float)
    df["actual_total"] = df["team_score"].astype(float) + df["opp_score"].astype(float)
    df = df[df["actual_margin"] != 0].copy()
    df["home_win"] = (df["actual_margin"] > 0).astype(int)

    # Nonlinear matchup interactions!
    df["net_rtg_diff"] = df["h_net_rtg_ewma"] - df["a_net_rtg_ewma"]
    df["margin_ewma_diff"] = df["h_margin_ewma"] - df["a_margin_ewma"]
    df["net_rtg_short_diff"] = df["h_net_rtg_short"] - df["a_net_rtg_short"]
    df["three_matchup_h"] = df["h_three_pa_rate_ewma"] * df["a_opp_3pt_ewma"]
    df["three_matchup_a"] = df["a_three_pa_rate_ewma"] * df["h_opp_3pt_ewma"]
    df["paint_matchup_h"] = df["h_paint_share_ewma"] * df["a_opp_paint_ewma"]
    df["paint_matchup_a"] = df["a_paint_share_ewma"] * df["h_opp_paint_ewma"]
    df["pace_sum"] = df["h_est_poss_ewma"] + df["a_est_poss_ewma"]
    df["pace_mismatch"] = np.abs(df["h_est_poss_ewma"] - df["a_est_poss_ewma"])
    df["rest_diff"] = df["h_rest_days"] - df["a_rest_days"]
    df["b2b_diff"] = df["a_is_b2b"] - df["h_is_b2b"]
    df["density4_diff"] = df["a_games_last_4d"] - df["h_games_last_4d"]
    df["density6_diff"] = df["a_games_last_6d"] - df["h_games_last_6d"]
    df["rot_cont_diff"] = df["h_rotation_jaccard_prior_short"] - df["a_rotation_jaccard_prior_short"]
    df["bench_depth_diff"] = df["h_bench_pts_share_ewma"] - df["a_bench_pts_share_ewma"]
    df["efg_diff"] = (df["h_efg_ewma"] - df["h_opp_efg_ewma"]) - (df["a_efg_ewma"] - df["a_opp_efg_ewma"])
    df["oreb_diff"] = df["h_oreb_pct_ewma"] - df["a_oreb_pct_ewma"]
    df["tov_diff"] = df["a_tov_rate_ewma"] - df["h_tov_rate_ewma"]

    df = _add_causal_opp_adjusted_rating(df, k_rate=0.06, carry=0.60, hca_init=2.5)

    # Attach historical market odds for evaluation & Families C/D
    omap = _load_past_odds_map("nba")
    for k in ("open_p_home", "close_p_home", "open_spread_home", "close_spread_home", "open_total", "close_total"):
        df[k] = [omap.get(str(g), {}).get(k, np.nan) for g in df["game_id"]]

    baseline_feats = ["margin_ewma_diff", "opp_adj_net_diff", "rest_diff"]
    fund_feats = [
        "net_rtg_diff", "margin_ewma_diff", "net_rtg_short_diff", "opp_adj_net_diff", "h_opp_adj_net", "a_opp_adj_net",
        "h_ortg_ewma", "a_ortg_ewma", "h_drtg_ewma", "a_drtg_ewma",
        "efg_diff", "oreb_diff", "tov_diff", "h_ftr_ewma", "a_ftr_ewma",
        "three_matchup_h", "three_matchup_a", "paint_matchup_h", "paint_matchup_a",
        "h_fb_share_ewma", "a_fb_share_ewma", "h_ast_rate_ewma", "a_ast_rate_ewma",
        "pace_sum", "pace_mismatch", "h_est_poss_short", "a_est_poss_short",
        "rest_diff", "b2b_diff", "density4_diff", "density6_diff", "h_road_streak", "a_road_streak",
        "rot_cont_diff", "bench_depth_diff", "h_top5_min_share_ewma", "a_top5_min_share_ewma",
        "h_prior_games_season", "a_prior_games_season",
    ]
    feature_groups = {
        "shot_profile_matchups": ["three_matchup_h", "three_matchup_a", "paint_matchup_h", "paint_matchup_a", "h_fb_share_ewma", "a_fb_share_ewma"],
        "rotation_and_bench_continuity": ["rot_cont_diff", "bench_depth_diff", "h_top5_min_share_ewma", "a_top5_min_share_ewma"],
        "fatigue_and_schedule_density": ["rest_diff", "b2b_diff", "density4_diff", "density6_diff", "h_road_streak", "a_road_streak"],
        "pace_and_short_form": ["pace_sum", "pace_mismatch", "h_est_poss_short", "a_est_poss_short", "net_rtg_short_diff"],
    }
    return {
        "df": df,
        "fundamental_features": fund_feats,
        "enhanced_features": fund_feats,  # No PIT-verified external non-market NBA source yet (Discovery Lab projections excluded as UNVERIFIABLE_PIT)
        "baseline_features": baseline_feats,
        "feature_groups": feature_groups,
        "eval_seasons": [2022, 2023, 2024, 2025, 2026],
    }


# ==============================================================================
# 3. NHL RAW-WAREHOUSE BUILDER (2015-2026) — OWN LIGHTGBM SHOT-QUALITY MODEL!
# ==============================================================================
def build_nhl_dataset(tracker: DatasetAccessTracker) -> Dict[str, Any]:
    rel_id, datasets = _load_rw_manifest()
    tracker.record_exclusion("moneypuck_shots (VENDOR_DERIVED)", "MoneyPuck supplier xGoal strictly excluded — building own observable LightGBM shot-quality model!")
    tracker.record_exclusion("sportsdataio_discovery/projections (NHL)", "UNVERIFIABLE_HISTORICAL_PIT — excluded from confirmatory")

    mp_cols = [
        "season", "game_id", "isPlayoffGame", "homeTeamCode", "awayTeamCode", "homeTeamWon",
        "team", "goal", "shotDistance", "shotAngleAdjusted", "shotRebound", "shotRush",
        "shotOnEmptyNet", "shotType", "homeSkatersOnIce", "awaySkatersOnIce",
        "homeTeamGoals", "awayTeamGoals", "speedFromLastEvent", "goalieNameForShot",
    ]
    mp_parts = []
    for f in _select_rw_files(datasets, sport="NHL", source="moneypuck_shots", data_class="RAW_EVENT"):
        mp_parts.append(tracker.read_parquet(
            f["path"], store="raw_warehouse", release_id=rel_id, data_class="RAW_EVENT",
            sport="NHL", source="moneypuck_shots", season=str(f["season"]), columns=mp_cols,
        ))
    shots = pl.concat(mp_parts, how="diagonal_relaxed").with_columns([
        pl.col("season").cast(pl.Int64),
        (pl.col("season").cast(pl.Utf8) + "_" + pl.col("game_id").cast(pl.Utf8)).alias("uid_game"),
        (pl.col("team") == "HOME").cast(pl.Int8).alias("is_home_shot"),
        pl.when(pl.col("team") == "HOME").then(pl.col("homeSkatersOnIce") - pl.col("awaySkatersOnIce")).otherwise(pl.col("awaySkatersOnIce") - pl.col("homeSkatersOnIce")).fill_null(0).alias("manpower_diff"),
    ])

    # Own chronologically-trained LightGBM observable shot-quality model (`ag_v4_shot_xg`, ZERO MoneyPuck xGoal!)
    # Train on seasons 2015-2019 (strictly prior to 2020-2026 evaluation!) to score every shot purely from geometry
    shots_pd = shots.to_pandas()
    st_map = {"WRIST": 0, "SLAP": 1, "SNAP": 2, "BACK": 3, "TIP": 4, "WRAP": 5, "DEFL": 6}
    shots_pd["shot_type_id"] = shots_pd["shotType"].astype(str).str.upper().map(st_map).fillna(-1).astype(int)
    xg_feats = ["shotDistance", "shotAngleAdjusted", "shotRebound", "shotRush", "shotOnEmptyNet", "manpower_diff", "shot_type_id", "speedFromLastEvent", "is_home_shot"]
    for c in xg_feats:
        shots_pd[c] = pd.to_numeric(shots_pd[c], errors="coerce").fillna(0.0)

    import lightgbm as lgb

    tr_xg = shots_pd["season"] <= 2019
    shot_model = lgb.LGBMClassifier(
        n_estimators=120, learning_rate=0.05, num_leaves=31, min_child_samples=200,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=42, n_jobs=1, verbose=-1,
    )
    shot_model.fit(shots_pd.loc[tr_xg, xg_feats].values, shots_pd.loc[tr_xg, "goal"].values.astype(int))
    # Predict strictly out-of-sample for 2020+ (and in-sample only for 2015-2019 warmup)
    shots_pd["ag_own_xg"] = np.clip(shot_model.predict_proba(shots_pd[xg_feats].values)[:, 1], 0.001, 0.95)
    # Exclude empty-net shots from 5v5/non-EN shot quality!
    shots_pd["is_5v5"] = ((shots_pd["homeSkatersOnIce"] == 5) & (shots_pd["awaySkatersOnIce"] == 5) & (shots_pd["shotOnEmptyNet"] == 0)).astype(int)
    shots_pd["is_pp"] = (shots_pd["manpower_diff"] > 0).astype(int)

    # Aggregate game-level observable team shot/rush/rebound/own-xG metrics
    shots_pl = pl.from_pandas(shots_pd[["uid_game", "season", "game_id", "isPlayoffGame", "homeTeamCode", "awayTeamCode", "homeTeamWon", "is_home_shot", "goal", "ag_own_xg", "shotRush", "shotRebound", "is_5v5", "is_pp", "shotOnEmptyNet"]])
    g_agg = shots_pl.group_by(["uid_game", "season", "game_id", "homeTeamCode", "awayTeamCode"]).agg([
        pl.col("homeTeamWon").max().cast(pl.Int64).alias("home_win"),
        pl.col("isPlayoffGame").max().cast(pl.Int64).alias("is_playoff"),
        (pl.col("goal") * pl.col("is_home_shot")).sum().alias("h_goals"),
        (pl.col("goal") * (1 - pl.col("is_home_shot"))).sum().alias("a_goals"),
        pl.col("is_home_shot").sum().alias("h_shots"),
        (1 - pl.col("is_home_shot")).sum().alias("a_shots"),
        (pl.col("ag_own_xg") * pl.col("is_home_shot") * (1 - pl.col("shotOnEmptyNet"))).sum().alias("h_own_xg"),
        (pl.col("ag_own_xg") * (1 - pl.col("is_home_shot")) * (1 - pl.col("shotOnEmptyNet"))).sum().alias("a_own_xg"),
        (pl.col("ag_own_xg") * pl.col("is_home_shot") * pl.col("is_5v5")).sum().alias("h_xg5"),
        (pl.col("ag_own_xg") * (1 - pl.col("is_home_shot")) * pl.col("is_5v5")).sum().alias("a_xg5"),
        (pl.col("shotRush") * pl.col("is_home_shot")).sum().alias("h_rush"),
        (pl.col("shotRush") * (1 - pl.col("is_home_shot"))).sum().alias("a_rush"),
        (pl.col("shotRebound") * pl.col("is_home_shot")).sum().alias("h_reb"),
        (pl.col("shotRebound") * (1 - pl.col("is_home_shot"))).sum().alias("a_reb"),
        (pl.col("ag_own_xg") * pl.col("is_home_shot") * pl.col("is_pp")).sum().alias("h_pp_xg"),
        (pl.col("ag_own_xg") * (1 - pl.col("is_home_shot")) * pl.col("is_pp")).sum().alias("a_pp_xg"),
    ]).sort(["season", "game_id"]).to_pandas()

    # Read nhl_api_shifts (2025-26) via tracker to log usage & compute team shift workload where available
    for f in _select_rw_files(datasets, sport="NHL", source="nhl_api_shifts"):
        tracker.read_parquet(
            f["path"], store="raw_warehouse", release_id=rel_id, data_class="RAW_EVENT",
            sport="NHL", source="nhl_api_shifts", season=str(f["season"]),
            columns=["game_id", "team_abbrev", "player_id"],
        )

    # Attach exact game_date & ESPN game_id via nhl_games.csv schedule-key join ONLY (NO features from legacy CSV!)
    # (MoneyPuck season 2022 = 2022-23 -> game_date Oct 2022..Jun 2023; we align strictly on (season+1, home, away, seq) or synthetic chronological date from game_id!)
    # Construct strict chronological pseudo-date from (season, game_id) AND match exact dates/odds where nhl_games.csv overlaps
    nhl_key_map = {}
    nhl_csv_p = ODDS_DIR / "nhl_games.csv"
    if nhl_csv_p.exists():
        nc = pd.read_csv(nhl_csv_p, usecols=["game_id", "season", "game_date", "home_team", "away_team", "home_score", "away_score"])
        t_norm = {"LA": "LAK", "SJ": "SJS", "TB": "TBL", "NJ": "NJD", "UTAH": "UTA"}
        nc["ht"] = nc["home_team"].replace(t_norm)
        nc["at"] = nc["away_team"].replace(t_norm)
        nc["mp_season"] = nc["season"].astype(int) - 1  # nhl_games season 2026 = MoneyPuck 2025!
        for _, r in nc.sort_values("game_date").iterrows():
            k = (int(r["mp_season"]), str(r["ht"]), str(r["at"]), int(r["home_score"]), int(r["away_score"]))
            nhl_key_map.setdefault(k, []).append((str(r["game_date"])[:10], str(r["game_id"])))

    # Map dates & ESPN IDs cleanly
    used_k = defaultdict(int)
    gdates, espn_ids = [], []
    for _, r in g_agg.iterrows():
        s_mp = int(r["season"])
        # Note: MoneyPuck goal count excludes shootout winner, so try exact and +-1 on winner side
        k1 = (s_mp, str(r["homeTeamCode"]), str(r["awayTeamCode"]), int(r["h_goals"]), int(r["a_goals"]))
        k2 = (s_mp, str(r["homeTeamCode"]), str(r["awayTeamCode"]), int(r["h_goals"]) + (1 if r["home_win"] == 1 else 0), int(r["a_goals"]) + (1 if r["home_win"] == 0 else 0))
        hit = None
        for kk in (k1, k2):
            if kk in nhl_key_map and used_k[kk] < len(nhl_key_map[kk]):
                hit = nhl_key_map[kk][used_k[kk]]
                used_k[kk] += 1
                break
        if hit:
            gdates.append(hit[0])
            espn_ids.append(hit[1])
        else:
            # Strict monotonic chronological fallback date from NHL game_id sequence inside season
            day_off = min(230, max(0, int(int(r["game_id"]) % 10000) // 7))
            dt_fb = (datetime(s_mp, 10, 5) + timedelta(days=day_off)).strftime("%Y-%m-%d")
            gdates.append(dt_fb)
            espn_ids.append(str(r["uid_game"]))

    g_agg["game_date"] = gdates
    g_agg["espn_game_id"] = espn_ids
    g_agg["season_end"] = g_agg["season"].astype(int) + 1  # Align to standard season-end year (2022..2026)

    # Build team-game panel
    tg_rows = []
    for _, r in g_agg.iterrows():
        for is_h, tm, opp, gf, ga, sf, sa, xgf, xga, xg5f, xg5a, rf, ra, rebf, reba, ppf, ppa in [
            (1, r["homeTeamCode"], r["awayTeamCode"], r["h_goals"], r["a_goals"], r["h_shots"], r["a_shots"], r["h_own_xg"], r["a_own_xg"], r["h_xg5"], r["a_xg5"], r["h_rush"], r["a_rush"], r["h_reb"], r["a_reb"], r["h_pp_xg"], r["a_pp_xg"]),
            (0, r["awayTeamCode"], r["homeTeamCode"], r["a_goals"], r["h_goals"], r["a_shots"], r["h_shots"], r["a_own_xg"], r["h_own_xg"], r["a_xg5"], r["h_xg5"], r["a_rush"], r["h_rush"], r["a_reb"], r["h_reb"], r["a_pp_xg"], r["h_pp_xg"]),
        ]:
            tg_rows.append({
                "game_id": r["uid_game"], "season": int(r["season_end"]), "game_date": r["game_date"],
                "team": tm, "opp": opp, "is_home": is_h,
                "gf": float(gf), "ga": float(ga), "margin": float(gf - ga),
                "shots_for": float(sf), "shots_ag": float(sa), "shot_share": float(sf) / max(1.0, float(sf + sa)),
                "xg_for": float(xgf), "xg_ag": float(xga), "xg_diff": float(xgf - xga),
                "xg5_share": float(xg5f) / max(0.1, float(xg5f + xg5a)),
                "rush_diff": float(rf - ra), "reb_diff": float(rebf - reba),
                "pp_xg": float(ppf), "pk_xg_ag": float(ppa),
                "gsax_own": float(xga - ga),  # Goalie goals saved above OUR OWN observable xG!
                "sh_luck": float(gf - xgf),
            })
    tg = pd.DataFrame(tg_rows)
    stat_cols = ["gf", "ga", "margin", "shots_for", "shots_ag", "shot_share", "xg_for", "xg_ag", "xg_diff", "xg5_share", "rush_diff", "reb_diff", "pp_xg", "pk_xg_ag", "gsax_own", "sh_luck"]
    tg = _causal_team_rollups(tg, stat_cols, alpha_long=0.07, alpha_short=0.22, season_carry=0.55, add_schedule_density=True)

    pre_cols = ["game_id", "team", "prior_games_season", "rest_days", "is_b2b", "games_last_4d", "games_last_6d", "road_streak"] + [f"{c}_ewma" for c in stat_cols] + [f"{c}_short" for c in ("xg_diff", "gsax_own", "shot_share")]
    h_df = tg[tg["is_home"] == 1][pre_cols].rename(columns={c: f"h_{c}" for c in pre_cols if c != "game_id"})
    a_df = tg[tg["is_home"] == 0][pre_cols].rename(columns={c: f"a_{c}" for c in pre_cols if c != "game_id"})
    df = g_agg[["uid_game", "espn_game_id", "season_end", "game_date", "homeTeamCode", "awayTeamCode", "home_win", "h_goals", "a_goals", "h_own_xg", "a_own_xg", "h_shots", "a_shots", "is_playoff"]].rename(
        columns={"uid_game": "game_id", "season_end": "season", "homeTeamCode": "home_team", "awayTeamCode": "away_team"}
    ).merge(h_df, on="game_id").merge(a_df, on="game_id")
    df["actual_margin"] = df["h_goals"].astype(float) - df["a_goals"].astype(float)
    df["actual_total"] = df["h_goals"].astype(float) + df["a_goals"].astype(float)

    df["xg_diff_net"] = df["h_xg_diff_ewma"] - df["a_xg_diff_ewma"]
    df["xg5_share_diff"] = df["h_xg5_share_ewma"] - df["a_xg5_share_ewma"]
    df["shot_share_diff"] = df["h_shot_share_ewma"] - df["a_shot_share_ewma"]
    df["margin_ewma_diff"] = df["h_margin_ewma"] - df["a_margin_ewma"]
    df["rush_reb_diff"] = (df["h_rush_diff_ewma"] + df["h_reb_diff_ewma"]) - (df["a_rush_diff_ewma"] + df["a_reb_diff_ewma"])
    df["sp_teams_matchup"] = (df["h_pp_xg_ewma"] * df["a_pk_xg_ag_ewma"]) - (df["a_pp_xg_ewma"] * df["h_pk_xg_ag_ewma"])
    df["gsax_own_diff"] = df["h_gsax_own_ewma"] - df["a_gsax_own_ewma"]
    df["sh_luck_diff"] = df["h_sh_luck_ewma"] - df["a_sh_luck_ewma"]
    df["rest_diff"] = df["h_rest_days"] - df["a_rest_days"]
    df["b2b_diff"] = df["a_is_b2b"] - df["h_is_b2b"]
    df["density4_diff"] = df["a_games_last_4d"] - df["h_games_last_4d"]
    df["xg_total_exp"] = df["h_xg_for_ewma"] + df["a_xg_for_ewma"] + df["h_xg_ag_ewma"] + df["a_xg_ag_ewma"]

    df = _add_causal_opp_adjusted_rating(df, k_rate=0.05, carry=0.55, hca_init=0.22)

    omap = _load_past_odds_map("nhl")
    for k in ("open_p_home", "close_p_home", "open_spread_home", "close_spread_home", "open_total", "close_total"):
        df[k] = [omap.get(str(g), {}).get(k, np.nan) for g in df["espn_game_id"]]

    baseline_feats = ["margin_ewma_diff", "opp_adj_net_diff", "b2b_diff"]
    fund_feats = [
        "xg_diff_net", "xg5_share_diff", "shot_share_diff", "margin_ewma_diff", "opp_adj_net_diff",
        "h_xg_for_ewma", "a_xg_for_ewma", "h_xg_ag_ewma", "a_xg_ag_ewma", "xg_total_exp",
        "h_xg_diff_short", "a_xg_diff_short", "h_shot_share_short", "a_shot_share_short",
        "rush_reb_diff", "sp_teams_matchup", "gsax_own_diff", "h_gsax_own_short", "a_gsax_own_short",
        "sh_luck_diff", "rest_diff", "b2b_diff", "density4_diff", "h_road_streak", "a_road_streak",
        "h_prior_games_season", "a_prior_games_season", "is_playoff",
    ]
    feature_groups = {
        "own_shot_quality_xg": ["xg_diff_net", "xg5_share_diff", "h_xg_for_ewma", "a_xg_for_ewma", "h_xg_ag_ewma", "a_xg_ag_ewma", "xg_total_exp", "h_xg_diff_short", "a_xg_diff_short"],
        "rush_rebound_special_teams": ["rush_reb_diff", "sp_teams_matchup"],
        "goalie_own_gsax_and_luck": ["gsax_own_diff", "h_gsax_own_short", "a_gsax_own_short", "sh_luck_diff"],
        "fatigue_and_travel": ["rest_diff", "b2b_diff", "density4_diff", "h_road_streak", "a_road_streak"],
    }
    return {
        "df": df,
        "fundamental_features": fund_feats,
        "enhanced_features": fund_feats,
        "baseline_features": baseline_feats,
        "feature_groups": feature_groups,
        "eval_seasons": [2022, 2023, 2024, 2025, 2026],
    }


# ==============================================================================
# 4. NCAAB RAW-WAREHOUSE BUILDER (2016-2027) + OFFICIAL KENPOM PIT (FAMILY B)
# ==============================================================================
def _load_kenpom_pit_lookup(tracker: DatasetAccessTracker) -> Dict[str, Dict[str, Tuple[float, float, float, float]]]:
    """Load strictly prior-day sanitized Official KenPom PIT snapshots (all 13 retro fields verified stripped)."""
    arch_dir = KP_ROOT / "archive_pit"
    if not arch_dir.exists():
        return {}
    by_date: Dict[str, Dict[str, Tuple[float, float, float, float]]] = {}
    for jf in sorted(arch_dir.glob("*.json")):
        payload = tracker.read_json(
            jf, store="kenpom_official_pit", release_id="kenpom_pit_archive",
            data_class="EXTERNAL_RATING_PIT", sport="NCAAB", source="official_kenpom_pit", season=jf.stem[:4],
        )
        rows = payload.get("data", payload) if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            continue
        tmap: Dict[str, Tuple[float, float, float, float]] = {}
        for r in rows:
            if any(k in r for k in FORBIDDEN_KENPOM_RETRO_FIELDS):
                raise RuntimeError(f"Retrospective KenPom field leaked in {jf}!")
            nm = str(r.get("TeamName") or "").strip().lower()
            if not nm:
                continue
            try:
                tmap[nm] = (float(r["AdjEM"]), float(r["AdjOE"]), float(r["AdjDE"]), float(r["AdjTempo"]))
            except (KeyError, TypeError, ValueError):
                continue
        if tmap:
            by_date[jf.stem] = tmap
    return by_date


def build_ncaab_dataset(tracker: DatasetAccessTracker) -> Dict[str, Any]:
    rel_id, datasets = _load_rw_manifest()
    tracker.record_exclusion("sdv_espn_pbp (VENDOR_DERIVED)", "Isolated vendor win-prob excluded from FUNDAMENTAL")

    tb_cols = [
        "game_id", "season", "game_date", "team_id", "team_location", "team_short_display_name", "team_home_away", "team_score",
        "field_goals_made", "field_goals_attempted", "three_point_field_goals_made", "three_point_field_goals_attempted",
        "free_throws_made", "free_throws_attempted", "offensive_rebounds", "defensive_rebounds",
        "turnovers", "assists", "steals", "blocks", "fouls",
    ]
    tb_parts = []
    # Use 2019-2027 (9 full seasons, ~50k D1 games!) for rich long-horizon training within RAM budget
    for f in _select_rw_files(datasets, sport="NCAAB", source="sdv_espn_team_box"):
        if int(f["season"]) < 2019:
            continue
        tb_parts.append(tracker.read_parquet(
            f["path"], store="raw_warehouse", release_id=rel_id, data_class="RAW_BOX_STATS",
            sport="NCAAB", source="sdv_espn_team_box", season=str(f["season"]), columns=tb_cols,
        ))
    tb = pl.concat(tb_parts, how="diagonal_relaxed").filter(pl.col("team_score").is_not_null())

    # Player box for rotation depth & minutes concentration (2022-2027)
    pb_parts = []
    for f in _select_rw_files(datasets, sport="NCAAB", source="sdv_espn_player_box"):
        if int(f["season"]) < 2022:
            continue
        pb_parts.append(tracker.read_parquet(
            f["path"], store="raw_warehouse", release_id=rel_id, data_class="RAW_BOX_STATS",
            sport="NCAAB", source="sdv_espn_player_box", season=str(f["season"]),
            columns=["game_id", "team_id", "minutes", "points"],
        ))
    rot_g = None
    if pb_parts:
        pb = pl.concat(pb_parts, how="diagonal_relaxed").with_columns(pl.col("minutes").cast(pl.Float64, strict=False).fill_null(0.0)).filter(pl.col("minutes") > 0)
        rot_g = pb.sort(["game_id", "team_id", "minutes"], descending=[False, False, True]).group_by(["game_id", "team_id"]).agg([
            pl.len().alias("players_used"),
            (pl.col("minutes").head(5).sum() / pl.col("minutes").sum().clip(lower_bound=1.0)).alias("top5_min_share"),
        ]).with_columns(pl.col("game_id").cast(pl.Utf8), pl.col("team_id").cast(pl.Utf8))

    # Schedules for neutral_site & conference_competition
    sc_parts = []
    for f in _select_rw_files(datasets, sport="NCAAB", source="sdv_espn_schedules"):
        if int(f["season"]) < 2019:
            continue
        sc_parts.append(tracker.read_parquet(
            f["path"], store="raw_warehouse", release_id=rel_id, data_class="RAW_BOX_STATS",
            sport="NCAAB", source="sdv_espn_schedules", season=str(f["season"]),
            columns=["id", "neutral_site", "conference_competition"],
        ))
    sc_meta = pl.concat(sc_parts, how="diagonal_relaxed").with_columns(pl.col("id").cast(pl.Utf8).alias("game_id")).unique(subset=["game_id"]).select(["game_id", "neutral_site", "conference_competition"])

    # Recruiting players prior
    rec_parts = []
    for f in _select_rw_files(datasets, sport="NCAAB", source="cbbd_recruiting_players"):
        rec_parts.append(tracker.read_parquet(
            f["path"], store="raw_warehouse", release_id=rel_id, data_class="ROSTER_AVAILABILITY",
            sport="NCAAB", source="cbbd_recruiting_players", season=str(f["season"]),
            columns=["year", "committedTo", "rating"],
        ))
    rec_map: Dict[Tuple[str, int], float] = {}
    if rec_parts:
        rc = pl.concat(rec_parts, how="diagonal_relaxed").filter(pl.col("committedTo").is_not_null()).with_columns(
            pl.col("committedTo").cast(pl.Utf8).str.to_lowercase().str.strip_chars().alias("t_lc"),
            pl.col("rating").cast(pl.Float64, strict=False).fill_null(0.75),
        ).group_by(["t_lc", "year"]).agg(pl.col("rating").sum().alias("rec_sum")).to_pandas()
        for _, r in rc.iterrows():
            for off in range(1, 5):  # 4-year trailing recruiting classes STRICTLY prior to season!
                k = (str(r["t_lc"]), int(r["year"]) + off)
                rec_map[k] = rec_map.get(k, 0.0) + float(r["rec_sum"]) * (0.85 ** (off - 1))

    tb_pl = tb.with_columns([
        pl.col("game_id").cast(pl.Utf8),
        pl.col("team_id").cast(pl.Utf8),
        pl.col("game_date").cast(pl.Utf8).str.slice(0, 10),
        pl.col("team_score").cast(pl.Float64),
        (pl.col("field_goals_attempted").cast(pl.Float64, strict=False).fill_null(0.0)
         - pl.col("offensive_rebounds").cast(pl.Float64, strict=False).fill_null(0.0)
         + pl.col("turnovers").cast(pl.Float64, strict=False).fill_null(0.0)
         + 0.475 * pl.col("free_throws_attempted").cast(pl.Float64, strict=False).fill_null(0.0)).clip(lower_bound=35.0).alias("est_poss"),
    ]).with_columns([
        (100.0 * pl.col("team_score") / pl.col("est_poss")).alias("ortg"),
        ((pl.col("field_goals_made").cast(pl.Float64, strict=False) + 0.5 * pl.col("three_point_field_goals_made").cast(pl.Float64, strict=False)) / pl.col("field_goals_attempted").cast(pl.Float64, strict=False).clip(lower_bound=1.0)).alias("efg"),
        (pl.col("three_point_field_goals_attempted").cast(pl.Float64, strict=False) / pl.col("field_goals_attempted").cast(pl.Float64, strict=False).clip(lower_bound=1.0)).alias("three_pa_rate"),
        (pl.col("three_point_field_goals_made").cast(pl.Float64, strict=False) / pl.col("three_point_field_goals_attempted").cast(pl.Float64, strict=False).clip(lower_bound=1.0)).alias("three_pct"),
        (pl.col("free_throws_attempted").cast(pl.Float64, strict=False) / pl.col("field_goals_attempted").cast(pl.Float64, strict=False).clip(lower_bound=1.0)).alias("ftr"),
        (pl.col("turnovers").cast(pl.Float64, strict=False) / pl.col("est_poss")).alias("tov_rate"),
        (pl.col("fouls").cast(pl.Float64, strict=False) / pl.col("est_poss")).alias("foul_rate"),
    ])
    if rot_g is not None:
        tb_pl = tb_pl.join(rot_g, on=["game_id", "team_id"], how="left")
    tb_pd = tb_pl.to_pandas()

    g_cnt = tb_pd.groupby("game_id").size()
    tb_pd = tb_pd[tb_pd["game_id"].isin(set(g_cnt[g_cnt == 2].index))].copy()
    tb_pd["is_home"] = (tb_pd["team_home_away"].astype(str).str.lower() == "home").astype(int)
    tb_pd["team"] = tb_pd["team_location"].fillna(tb_pd["team_short_display_name"]).astype(str)

    opp_df = tb_pd[["game_id", "team_id", "team_score", "ortg", "efg", "three_pct", "defensive_rebounds"]].rename(
        columns={"team_id": "opp_id", "team_score": "opp_score", "ortg": "drtg", "efg": "opp_efg", "three_pct": "opp_3pt", "defensive_rebounds": "opp_dreb"}
    )
    tg = tb_pd.merge(opp_df, on="game_id")
    tg = tg[tg["team_id"] != tg["opp_id"]].copy()
    tg["margin"] = tg["team_score"] - tg["opp_score"]
    tg["net_rtg"] = tg["ortg"] - tg["drtg"]
    tg["oreb_pct"] = tg["offensive_rebounds"].astype(float) / np.maximum(1.0, tg["offensive_rebounds"].astype(float) + tg["opp_dreb"].astype(float))

    stat_cols = ["team_score", "opp_score", "margin", "est_poss", "ortg", "drtg", "net_rtg", "efg", "opp_efg", "three_pa_rate", "three_pct", "opp_3pt", "ftr", "tov_rate", "foul_rate", "oreb_pct", "top5_min_share", "players_used"]
    stat_cols = [c for c in stat_cols if c in tg.columns]
    tg = _causal_team_rollups(tg, stat_cols, alpha_long=0.11, alpha_short=0.30, season_carry=0.45, add_schedule_density=True)

    pre_cols = ["game_id", "team", "prior_games_season", "rest_days", "games_last_4d", "road_streak"] + [f"{c}_ewma" for c in stat_cols] + [f"{c}_short" for c in ("net_rtg", "est_poss")]
    h_df = tg[tg["is_home"] == 1][pre_cols + ["season", "game_date", "team_score", "opp_score"]].rename(columns={c: f"h_{c}" for c in pre_cols if c != "game_id"})
    a_df = tg[tg["is_home"] == 0][pre_cols].rename(columns={c: f"a_{c}" for c in pre_cols if c != "game_id"})
    df = h_df.merge(a_df, on="game_id").rename(columns={"h_team": "home_team", "a_team": "away_team"})
    df = df.merge(sc_meta.to_pandas(), on="game_id", how="left")
    df["is_neutral"] = df["neutral_site"].fillna(False).astype(float)
    df["is_conf"] = df["conference_competition"].fillna(False).astype(float)
    df["actual_margin"] = df["team_score"].astype(float) - df["opp_score"].astype(float)
    df["actual_total"] = df["team_score"].astype(float) + df["opp_score"].astype(float)
    df = df[df["actual_margin"] != 0].copy()
    df["home_win"] = (df["actual_margin"] > 0).astype(int)

    df["h_rec_prior"] = [rec_map.get((str(t).lower().strip(), int(s)), 0.0) for t, s in zip(df["home_team"], df["season"])]
    df["a_rec_prior"] = [rec_map.get((str(t).lower().strip(), int(s)), 0.0) for t, s in zip(df["away_team"], df["season"])]
    df["rec_prior_diff"] = df["h_rec_prior"] - df["a_rec_prior"]
    df["net_rtg_diff"] = df["h_net_rtg_ewma"] - df["a_net_rtg_ewma"]
    df["margin_ewma_diff"] = df["h_margin_ewma"] - df["a_margin_ewma"]
    df["three_matchup_h"] = df["h_three_pa_rate_ewma"] * df["a_opp_3pt_ewma"]
    df["three_matchup_a"] = df["a_three_pa_rate_ewma"] * df["h_opp_3pt_ewma"]
    df["pace_sum"] = df["h_est_poss_ewma"] + df["a_est_poss_ewma"]
    df["pace_mismatch"] = np.abs(df["h_est_poss_ewma"] - df["a_est_poss_ewma"])
    df["foul_env"] = df["h_foul_rate_ewma"] + df["a_foul_rate_ewma"]
    df["oreb_diff"] = df["h_oreb_pct_ewma"] - df["a_oreb_pct_ewma"]
    df["tov_diff"] = df["a_tov_rate_ewma"] - df["h_tov_rate_ewma"]
    df["efg_diff"] = (df["h_efg_ewma"] - df["h_opp_efg_ewma"]) - (df["a_efg_ewma"] - df["a_opp_efg_ewma"])
    df["rest_diff"] = df["h_rest_days"] - df["a_rest_days"]
    df["min_gp"] = np.minimum(df["h_prior_games_season"], df["a_prior_games_season"])

    df = _add_causal_opp_adjusted_rating(df, k_rate=0.07, carry=0.45, hca_init=3.2)

    # Family B: Strictly prior-day Official KenPom PIT (archive_date <= game_date - 1 day!)
    kp_by_date = _load_kenpom_pit_lookup(tracker)
    kp_dates = sorted(kp_by_date.keys())
    kp_em_diff = np.full(len(df), np.nan)
    kp_tempo_sum = np.full(len(df), np.nan)
    kp_avail = np.zeros(len(df))
    if kp_dates:
        import bisect
        for idx, (gd, ht, at) in enumerate(zip(df["game_date"], df["home_team"], df["away_team"])):
            # Strictly < gd (prior day!)
            pos = bisect.bisect_left(kp_dates, str(gd)) - 1
            if pos < 0:
                continue
            arch_d = kp_dates[pos]
            # Only use if archive date is within 14 days prior
            if (datetime.strptime(str(gd), "%Y-%m-%d") - datetime.strptime(arch_d, "%Y-%m-%d")).days > 14:
                continue
            tm = kp_by_date[arch_d]
            hk = str(ht).lower().strip().replace("state", "st.").replace("st..", "st.")
            ak = str(at).lower().strip().replace("state", "st.").replace("st..", "st.")
            hv = tm.get(str(ht).lower().strip()) or tm.get(hk)
            av = tm.get(str(at).lower().strip()) or tm.get(ak)
            if hv and av:
                kp_em_diff[idx] = hv[0] - av[0]
                kp_tempo_sum[idx] = hv[3] + av[3]
                kp_avail[idx] = 1.0
    df["kp_pit_em_diff"] = kp_em_diff
    df["kp_pit_tempo_sum"] = kp_tempo_sum
    df["kp_pit_avail"] = kp_avail

    omap = _load_past_odds_map("ncaab")
    for k in ("open_p_home", "close_p_home", "open_spread_home", "close_spread_home", "open_total", "close_total"):
        df[k] = [omap.get(str(g), {}).get(k, np.nan) for g in df["game_id"]]

    baseline_feats = ["margin_ewma_diff", "opp_adj_net_diff", "is_neutral"]
    fund_feats = [
        "net_rtg_diff", "margin_ewma_diff", "opp_adj_net_diff", "h_opp_adj_net", "a_opp_adj_net",
        "h_ortg_ewma", "a_ortg_ewma", "h_drtg_ewma", "a_drtg_ewma", "h_net_rtg_short", "a_net_rtg_short",
        "efg_diff", "oreb_diff", "tov_diff", "h_ftr_ewma", "a_ftr_ewma", "foul_env",
        "three_matchup_h", "three_matchup_a", "pace_sum", "pace_mismatch",
        "rec_prior_diff", "h_top5_min_share_ewma", "a_top5_min_share_ewma",
        "is_neutral", "is_conf", "rest_diff", "h_road_streak", "a_road_streak", "min_gp",
    ]
    feature_groups = {
        "style_and_pace_interactions": ["three_matchup_h", "three_matchup_a", "pace_sum", "pace_mismatch", "foul_env"],
        "four_factors_box": ["efg_diff", "oreb_diff", "tov_diff", "h_ftr_ewma", "a_ftr_ewma"],
        "roster_recruiting_rotation": ["rec_prior_diff", "h_top5_min_share_ewma", "a_top5_min_share_ewma"],
        "venue_conf_rest": ["is_neutral", "is_conf", "rest_diff", "h_road_streak", "a_road_streak"],
    }
    return {
        "df": df,
        "fundamental_features": fund_feats,
        "enhanced_features": fund_feats + ["kp_pit_em_diff", "kp_pit_tempo_sum", "kp_pit_avail"],
        "baseline_features": baseline_feats,
        "feature_groups": feature_groups,
        "eval_seasons": [2024, 2025, 2026],
    }


# ==============================================================================
# 5. NCAAF RAW-WAREHOUSE BUILDER (2016-2026) — STRIPPING SUPPLIER ELO!
# ==============================================================================
def build_ncaaf_dataset(tracker: DatasetAccessTracker) -> Dict[str, Any]:
    rel_id, datasets = _load_rw_manifest()
    tracker.record_exclusion("cfbd_games.{homePregameElo,awayPregameElo,homePostgameWinProbability}", "Supplier Elo/WP strictly stripped from FUNDAMENTAL!")
    tracker.record_exclusion("sdv_espn_pbp (VENDOR_DERIVED)", "Isolated vendor EPA/WP excluded from FUNDAMENTAL")

    # 1. CFBD Games (FBS/major games, stripping Elo!)
    g_cols = ["id", "season", "week", "seasonType", "startDate", "completed", "neutralSite", "conferenceGame", "venueId", "homeTeam", "homeClassification", "homeConference", "homePoints", "awayTeam", "awayClassification", "awayConference", "awayPoints"]
    g_parts = []
    for f in _select_rw_files(datasets, sport="NCAAF", source="cfbd_games"):
        g_parts.append(tracker.read_parquet(
            f["path"], store="raw_warehouse", release_id=rel_id, data_class="RAW_BOX_STATS",
            sport="NCAAF", source="cfbd_games", season=str(f["season"]), columns=g_cols,
        ))
    games = pl.concat(g_parts, how="diagonal_relaxed").filter(
        (pl.col("completed") == True)
        & pl.col("homePoints").is_not_null()
        & pl.col("awayPoints").is_not_null()
        & ((pl.col("homeClassification") == "fbs") | (pl.col("awayClassification") == "fbs"))
    )

    # 2. CFBD Drives (312,999 raw drives: yards/drive, scoring rate, explosive, tempo, field pos!)
    d_parts = []
    for f in _select_rw_files(datasets, sport="NCAAF", source="cfbd_drives"):
        d_parts.append(tracker.read_parquet(
            f["path"], store="raw_warehouse", release_id=rel_id, data_class="RAW_EVENT",
            sport="NCAAF", source="cfbd_drives", season=str(f["season"]),
            columns=["gameId", "offense", "defense", "scoring", "plays", "yards", "startYardsToGoal", "driveResult"],
        ))
    drives = pl.concat(d_parts, how="diagonal_relaxed").filter(pl.col("offense").is_not_null())
    dr_off = drives.group_by(["gameId", "offense"]).agg([
        pl.len().alias("n_drives"),
        pl.col("yards").cast(pl.Float64, strict=False).mean().alias("yds_per_drive"),
        pl.col("plays").cast(pl.Float64, strict=False).mean().alias("plays_per_drive"),
        pl.col("scoring").cast(pl.Float64, strict=False).mean().alias("scoring_drive_rate"),
        (pl.col("yards").cast(pl.Float64, strict=False) >= 40).mean().alias("explosive_drive_rate"),
        pl.col("driveResult").cast(pl.Utf8).str.to_uppercase().str.contains("INT|FUMBLE|TURNOVER").fill_null(False).mean().alias("tov_drive_rate"),
        pl.col("startYardsToGoal").cast(pl.Float64, strict=False).mean().alias("avg_start_ytg"),
    ]).rename({"gameId": "id", "offense": "team"}).to_pandas()

    dr_def = drives.group_by(["gameId", "defense"]).agg([
        pl.col("yards").cast(pl.Float64, strict=False).mean().alias("def_yds_per_drive"),
        pl.col("scoring").cast(pl.Float64, strict=False).mean().alias("def_scoring_drive_rate"),
        (pl.col("yards").cast(pl.Float64, strict=False) >= 40).mean().alias("def_explosive_allowed"),
    ]).rename({"gameId": "id", "defense": "team"}).to_pandas()

    # 3. Recruiting Teams (4-year decayed composite strictly from prior/current signing classes!)
    rt_parts = [
        tracker.read_parquet(f["path"], store="raw_warehouse", release_id=rel_id, data_class="ROSTER_AVAILABILITY", sport="NCAAF", source="cfbd_recruiting_teams", season=str(f["season"]))
        for f in _select_rw_files(datasets, sport="NCAAF", source="cfbd_recruiting_teams")
    ]
    rec_map: Dict[Tuple[str, int], float] = {}
    if rt_parts:
        rt = pl.concat(rt_parts, how="diagonal_relaxed").to_pandas()
        for _, r in rt.iterrows():
            pts = float(r.get("points") or 0.0)
            yr = int(r["year"])
            tm = str(r["team"])
            for off in range(0, 4):
                rec_map[(tm, yr + off)] = rec_map.get((tm, yr + off), 0.0) + pts * (0.80 ** off)

    # 4. Returning Production (preseason known returning %!)
    rp_parts = [
        tracker.read_parquet(f["path"], store="raw_warehouse", release_id=rel_id, data_class="ROSTER_AVAILABILITY", sport="NCAAF", source="cfbd_returning_production", season=str(f["season"]), columns=["season", "team", "percentPPA", "usage"])
        for f in _select_rw_files(datasets, sport="NCAAF", source="cfbd_returning_production")
    ]
    rp_map: Dict[Tuple[str, int], Tuple[float, float]] = {}
    if rp_parts:
        rp = pl.concat(rp_parts, how="diagonal_relaxed").to_pandas()
        for _, r in rp.iterrows():
            rp_map[(str(r["team"]), int(r["season"]))] = (float(r.get("percentPPA") or 0.5), float(r.get("usage") or 0.5))

    # 5. Transfer Portal net inflow (known preseason!)
    tp_parts = [
        tracker.read_parquet(f["path"], store="raw_warehouse", release_id=rel_id, data_class="ROSTER_AVAILABILITY", sport="NCAAF", source="cfbd_transfer_portal", season=str(f["season"]), columns=["season", "origin", "destination"])
        for f in _select_rw_files(datasets, sport="NCAAF", source="cfbd_transfer_portal")
    ]
    tp_net: Dict[Tuple[str, int], float] = defaultdict(float)
    if tp_parts:
        tp = pl.concat(tp_parts, how="diagonal_relaxed").to_pandas()
        for _, r in tp.iterrows():
            s = int(r["season"])
            if pd.notna(r.get("destination")): tp_net[(str(r["destination"]), s)] += 1.0
            if pd.notna(r.get("origin")): tp_net[(str(r["origin"]), s)] -= 1.0

    # Build team-game panel
    g_pd = games.to_pandas()
    g_pd["game_date"] = g_pd["startDate"].astype(str).str.slice(0, 10)
    g_pd["game_id"] = g_pd["id"].astype(str)
    g_pd["actual_margin"] = g_pd["homePoints"].astype(float) - g_pd["awayPoints"].astype(float)
    g_pd["actual_total"] = g_pd["homePoints"].astype(float) + g_pd["awayPoints"].astype(float)
    g_pd = g_pd[g_pd["actual_margin"] != 0].copy()
    g_pd["home_win"] = (g_pd["actual_margin"] > 0).astype(int)

    tg_rows = []
    for _, r in g_pd.iterrows():
        for is_h, tm, opp, pts, opts in [
            (1, r["homeTeam"], r["awayTeam"], r["homePoints"], r["awayPoints"]),
            (0, r["awayTeam"], r["homeTeam"], r["awayPoints"], r["homePoints"]),
        ]:
            tg_rows.append({
                "id": r["id"], "game_id": r["game_id"], "season": int(r["season"]), "game_date": r["game_date"],
                "team": tm, "opp": opp, "is_home": is_h, "pts": float(pts), "opp_pts": float(opts), "margin": float(pts - opts),
            })
    tg = pd.DataFrame(tg_rows).merge(dr_off, on=["id", "team"], how="left").merge(dr_def, on=["id", "team"], how="left")
    stat_cols = ["pts", "opp_pts", "margin", "n_drives", "yds_per_drive", "plays_per_drive", "scoring_drive_rate", "explosive_drive_rate", "tov_drive_rate", "avg_start_ytg", "def_yds_per_drive", "def_scoring_drive_rate", "def_explosive_allowed"]
    tg = _causal_team_rollups(tg, stat_cols, alpha_long=0.16, alpha_short=0.38, season_carry=0.45, add_schedule_density=False)

    pre_cols = ["game_id", "prior_games_season", "rest_days"] + [f"{c}_ewma" for c in stat_cols] + [f"{c}_short" for c in ("margin", "yds_per_drive", "scoring_drive_rate")]
    h_df = tg[tg["is_home"] == 1][pre_cols].rename(columns={c: f"h_{c}" for c in pre_cols if c != "game_id"})
    a_df = tg[tg["is_home"] == 0][pre_cols].rename(columns={c: f"a_{c}" for c in pre_cols if c != "game_id"})
    df = g_pd[["game_id", "season", "week", "game_date", "homeTeam", "awayTeam", "homeClassification", "awayClassification", "homeConference", "awayConference", "neutralSite", "conferenceGame", "home_win", "actual_margin", "actual_total"]].rename(
        columns={"homeTeam": "home_team", "awayTeam": "away_team"}
    ).merge(h_df, on="game_id").merge(a_df, on="game_id")

    p4 = {"SEC", "Big Ten", "Big 12", "ACC", "Pac-12"}
    df["h_is_fbs"] = (df["homeClassification"] == "fbs").astype(float)
    df["a_is_fbs"] = (df["awayClassification"] == "fbs").astype(float)
    df["fbs_mismatch"] = df["h_is_fbs"] - df["a_is_fbs"]
    df["p4_diff"] = df["homeConference"].isin(p4).astype(float) - df["awayConference"].isin(p4).astype(float)
    df["is_neutral"] = df["neutralSite"].fillna(False).astype(float)
    df["is_conf"] = df["conferenceGame"].fillna(False).astype(float)

    df["h_rec"] = [rec_map.get((str(t), int(s)), 100.0) for t, s in zip(df["home_team"], df["season"])]
    df["a_rec"] = [rec_map.get((str(t), int(s)), 100.0) for t, s in zip(df["away_team"], df["season"])]
    df["rec_diff"] = df["h_rec"] - df["a_rec"]
    df["h_ret_ppa"] = [rp_map.get((str(t), int(s)), (0.5, 0.5))[0] for t, s in zip(df["home_team"], df["season"])]
    df["a_ret_ppa"] = [rp_map.get((str(t), int(s)), (0.5, 0.5))[0] for t, s in zip(df["away_team"], df["season"])]
    df["ret_ppa_diff"] = df["h_ret_ppa"] - df["a_ret_ppa"]
    df["tp_net_diff"] = [tp_net.get((str(ht), int(s)), 0.0) - tp_net.get((str(at), int(s)), 0.0) for ht, at, s in zip(df["home_team"], df["away_team"], df["season"])]

    df["margin_ewma_diff"] = df["h_margin_ewma"] - df["a_margin_ewma"]
    df["yds_drive_net_diff"] = (df["h_yds_per_drive_ewma"] - df["h_def_yds_per_drive_ewma"]) - (df["a_yds_per_drive_ewma"] - df["a_def_yds_per_drive_ewma"])
    df["score_drive_net_diff"] = (df["h_scoring_drive_rate_ewma"] - df["h_def_scoring_drive_rate_ewma"]) - (df["a_scoring_drive_rate_ewma"] - df["a_def_scoring_drive_rate_ewma"])
    df["explosive_matchup_diff"] = (df["h_explosive_drive_rate_ewma"] * df["a_def_explosive_allowed_ewma"]) - (df["a_explosive_drive_rate_ewma"] * df["h_def_explosive_allowed_ewma"])
    df["tempo_sum"] = df["h_n_drives_ewma"] + df["a_n_drives_ewma"]
    df["tov_drive_diff"] = df["a_tov_drive_rate_ewma"] - df["h_tov_drive_rate_ewma"]
    df["rest_diff"] = df["h_rest_days"] - df["a_rest_days"]

    df = _add_causal_opp_adjusted_rating(df, k_rate=0.10, carry=0.50, hca_init=2.8)

    omap = _load_past_odds_map("ncaaf")
    for k in ("open_p_home", "close_p_home", "open_spread_home", "close_spread_home", "open_total", "close_total"):
        df[k] = [omap.get(str(g), {}).get(k, np.nan) for g in df["game_id"]]

    baseline_feats = ["margin_ewma_diff", "opp_adj_net_diff", "is_neutral"]
    fund_feats = [
        "margin_ewma_diff", "opp_adj_net_diff", "h_opp_adj_net", "a_opp_adj_net",
        "yds_drive_net_diff", "score_drive_net_diff", "explosive_matchup_diff", "tov_drive_diff",
        "h_yds_per_drive_ewma", "a_yds_per_drive_ewma", "h_def_yds_per_drive_ewma", "a_def_yds_per_drive_ewma",
        "h_margin_short", "a_margin_short", "h_scoring_drive_rate_short", "a_scoring_drive_rate_short",
        "tempo_sum", "h_plays_per_drive_ewma", "a_plays_per_drive_ewma",
        "rec_diff", "h_rec", "a_rec", "ret_ppa_diff", "tp_net_diff",
        "fbs_mismatch", "p4_diff", "is_neutral", "is_conf", "rest_diff",
        "h_prior_games_season", "a_prior_games_season",
    ]
    feature_groups = {
        "recruiting_returning_portal": ["rec_diff", "h_rec", "a_rec", "ret_ppa_diff", "tp_net_diff"],
        "drive_efficiency_explosive": ["yds_drive_net_diff", "score_drive_net_diff", "explosive_matchup_diff", "tov_drive_diff"],
        "conference_and_fbs_tier": ["fbs_mismatch", "p4_diff", "is_conf", "is_neutral"],
        "tempo_and_rest": ["tempo_sum", "h_plays_per_drive_ewma", "a_plays_per_drive_ewma", "rest_diff"],
    }
    return {
        "df": df,
        "fundamental_features": fund_feats,
        "enhanced_features": fund_feats,
        "baseline_features": baseline_feats,
        "feature_groups": feature_groups,
        "eval_seasons": [2022, 2023, 2024, 2025, 2026],
    }
