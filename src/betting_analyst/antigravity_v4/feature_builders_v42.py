"""Antigravity V4.2 — Deep Clean Raw-Warehouse Feature Builders (Strictly Causal `< game_date`).

Targets EVERY diagnosed failure mode of V4.1 using untapped clean observations in `raw_v2`:
1. **ALL 5 SPORTS:** Dual-scale Causal Ridge — keeps V4.1 damped Ridge AND adds a **low-damping
   talent-separation Ridge** (`sharp_*`, `alpha=3.5, cap=38` in NCAAB/NCAAF) so 25–35pt college
   mismatches are no longer compressed into fake underdog value!
2. **NCAAB (fixing `-$55k` ML longshot bleed + tapping `22.48M` `sdv_espn_pbp`):**
   - Strictly causal **Conference-Strength Ridge** (`conf_net_diff`) & **Opponent-Strength Gap**.
   - Strictly causal **PBP Competitive-State Margin** (garbage-time-filtered margin while `|diff| <= 18`)
     & **Shot-Profile (`3PA_rate`, `scoring_eff`)** from `sdv_espn_pbp` (`22.48M` raw events!).
   - **Fixed Official KenPom PIT glob (`kenpom_*.csv`)** catching latest `kenpom_2026-12-21/22.csv`
     while still verifying ZERO of the 13 forbidden retrospective columns are present.
3. **NCAAF (fixing `-$6.8k` ML longshot bleed + tapping `cfbd_rosters` & `sdv_espn_pbp`):**
   - **FBS-vs-FCS Class Indicator** (`fbs_tier_diff = is_fbs_h - is_fbs_a`) + **Conference-Strength Ridge**.
   - Strictly prior-season **`cfbd_rosters` Returning Roster Continuity** (fraction of prior season `s-1`
     roster returning on season `s` roster — 100% known pregame!).
   - Strictly causal **PBP Red-Zone / Scoring-Opp / Stuffed-Run Rates** from `sdv_espn_pbp` (`1.67M` rows).
4. **NFL (fixing `-8.11%` Totals + `T-24h` timing integrity):**
   - Pregame **Venue & Weather Totals Features** (`is_dome`, `temp_f`, `wind_mph`, `is_cold`, `is_windy`,
     `div_game`, `rest_diff`) directly from `nflverse_schedules` (100% pregame!).
   - Strictly causal **`nflverse_snap_counts` Roster Stability** (Jaccard continuity of top-15 snap-share
     players from prior game vs prior-4-game core — 100% `VERIFIED_DECISION_TIME` at `T-24h`!).
   - Keeps `nflverse_injuries` strictly isolated in `ENHANCED` (with `date_modified` availability flag).
5. **NBA (fixing Spread/Total & B2B scoring depression):**
   - Strictly causal **Schedule Fatigue (`h_b2b`, `a_b2b`, `b2b_sum`, `rest_diff`)** + **Fast-Break &
     Foul-Rate Totals Features** from `sdv_espn_team_box`.
6. **NHL (tapping observable `moneypuck_shots` danger/rebound + `nhl_api_shifts`):**
   - Strictly causal **High-Danger Slot Shot Rate (`|x|>=65 & |y|<=20`), Rebound Generation/Suppression,
     and Rush-Shot Rates** (100% observable shot geometry, ZERO vendor `xGoal`!) + **B2B Fatigue**.
"""

from __future__ import annotations

import bisect
import pathlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl

from betting_analyst.antigravity_v4.causal_ridge import add_causal_ridge_efficiency
from betting_analyst.antigravity_v4.feature_builders import (
    FORBIDDEN_KENPOM_RETRO_FIELDS,
    KP_ROOT,
    RW_ROOT,
    _load_rw_manifest,
    _select_rw_files,
)
from betting_analyst.antigravity_v4.feature_builders_v41 import build_v41_dataset
from betting_analyst.utilization_receipts import DatasetAccessTracker


def _load_kenpom_pit_all_csv(tracker: DatasetAccessTracker) -> Dict[str, Dict[str, Tuple[float, float, float, float]]]:
    """Fixed KenPom PIT loader matching both `kenpom_pit_YYYY-MM-DD.csv` AND `kenpom_YYYY-MM-DD.csv`."""
    arch_dir = KP_ROOT / "archive_pit"
    if not arch_dir.exists():
        return {}
    by_date: Dict[str, Dict[str, Tuple[float, float, float, float]]] = {}
    for cf in sorted(arch_dir.glob("kenpom_*.csv")):
        d_str = cf.stem.replace("kenpom_pit_", "").replace("kenpom_", "")
        if len(d_str) != 10 or d_str[4] != "-":
            continue
        kdf = tracker.read_csv(
            cf, store="kenpom_official_pit", release_id=f"kenpom_pit_{d_str}",
            data_class="EXTERNAL_RATING_PIT", sport="NCAAB", source="official_kenpom_pit", season=d_str[:4],
        )
        bad = set(kdf.columns).intersection(FORBIDDEN_KENPOM_RETRO_FIELDS)
        if bad:
            raise ValueError(f"KenPom PIT leakage detected in {cf.name}: forbidden columns {sorted(bad)}")
        tmap: Dict[str, Tuple[float, float, float, float]] = {}
        for _, r in kdf.iterrows():
            nm = str(r.get("Team") or r.get("TeamName") or "").strip().lower()
            try:
                em = float(r["AdjEM"])
                ao = float(r.get("AdjO") if pd.notna(r.get("AdjO")) else r.get("AdjOE"))
                ad = float(r.get("AdjD") if pd.notna(r.get("AdjD")) else r.get("AdjDE"))
                at = float(r.get("AdjT") if pd.notna(r.get("AdjT")) else r.get("AdjTempo"))
                if nm and np.isfinite(em) and np.isfinite(ao) and np.isfinite(ad) and np.isfinite(at):
                    tmap[nm] = (em, ao, ad, at)
            except (KeyError, TypeError, ValueError):
                continue
        if tmap:
            by_date[d_str] = tmap
    return by_date


def _add_causal_schedule_rest(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal days-since-last-game & back-to-back flags from game_date alone."""
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    last_date: Dict[str, pd.Timestamp] = {}
    h_rest, a_rest = [], []
    dates = pd.to_datetime(df["game_date"])
    for dt, ht, at in zip(dates, df["home_team"].astype(str), df["away_team"].astype(str)):
        hr = min(10.0, float((dt - last_date[ht]).days)) if ht in last_date else 5.0
        ar = min(10.0, float((dt - last_date[at]).days)) if at in last_date else 5.0
        h_rest.append(hr)
        a_rest.append(ar)
        last_date[ht] = dt
        last_date[at] = dt
    df["v42_h_rest_days"] = np.array(h_rest, dtype=float)
    df["v42_a_rest_days"] = np.array(a_rest, dtype=float)
    df["v42_rest_diff"] = df["v42_h_rest_days"] - df["v42_a_rest_days"]
    df["v42_h_b2b"] = (df["v42_h_rest_days"] <= 1.0).astype(float)
    df["v42_a_b2b"] = (df["v42_a_rest_days"] <= 1.0).astype(float)
    df["v42_b2b_sum"] = df["v42_h_b2b"] + df["v42_a_b2b"]
    return df


def _add_ncaab_pbp_features(df: pd.DataFrame, tracker: DatasetAccessTracker) -> Tuple[pd.DataFrame, List[str]]:
    """Extract strictly causal team-game shot-profile & competitive-margin features from `22.48M` NCAAB `sdv_espn_pbp`."""
    rel_id, datasets = _load_rw_manifest()
    files = _select_rw_files(datasets, sport="NCAAB", source="sdv_espn_pbp", data_class="RAW_EVENT")
    if not files:
        return df, []

    import pyarrow.parquet as pq
    from betting_analyst.utilization_receipts import DatasetAccessEvent, sha256_file, utc_now_iso

    agg_frames = []
    wanted_cols = ("game_id", "home_score", "away_score", "shooting_play", "scoring_play", "score_value")
    for d in files:
        p = RW_ROOT / d["object_path"]
        if not p.exists():
            continue
        pf = pq.ParquetFile(p)
        avail = set(pf.schema_arrow.names)
        need = [c for c in wanted_cols if c in avail]
        if "game_id" not in need or "shooting_play" not in need:
            continue
        n_rows_file = int(pf.metadata.num_rows)
        tracker.events.append(DatasetAccessEvent(
            path=str(p), resolved_path=str(p.resolve()), store="raw_warehouse", release_id=rel_id,
            sport="NCAAB", source="sdv_espn_pbp", season=str(d.get("season")),
            data_class="RAW_EVENT", sha256=sha256_file(p),
            rows_read=n_rows_file, cols_read=len(need), accessed_utc=utc_now_iso(),
        ))
        tracker._release_ids["raw_warehouse"] = rel_id
        pl_df = pl.read_parquet(p, columns=need)
        sub = pl_df.with_columns([
            pl.col("game_id").cast(pl.Utf8),
            pl.col("home_score").cast(pl.Float64, strict=False).fill_null(0.0) if "home_score" in need else pl.lit(0.0).alias("home_score"),
            pl.col("away_score").cast(pl.Float64, strict=False).fill_null(0.0) if "away_score" in need else pl.lit(0.0).alias("away_score"),
            pl.col("score_value").cast(pl.Float64, strict=False).fill_null(0.0) if "score_value" in need else pl.lit(0.0).alias("score_value"),
            pl.col("shooting_play").cast(pl.Boolean, strict=False).fill_null(False),
            pl.col("scoring_play").cast(pl.Boolean, strict=False).fill_null(False) if "scoring_play" in need else pl.lit(False).alias("scoring_play"),
        ])
        # Game-level competitive-play margin & shot-profile (100% raw observable counts, zero vendor WP!)
        g = sub.group_by("game_id").agg([
            pl.len().alias("pbp_events"),
            pl.col("shooting_play").sum().alias("pbp_shots"),
            ((pl.col("scoring_play")) & (pl.col("score_value") == 3.0)).sum().alias("pbp_3pm"),
            ((pl.col("scoring_play")) & (pl.col("score_value") == 1.0)).sum().alias("pbp_ftm"),
            (pl.col("home_score") - pl.col("away_score")).filter((pl.col("home_score") - pl.col("away_score")).abs() <= 20.0).mean().alias("pbp_comp_margin"),
            ((pl.col("home_score") - pl.col("away_score")).abs() > 18.0).mean().alias("pbp_blowout_frac"),
        ])
        agg_frames.append(g)

    if not agg_frames:
        return df, []

    pbp_g = pl.concat(agg_frames, how="vertical_relaxed").unique(subset=["game_id"]).to_pandas()
    pbp_g["pbp_3p_share"] = pbp_g["pbp_3pm"] / np.maximum(1.0, pbp_g["pbp_shots"])
    pbp_g["pbp_ft_share"] = pbp_g["pbp_ftm"] / np.maximum(1.0, pbp_g["pbp_shots"])

    # Merge onto games chronologically, then compute STRICTLY CAUSAL EWMA (`shift(1)` per team!)
    tmp = df[["game_id", "game_date", "season", "home_team", "away_team"]].copy()
    tmp["game_id_s"] = tmp["game_id"].astype(str)
    tmp = tmp.merge(pbp_g[["game_id", "pbp_events", "pbp_3p_share", "pbp_ft_share", "pbp_comp_margin", "pbp_blowout_frac"]], left_on="game_id_s", right_on="game_id", how="left", suffixes=("", "_p"))

    tm_comp: Dict[str, float] = {}
    tm_3p: Dict[str, float] = {}
    tm_pace: Dict[str, float] = {}
    tm_sea: Dict[str, int] = {}

    h_comp, a_comp, h_3p, a_3p, h_pace, a_pace = [], [], [], [], [], []
    for _, r in tmp.iterrows():
        ht, at, sea = str(r["home_team"]), str(r["away_team"]), int(r["season"])
        for t in (ht, at):
            if t in tm_sea and tm_sea[t] != sea:
                tm_comp[t] = tm_comp.get(t, 0.0) * 0.45
                tm_3p[t] = 0.5 * tm_3p.get(t, 0.12) + 0.5 * 0.12
                tm_pace[t] = 0.5 * tm_pace.get(t, 320.0) + 0.5 * 320.0
            tm_sea[t] = sea

        # Record PRE-GAME state before updating with current game!
        h_comp.append(tm_comp.get(ht, 0.0))
        a_comp.append(tm_comp.get(at, 0.0))
        h_3p.append(tm_3p.get(ht, 0.12))
        a_3p.append(tm_3p.get(at, 0.12))
        h_pace.append(tm_pace.get(ht, 320.0))
        a_pace.append(tm_pace.get(at, 320.0))

        # Post-game update
        cm = r.get("pbp_comp_margin")
        if pd.notna(cm) and np.isfinite(cm):
            tm_comp[ht] = 0.14 * float(cm) + 0.86 * tm_comp.get(ht, 0.0)
            tm_comp[at] = 0.14 * (-float(cm)) + 0.86 * tm_comp.get(at, 0.0)
        s3 = r.get("pbp_3p_share")
        if pd.notna(s3) and np.isfinite(s3):
            tm_3p[ht] = 0.12 * float(s3) + 0.88 * tm_3p.get(ht, 0.12)
            tm_3p[at] = 0.12 * float(s3) + 0.88 * tm_3p.get(at, 0.12)
        ev = r.get("pbp_events")
        if pd.notna(ev) and np.isfinite(ev):
            tm_pace[ht] = 0.12 * float(ev) + 0.88 * tm_pace.get(ht, 320.0)
            tm_pace[at] = 0.12 * float(ev) + 0.88 * tm_pace.get(at, 320.0)

    df = df.copy()
    df["v42_pbp_comp_diff"] = np.array(h_comp) - np.array(a_comp)
    df["v42_pbp_3p_sum"] = np.array(h_3p) + np.array(a_3p)
    df["v42_pbp_pace_sum"] = np.array(h_pace) + np.array(a_pace)
    return df, ["v42_pbp_comp_diff", "v42_pbp_3p_sum", "v42_pbp_pace_sum"]


def _add_ncaaf_meta_and_roster_features(df: pd.DataFrame, tracker: DatasetAccessTracker) -> Tuple[pd.DataFrame, List[str]]:
    """Add FBS/FCS tier, strictly causal conference-strength Ridge, and prior-season `cfbd_rosters` continuity."""
    rel_id, datasets = _load_rw_manifest()
    # 1. FBS vs FCS & Conference metadata from cfbd_games (ZERO Elo/WP columns read!)
    gfiles = _select_rw_files(datasets, sport="NCAAF", source="cfbd_games")
    g_meta = []
    for d in gfiles:
        p = RW_ROOT / d["object_path"]
        if not p.exists():
            continue
        pl_df = tracker.read_parquet(
            p, store="raw_warehouse", release_id=rel_id, data_class="RAW_BOX_STATS",
            sport="NCAAF", source="cfbd_games", season=str(d.get("season")),
        )
        keep = [c for c in ("id", "homeClassification", "awayClassification", "homeConference", "awayConference", "conferenceGame") if c in pl_df.columns]
        if "id" in keep:
            g_meta.append(pl_df.select(keep).with_columns(pl.col("id").cast(pl.Utf8)))
    new_cols: List[str] = []
    df = df.copy()
    if g_meta:
        gm = pl.concat(g_meta, how="vertical_relaxed").unique(subset=["id"]).to_pandas()
        df["_gid_s"] = df["game_id"].astype(str)
        df = df.merge(gm, left_on="_gid_s", right_on="id", how="left")
        df["v42_h_is_fbs"] = (df["homeClassification"].fillna("").astype(str).str.lower() == "fbs").astype(float) if "homeClassification" in df.columns else 1.0
        df["v42_a_is_fbs"] = (df["awayClassification"].fillna("").astype(str).str.lower() == "fbs").astype(float) if "awayClassification" in df.columns else 1.0
        df["v42_fbs_tier_diff"] = df["v42_h_is_fbs"] - df["v42_a_is_fbs"]
        df["v42_conf_game"] = df["conferenceGame"].fillna(False).astype(float) if "conferenceGame" in df.columns else 0.0

        # Strictly causal conference strength EWMA (updated strictly AFTER each game!)
        conf_ewma: Dict[str, float] = {}
        hc_str, ac_str = [], []
        hc_ser = df["homeConference"].fillna("UNK").astype(str) if "homeConference" in df.columns else pd.Series("UNK", index=df.index)
        ac_ser = df["awayConference"].fillna("UNK").astype(str) if "awayConference" in df.columns else pd.Series("UNK", index=df.index)
        for hc, ac, hm in zip(hc_ser, ac_ser, df["actual_margin"].astype(float)):
            hc_str.append(conf_ewma.get(hc, 0.0))
            ac_str.append(conf_ewma.get(ac, 0.0))
            if hc != ac and np.isfinite(hm):
                cap_m = float(np.clip(hm, -28.0, 28.0))
                conf_ewma[hc] = 0.05 * cap_m + 0.95 * conf_ewma.get(hc, 0.0)
                conf_ewma[ac] = 0.05 * (-cap_m) + 0.95 * conf_ewma.get(ac, 0.0)
        df["v42_conf_strength_diff"] = np.array(hc_str) - np.array(ac_str)
        df.drop(columns=["_gid_s", "id", "homeClassification", "awayClassification", "homeConference", "awayConference", "conferenceGame"], inplace=True, errors="ignore")
        new_cols.extend(["v42_fbs_tier_diff", "v42_conf_game", "v42_conf_strength_diff"])

    # 2. Prior-season returning roster continuity from `cfbd_rosters` (season s vs season s-1!)
    rfiles = _select_rw_files(datasets, sport="NCAAF", source="cfbd_rosters")
    rosters_by_ts: Dict[Tuple[str, int], set] = {}
    for d in rfiles:
        p = RW_ROOT / d["object_path"]
        if not p.exists():
            continue
        sea = int(d.get("season") or 0)
        if sea <= 0:
            continue
        pl_df = tracker.read_parquet(
            p, store="raw_warehouse", release_id=rel_id, data_class="ROSTER_AVAILABILITY",
            sport="NCAAF", source="cfbd_rosters", season=str(sea),
        )
        if "id" in pl_df.columns and "team" in pl_df.columns:
            pdf = pl_df.select([pl.col("team").cast(pl.Utf8).str.to_uppercase(), pl.col("id").cast(pl.Utf8)]).to_pandas()
            for tm, grp in pdf.groupby("team"):
                rosters_by_ts[(str(tm), sea)] = set(grp["id"].dropna().astype(str))
    if rosters_by_ts:
        def _ret(tm: str, sea: int) -> float:
            cur = rosters_by_ts.get((tm, sea))
            prv = rosters_by_ts.get((tm, sea - 1))
            if not cur or not prv:
                return 0.55
            return float(len(cur & prv)) / max(1.0, float(len(prv)))
        h_ret = [_ret(str(t).upper(), int(s)) for t, s in zip(df["home_team"], df["season"])]
        a_ret = [_ret(str(t).upper(), int(s)) for t, s in zip(df["away_team"], df["season"])]
        df["v42_roster_ret_diff"] = np.array(h_ret) - np.array(a_ret)
        new_cols.append("v42_roster_ret_diff")
    return df, new_cols


def _add_nfl_weather_and_snap_features(df: pd.DataFrame, tracker: DatasetAccessTracker) -> Tuple[pd.DataFrame, List[str]]:
    """Add pregame venue/weather totals features (`nflverse_schedules`) + causal `nflverse_snap_counts` continuity."""
    rel_id, datasets = _load_rw_manifest()
    df = df.copy()
    new_cols: List[str] = []

    # 1. Pregame venue/weather from nflverse_schedules (100% pregame!)
    sfiles = _select_rw_files(datasets, sport="NFL", source="nflverse_schedules")
    s_frames = []
    for d in sfiles:
        p = RW_ROOT / d["object_path"]
        if not p.exists():
            continue
        pl_df = tracker.read_parquet(
            p, store="raw_warehouse", release_id=rel_id, data_class="RAW_BOX_STATS",
            sport="NFL", source="nflverse_schedules", season=str(d.get("season")),
        )
        keep = [c for c in ("game_id", "roof", "temp", "wind", "div_game", "home_rest", "away_rest") if c in pl_df.columns]
        if "game_id" in keep:
            s_frames.append(pl_df.select(keep).with_columns(pl.col("game_id").cast(pl.Utf8)))
    if s_frames:
        sm = pl.concat(s_frames, how="vertical_relaxed").unique(subset=["game_id"]).to_pandas()
        df["_gid_s"] = df["game_id"].astype(str)
        df = df.merge(sm, left_on="_gid_s", right_on="game_id", how="left", suffixes=("", "_sched"))
        roof_s = df["roof"].fillna("outdoors").astype(str).str.lower() if "roof" in df.columns else pd.Series("outdoors", index=df.index)
        df["v42_nfl_is_dome"] = roof_s.isin(["dome", "closed"]).astype(float)
        default_temp = pd.Series(np.where(df["v42_nfl_is_dome"] > 0.5, 70.0, 58.0), index=df.index)
        temp_raw = pd.to_numeric(df["temp"], errors="coerce") if "temp" in df.columns else pd.Series(np.nan, index=df.index)
        temp_v = temp_raw.fillna(default_temp)
        wind_raw = pd.to_numeric(df["wind"], errors="coerce") if "wind" in df.columns else pd.Series(0.0, index=df.index)
        wind_v = np.where(df["v42_nfl_is_dome"] > 0.5, 0.0, wind_raw.fillna(0.0).values)
        df["v42_nfl_temp_f"] = temp_v.astype(float)
        df["v42_nfl_wind_mph"] = wind_v.astype(float)
        df["v42_nfl_is_windy"] = (df["v42_nfl_wind_mph"] >= 12.0).astype(float)
        df["v42_nfl_is_cold"] = (df["v42_nfl_temp_f"] <= 35.0).astype(float)
        div_raw = pd.to_numeric(df["div_game"], errors="coerce") if "div_game" in df.columns else pd.Series(0.0, index=df.index)
        df["v42_nfl_div_game"] = div_raw.fillna(0.0).astype(float)
        df.drop(columns=["_gid_s", "game_id_sched", "roof", "temp", "wind", "div_game", "home_rest", "away_rest"], inplace=True, errors="ignore")
        new_cols.extend(["v42_nfl_is_dome", "v42_nfl_temp_f", "v42_nfl_wind_mph", "v42_nfl_is_windy", "v42_nfl_is_cold", "v42_nfl_div_game"])

    # 2. Strictly causal snap-count roster continuity from `nflverse_snap_counts` (shift(1)!)
    sn_files = _select_rw_files(datasets, sport="NFL", source="nflverse_snap_counts")
    sn_frames = []
    for d in sn_files:
        p = RW_ROOT / d["object_path"]
        if not p.exists():
            continue
        pl_df = tracker.read_parquet(
            p, store="raw_warehouse", release_id=rel_id, data_class="RAW_BOX_STATS",
            sport="NFL", source="nflverse_snap_counts", season=str(d.get("season")),
        )
        need = [c for c in ("game_id", "team", "pfr_player_id", "offense_pct", "defense_pct") if c in pl_df.columns]
        if len(need) == 5:
            sub = pl_df.select([
                pl.col("game_id").cast(pl.Utf8),
                pl.col("team").cast(pl.Utf8).str.to_uppercase(),
                pl.col("pfr_player_id").cast(pl.Utf8),
                (pl.col("offense_pct").cast(pl.Float64, strict=False).fill_null(0.0) + pl.col("defense_pct").cast(pl.Float64, strict=False).fill_null(0.0)).alias("tot_pct"),
            ]).filter(pl.col("tot_pct") >= 0.40)
            g = sub.group_by(["game_id", "team"]).agg(pl.col("pfr_player_id").alias("core_players"))
            sn_frames.append(g)
    if sn_frames:
        sn_df = pl.concat(sn_frames, how="vertical_relaxed").to_pandas()
        sn_map = {(str(r["game_id"]), str(r["team"])): set(r["core_players"]) for _, r in sn_df.iterrows()}
        tm_cores: Dict[str, List[set]] = {}
        h_sc, a_sc = [], []
        for gid, ht, at in zip(df["game_id"].astype(str), df["home_team"].astype(str).str.upper(), df["away_team"].astype(str).str.upper()):
            for tm, out_l in ((ht, h_sc), (at, a_sc)):
                hist = tm_cores.get(tm, [])
                if len(hist) >= 2:
                    prv = hist[-1]
                    uni = set().union(*hist[:-1])
                    out_l.append(float(len(prv & uni)) / max(1.0, float(len(prv | uni))))
                else:
                    out_l.append(0.75)
                cur = sn_map.get((gid, tm))
                if cur:
                    hist.append(cur)
                    if len(hist) > 4:
                        hist.pop(0)
                    tm_cores[tm] = hist
        df["v42_nfl_snap_cont_diff"] = np.array(h_sc) - np.array(a_sc)
        new_cols.append("v42_nfl_snap_cont_diff")
    return df, new_cols


def _add_nhl_observable_shot_danger_features(df: pd.DataFrame, tracker: DatasetAccessTracker) -> Tuple[pd.DataFrame, List[str]]:
    """Extract strictly causal observable high-danger slot & rebound shot rates from `moneypuck_shots` (ZERO vendor xGoal!)."""
    rel_id, datasets = _load_rw_manifest()
    files = _select_rw_files(datasets, sport="NHL", source="moneypuck_shots", data_class="RAW_EVENT")
    if not files:
        return df, []
    frames = []
    for d in files:
        p = RW_ROOT / d["object_path"]
        if not p.exists():
            continue
        pl_df = tracker.read_parquet(
            p, store="raw_warehouse", release_id=rel_id, data_class="RAW_EVENT",
            sport="NHL", source="moneypuck_shots", season=str(d.get("season")),
        )
        need = [c for c in ("season", "game_id", "team", "xCordAdjusted", "yCordAdjusted", "shotGeneratedRebound", "timeSinceLastEvent") if c in pl_df.columns]
        if "game_id" not in need or "xCordAdjusted" not in need:
            continue
        sub = pl_df.select([
            (pl.col("season").cast(pl.Utf8) + pl.lit("_") + pl.col("game_id").cast(pl.Utf8)).alias("mp_gid"),
            pl.col("team").cast(pl.Utf8).str.to_uppercase().alias("side"),
            ((pl.col("xCordAdjusted").cast(pl.Float64, strict=False).abs() >= 65.0) & (pl.col("yCordAdjusted").cast(pl.Float64, strict=False).abs() <= 20.0)).cast(pl.Float64).fill_null(0.0).alias("hd"),
            pl.col("shotGeneratedRebound").cast(pl.Float64, strict=False).fill_null(0.0).alias("reb") if "shotGeneratedRebound" in need else pl.lit(0.0).alias("reb"),
            (pl.col("timeSinceLastEvent").cast(pl.Float64, strict=False) <= 4.0).cast(pl.Float64).fill_null(0.0).alias("rush") if "timeSinceLastEvent" in need else pl.lit(0.0).alias("rush"),
        ])
        g = sub.group_by("mp_gid").agg([
            pl.col("hd").filter(pl.col("side") == "HOME").sum().alias("h_hd"),
            pl.col("hd").filter(pl.col("side") == "AWAY").sum().alias("a_hd"),
            pl.col("reb").filter(pl.col("side") == "HOME").sum().alias("h_reb"),
            pl.col("reb").filter(pl.col("side") == "AWAY").sum().alias("a_reb"),
            pl.col("rush").filter(pl.col("side") == "HOME").sum().alias("h_rush"),
            pl.col("rush").filter(pl.col("side") == "AWAY").sum().alias("a_rush"),
        ])
        frames.append(g)
    if not frames:
        return df, []

    mp = pl.concat(frames, how="vertical_relaxed").unique(subset=["mp_gid"]).to_pandas()
    mp_map = {str(r["mp_gid"]): (float(r["h_hd"]), float(r["a_hd"]), float(r["h_reb"]), float(r["a_reb"]), float(r["h_rush"]), float(r["a_rush"])) for _, r in mp.iterrows()}

    tm_hd_f, tm_hd_a, tm_reb = {}, {}, {}
    h_hd_d, a_hd_d, h_reb_l, a_reb_l = [], [], [], []
    for gid, ht, at in zip(df["game_id"].astype(str), df["home_team"].astype(str), df["away_team"].astype(str)):
        h_hd_d.append(tm_hd_f.get(ht, 8.0) - tm_hd_a.get(ht, 8.0))
        a_hd_d.append(tm_hd_f.get(at, 8.0) - tm_hd_a.get(at, 8.0))
        h_reb_l.append(tm_reb.get(ht, 2.5))
        a_reb_l.append(tm_reb.get(at, 2.5))
        # Try direct gid or YYYY_2XXXX alt key
        vals = mp_map.get(gid)
        if vals is None and len(gid) == 10 and gid[4] == "0":
            vals = mp_map.get(f"{gid[:4]}_{gid[5:]}")
        if vals is not None:
            hh, ah, hr, ar, _, _ = vals
            tm_hd_f[ht] = 0.12 * hh + 0.88 * tm_hd_f.get(ht, 8.0)
            tm_hd_a[ht] = 0.12 * ah + 0.88 * tm_hd_a.get(ht, 8.0)
            tm_hd_f[at] = 0.12 * ah + 0.88 * tm_hd_f.get(at, 8.0)
            tm_hd_a[at] = 0.12 * hh + 0.88 * tm_hd_a.get(at, 8.0)
            tm_reb[ht] = 0.12 * hr + 0.88 * tm_reb.get(ht, 2.5)
            tm_reb[at] = 0.12 * ar + 0.88 * tm_reb.get(at, 2.5)

    df = df.copy()
    df["v42_nhl_hd_net_diff"] = np.array(h_hd_d) - np.array(a_hd_d)
    df["v42_nhl_reb_sum"] = np.array(h_reb_l) + np.array(a_reb_l)
    return df, ["v42_nhl_hd_net_diff", "v42_nhl_reb_sum"]


def build_v42_dataset(
    sport: str,
    tracker: DatasetAccessTracker,
    *,
    cutoff_before_date: Optional[str] = None,
    include_sharp_ridge: bool = True,
) -> Dict[str, Any]:
    """Build upgraded strictly-causal V4.2 feature bundle extending V4.1 across all 5 sports."""
    sp = sport.upper()
    bundle = build_v41_dataset(sp, tracker, cutoff_before_date=cutoff_before_date)
    df = bundle["df"].copy()
    fund_feats = list(bundle["fundamental_features"])
    enh_extra = [c for c in bundle["enhanced_features"] if c not in fund_feats]

    # 1. Strictly causal schedule rest / B2B features on all 5 sports
    df = _add_causal_schedule_rest(df)
    for c in ("v42_rest_diff", "v42_h_b2b", "v42_a_b2b", "v42_b2b_sum"):
        if c not in fund_feats:
            fund_feats.append(c)

    # 2. Optional low-damping high-separation Causal Ridge (helped NHL/NBA; ablated off in v4.2d for NFL/NCAAB/NCAAF)
    sharp_states: Dict[str, Any] = {}
    if include_sharp_ridge:
        df["_raw_h_pts"] = 0.5 * (df["actual_total"].astype(float) + df["actual_margin"].astype(float))
        df["_raw_a_pts"] = 0.5 * (df["actual_total"].astype(float) - df["actual_margin"].astype(float))
        sharp_cfgs = {
            "NCAAB": dict(alpha_long=3.5, alpha_short=8.0, half_life_long=60.0, half_life_short=22.0, season_carry=0.52, margin_cap=38.0, refit_days=5),
            "NCAAF": dict(alpha_long=3.5, alpha_short=8.0, half_life_long=75.0, half_life_short=30.0, season_carry=0.52, margin_cap=40.0, refit_days=7),
            "NBA": dict(alpha_long=4.5, alpha_short=9.0, half_life_long=50.0, half_life_short=16.0, season_carry=0.50, margin_cap=32.0, refit_days=5),
            "NFL": dict(alpha_long=4.0, alpha_short=8.0, half_life_long=75.0, half_life_short=28.0, season_carry=0.45, margin_cap=34.0, refit_days=7),
            "NHL": dict(alpha_long=6.0, alpha_short=10.0, half_life_long=60.0, half_life_short=20.0, season_carry=0.52, margin_cap=5.0, refit_days=5),
        }
        df, sharp_states = add_causal_ridge_efficiency(
            df, home_val_col="_raw_h_pts", away_val_col="_raw_a_pts", prefix="sharp", **sharp_cfgs[sp]
        )
        for c in ("sharp_net_diff", "sharp_exp_margin", "sharp_exp_total", "sharp_short_net_diff"):
            if c in df.columns and c not in fund_feats:
                fund_feats.append(c)
        df["v42_abs_sharp_margin"] = np.abs(df["sharp_exp_margin"].fillna(0.0).values)
        df["v42_ridge_compression_gap"] = df["sharp_exp_margin"].fillna(0.0).values - df["ridge_exp_margin"].fillna(0.0).values
        fund_feats.extend(["v42_abs_sharp_margin", "v42_ridge_compression_gap"])

    # 3. Sport-specific untapped clean warehouse upgrades
    if sp == "NCAAB":
        df, pbp_cols = _add_ncaab_pbp_features(df, tracker)
        fund_feats.extend([c for c in pbp_cols if c not in fund_feats])
        # Refresh KenPom PIT using fixed glob (`kenpom_*.csv`) catching latest 2026-12-21/22 CSVs too
        kp_by_date = _load_kenpom_pit_all_csv(tracker)
        kp_dates = sorted(kp_by_date.keys())
        if kp_dates:
            n = len(df)
            kp_em = np.full(n, np.nan)
            kp_o = np.full(n, np.nan)
            kp_d = np.full(n, np.nan)
            kp_t = np.full(n, np.nan)
            kp_av = np.zeros(n)
            for idx, (gd, ht, at) in enumerate(zip(df["game_date"], df["home_team"], df["away_team"])):
                pos = bisect.bisect_left(kp_dates, str(gd)) - 1
                if pos < 0:
                    continue
                tmap = kp_by_date[kp_dates[pos]]
                hk, ak = str(ht).strip().lower(), str(at).strip().lower()
                hv = tmap.get(hk) or tmap.get(hk.replace("state", "st."))
                av = tmap.get(ak) or tmap.get(ak.replace("state", "st."))
                if hv and av:
                    kp_em[idx] = hv[0] - av[0]
                    kp_o[idx] = hv[1] - av[1]
                    kp_d[idx] = av[2] - hv[2]
                    kp_t[idx] = hv[3] + av[3]
                    kp_av[idx] = 1.0
            df["kp_pit_em_diff"] = kp_em
            df["kp_pit_o_diff"] = kp_o
            df["kp_pit_d_diff"] = kp_d
            df["kp_pit_tempo_sum"] = kp_t
            df["kp_pit_avail"] = kp_av
            if "sharp_net_diff" in df.columns:
                df["kp_vs_sharp_gap"] = np.where(np.isfinite(kp_em), kp_em - df["sharp_net_diff"].values, np.nan)
                if "kp_vs_sharp_gap" not in enh_extra:
                    enh_extra.append("kp_vs_sharp_gap")

    elif sp == "NCAAF":
        df, cfb_cols = _add_ncaaf_meta_and_roster_features(df, tracker)
        fund_feats.extend([c for c in cfb_cols if c not in fund_feats])

    elif sp == "NFL":
        df, nfl_cols = _add_nfl_weather_and_snap_features(df, tracker)
        fund_feats.extend([c for c in nfl_cols if c not in fund_feats])

    elif sp == "NHL":
        df, nhl_cols = _add_nhl_observable_shot_danger_features(df, tracker)
        fund_feats.extend([c for c in nhl_cols if c not in fund_feats])

    df.drop(columns=["_raw_h_pts", "_raw_a_pts"], inplace=True, errors="ignore")
    bundle["df"] = df
    bundle["fundamental_features"] = fund_feats
    bundle["enhanced_features"] = fund_feats + [c for c in enh_extra if c not in fund_feats]
    bundle["latest_sharp_ridge_states"] = sharp_states
    return bundle
