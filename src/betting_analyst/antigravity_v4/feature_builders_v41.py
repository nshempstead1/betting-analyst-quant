"""Antigravity V4.1 — Upgraded 5-Sport Raw-Warehouse Feature Builders.

Enhances V4.0 strictly causally (`game_date < eval_date`) using our full 78M+ raw warehouse
and authorized Official KenPom PIT archive (`kenpom_pit_*.csv`):
1. ALL 5 SPORTS: Multi-horizon sparse Regularized Ridge Opponent-Adjusted Offense, Defense,
   Net Rating, Pace/Volume, HCA, Short-Window Form, and Momentum (`causal_ridge.py`),
   with smooth Huber blowout damping (`cap * tanh(m / cap)`).
2. NCAAB:
   - Causal Ridge on raw points + pace + opponent-adjusted efficiency.
   - Causal Player-Box Roster Continuity & Returning Minutes Share from `sdv_espn_player_box` (~1.05M rows).
   - FIXED Official KenPom PIT CSV archive loader (`kenpom_pit_*.csv`, strictly `< game_date`,
     all 13 retrospective fields verified absent) + early-season dynamic interaction (`kp_pit_early_em`)
     for `ag_v4_1_enhanced`.
3. NHL:
   - Causal Ridge on goals + own-LGBM observable shot-quality xG (`h_own_xg`/`a_own_xg`) + shot volume!
4. NBA:
   - Causal Ridge on raw points + pace.
   - Causal Player-Box Star Impact (`top3_gs_ewma`) & Roster Minutes Continuity (`sdv_espn_player_box`, ~360k rows).
5. NFL:
   - Causal Ridge on raw points + Huber blowout cap.
   - Position-Weighted Pre-Game Injury Impact (`nflverse_injuries`, weighted by QB/OL/WR/CB/DL × Out/Doubtful/Questionable)
     for `ag_v4_1_enhanced`.
6. NCAAF:
   - Causal Ridge on Huber-capped margin & raw points (ZERO CFBD supplier Elo/WP!).
"""

from __future__ import annotations

import bisect
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    build_nba_dataset,
    build_ncaab_dataset,
    build_ncaaf_dataset,
    build_nfl_dataset,
    build_nhl_dataset,
)
from betting_analyst.utilization_receipts import DatasetAccessTracker

NFL_POS_WEIGHTS: Dict[str, float] = {
    "QB": 5.0,
    "OT": 1.6, "T": 1.6, "OG": 1.3, "G": 1.3, "C": 1.3, "OL": 1.4,
    "WR": 1.5, "CB": 1.5, "DE": 1.4, "EDGE": 1.4, "OLB": 1.2,
    "RB": 1.0, "TE": 1.0, "DT": 1.0, "LB": 1.0, "ILB": 1.0, "MLB": 1.0, "S": 1.0, "FS": 1.0, "SS": 1.0, "DB": 1.0,
}
NFL_STATUS_WEIGHTS: Dict[str, float] = {
    "OUT": 1.0,
    "DOUBTFUL": 0.75,
    "QUESTIONABLE": 0.35,
}


def _load_kenpom_pit_csv_lookup(tracker: DatasetAccessTracker) -> Dict[str, Dict[str, Tuple[float, float, float, float]]]:
    """Load strictly prior-day Official KenPom PIT CSV snapshots (`kenpom_pit_YYYY-MM-DD.csv`).

    Verifies ZERO of the 13 forbidden retrospective columns are present.
    Returns `{archive_date: {team_lower: (AdjEM, AdjO, AdjD, AdjT)}}`.
    """
    arch_dir = KP_ROOT / "archive_pit"
    if not arch_dir.exists():
        return {}
    by_date: Dict[str, Dict[str, Tuple[float, float, float, float]]] = {}
    for cf in sorted(arch_dir.glob("kenpom_pit_*.csv")):
        d_str = cf.stem.replace("kenpom_pit_", "")
        if len(d_str) != 10:
            continue
        kdf = tracker.read_csv(
            cf,
            store="kenpom_official_pit",
            release_id=f"kenpom_pit_{d_str}",
            data_class="EXTERNAL_RATING_PIT",
            sport="NCAAB",
            source="official_kenpom_pit",
            season=d_str[:4],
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


def _compute_causal_basketball_player_features(
    tracker: DatasetAccessTracker,
    *,
    sport: str,
    team_col_mode: str = "abbrev",
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """Compute strictly causal team-game roster impact & continuity features directly from `sdv_espn_player_box`.

    Uses ONLY prior games (`shift(1)` per team):
    - `pbox_top3_gs_ewma`: EWMA of top-3 minutes players' combined GameScore/min (star talent level).
    - `pbox_continuity`: Jaccard/minutes-weighted continuity between team's last-game roster and prior-5-game core.
    - `pbox_returning_min`: fraction of prior season's total team minutes returning on current roster (NCAAB continuity!).
    """
    rel_id, datasets = _load_rw_manifest()
    pfiles = _select_rw_files(datasets, sport=sport, source="sdv_espn_player_box", data_class="RAW_BOX_STATS")
    if not pfiles:
        return pd.DataFrame(), {}

    frames = []
    cols_wanted = [
        "game_id", "season", "game_date", "athlete_id",
        "team_short_display_name", "team_location", "team_abbreviation",
        "minutes", "points", "rebounds", "assists", "steals", "blocks", "turnovers",
        "field_goals_made", "field_goals_attempted", "free_throws_made", "free_throws_attempted",
    ]
    for d in pfiles:
        obj_p = RW_ROOT / d["object_path"]
        if not obj_p.exists():
            continue
        pl_df = tracker.read_parquet(
            obj_p, store="raw_warehouse", release_id=rel_id,
            data_class="RAW_BOX_STATS", sport=sport, source="sdv_espn_player_box", season=str(d.get("season")),
        )
        keep = [c for c in cols_wanted if c in pl_df.columns]
        sub = pl_df.select(keep)
        # Normalize numeric columns safely in Polars
        exprs = [
            pl.col("game_id").cast(pl.Utf8),
            pl.col("season").cast(pl.Int64, strict=False),
            pl.col("game_date").cast(pl.Utf8).str.slice(0, 10).alias("game_date"),
            pl.col("athlete_id").cast(pl.Utf8),
        ]
        if team_col_mode == "abbrev" and "team_abbreviation" in sub.columns:
            exprs.append(pl.col("team_abbreviation").cast(pl.Utf8).str.to_uppercase().alias("team"))
        elif "team_location" in sub.columns:
            exprs.append(pl.col("team_location").cast(pl.Utf8).str.to_uppercase().alias("team"))
        else:
            exprs.append(pl.col("team_short_display_name").cast(pl.Utf8).str.to_uppercase().alias("team"))
        for nc in ("minutes", "points", "rebounds", "assists", "steals", "blocks", "turnovers", "field_goals_made", "field_goals_attempted", "free_throws_made", "free_throws_attempted"):
            if nc in sub.columns:
                exprs.append(pl.col(nc).cast(pl.Float64, strict=False).fill_null(0.0).alias(nc))
            else:
                exprs.append(pl.lit(0.0).alias(nc))
        sub = sub.select(exprs).filter(pl.col("minutes") > 0.5)
        frames.append(sub)

    if not frames:
        return pd.DataFrame(), {}

    all_p = pl.concat(frames, how="vertical_relaxed")
    # Raw Hollinger-style GameScore (100% raw box counts, zero vendor ratings!)
    all_p = all_p.with_columns(
        (
            pl.col("points")
            + 0.4 * pl.col("field_goals_made")
            - 0.7 * pl.col("field_goals_attempted")
            - 0.4 * (pl.col("free_throws_attempted") - pl.col("free_throws_made"))
            + 0.7 * pl.col("rebounds")
            + 0.7 * pl.col("assists")
            + 1.0 * pl.col("steals")
            + 0.7 * pl.col("blocks")
            - 1.0 * pl.col("turnovers")
        ).alias("gs")
    )
    # Per-game team summary: top-3 minutes players' avg GS/min + bench share + athlete set
    all_p = all_p.sort(["season", "team", "game_date", "game_id", "minutes"], descending=[False, False, False, False, True])
    all_p = all_p.with_columns(
        pl.int_range(pl.len()).over(["team", "game_id"]).alias("min_rank")
    )
    g_sum = all_p.group_by(["team", "season", "game_date", "game_id"]).agg([
        pl.col("gs").filter(pl.col("min_rank") < 3).sum().alias("top3_gs"),
        pl.col("minutes").filter(pl.col("min_rank") < 3).sum().alias("top3_min"),
        pl.col("minutes").filter(pl.col("min_rank") >= 5).sum().alias("bench_min"),
        pl.col("minutes").sum().alias("tot_min"),
        pl.col("athlete_id").filter(pl.col("min_rank") < 6).alias("core_ids"),
    ]).sort(["team", "game_date", "game_id"])

    # Compute prior-season team rosters for returning-minutes share (strictly prior season s-1!)
    sea_rosters = all_p.group_by(["team", "season", "athlete_id"]).agg(
        pl.col("minutes").sum().alias("sea_min")
    ).to_pandas()
    prev_sea_map: Dict[Tuple[str, int], Dict[str, float]] = {}
    for (tm, sea), grp in sea_rosters.groupby(["team", "season"]):
        tot_m = float(grp["sea_min"].sum())
        if tot_m > 0:
            prev_sea_map[(str(tm), int(sea))] = {
                str(aid): float(m) / tot_m for aid, m in zip(grp["athlete_id"], grp["sea_min"])
            }

    pdf = g_sum.to_pandas()
    out_rows: List[Dict[str, Any]] = []
    latest_states: Dict[str, Dict[str, float]] = {}

    for tm, grp in pdf.groupby("team", sort=False):
        tm_s = str(tm)
        ewma_top3 = np.nan
        ewma_bench = np.nan
        recent_cores: List[set] = []
        last_sea = None
        last_ret_share = 0.55

        for _, r in grp.iterrows():
            sea = int(r["season"])
            if last_sea is not None and sea != last_sea:
                ewma_top3 = ewma_top3 * 0.45 if np.isfinite(ewma_top3) else np.nan
                recent_cores = []
            last_sea = sea

            # STRICTLY CAUSAL: record pre-game state BEFORE observing current game!
            if len(recent_cores) >= 2:
                prev_core = recent_cores[-1]
                prior_union = set().union(*recent_cores[:-1]) if len(recent_cores) > 1 else prev_core
                cont = float(len(prev_core & prior_union)) / max(1.0, float(len(prev_core | prior_union)))
            else:
                cont = 0.70

            out_rows.append({
                "game_id": str(r["game_id"]),
                "team": tm_s,
                "pbox_top3_gs_ewma": float(ewma_top3) if np.isfinite(ewma_top3) else np.nan,
                "pbox_bench_share_ewma": float(ewma_bench) if np.isfinite(ewma_bench) else np.nan,
                "pbox_continuity": cont,
                "pbox_returning_min": last_ret_share,
            })

            # Post-game update (for FUTURE games only!)
            cur_top3 = float(r["top3_gs"]) / max(1.0, float(r["top3_min"]))
            cur_bench = float(r["bench_min"]) / max(1.0, float(r["tot_min"]))
            ewma_top3 = cur_top3 if not np.isfinite(ewma_top3) else (0.14 * cur_top3 + 0.86 * ewma_top3)
            ewma_bench = cur_bench if not np.isfinite(ewma_bench) else (0.12 * cur_bench + 0.88 * ewma_bench)
            cur_core = set(str(x) for x in (r["core_ids"] if isinstance(r["core_ids"], (list, np.ndarray)) else []))
            recent_cores.append(cur_core)
            if len(recent_cores) > 5:
                recent_cores.pop(0)
            prev_map = prev_sea_map.get((tm_s, sea - 1))
            if prev_map and cur_core:
                last_ret_share = float(sum(prev_map.get(a, 0.0) for a in cur_core))

        if len(recent_cores) >= 2:
            prev_core = recent_cores[-1]
            prior_union = set().union(*recent_cores[:-1])
            cont_now = float(len(prev_core & prior_union)) / max(1.0, float(len(prev_core | prior_union)))
        else:
            cont_now = 0.70
        latest_states[tm_s] = {
            "pbox_top3_gs_ewma": float(ewma_top3) if np.isfinite(ewma_top3) else 0.45,
            "pbox_bench_share_ewma": float(ewma_bench) if np.isfinite(ewma_bench) else 0.25,
            "pbox_continuity": cont_now,
            "pbox_returning_min": last_ret_share,
        }

    return pd.DataFrame(out_rows), latest_states


def _compute_nfl_position_weighted_injuries(tracker: DatasetAccessTracker) -> Dict[Tuple[int, int, str], Tuple[float, float]]:
    """Compute pregame position-weighted injury load and QB injury flag from `nflverse_injuries`."""
    rel_id, datasets = _load_rw_manifest()
    ifiles = _select_rw_files(datasets, sport="NFL", source="nflverse_injuries")
    lookup: Dict[Tuple[int, int, str], Tuple[float, float]] = {}
    for d in ifiles:
        obj_p = RW_ROOT / d["object_path"]
        if not obj_p.exists():
            continue
        pl_df = tracker.read_parquet(
            obj_p, store="raw_warehouse", release_id=rel_id,
            data_class="ROSTER_AVAILABILITY", sport="NFL", source="nflverse_injuries", season=str(d.get("season")),
        )
        need = [c for c in ("season", "week", "team", "position", "report_status") if c in pl_df.columns]
        if len(need) < 5:
            continue
        pdf = pl_df.select(need).to_pandas()
        for (sea, wk, tm), grp in pdf.groupby(["season", "week", "team"]):
            tot_w = 0.0
            qb_w = 0.0
            for pos, st in zip(grp["position"], grp["report_status"]):
                sw = NFL_STATUS_WEIGHTS.get(str(st or "").strip().upper(), 0.0)
                if sw <= 0:
                    continue
                p_u = str(pos or "").strip().upper()
                pw = NFL_POS_WEIGHTS.get(p_u, 0.5)
                tot_w += sw * pw
                if p_u == "QB":
                    qb_w += sw
            lookup[(int(sea), int(wk), str(tm).strip().upper())] = (tot_w, min(1.0, qb_w))
    return lookup


def _merge_player_box_into_games(df: pd.DataFrame, pbox_df: pd.DataFrame) -> pd.DataFrame:
    if pbox_df.empty:
        return df
    df = df.copy()
    df["game_id_str"] = df["game_id"].astype(str)
    df["ht_u"] = df["home_team"].astype(str).str.upper()
    df["at_u"] = df["away_team"].astype(str).str.upper()
    cols = ["pbox_top3_gs_ewma", "pbox_bench_share_ewma", "pbox_continuity", "pbox_returning_min"]
    h_pb = pbox_df.rename(columns={"game_id": "game_id_str", "team": "ht_u", **{c: f"h_{c}" for c in cols}})
    a_pb = pbox_df.rename(columns={"game_id": "game_id_str", "team": "at_u", **{c: f"a_{c}" for c in cols}})
    df = df.merge(h_pb[["game_id_str", "ht_u"] + [f"h_{c}" for c in cols]], on=["game_id_str", "ht_u"], how="left")
    df = df.merge(a_pb[["game_id_str", "at_u"] + [f"a_{c}" for c in cols]], on=["game_id_str", "at_u"], how="left")
    df["pbox_top3_gs_diff"] = df["h_pbox_top3_gs_ewma"] - df["a_pbox_top3_gs_ewma"]
    df["pbox_continuity_diff"] = df["h_pbox_continuity"] - df["a_pbox_continuity"]
    df["pbox_returning_min_diff"] = df["h_pbox_returning_min"] - df["a_pbox_returning_min"]
    df["pbox_bench_diff"] = df["h_pbox_bench_share_ewma"] - df["a_pbox_bench_share_ewma"]
    df.drop(columns=["game_id_str", "ht_u", "at_u"], inplace=True)
    return df


def build_v41_dataset(sport: str, tracker: DatasetAccessTracker, *, cutoff_before_date: Optional[str] = None) -> Dict[str, Any]:
    """Build upgraded V4.1 feature bundle for any of the 5 sports (100% strictly causal)."""
    sp = sport.upper()
    base_builders = {
        "NCAAB": build_ncaab_dataset,
        "NHL": build_nhl_dataset,
        "NBA": build_nba_dataset,
        "NFL": build_nfl_dataset,
        "NCAAF": build_ncaaf_dataset,
    }
    bundle = base_builders[sp](tracker)
    df = bundle["df"].copy()
    if cutoff_before_date:
        df = df[df["game_date"].astype(str) < str(cutoff_before_date)].reset_index(drop=True)

    # Exact raw game scores reconstructed cleanly from actual_total & actual_margin (100% present on all 5 sports)
    df["_raw_h_pts"] = 0.5 * (df["actual_total"].astype(float) + df["actual_margin"].astype(float))
    df["_raw_a_pts"] = 0.5 * (df["actual_total"].astype(float) - df["actual_margin"].astype(float))

    # 1. Exact Multi-Horizon Causal Regularized Ridge Efficiency per sport
    ridge_cfgs = {
        "NCAAB": dict(alpha_long=14.0, alpha_short=22.0, half_life_long=50.0, half_life_short=18.0, season_carry=0.45, margin_cap=22.0, refit_days=5, pace_col="actual_total"),
        "NBA": dict(alpha_long=10.0, alpha_short=16.0, half_life_long=45.0, half_life_short=14.0, season_carry=0.48, margin_cap=20.0, refit_days=5, pace_col="actual_total"),
        "NHL": dict(alpha_long=14.0, alpha_short=20.0, half_life_long=55.0, half_life_short=18.0, season_carry=0.50, margin_cap=3.2, refit_days=5, pace_col="actual_total"),
        "NFL": dict(alpha_long=8.0, alpha_short=12.0, half_life_long=70.0, half_life_short=28.0, season_carry=0.42, margin_cap=22.0, refit_days=7, pace_col="actual_total"),
        "NCAAF": dict(alpha_long=12.0, alpha_short=18.0, half_life_long=65.0, half_life_short=25.0, season_carry=0.48, margin_cap=24.0, refit_days=7, pace_col="actual_total"),
    }
    extra_pairs = None
    if sp == "NHL" and "h_own_xg" in df.columns and "a_own_xg" in df.columns:
        extra_pairs = [
            ("xg", "h_own_xg", "a_own_xg", 12.0),
            ("sh", "h_shots", "a_shots", 14.0),
        ]

    df, latest_ridge_states = add_causal_ridge_efficiency(
        df,
        home_val_col="_raw_h_pts",
        away_val_col="_raw_a_pts",
        extra_pairs=extra_pairs,
        prefix="ridge",
        **ridge_cfgs[sp],
    )

    ridge_feats = [
        "ridge_off_h", "ridge_def_h", "ridge_off_a", "ridge_def_a",
        "ridge_net_diff", "ridge_exp_margin", "ridge_exp_total",
        "ridge_hca", "ridge_short_net_diff", "ridge_momentum_diff",
        "ridge_pace_h", "ridge_pace_a", "ridge_exp_pace",
    ]
    if extra_pairs:
        for nm, _, _, _ in extra_pairs:
            ridge_feats.extend([
                f"ridge_{nm}_off_h", f"ridge_{nm}_def_h",
                f"ridge_{nm}_off_a", f"ridge_{nm}_def_a",
                f"ridge_{nm}_net_diff",
            ])

    fund_feats = list(bundle["fundamental_features"]) + [c for c in ridge_feats if c in df.columns and c not in bundle["fundamental_features"]]
    enh_extra = [c for c in bundle["enhanced_features"] if c not in bundle["fundamental_features"]]
    latest_pbox_states: Dict[str, Dict[str, float]] = {}

    # 2. Sport-specific deep raw-warehouse upgrades
    if sp in ("NBA", "NCAAB"):
        pbox_df, latest_pbox_states = _compute_causal_basketball_player_features(
            tracker, sport=sp, team_col_mode="abbrev" if sp == "NBA" else "location"
        )
        if not pbox_df.empty:
            df = _merge_player_box_into_games(df, pbox_df)
            p_cols = [
                "h_pbox_top3_gs_ewma", "a_pbox_top3_gs_ewma", "pbox_top3_gs_diff",
                "h_pbox_continuity", "a_pbox_continuity", "pbox_continuity_diff",
                "h_pbox_returning_min", "a_pbox_returning_min", "pbox_returning_min_diff",
                "pbox_bench_diff",
            ]
            fund_feats.extend([c for c in p_cols if c in df.columns and c not in fund_feats])

    if sp == "NCAAB":
        # FIXED Official KenPom PIT CSV loader (strictly prior-day archive_date < game_date!)
        kp_by_date = _load_kenpom_pit_csv_lookup(tracker)
        kp_dates = sorted(kp_by_date.keys())
        n = len(df)
        kp_em = np.full(n, np.nan)
        kp_o = np.full(n, np.nan)
        kp_d = np.full(n, np.nan)
        kp_t = np.full(n, np.nan)
        kp_av = np.zeros(n)
        if kp_dates:
            for idx, (gd, ht, at) in enumerate(zip(df["game_date"], df["home_team"], df["away_team"])):
                pos = bisect.bisect_left(kp_dates, str(gd)) - 1
                if pos < 0:
                    continue
                tmap = kp_by_date[kp_dates[pos]]
                hk = str(ht).strip().lower()
                ak = str(at).strip().lower()
                hv = tmap.get(hk) or tmap.get(hk.replace("state", "st."))
                av = tmap.get(ak) or tmap.get(ak.replace("state", "st."))
                if hv and av:
                    kp_em[idx] = hv[0] - av[0]
                    kp_o[idx] = hv[1] - av[1]
                    kp_d[idx] = av[2] - hv[2]  # lower AdjD is better defense -> positive favors home
                    kp_t[idx] = hv[3] + av[3]
                    kp_av[idx] = 1.0
        df["kp_pit_em_diff"] = kp_em
        df["kp_pit_o_diff"] = kp_o
        df["kp_pit_d_diff"] = kp_d
        df["kp_pit_tempo_sum"] = kp_t
        df["kp_pit_avail"] = kp_av
        min_gp = df["min_gp"].fillna(0.0).values if "min_gp" in df.columns else np.zeros(n)
        df["kp_pit_early_em"] = np.where(np.isfinite(kp_em), kp_em / (1.0 + min_gp / 8.0), np.nan)
        df["kp_vs_ridge_gap"] = np.where(np.isfinite(kp_em), kp_em - df["ridge_net_diff"].values, np.nan)
        enh_extra = ["kp_pit_em_diff", "kp_pit_o_diff", "kp_pit_d_diff", "kp_pit_tempo_sum", "kp_pit_avail", "kp_pit_early_em", "kp_vs_ridge_gap"]

    if sp == "NFL" and "week" in df.columns:
        inj_map = _compute_nfl_position_weighted_injuries(tracker)
        if inj_map:
            h_iw, a_iw, h_qb, a_qb = [], [], [], []
            for sea, wk, ht, at in zip(df["season"], df["week"], df["home_team"], df["away_team"]):
                hw, hq = inj_map.get((int(sea), int(wk), str(ht).upper()), (0.0, 0.0))
                aw, aq = inj_map.get((int(sea), int(wk), str(at).upper()), (0.0, 0.0))
                h_iw.append(hw); a_iw.append(aw); h_qb.append(hq); a_qb.append(aq)
            df["nfl_pos_inj_diff"] = np.array(a_iw) - np.array(h_iw)  # positive favors home (away more injured)
            df["nfl_qb_inj_diff"] = np.array(a_qb) - np.array(h_qb)
            for c in ("nfl_pos_inj_diff", "nfl_qb_inj_diff"):
                if c not in enh_extra:
                    enh_extra.append(c)

    df.drop(columns=["_raw_h_pts", "_raw_a_pts"], inplace=True, errors="ignore")
    bundle["df"] = df
    bundle["fundamental_features"] = fund_feats
    bundle["enhanced_features"] = fund_feats + [c for c in enh_extra if c not in fund_feats]
    bundle["latest_ridge_states"] = latest_ridge_states
    bundle["latest_pbox_states"] = latest_pbox_states
    return bundle
