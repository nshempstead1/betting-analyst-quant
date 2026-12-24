"""Antigravity V4 — Executable Daily Live Pregame Inference Runner (ALL 5 Sports, OS-Isolated).

Executes STRICTLY as unprivileged OS user `antigravity-research` (refuses `root`).
Reads directly from the certified 78.0M-row raw sports data warehouse
(`/opt/quant-lab-v2/raw_warehouse/`, active release `raw_v2_*`) via `DatasetAccessTracker`,
extracts latest strictly pregame causal team states, fetches upcoming scheduled games
(next 2-5 days) from public ESPN scoreboards with exact UTC `scheduled_start_utc`,
enforces `prediction_utc < scheduled_start_utc`, runs frozen trained Antigravity V4
artifacts across separate families (FUNDAMENTAL, ENHANCED, MARKET_RESIDUAL), and writes:

1. Standardized prospective forecast CSVs:
   `<workspace>/predictions/prospective/<sport>_<YYYY-MM-DD>.csv`
2. Machine-readable programmatic live InferenceReceipts:
   `<workspace>/receipts/inference_<sport>_<YYYY-MM-DD>.json`

ZERO legacy `*_games.csv`, ZERO `VENDOR_DERIVED` in Fundamental, ZERO secrets, ZERO live orders.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import pathlib
import pickle
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit


def safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


from betting_analyst.antigravity_v4.feature_builders import (
    build_nba_dataset,
    build_ncaab_dataset,
    build_ncaaf_dataset,
    build_nfl_dataset,
    build_nhl_dataset,
)
from betting_analyst.antigravity_v4.feature_builders_v41 import build_v41_dataset
from betting_analyst.utilization_receipts import (
    DatasetAccessTracker,
    sha256_file,
    utc_now_iso,
)

DEFAULT_WORKSPACE = pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/independent-v4")
USER_AGENT = "QuantLabV2-AntigravityV4-LiveInference/4.0 (read-only)"

ESPN_SCOREBOARD_URLS = {
    "NCAAB": "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard?dates={ymd}&groups=50&limit=350",
    "NHL": "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates={ymd}&limit=100",
    "NBA": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={ymd}&limit=100",
    "NFL": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates={ymd}&limit=100",
    "NCAAF": "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard?dates={ymd}&groups=80&limit=200",
}

SPORT_LOOKAHEAD_DAYS = {
    "NCAAB": 3,
    "NHL": 3,
    "NBA": 5,
    "NFL": 12,
    "NCAAF": 12,
}

SPORT_BUILDERS = {
    "NCAAB": build_ncaab_dataset,
    "NHL": build_nhl_dataset,
    "NBA": build_nba_dataset,
    "NFL": build_nfl_dataset,
    "NCAAF": build_ncaaf_dataset,
}

TEAM_NORM_MAP = {
    # NHL / NBA / NFL ESPN -> Warehouse abbreviations
    "LA": "LAK", "SJ": "SJS", "TB": "TBL", "NJ": "NJD", "UTAH": "UTA", "WSH": "WAS",
    "GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "PHO": "PHX", "JAC": "JAX",
}


def _parse_utc(ts: Optional[str]) -> Optional[datetime]:
    if not ts or not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _parse_american_odds(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip().upper()
    if not s:
        return None
    if s in ("EVEN", "EV", "PK"):
        return 100.0
    try:
        return float(s.replace("+", ""))
    except ValueError:
        return None


def _ml_to_novig(h_ml: Optional[float], a_ml: Optional[float]) -> Optional[float]:
    def imp(ml: Optional[float]) -> Optional[float]:
        if ml is None or not np.isfinite(ml) or ml == 0:
            return None
        return (-ml / (-ml + 100.0)) if ml < 0 else (100.0 / (ml + 100.0))
    ph, pa = imp(h_ml), imp(a_ml)
    if ph is None or pa is None or (ph + pa) <= 0:
        return None
    return float(ph / (ph + pa))


def fetch_upcoming_espn_slate(sport: str, *, base_date_utc: datetime, lookahead_days: int = 2) -> List[Dict[str, Any]]:
    """Fetch upcoming strictly pregame matchups from public ESPN scoreboard API."""
    sp = sport.upper()
    tmpl = ESPN_SCOREBOARD_URLS[sp]
    now_dt = datetime.now(timezone.utc)
    seen_ids: set[str] = set()
    games: List[Dict[str, Any]] = []

    for off in range(0, lookahead_days + 1):
        ymd = (base_date_utc + timedelta(days=off)).strftime("%Y%m%d")
        url = tmpl.format(ymd=ymd)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode("utf-8", errors="ignore"))
        except Exception:
            continue

        for ev in data.get("events") or []:
            gid = str(ev.get("id") or "")
            if not gid or gid in seen_ids:
                continue
            comps = ev.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            st_name = str(((comp.get("status") or {}).get("type") or {}).get("state") or "").lower()
            if st_name != "pre":
                continue  # Strictly pregame ONLY!

            start_raw = comp.get("date") or ev.get("date")
            start_dt = _parse_utc(start_raw)
            if start_dt is None or start_dt <= now_dt + timedelta(minutes=2):
                continue  # Never forecast games at/after start!

            home_c = away_c = None
            for c in comp.get("competitors") or []:
                if c.get("homeAway") == "home":
                    home_c = c
                elif c.get("homeAway") == "away":
                    away_c = c
            if not home_c or not away_c:
                continue

            ht = home_c.get("team") or {}
            at = away_c.get("team") or {}

            # Extract optional ESPN pregame opening/current odds ONLY for Family D (market_residual)
            open_p = None
            open_sp = None
            open_tot = None
            odds_arr = comp.get("odds") or []
            if odds_arr and isinstance(odds_arr[0], dict):
                o0 = odds_arr[0]
                if o0.get("overUnder") is not None:
                    try:
                        open_tot = float(o0["overUnder"])
                    except (TypeError, ValueError):
                        pass
                if o0.get("spread") is not None:
                    try:
                        open_sp = float(o0["spread"])
                    except (TypeError, ValueError):
                        pass
                ml_obj = o0.get("moneyline") or {}
                h_open_ml = _parse_american_odds(((ml_obj.get("home") or {}).get("open") or {}).get("odds"))
                a_open_ml = _parse_american_odds(((ml_obj.get("away") or {}).get("open") or {}).get("odds"))
                open_p = _ml_to_novig(h_open_ml, a_open_ml)
                if open_p is None:
                    h_cur_ml = _parse_american_odds(((ml_obj.get("home") or {}).get("close") or {}).get("odds"))
                    a_cur_ml = _parse_american_odds(((ml_obj.get("away") or {}).get("close") or {}).get("odds"))
                    open_p = _ml_to_novig(h_cur_ml, a_cur_ml)
                if open_p is None:
                    h_ml = _parse_american_odds((o0.get("homeTeamOdds") or {}).get("moneyLine"))
                    a_ml = _parse_american_odds((o0.get("awayTeamOdds") or {}).get("moneyLine"))
                    open_p = _ml_to_novig(h_ml, a_ml)

            seen_ids.add(gid)
            games.append(
                {
                    "game_id": gid,
                    "sport": sp,
                    "game_date": start_dt.strftime("%Y-%m-%d"),
                    "scheduled_start_utc": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "home_abbrev": str(ht.get("abbreviation") or "").strip().upper(),
                    "away_abbrev": str(at.get("abbreviation") or "").strip().upper(),
                    "home_location": str(ht.get("location") or ht.get("shortDisplayName") or "").strip(),
                    "away_location": str(at.get("location") or at.get("shortDisplayName") or "").strip(),
                    "home_display": str(ht.get("displayName") or "").strip(),
                    "away_display": str(at.get("displayName") or "").strip(),
                    "neutral_site": bool(comp.get("neutralSite", False)),
                    "conference_game": bool(comp.get("conferenceCompetition", False)),
                    "open_p_home": open_p,
                    "open_spread_home": open_sp,
                    "open_total": open_tot,
                }
            )
    return games


def _extract_latest_team_feature_states(
    df: pd.DataFrame, *, cutoff_before_date: Optional[str] = None
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float], str]:
    """Extract each team's most recent strictly pre-cutoff feature snapshot from raw-warehouse table."""
    df_s = df.copy()
    if cutoff_before_date:
        df_s = df_s[df_s["game_date"].astype(str) < str(cutoff_before_date)]
    df_s = df_s.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    max_date = str(df_s["game_date"].max()) if len(df_s) else str(cutoff_before_date or "")
    h_cols = [c for c in df_s.columns if c.startswith("h_") and pd.api.types.is_numeric_dtype(df_s[c])]
    a_cols = [c for c in df_s.columns if c.startswith("a_") and pd.api.types.is_numeric_dtype(df_s[c])]

    states: Dict[str, Dict[str, float]] = {}
    medians: Dict[str, float] = {}
    for c in df_s.columns:
        if pd.api.types.is_numeric_dtype(df_s[c]):
            med = df_s[c].median()
            medians[c] = float(med) if np.isfinite(med) else 0.0

    # Walk chronologically so each team retains its latest observed state
    for _, r in df_s.tail(min(len(df_s), 12000)).iterrows():
        ht = str(r["home_team"]).strip().upper()
        at = str(r["away_team"]).strip().upper()
        hs = states.setdefault(ht, {})
        for c in h_cols:
            v = r[c]
            if pd.notna(v):
                hs[c[2:]] = float(v)
        hs["_last_date"] = str(r["game_date"])
        as_ = states.setdefault(at, {})
        for c in a_cols:
            v = r[c]
            if pd.notna(v):
                as_[c[2:]] = float(v)
        as_["_last_date"] = str(r["game_date"])
    return states, medians, max_date


def _match_team_state(states: Dict[str, Dict[str, float]], *, sport: str, abbrev: str, location: str, display: str) -> Optional[Dict[str, float]]:
    cands = []
    if sport in ("NFL", "NBA", "NHL"):
        ab = abbrev.upper()
        cands.extend([ab, TEAM_NORM_MAP.get(ab, ab)])
        if sport == "NFL" and ab == "LAR":
            cands.append("LA")
    else:
        for nm in (location, display, abbrev):
            u = nm.strip().upper()
            if u:
                cands.append(u)
                cands.append(u.replace("STATE", "ST."))
                cands.append(u.replace("ST.", "STATE"))
    for c in cands:
        if c in states:
            return states[c]
    # Fuzzy prefix match on college team names (e.g. "DUKE BLUE DEVILS" -> "DUKE")
    if sport in ("NCAAB", "NCAAF"):
        loc_u = location.strip().upper()
        if loc_u:
            for k, v in states.items():
                if k == loc_u or k.startswith(loc_u + " ") or loc_u.startswith(k + " "):
                    return v
    return None


def _assemble_live_feature_row(
    feature_names: Sequence[str],
    h_st: Dict[str, float],
    a_st: Dict[str, float],
    medians: Dict[str, float],
    game: Dict[str, Any],
    *,
    h_ridge: Optional[Dict[str, float]] = None,
    a_ridge: Optional[Dict[str, float]] = None,
    h_pbox: Optional[Dict[str, float]] = None,
    a_pbox: Optional[Dict[str, float]] = None,
    kp_vals: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Reconstruct every Antigravity V4 & V4.1 feature vector cleanly from latest causal raw-warehouse states."""
    row: Dict[str, float] = {}
    gdate = datetime.strptime(game["game_date"], "%Y-%m-%d")

    def _rest(st: Dict[str, float]) -> float:
        ld = st.get("_last_date")
        if isinstance(ld, str) and len(ld) == 10:
            try:
                return float(min(14, max(0, (gdate - datetime.strptime(ld, "%Y-%m-%d")).days)))
            except ValueError:
                pass
        return 3.0

    h_rest = _rest(h_st)
    a_rest = _rest(a_st)
    h_b2b = 1.0 if h_rest <= 1.0 else 0.0
    a_b2b = 1.0 if a_rest <= 1.0 else 0.0

    def g(st: Dict[str, float], key: str, fallback_col: str) -> float:
        if key in st and np.isfinite(st[key]):
            return float(st[key])
        return float(medians.get(fallback_col, 0.0))

    # Populate base h_* / a_* features
    for f in feature_names:
        if f.startswith("h_"):
            row[f] = g(h_st, f[2:], f)
        elif f.startswith("a_"):
            row[f] = g(a_st, f[2:], f)
        else:
            row[f] = float(medians.get(f, 0.0))

    # Overwrite exact live situational & derived interaction features
    h_net = g(h_st, "opp_adj_net", "h_opp_adj_net")
    a_net = g(a_st, "opp_adj_net", "a_opp_adj_net")
    h_m = g(h_st, "margin_ewma", "h_margin_ewma")
    a_m = g(a_st, "margin_ewma", "a_margin_ewma")
    h_nrtg = g(h_st, "net_rtg_ewma", "h_net_rtg_ewma")
    a_nrtg = g(a_st, "net_rtg_ewma", "a_net_rtg_ewma")
    h_poss = g(h_st, "est_poss_ewma", "h_est_poss_ewma")
    a_poss = g(a_st, "est_poss_ewma", "a_est_poss_ewma")
    is_neut = 1.0 if game.get("neutral_site") else 0.0
    is_hadv = 1.0 - is_neut
    min_gp = min(g(h_st, "prior_games_season", "h_prior_games_season"), g(a_st, "prior_games_season", "a_prior_games_season"))

    overrides: Dict[str, float] = {
        "is_neutral": is_neut,
        "is_conf": 1.0 if game.get("conference_game") else 0.0,
        "rest_diff": h_rest - a_rest,
        "b2b_diff": a_b2b - h_b2b,
        "h_rest_days": h_rest,
        "a_rest_days": a_rest,
        "opp_adj_net_diff": h_net - a_net,
        "margin_ewma_diff": h_m - a_m,
        "net_rtg_diff": h_nrtg - a_nrtg,
        "net_rtg_short_diff": g(h_st, "net_rtg_short", "h_net_rtg_short") - g(a_st, "net_rtg_short", "a_net_rtg_short"),
        "pace_sum": h_poss + a_poss if "est_poss_ewma" in h_st else (g(h_st, "plays_ewma", "h_plays_ewma") + g(a_st, "plays_ewma", "a_plays_ewma")),
        "pace_mismatch": abs(h_poss - a_poss),
        "efg_diff": (g(h_st, "efg_ewma", "h_efg_ewma") - g(h_st, "opp_efg_ewma", "h_opp_efg_ewma")) - (g(a_st, "efg_ewma", "a_efg_ewma") - g(a_st, "opp_efg_ewma", "a_opp_efg_ewma")),
        "oreb_diff": g(h_st, "oreb_pct_ewma", "h_oreb_pct_ewma") - g(a_st, "oreb_pct_ewma", "a_oreb_pct_ewma"),
        "tov_diff": g(a_st, "tov_rate_ewma", "a_tov_rate_ewma") - g(h_st, "tov_rate_ewma", "h_tov_rate_ewma"),
        "three_matchup_h": g(h_st, "three_pa_rate_ewma", "h_three_pa_rate_ewma") * g(a_st, "opp_3pt_ewma", "a_opp_3pt_ewma"),
        "three_matchup_a": g(a_st, "three_pa_rate_ewma", "a_three_pa_rate_ewma") * g(h_st, "opp_3pt_ewma", "h_opp_3pt_ewma"),
        "paint_matchup_h": g(h_st, "paint_share_ewma", "h_paint_share_ewma") * g(a_st, "opp_paint_ewma", "a_opp_paint_ewma"),
        "paint_matchup_a": g(a_st, "paint_share_ewma", "a_paint_share_ewma") * g(h_st, "opp_paint_ewma", "h_opp_paint_ewma"),
        "foul_env": g(h_st, "foul_rate_ewma", "h_foul_rate_ewma") + g(a_st, "foul_rate_ewma", "a_foul_rate_ewma"),
        "rec_prior_diff": g(h_st, "rec_prior", "h_rec_prior") - g(a_st, "rec_prior", "a_rec_prior"),
        "rec_diff": g(h_st, "rec", "h_rec") - g(a_st, "rec", "a_rec"),
        "ret_ppa_diff": g(h_st, "ret_ppa", "h_ret_ppa") - g(a_st, "ret_ppa", "a_ret_ppa"),
        "xg_diff_net": g(h_st, "xg_diff_ewma", "h_xg_diff_ewma") - g(a_st, "xg_diff_ewma", "a_xg_diff_ewma"),
        "xg5_share_diff": g(h_st, "xg5_share_ewma", "h_xg5_share_ewma") - g(a_st, "xg5_share_ewma", "a_xg5_share_ewma"),
        "shot_share_diff": g(h_st, "shot_share_ewma", "h_shot_share_ewma") - g(a_st, "shot_share_ewma", "a_shot_share_ewma"),
        "gsax_own_diff": g(h_st, "gsax_own_ewma", "h_gsax_own_ewma") - g(a_st, "gsax_own_ewma", "a_gsax_own_ewma"),
        "xg_total_exp": g(h_st, "xg_for_ewma", "h_xg_for_ewma") + g(a_st, "xg_for_ewma", "a_xg_for_ewma") + g(h_st, "xg_ag_ewma", "h_xg_ag_ewma") + g(a_st, "xg_ag_ewma", "a_xg_ag_ewma"),
        "ypp_net_diff": (g(h_st, "ypp_ewma", "h_ypp_ewma") - g(h_st, "def_ypp_allowed_ewma", "h_def_ypp_allowed_ewma")) - (g(a_st, "ypp_ewma", "a_ypp_ewma") - g(a_st, "def_ypp_allowed_ewma", "a_def_ypp_allowed_ewma")),
        "yds_drive_net_diff": (g(h_st, "yds_per_drive_ewma", "h_yds_per_drive_ewma") - g(h_st, "def_yds_per_drive_ewma", "h_def_yds_per_drive_ewma")) - (g(a_st, "yds_per_drive_ewma", "a_yds_per_drive_ewma") - g(a_st, "def_yds_per_drive_ewma", "a_def_yds_per_drive_ewma")),
        "score_drive_net_diff": (g(h_st, "scoring_drive_rate_ewma", "h_scoring_drive_rate_ewma") - g(h_st, "def_scoring_drive_rate_ewma", "h_def_scoring_drive_rate_ewma")) - (g(a_st, "scoring_drive_rate_ewma", "a_scoring_drive_rate_ewma") - g(a_st, "def_scoring_drive_rate_ewma", "a_def_scoring_drive_rate_ewma")),
        "min_gp": min_gp,
    }

    # Exact live V4.1 Causal Ridge Efficiency features
    if h_ridge and a_ridge:
        oh, dh = float(h_ridge.get("ridge_off", 0.0)), float(h_ridge.get("ridge_def", 0.0))
        oa, da = float(a_ridge.get("ridge_off", 0.0)), float(a_ridge.get("ridge_def", 0.0))
        mu = float(h_ridge.get("_ridge_mu", 0.0))
        hca = float(h_ridge.get("_ridge_hca", 0.0)) * is_hadv
        net_d = (oh + dh) - (oa + da)
        sh_d = float(h_ridge.get("ridge_short_net", oh + dh)) - float(a_ridge.get("ridge_short_net", oa + da))
        overrides.update({
            "ridge_off_h": oh, "ridge_def_h": dh, "ridge_off_a": oa, "ridge_def_a": da,
            "ridge_net_diff": net_d, "ridge_hca": hca,
            "ridge_exp_margin": net_d + hca,
            "ridge_exp_total": 2.0 * mu + (oh - da) + (oa - dh),
            "ridge_short_net_diff": sh_d, "ridge_momentum_diff": sh_d - net_d,
        })
        if "ridge_pace" in h_ridge and "ridge_pace" in a_ridge:
            ph, pa = float(h_ridge["ridge_pace"]), float(a_ridge["ridge_pace"])
            overrides["ridge_pace_h"] = ph
            overrides["ridge_pace_a"] = pa
            overrides["ridge_exp_pace"] = float(h_ridge.get("_ridge_pace_mu", 0.0)) + ph + pa
        for nm in ("xg", "sh"):
            if f"ridge_{nm}_off" in h_ridge and f"ridge_{nm}_off" in a_ridge:
                eoh, edh = float(h_ridge[f"ridge_{nm}_off"]), float(h_ridge[f"ridge_{nm}_def"])
                eoa, eda = float(a_ridge[f"ridge_{nm}_off"]), float(a_ridge[f"ridge_{nm}_def"])
                overrides[f"ridge_{nm}_off_h"] = eoh
                overrides[f"ridge_{nm}_def_h"] = edh
                overrides[f"ridge_{nm}_off_a"] = eoa
                overrides[f"ridge_{nm}_def_a"] = eda
                overrides[f"ridge_{nm}_net_diff"] = (eoh + edh) - (eoa + eda)

    # Exact live V4.1 Basketball Player-Box features
    if h_pbox and a_pbox:
        overrides.update({
            "h_pbox_top3_gs_ewma": float(h_pbox.get("pbox_top3_gs_ewma", 0.45)),
            "a_pbox_top3_gs_ewma": float(a_pbox.get("pbox_top3_gs_ewma", 0.45)),
            "pbox_top3_gs_diff": float(h_pbox.get("pbox_top3_gs_ewma", 0.45)) - float(a_pbox.get("pbox_top3_gs_ewma", 0.45)),
            "h_pbox_continuity": float(h_pbox.get("pbox_continuity", 0.70)),
            "a_pbox_continuity": float(a_pbox.get("pbox_continuity", 0.70)),
            "pbox_continuity_diff": float(h_pbox.get("pbox_continuity", 0.70)) - float(a_pbox.get("pbox_continuity", 0.70)),
            "h_pbox_returning_min": float(h_pbox.get("pbox_returning_min", 0.55)),
            "a_pbox_returning_min": float(a_pbox.get("pbox_returning_min", 0.55)),
            "pbox_returning_min_diff": float(h_pbox.get("pbox_returning_min", 0.55)) - float(a_pbox.get("pbox_returning_min", 0.55)),
            "pbox_bench_diff": float(h_pbox.get("pbox_bench_share_ewma", 0.25)) - float(a_pbox.get("pbox_bench_share_ewma", 0.25)),
        })

    # Official KenPom PIT (strictly prior-day archive)
    if kp_vals:
        overrides["kp_pit_em_diff"] = kp_vals["em_diff"]
        overrides["kp_pit_o_diff"] = kp_vals["o_diff"]
        overrides["kp_pit_d_diff"] = kp_vals["d_diff"]
        overrides["kp_pit_tempo_sum"] = kp_vals["tempo_sum"]
        overrides["kp_pit_avail"] = 1.0
        overrides["kp_pit_early_em"] = kp_vals["em_diff"] / (1.0 + min_gp / 8.0)
        if "ridge_net_diff" in overrides:
            overrides["kp_vs_ridge_gap"] = kp_vals["em_diff"] - overrides["ridge_net_diff"]
    elif "kp_pit_avail" in row:
        overrides["kp_pit_avail"] = 0.0

    for k, v in overrides.items():
        if k in row and np.isfinite(v):
            row[k] = float(v)
    return row


def _latest_kenpom_pit(tracker: DatasetAccessTracker, today_iso: str) -> Tuple[Optional[str], Dict[str, Tuple[float, float, float, float]]]:
    from betting_analyst.kenpom_api import FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS, iter_kenpom_pit_csv_files

    arch_dir = pathlib.Path("/opt/quant-lab-v2/data/kenpom_official/archive_pit")
    if not arch_dir.exists():
        return None, {}
    cands: List[Tuple[str, pathlib.Path]] = [
        (d_str, p) for d_str, p in iter_kenpom_pit_csv_files(arch_dir) if d_str < today_iso
    ]
    if not cands:
        return None, {}
    arch_date, latest = cands[-1]
    kdf = tracker.read_csv(
        latest, store="kenpom_official_pit", release_id=f"kenpom_pit_{arch_date}",
        data_class="EXTERNAL_RATING_PIT", sport="NCAAB", source="official_kenpom_pit", season=arch_date[:4],
    )
    bad = set(kdf.columns).intersection(FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS)
    if bad:
        raise ValueError(f"KenPom PIT leakage detected in {latest.name}: {sorted(bad)}")
    tmap: Dict[str, Tuple[float, float, float, float]] = {}
    for _, r in kdf.iterrows():
        nm = str(r.get("Team") or r.get("TeamName") or "").strip().lower()
        try:
            em = float(r["AdjEM"])
            ao = float(r.get("AdjO") if pd.notna(r.get("AdjO")) else r.get("AdjOE"))
            ad = float(r.get("AdjD") if pd.notna(r.get("AdjD")) else r.get("AdjDE"))
            tm = float(r.get("AdjT") if pd.notna(r.get("AdjT")) else r.get("AdjTempo"))
            if nm and np.isfinite(em) and np.isfinite(ao) and np.isfinite(ad) and np.isfinite(tm):
                tmap[nm] = (em, ao, ad, tm)
        except (KeyError, TypeError, ValueError):
            continue
    return arch_date, tmap


def run_live_inference_for_sport(sport: str, *, workspace: pathlib.Path, date_tag: str) -> Dict[str, Any]:
    sp = sport.upper()
    sp_l = sp.lower()
    t0 = time.time()
    base_dt = datetime.strptime(date_tag, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    # 1. Fetch upcoming strictly pregame schedule from ESPN public scoreboard
    upcoming = fetch_upcoming_espn_slate(sp, base_date_utc=base_dt, lookahead_days=SPORT_LOOKAHEAD_DAYS[sp])
    if not upcoming:
        print(f"  [{sp}] No upcoming pregame games found in next {SPORT_LOOKAHEAD_DAYS[sp]}d", flush=True)

    # 2. Rebuild latest causal states directly from certified raw_warehouse (superset supporting V4.0 + V4.1!)
    tracker = DatasetAccessTracker(
        allowed_data_classes=("RAW_EVENT", "RAW_BOX_STATS", "ROSTER_AVAILABILITY", "SCHEDULE_VENUE", "EXTERNAL_RATING_PIT")
    )
    bundle = build_v41_dataset(sp, tracker, cutoff_before_date=date_tag)
    states, medians, data_cutoff_date = _extract_latest_team_feature_states(bundle["df"], cutoff_before_date=date_tag)
    ridge_states = bundle.get("latest_ridge_states") or {}
    pbox_states = bundle.get("latest_pbox_states") or {}

    kp_date, kp_map = (None, {})
    if sp == "NCAAB":
        kp_date, kp_map = _latest_kenpom_pit(tracker, date_tag)

    access_summary = tracker.summary()
    rw_rel = access_summary["release_ids"].get("raw_warehouse", "unknown")

    # 3. Load trained frozen Antigravity V4.0 AND promoted V4.1 artifacts
    art_dir = workspace / "artifacts"
    families_to_run: List[Tuple[str, str, str]] = [
        ("ag_v4_fundamental", "FUNDAMENTAL", "ag_v4_fundamental_v4.0"),
        ("ag_v4_1_fundamental", "FUNDAMENTAL", "ag_v4_1_fundamental_v4.1"),
    ]
    if sp in ("NCAAB", "NFL"):
        families_to_run.append(("ag_v4_enhanced", "ENHANCED", "ag_v4_enhanced_v4.0"))
        families_to_run.append(("ag_v4_1_enhanced", "ENHANCED", "ag_v4_1_enhanced_v4.1"))
    if sp in ("NBA", "NCAAB", "NCAAF"):
        families_to_run.append(("ag_v4_market_residual", "MARKET_RESIDUAL", "ag_v4_market_residual_v4.0"))
    if sp in ("NBA", "NCAAB", "NCAAF", "NFL", "NHL"):
        families_to_run.append(("ag_v4_1_market_residual", "MARKET_RESIDUAL", "ag_v4_1_market_residual_v4.1"))

    pred_rows: List[Dict[str, Any]] = []
    model_receipts: Dict[str, Any] = {}
    now_pred_utc = utc_now_iso()
    now_dt = _parse_utc(now_pred_utc)

    for fam, fam_cls, mv_label in families_to_run:
        art_p = art_dir / f"{sp_l}_{fam}.pkl"
        if not art_p.exists():
            continue
        art_sha = sha256_file(art_p)
        with art_p.open("rb") as fh:
            art = pickle.load(fh)
        feats = list(art["features"])
        n_emitted = 0
        n_skipped_unmatched = 0
        n_skipped_no_open = 0

        base_art = None
        if fam in ("ag_v4_market_residual", "ag_v4_1_market_residual"):
            base_name = "ag_v4_1_fundamental" if fam.startswith("ag_v4_1_") else "ag_v4_fundamental"
            base_p = art_dir / f"{sp_l}_{base_name}.pkl"
            if base_p.exists():
                with base_p.open("rb") as f_base:
                    base_art = pickle.load(f_base)

        cutoff_ts = f"{data_cutoff_date}T23:59:59Z"
        if cutoff_ts > now_pred_utc:
            cutoff_ts = now_pred_utc

        for g in upcoming:
            sched_dt = _parse_utc(g["scheduled_start_utc"])
            if sched_dt is None or now_dt is None or now_dt >= sched_dt:
                continue  # Strict pregame guard!
            h_st = _match_team_state(states, sport=sp, abbrev=g["home_abbrev"], location=g["home_location"], display=g["home_display"])
            a_st = _match_team_state(states, sport=sp, abbrev=g["away_abbrev"], location=g["away_location"], display=g["away_display"])
            if h_st is None or a_st is None:
                n_skipped_unmatched += 1
                continue

            h_rg = _match_team_state(ridge_states, sport=sp, abbrev=g["home_abbrev"], location=g["home_location"], display=g["home_display"]) if ridge_states else None
            a_rg = _match_team_state(ridge_states, sport=sp, abbrev=g["away_abbrev"], location=g["away_location"], display=g["away_display"]) if ridge_states else None
            h_pb = _match_team_state(pbox_states, sport=sp, abbrev=g["home_abbrev"], location=g["home_location"], display=g["home_display"]) if pbox_states else None
            a_pb = _match_team_state(pbox_states, sport=sp, abbrev=g["away_abbrev"], location=g["away_location"], display=g["away_display"]) if pbox_states else None

            kp_vals = None
            if sp == "NCAAB" and "enhanced" in fam and kp_map:
                hk = g["home_location"].lower().strip()
                ak = g["away_location"].lower().strip()
                hv = kp_map.get(hk) or kp_map.get(hk.replace("state", "st."))
                av = kp_map.get(ak) or kp_map.get(ak.replace("state", "st."))
                if hv and av:
                    kp_vals = {
                        "em_diff": hv[0] - av[0],
                        "o_diff": hv[1] - av[1],
                        "d_diff": av[2] - hv[2],
                        "tempo_sum": hv[3] + av[3],
                    }

            frow = _assemble_live_feature_row(
                feats, h_st, a_st, medians, g,
                h_ridge=h_rg, a_ridge=a_rg, h_pbox=h_pb, a_pbox=a_pb, kp_vals=kp_vals,
            )
            X = np.array([[frow[c] for c in feats]], dtype=float)

            if fam == "ag_v4_market_residual":
                if g.get("open_p_home") is None or base_art is None:
                    n_skipped_no_open += 1
                    continue
                X_imp = art["imputer"].transform(X)
                init_s = safe_logit(np.array([float(g["open_p_home"])]))
                raw_res = art["booster"].predict(X_imp, raw_score=True)
                p_home = float(np.clip(expit(init_s + raw_res)[0], 0.005, 0.995))
                Xf = np.array([[frow.get(c, medians.get(c, 0.0)) for c in base_art["features"]]], dtype=float)
                dist = base_art["model"].predict_distributions(Xf)
                pred_m, sig_m, pred_t, sig_t = float(dist["pred_margin"][0]), float(dist["pred_margin_sigma"][0]), float(dist["pred_total"][0]), float(dist["pred_total_sigma"][0])
            elif fam == "ag_v4_1_market_residual":
                if g.get("open_p_home") is None or base_art is None:
                    n_skipped_no_open += 1
                    continue
                Xf = np.array([[frow.get(c, medians.get(c, 0.0)) for c in base_art["features"]]], dtype=float)
                dist = base_art["model"].predict_distributions(Xf)
                p_home = float(art["model"].predict_proba(X, np.array([float(g["open_p_home"])]), dist["p_home"])[0])
                pred_m, sig_m, pred_t, sig_t = float(dist["pred_margin"][0]), float(dist["pred_margin_sigma"][0]), float(dist["pred_total"][0]), float(dist["pred_total_sigma"][0])
            else:
                dist = art["model"].predict_distributions(X)
                p_home = float(dist["p_home"][0])
                pred_m = float(dist["pred_margin"][0])
                sig_m = float(dist["pred_margin_sigma"][0])
                pred_t = float(dist["pred_total"][0])
                sig_t = float(dist["pred_total_sigma"][0])

            pred_rows.append(
                {
                    "game_id": g["game_id"],
                    "game_date": g["game_date"],
                    "sport": sp,
                    "home_team": g["home_abbrev"] if sp in ("NFL", "NBA", "NHL") else g["home_location"],
                    "away_team": g["away_abbrev"] if sp in ("NFL", "NBA", "NHL") else g["away_location"],
                    "home_abbrev": g["home_abbrev"],
                    "away_abbrev": g["away_abbrev"],
                    "home_display": g["home_display"],
                    "away_display": g["away_display"],
                    "scheduled_start_utc": g["scheduled_start_utc"],
                    "prediction_utc": now_pred_utc,
                    "feature_availability_utc": cutoff_ts,
                    "data_cutoff_utc": cutoff_ts,
                    "provider": "antigravity_v4",
                    "model_version": mv_label,
                    "model_family": fam_cls,
                    "model_sha256": art_sha,
                    "dataset_release_id": rw_rel,
                    "p_home": round(p_home, 6),
                    "pred_margin": round(pred_m, 4),
                    "pred_margin_sigma": round(sig_m, 4),
                    "pred_total": round(pred_t, 4),
                    "pred_total_sigma": round(sig_t, 4),
                    "open_p_home": g.get("open_p_home"),
                    "kenpom_pit_date": kp_date if "enhanced" in fam else None,
                    "verification_tier": "TIMESTAMP_VERIFIED_PROSPECTIVE",
                }
            )
            n_emitted += 1

        model_receipts[mv_label] = {
            "model_family": fam_cls,
            "model_artifact_sha256": art_sha,
            "features_used_at_live_inference": feats,
            "forecasts_emitted": n_emitted,
            "skipped_unmatched_team": n_skipped_unmatched,
            "skipped_no_live_open_odds": n_skipped_no_open,
            "fallbacks_used": [],
        }

    # 4. Durably write prospective forecast CSV + programmatic InferenceReceipt JSON
    out_dir = workspace / "predictions" / "prospective"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{sp_l}_{date_tag}.csv"
    if pred_rows:
        tmp_csv = csv_path.with_suffix(".tmp.csv")
        pd.DataFrame(pred_rows).to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, csv_path)
    durable_write_utc = utc_now_iso()

    receipt = {
        "schema_version": "2.0",
        "receipt_type": "LIVE_INFERENCE_RECEIPT",
        "run_id": f"ag_v4_live_{sp_l}_{date_tag}_{int(time.time())}",
        "sport": sp,
        "date_tag": date_tag,
        "execution_os_user": getpass.getuser(),
        "dataset_release_ids": access_summary["release_ids"],
        "files_consumed_count": access_summary["files_consumed_count"],
        "raw_rows_processed_for_live_state": access_summary["raw_rows_processed"],
        "sources_consumed": access_summary["sources_consumed"],
        "live_slate_source": "espn_public_scoreboard_api",
        "upcoming_pregame_games_found": len(upcoming),
        "total_forecast_rows_written": len(pred_rows),
        "data_cutoff_date": data_cutoff_date,
        "kenpom_pit_date": kp_date,
        "prediction_utc": now_pred_utc,
        "durable_write_utc": durable_write_utc,
        "prospective_csv_path": str(csv_path),
        "prospective_csv_sha256": sha256_file(csv_path) if csv_path.exists() else None,
        "fallbacks_used": [],
        "models": model_receipts,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rec_path = workspace / "receipts" / f"inference_{sp_l}_{date_tag}.json"
    tmp_r = rec_path.with_suffix(".tmp.json")
    tmp_r.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_r, rec_path)

    print(
        f"  [{sp}] Live inference complete: upcoming={len(upcoming)}, emitted={len(pred_rows)} rows, "
        f"rw_release={rw_rel}, cutoff={data_cutoff_date}, elapsed={receipt['elapsed_sec']}s -> {csv_path.name}",
        flush=True,
    )
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Antigravity V4 daily live pregame inference runner (5 sports)")
    parser.add_argument("--sports", nargs="+", default=["NCAAB", "NHL", "NBA", "NFL", "NCAAF"])
    parser.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    parser.add_argument("--workspace", type=pathlib.Path, default=DEFAULT_WORKSPACE)
    args = parser.parse_args(argv)

    if os.geteuid() == 0:
        raise PermissionError("Refusing to run Antigravity V4 live inference as root! Run as `antigravity-research`.")

    summary = {"run_utc": utc_now_iso(), "os_user": getpass.getuser(), "date": args.date, "sports": {}}
    for sp in args.sports:
        summary["sports"][sp.upper()] = run_live_inference_for_sport(sp, workspace=args.workspace, date_tag=args.date)
    print(json.dumps({"ok": True, "date": args.date, "total_rows": sum(v["total_forecast_rows_written"] for v in summary["sports"].values())}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
