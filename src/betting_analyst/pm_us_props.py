"""Read-Only Polymarket US NFL Player-Prop Projection, Inverted-Rung & Self-Learning CLV Engine.

Strictly public market-data endpoints ONLY (`gateway.polymarket.us`, zero API keys, zero order code).
Pulls real weekly NFL player boxscores from `nflreadpy` (free public data), computes recency-weighted
+ opponent-adjusted parametric distributions (Zero-Inflated Gamma for yardage, NegBin/Poisson for counts),
prices YES and NO binary contracts across Polymarket US player-prop ladders, detects inverted alt-rungs,
and logs/grades paper trades with Taker (0.0695 fee) vs. Passive Maker (0% fee) PnL & CLV.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from polymarket_us import PolymarketUS
from scipy.stats import gamma as scipy_gamma
from scipy.stats import nbinom as scipy_nbinom
from scipy.stats import poisson as scipy_poisson

from betting_analyst.model_lab import DEFAULT_CONFIGS_DIR, load_model_config
from betting_analyst.pm_us_paper import (
    DEFAULT_LEDGER_DIR,
    DEFAULT_TAKER_FEE_THETA,
    _compute_maker_bid,
    _extract_event_date,
    _extract_event_teams,
    _fetch_pm_us_bbo_and_depth,
    _load_ledger,
    _save_ledger,
    fetch_live_pm_us_events,
    polymarket_us_fee_adj_ev_pct,
    polymarket_us_kelly,
    resolve_pm_us_team,
)
from betting_analyst.sharp_consensus import (
    load_live_sharp_nfl_props,
    lookup_sharp_player_prop_prob,
)
from betting_analyst.stage3_ingest import DEFAULT_CACHE_DIR
from betting_analyst.stage6_calibrate import blend_with_market

DEFAULT_PROPS_CONFIG = DEFAULT_CONFIGS_DIR / "nfl_props_v4.json"
DEFAULT_PROPS_LEDGER = DEFAULT_LEDGER_DIR / "nfl_props_paper_ledger.jsonl"
DEFAULT_PLAYER_CACHE = DEFAULT_CACHE_DIR / "nfl_player_weeks.csv"

PROP_MARKET_MAP: dict[str, tuple[str, str, str]] = {
    # sportsMarketType -> (prop_type, stat_col, dist_family)
    "football_player_interceptions_thrown": ("INT", "interceptions", "count"),
    "football_player_receptions": ("REC", "receptions", "count"),
    "football_player_receiving_yards": ("REC_YDS", "receiving_yards", "yardage"),
    "football_player_rushing_yards": ("RUSH_YDS", "rushing_yards", "yardage"),
    "football_player_rushing_attempts": ("RUSH_ATT", "carries", "count"),
    "football_player_passing_yards": ("PASS_YDS", "passing_yards", "passing_yardage"),
    "football_player_passing_attempts": ("PASS_ATT", "attempts", "count"),
    "football_player_passing_completions": ("PASS_COMP", "completions", "count"),
    "football_player_passing_touchdowns": ("PASS_TD", "passing_tds", "count"),
    "football_player_touchdowns": ("ANYTIME_TD", "anytime_tds", "count"),
    "football_player_scrimmage_yards": ("SCRIM_YDS", "scrimmage_yards", "yardage"),
    "football_player_fantasy_points_ppr": ("PPR_FPTS", "fantasy_points_ppr", "yardage"),
}

_PLAYER_Q_RE = re.compile(
    r"^Will\s+(.+?)\s+(?:record|throw|score)\s+(\d+(?:\.\d+)?)\+?\s+",
    re.IGNORECASE,
)


def normalize_player_name(name: str) -> str:
    """Normalize player names ('Aaron Jones Sr.', 'T.J. Hockenson') for reliable matching."""
    clean = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    clean = re.sub(r"\b(jr\.?|sr\.?|ii|iii|iv|v)\b", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"[^a-zA-Z0-9\s]", "", clean).lower()
    return re.sub(r"\s+", " ", clean).strip()


def _attach_derived_player_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure scrimmage_yards, anytime_tds, completions, and fantasy_points_ppr exist cleanly."""
    work = df.copy()
    for col in ("passing_yards", "passing_tds", "interceptions", "attempts", "completions", "receptions", "targets", "receiving_yards", "receiving_tds", "carries", "rushing_yards", "rushing_tds"):
        if col not in work.columns:
            work[col] = 0.0
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0)
    if "scrimmage_yards" not in work.columns:
        work["scrimmage_yards"] = work["rushing_yards"] + work["receiving_yards"]
    if "anytime_tds" not in work.columns:
        work["anytime_tds"] = work["rushing_tds"] + work["receiving_tds"]
    if "fantasy_points_ppr" not in work.columns:
        work["fantasy_points_ppr"] = (
            0.04 * work["passing_yards"]
            + 4.0 * work["passing_tds"]
            - 2.0 * work["interceptions"]
            + 0.1 * work["rushing_yards"]
            + 0.1 * work["receiving_yards"]
            + 1.0 * work["receptions"]
            + 6.0 * work["anytime_tds"]
        ).round(2)
    return work


def fetch_and_cache_nfl_player_weeks(
    seasons: Sequence[int] = (2025, 2026),
    cache_path: Path = DEFAULT_PLAYER_CACHE,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download and cache multi-season weekly NFL player stats from `nflreadpy`."""
    if cache_path.exists() and not force_refresh:
        return _attach_derived_player_cols(pd.read_csv(cache_path))

    import nflreadpy as nfl

    def _to_pd(obj: Any) -> pd.DataFrame:
        if isinstance(obj, pd.DataFrame):
            return obj.copy()
        if hasattr(obj, "to_dict"):
            try:
                return pd.DataFrame(obj.to_dict(as_series=False))
            except TypeError:
                return pd.DataFrame(obj.to_dict())
        return pd.DataFrame(obj)

    ps = _to_pd(nfl.load_player_stats(seasons=list(seasons), summary_level="week"))
    name_col = "player_display_name" if "player_display_name" in ps.columns else "player_name"
    team_col = "team" if "team" in ps.columns else "recent_team"
    int_col = "passing_interceptions" if "passing_interceptions" in ps.columns else "interceptions"

    out = pd.DataFrame(
        {
            "season": pd.to_numeric(ps["season"], errors="coerce").fillna(0).astype(int),
            "week": pd.to_numeric(ps["week"], errors="coerce").fillna(0).astype(int),
            "team": ps[team_col].astype(str).str.upper(),
            "opponent_team": ps["opponent_team"].astype(str).str.upper() if "opponent_team" in ps.columns else "",
            "player_name": ps[name_col].astype(str),
            "player_norm": ps[name_col].astype(str).map(normalize_player_name),
            "position": ps["position"].astype(str).str.upper() if "position" in ps.columns else "",
            "passing_yards": pd.to_numeric(ps.get("passing_yards", 0), errors="coerce").fillna(0.0),
            "passing_tds": pd.to_numeric(ps.get("passing_tds", 0), errors="coerce").fillna(0.0),
            "interceptions": pd.to_numeric(ps.get(int_col, 0), errors="coerce").fillna(0.0),
            "attempts": pd.to_numeric(ps.get("attempts", 0), errors="coerce").fillna(0.0),
            "completions": pd.to_numeric(ps.get("completions", 0), errors="coerce").fillna(0.0),
            "receptions": pd.to_numeric(ps.get("receptions", 0), errors="coerce").fillna(0.0),
            "targets": pd.to_numeric(ps.get("targets", 0), errors="coerce").fillna(0.0),
            "receiving_yards": pd.to_numeric(ps.get("receiving_yards", 0), errors="coerce").fillna(0.0),
            "receiving_tds": pd.to_numeric(ps.get("receiving_tds", 0), errors="coerce").fillna(0.0),
            "carries": pd.to_numeric(ps.get("carries", 0), errors="coerce").fillna(0.0),
            "rushing_yards": pd.to_numeric(ps.get("rushing_yards", 0), errors="coerce").fillna(0.0),
            "rushing_tds": pd.to_numeric(ps.get("rushing_tds", 0), errors="coerce").fillna(0.0),
        }
    )
    out = _attach_derived_player_cols(out)

    # Attach game_date from nflreadpy schedules for exact date grading
    try:
        sched = _to_pd(nfl.load_schedules(seasons=list(seasons)))
        sched["game_date"] = pd.to_datetime(sched["gameday"]).dt.strftime("%Y-%m-%d")
        s_rows = []
        for _, r in sched.iterrows():
            s_rows.append({"season": int(r["season"]), "week": int(r["week"]), "team": str(r["home_team"]).upper(), "game_date": r["game_date"]})
            s_rows.append({"season": int(r["season"]), "week": int(r["week"]), "team": str(r["away_team"]).upper(), "game_date": r["game_date"]})
        date_df = pd.DataFrame(s_rows).drop_duplicates(subset=["season", "week", "team"])
        out = out.merge(date_df, on=["season", "week", "team"], how="left")
    except Exception:
        out["game_date"] = ""

    out = out.sort_values(["season", "week", "player_norm"]).reset_index(drop=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache_path, index=False)
    return out


_DEF_STAT_COLS = [
    "passing_yards",
    "passing_tds",
    "interceptions",
    "attempts",
    "completions",
    "receptions",
    "receiving_yards",
    "carries",
    "rushing_yards",
    "anytime_tds",
    "scrimmage_yards",
    "fantasy_points_ppr",
]


def compute_opponent_defense_multipliers(
    df_players: pd.DataFrame,
    shrinkage: float = 0.45,
    clip_min: float = 0.80,
    clip_max: float = 1.25,
) -> dict[tuple[str, str], float]:
    """Compute empirical-Bayes shrunk opponent allowance multipliers for each (defense_team, stat_col)."""
    if df_players.empty or "opponent_team" not in df_players.columns:
        return {}
    work = _attach_derived_player_cols(df_players)
    cur_season = int(work["season"].max())
    sub = work[work["season"] == cur_season].copy()
    if len(sub) < 150:
        sub = work.copy()

    stat_cols = [c for c in _DEF_STAT_COLS if c in sub.columns]
    # Sum team totals allowed per (opponent_team, season, week)
    game_totals = sub.groupby(["opponent_team", "season", "week"], as_index=False)[stat_cols].sum()
    team_avg = game_totals.groupby("opponent_team", as_index=True)[stat_cols].mean()
    league_avg = game_totals[stat_cols].mean()

    mults: dict[tuple[str, str], float] = {}
    for opp_team, row in team_avg.iterrows():
        for col in stat_cols:
            lg = float(league_avg[col])
            if lg <= 1e-6:
                mults[(str(opp_team), col)] = 1.0
                continue
            ratio = float(row[col]) / lg
            shrunk = 1.0 + shrinkage * (ratio - 1.0)
            mults[(str(opp_team), col)] = round(float(np.clip(shrunk, clip_min, clip_max)), 4)
    return mults


def compute_position_defense_multipliers(
    df_players: pd.DataFrame,
    shrinkage: float = 0.45,
    clip_min: float = 0.80,
    clip_max: float = 1.25,
) -> tuple[dict[tuple[str, str, str], float], dict[tuple[str, str], float]]:
    """Compute position-specific Empirical-Bayes opponent defense multipliers (e.g. PIT vs RB Rec vs RB Rush)."""
    team_mults = compute_opponent_defense_multipliers(df_players, shrinkage=shrinkage, clip_min=clip_min, clip_max=clip_max)
    if df_players.empty or "opponent_team" not in df_players.columns or "position" not in df_players.columns:
        return {}, team_mults

    work = _attach_derived_player_cols(df_players)
    cur_season = int(work["season"].max())
    sub = work[work["season"] == cur_season].copy()
    if len(sub) < 150:
        sub = work.copy()
    sub["pos_grp"] = sub["position"].astype(str).str.upper().where(sub["position"].astype(str).str.upper().isin(["QB", "RB", "WR", "TE"]), "OTHER")
    stat_cols = [c for c in _DEF_STAT_COLS if c in sub.columns]

    pgt = sub.groupby(["opponent_team", "pos_grp", "season", "week"], as_index=False)[stat_cols].sum()
    pos_mults: dict[tuple[str, str, str], float] = {}
    for pg in ("QB", "RB", "WR", "TE"):
        psub = pgt[pgt["pos_grp"] == pg]
        if len(psub) < 24:
            continue
        pavg = psub.groupby("opponent_team")[stat_cols].mean()
        pcnt = psub.groupby("opponent_team")["week"].count()
        plg = psub[stat_cols].mean()
        for opp_team, row in pavg.iterrows():
            n_w = float(pcnt.get(opp_team, 0))
            eff_sh = shrinkage * (n_w / (n_w + 5.0))
            for col in stat_cols:
                lg = float(plg[col])
                if lg <= 1e-6:
                    continue
                ratio = float(row[col]) / lg
                shrunk = 1.0 + eff_sh * (ratio - 1.0)
                pos_mults[(str(opp_team), pg, col)] = round(float(np.clip(shrunk, clip_min, clip_max)), 4)
    return pos_mults, team_mults


def parse_pm_us_nfl_player_props(
    event: dict[str, Any],
    away_team: str,
    home_team: str,
) -> list[dict[str, Any]]:
    """Extract open Polymarket US NFL player-prop markets using live `bestBidQuote` / `bestAskQuote`."""
    ev_slug = str(event.get("slug") or "")
    ev_date = _extract_event_date(event)
    start_time = str(event.get("startTime") or "")
    parsed: list[dict[str, Any]] = []

    for m in event.get("markets", []):
        if m.get("status") != "MARKET_STATUS_OPEN":
            continue
        smt = str(m.get("sportsMarketType") or "").lower()
        if smt not in PROP_MARKET_MAP:
            continue
        bid_q = m.get("bestBidQuote")
        ask_q = m.get("bestAskQuote")
        if not bid_q or not ask_q or bid_q.get("value") is None or ask_q.get("value") is None:
            continue
        yes_bid = float(bid_q["value"])
        yes_ask = float(ask_q["value"])
        if not (0.02 <= yes_bid < yes_ask <= 0.98):
            continue

        q_txt = str(m.get("question") or "").strip()
        match = _PLAYER_Q_RE.match(q_txt)
        if not match:
            continue
        player_raw = match.group(1).strip()
        line = float(m["line"]) if m.get("line") is not None else float(match.group(2))
        prop_type, stat_col, dist_family = PROP_MARKET_MAP[smt]

        parsed.append(
            {
                "event_slug": ev_slug,
                "event_date": ev_date,
                "start_time": start_time,
                "away_team": away_team,
                "home_team": home_team,
                "market_slug": str(m.get("slug") or ""),
                "sports_market_type": smt,
                "prop_type": prop_type,
                "stat_col": stat_col,
                "dist_family": dist_family,
                "player_raw": player_raw,
                "player_norm": normalize_player_name(player_raw),
                "line": line,
                "question": q_txt,
                "yes_bid": round(yes_bid, 4),
                "yes_ask": round(yes_ask, 4),
                "tick": float(m.get("orderPriceMinTickSize") or 0.01),
                "min_qty": float(m.get("minimumTradeQty") or 0.01),
            }
        )
    return parsed


def detect_inverted_prop_rungs(props: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect inverted alt-line ladders where an easier milestone (lower line) has a cheaper ask than a harder one."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for p in props:
        grouped.setdefault((p["player_norm"], p["prop_type"]), []).append(p)

    inversions: list[dict[str, Any]] = []
    for (p_norm, ptype), items in grouped.items():
        if len(items) < 2:
            continue
        ordered = sorted(items, key=lambda x: float(x["line"]))
        for i in range(len(ordered) - 1):
            easier = ordered[i]
            harder = ordered[i + 1]
            # Easier rung (lower >= threshold) should always cost >= harder rung!
            if easier["yes_ask"] + 1e-6 < harder["yes_ask"] and easier["yes_ask"] <= 0.85:
                inversions.append(
                    {
                        "player": easier["player_raw"],
                        "prop_type": ptype,
                        "easier_line": easier["line"],
                        "easier_ask": easier["yes_ask"],
                        "easier_slug": easier["market_slug"],
                        "harder_line": harder["line"],
                        "harder_ask": harder["yes_ask"],
                        "harder_slug": harder["market_slug"],
                        "saving_cents": round((harder["yes_ask"] - easier["yes_ask"]) * 100.0, 2),
                    }
                )
    return inversions


DEFAULT_PROP_REGIMES_PATH = Path("configs/overrides/nfl_prop_regimes.json")


def load_nfl_prop_regimes(path: Path = DEFAULT_PROP_REGIMES_PATH) -> dict[str, dict[str, Any]]:
    """Load optional team-level OC/QB regime-change overrides (e.g. mid-season playcaller swap)."""
    p = Path(path)
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k).upper(): dict(v) for k, v in raw.items() if isinstance(v, dict)}
    except Exception:
        pass
    return {}


def compute_live_prop_injury_modifiers(
    raw_inj_by_team: dict[str, list[dict[str, Any]]] | None,
    df_players: pd.DataFrame,
    *,
    player_team: str,
    opp_team: str,
    player_pos: str,
    player_norm: str,
    prop_type: str,
    max_boost: float = 1.14,
    min_mult: float = 0.92,
) -> tuple[float, list[str]]:
    """Compute position-specific defensive injury & teammate-absence multipliers from ESPN NFL injury reports.

    Examples:
      - Opponent CB OUT (e.g. Deommodore Lenoir) -> boosts opposing WR receiving & QB passing props.
      - Opponent LB/S OUT (e.g. Daiyan Henley) -> boosts opposing TE receiving/TD & mild RB boost.
      - High-usage teammate WR/RB OUT (e.g. Kimani Vidal / Evans / Deebo) -> redistributes volume to active teammates.
    """
    if not raw_inj_by_team:
        return 1.0, []

    p_team = str(player_team or "").upper()
    o_team = str(opp_team or "").upper()
    p_pos = str(player_pos or "").upper()
    ptype = str(prop_type or "").upper()
    if ptype == "INT":
        return 1.0, []

    mult = 1.0
    notes: list[str] = []

    # 1. Opponent defensive absences (fresh Out/Doubtful, or IR only if newly placed this week to avoid double-counting stale IR)
    opp_injs = raw_inj_by_team.get(o_team) or []
    opp_cbs_out: list[str] = []
    opp_lbs_s_out: list[str] = []
    opp_dl_out: list[str] = []
    for item in opp_injs:
        mp = float(item.get("miss_prob", 0.0))
        if mp < 0.70:
            continue
        st_low = str(item.get("status") or "").strip().lower()
        cmt_low = str(item.get("comment") or "").strip().lower()
        if "injured reserve" in st_low or st_low == "ir":
            if not any(tok in cmt_low for tok in ("placed", "this week", "monday", "tuesday", "wednesday", "thursday")):
                continue
        dpos = str(item.get("pos") or "").upper()
        dname = str(item.get("name") or "").strip()
        if dpos in {"CB", "DB"}:
            opp_cbs_out.append(dname)
        elif dpos in {"LB", "ILB", "OLB", "MLB", "S", "SS", "FS"}:
            opp_lbs_s_out.append(dname)
        elif dpos in {"DE", "DT", "DL", "NT", "EDGE"}:
            opp_dl_out.append(dname)

    if opp_cbs_out:
        n_cb = min(2, len(opp_cbs_out))
        if p_pos == "WR" and ptype in {"REC", "REC_YDS", "ANYTIME_TD", "SCRIM_YDS", "PPR_FPTS"}:
            boost = min(0.08, 0.045 * n_cb)
            mult *= 1.0 + boost
            notes.append(f"Opp CB OUT ({', '.join(opp_cbs_out[:2])} +{boost*100:.1f}%)")
        elif p_pos == "QB" and ptype in {"PASS_YDS", "PASS_COMP", "PASS_TD", "PPR_FPTS"}:
            boost = min(0.06, 0.03 * n_cb)
            mult *= 1.0 + boost
            notes.append(f"Opp CB OUT ({', '.join(opp_cbs_out[:2])} +{boost*100:.1f}%)")

    if opp_lbs_s_out:
        n_lb = min(2, len(opp_lbs_s_out))
        if p_pos == "TE" and ptype in {"REC", "REC_YDS", "ANYTIME_TD", "SCRIM_YDS", "PPR_FPTS"}:
            boost = min(0.09, 0.05 * n_lb)
            mult *= 1.0 + boost
            notes.append(f"Opp LB/S OUT ({', '.join(opp_lbs_s_out[:2])} +{boost*100:.1f}%)")
        elif p_pos == "RB" and ptype in {"RUSH_YDS", "RUSH_ATT", "REC", "REC_YDS", "SCRIM_YDS", "PPR_FPTS"}:
            boost = min(0.05, 0.025 * n_lb)
            mult *= 1.0 + boost
            notes.append(f"Opp LB/S OUT ({', '.join(opp_lbs_s_out[:2])} +{boost*100:.1f}%)")

    if opp_dl_out:
        n_dl = min(2, len(opp_dl_out))
        if p_pos == "RB" and ptype in {"RUSH_YDS", "RUSH_ATT", "SCRIM_YDS"}:
            boost = min(0.05, 0.025 * n_dl)
            mult *= 1.0 + boost
            notes.append(f"Opp DL OUT ({', '.join(opp_dl_out[:2])} +{boost*100:.1f}%)")

    # 2. High-usage teammate offensive absences (usage-weighted volume funnel, miss_prob >= 0.70)
    team_injs = raw_inj_by_team.get(p_team) or []
    if team_injs and not df_players.empty:
        cur_season = int(df_players["season"].max())
        t_df = df_players[(df_players["season"] == cur_season) & (df_players["team"] == p_team)]
        for item in team_injs:
            mp = float(item.get("miss_prob", 0.0))
            if mp < 0.70:
                continue
            tname = normalize_player_name(item.get("name", ""))
            if not tname or tname == player_norm:
                continue
            tpos = str(item.get("pos") or "").upper()
            if tpos not in {"WR", "TE", "RB"}:
                continue
            sub_t = t_df[t_df["player_norm"] == tname].sort_values("week").tail(6)
            if sub_t.empty:
                continue
            avg_tgts = float(sub_t["targets"].mean()) if "targets" in sub_t.columns else 0.0
            avg_carries = float(sub_t["carries"].mean()) if "carries" in sub_t.columns else 0.0

            if tpos in {"WR", "TE"} and avg_tgts >= 5.0:
                if p_pos in {"WR", "TE"} and ptype in {"REC", "REC_YDS", "ANYTIME_TD", "SCRIM_YDS", "PPR_FPTS"}:
                    boost = min(0.08, 0.011 * avg_tgts)
                    mult *= 1.0 + boost
                    notes.append(f"Tm {tpos} OUT ({item.get('name')} +{boost*100:.1f}%)")
            elif tpos == "RB" and avg_carries >= 7.0:
                if p_pos == "RB" and ptype in {"RUSH_YDS", "RUSH_ATT", "SCRIM_YDS", "ANYTIME_TD", "PPR_FPTS"}:
                    boost = min(0.10, 0.008 * avg_carries)
                    mult *= 1.0 + boost
                    notes.append(f"Tm RB OUT ({item.get('name')} +{boost*100:.1f}%)")
                elif p_pos == "QB" and ptype in {"RUSH_YDS", "RUSH_ATT", "PASS_ATT", "PASS_YDS"}:
                    boost = 0.03
                    mult *= 1.0 + boost
                    notes.append(f"Tm RB OUT ({item.get('name')} +3.0%)")

    mult = round(float(np.clip(mult, min_mult, max_boost)), 4)
    return mult, notes[:3]


def project_player_prop_prob(
    player_df: pd.DataFrame,
    stat_col: str,
    dist_family: str,
    line: float,
    opp_multiplier: float = 1.0,
    proj_cfg: dict[str, Any] | None = None,
    game_env_multiplier: float = 1.0,
    injury_context_multiplier: float = 1.0,
    regime_override_decay: float | None = None,
) -> dict[str, Any] | None:
    """Fit recency-weighted parametric distribution for a player's stat and return P(stat >= line).

    Includes automatic regime-shift recency acceleration (for mid-season OC/role shifts) and
    parametric median + right-skew trap diagnostics (`proj_median`, `skew_ratio`, `right_skew_trap`).
    """
    cfg = proj_cfg or {}
    min_games = int(cfg.get("min_games_required", 3))
    decay = float(cfg.get("recent_decay", 0.68))
    emp_w = float(cfg.get("empirical_anchor_weight", 0.15))
    tail_damp = float(cfg.get("tail_shrinkage_toward_half", 0.0))
    min_avg_usage = float(cfg.get("min_recent_usage", 0.0))
    regime_shift_enabled = bool(cfg.get("regime_shift_enabled", False))
    regime_shift_z = float(cfg.get("regime_shift_z_threshold", 1.15))
    regime_shift_decay = float(cfg.get("regime_shift_decay", 0.58))

    if player_df.empty:
        return None

    work = player_df.sort_values(["season", "week"]).copy()
    # For QB passing props, filter to games where QB threw >= 10 passes (ignore kneel-downs/1-snap relief)
    if stat_col in {"passing_yards", "passing_tds", "interceptions", "attempts", "completions"} and "attempts" in work.columns:
        starter_rows = work[work["attempts"] >= 10]
        if len(starter_rows) >= 2:
            work = starter_rows
        if stat_col == "completions" and float(work["completions"].sum()) <= 0.0 and float(work["attempts"].sum()) > 0.0:
            return None
        min_games = min(min_games, 2)
    elif min_avg_usage > 0.0 and {"targets", "carries"}.issubset(work.columns):
        # Skip ultra-low-usage backup players whose noisy 0/1-touch games cause extreme overconfidence
        recent_u = (work["targets"].tail(4) + work["carries"].tail(4)).mean()
        if float(recent_u) < min_avg_usage:
            return None

    if len(work) < min_games:
        return None

    vals = work[stat_col].to_numpy(dtype=np.float64)
    n = len(vals)

    # Regime-change recency acceleration: explicit team OC/QB override OR statistical usage/stat shift
    regime_shifted = False
    eff_decay = decay
    if regime_override_decay is not None:
        eff_decay = min(eff_decay, float(regime_override_decay))
        regime_shifted = True
    elif regime_shift_enabled and n >= 6:
        early = vals[:-3]
        recent3 = vals[-3:]
        early_std = float(np.std(early))
        if early_std > 1e-3:
            z_shift = abs(float(np.mean(recent3)) - float(np.mean(early))) / early_std
            if z_shift >= regime_shift_z:
                eff_decay = min(eff_decay, regime_shift_decay)
                regime_shifted = True

    # Exponential recency weights (most recent game has weight 1.0)
    ages = np.arange(n - 1, -1, -1, dtype=np.float64)
    w = np.power(eff_decay, ages)
    w /= w.sum()

    w_mean = float(np.sum(w * vals))
    w_var = float(np.sum(w * (vals - w_mean) ** 2))
    # Effective sample bias correction
    w_std = math.sqrt(max(0.0, w_var))
    eff_mult = float(np.clip(opp_multiplier * game_env_multiplier * injury_context_multiplier, 0.50, 1.32))
    adj_mean = max(0.01, w_mean * eff_mult)
    adj_std = w_std * eff_mult

    emp_hit = float(np.sum(w * (vals >= line)))
    recent_last4 = [round(float(v), 1) for v in vals[-4:]]

    if dist_family == "passing_yardage":
        cv_lo = float(cfg.get("passing_yards_cv_floor", 0.24))
        cv_hi = float(cfg.get("passing_yards_cv_cap", 0.45))
        cv = float(np.clip(adj_std / max(1.0, adj_mean), cv_lo, cv_hi))
        shape = 1.0 / (cv ** 2)
        scale = adj_mean / shape
        p_param = float(scipy_gamma.sf(max(0.0, line - 0.5), a=shape, scale=scale))
        proj_median = float(scipy_gamma.ppf(0.5, a=shape, scale=scale))
    elif dist_family == "yardage":
        # Zero-inflated Gamma captures NFL WR/TE/RB right-skew + occasional 0-yard games
        pos_mask = vals > 0.5
        p_zero = float(np.sum(w[~pos_mask])) if np.any(~pos_mask) else 0.0
        p_zero = min(0.65, p_zero)
        if np.any(pos_mask):
            w_pos = w[pos_mask] / np.sum(w[pos_mask])
            pos_mean = max(1.0, float(np.sum(w_pos * vals[pos_mask])) * eff_mult)
            pos_var = float(np.sum(w_pos * (vals[pos_mask] - float(np.sum(w_pos * vals[pos_mask]))) ** 2))
            pos_std = math.sqrt(max(0.0, pos_var)) * eff_mult
        else:
            pos_mean, pos_std = max(1.0, adj_mean), max(1.0, adj_std)
        cv_lo = float(cfg.get("yardage_cv_floor", 0.42))
        cv_hi = float(cfg.get("yardage_cv_cap", 0.95))
        cv = float(np.clip(pos_std / max(1.0, pos_mean), cv_lo, cv_hi))
        shape = 1.0 / (cv ** 2)
        scale = pos_mean / shape
        p_param = (1.0 - p_zero) * float(scipy_gamma.sf(max(0.0, line - 0.5), a=shape, scale=scale))
        if p_zero >= 0.5:
            proj_median = 0.0
        else:
            cond_q = (0.5 - p_zero) / max(1e-6, 1.0 - p_zero)
            proj_median = float(scipy_gamma.ppf(cond_q, a=shape, scale=scale))
    else:
        # Discrete counts: Negative Binomial when overdispersed, else Poisson
        k_thresh = max(1, int(math.ceil(line)))
        if adj_std ** 2 > adj_mean * 1.08 and adj_mean > 0.05:
            var_eff = adj_std ** 2
            r_nb = (adj_mean ** 2) / max(1e-4, var_eff - adj_mean)
            r_nb = float(np.clip(r_nb, 0.5, 40.0))
            p_nb = r_nb / (r_nb + adj_mean)
            p_param = float(scipy_nbinom.sf(k_thresh - 1, r_nb, p_nb))
            proj_median = float(scipy_nbinom.ppf(0.5, r_nb, p_nb))
        else:
            p_param = float(scipy_poisson.sf(k_thresh - 1, adj_mean))
            proj_median = float(scipy_poisson.ppf(0.5, adj_mean))

    # Mildly anchor small-sample parametric tails with recency-weighted empirical hit rate
    raw_prob = float(np.clip((1.0 - emp_w) * p_param + emp_w * emp_hit, 0.015, 0.985))
    # Optional logit temperature damping (curbs small-sample tail overconfidence in v2+)
    if tail_damp > 0.0:
        logit_p = math.log(raw_prob / (1.0 - raw_prob))
        damped_logit = logit_p * (1.0 - min(0.5, tail_damp))
        raw_prob = float(np.clip(1.0 / (1.0 + math.exp(-damped_logit)), 0.02, 0.98))

    # Right-skew trap diagnostic (e.g. backup RB mean 34.5 > 29.5 line while median is 24.0 < 29.5)
    skew_ratio = round(adj_mean / max(1.0, proj_median), 3) if proj_median > 0 else round(adj_mean, 3)
    right_skew_trap = bool(
        dist_family == "yardage"
        and adj_mean >= line
        and proj_median < line - 1.0
        and skew_ratio >= 1.14
    )

    return {
        "prob_yes": round(raw_prob, 5),
        "proj_mean": round(adj_mean, 2),
        "proj_median": round(proj_median, 2),
        "skew_ratio": skew_ratio,
        "right_skew_trap": right_skew_trap,
        "regime_shifted": regime_shifted,
        "w_mean_raw": round(w_mean, 2),
        "opp_mult": round(opp_multiplier, 3),
        "game_env_mult": round(game_env_multiplier, 3),
        "inj_ctx_mult": round(injury_context_multiplier, 3),
        "n_games": int(n),
        "emp_hit_rate": round(emp_hit, 4),
        "recent_last4": recent_last4,
    }


def _quote_float(q: Any) -> float | None:
    if q is None:
        return None
    if isinstance(q, dict):
        q = q.get("value")
    try:
        return float(q)
    except Exception:
        return None


def _extract_event_game_total(event: dict[str, Any]) -> float | None:
    """Estimate implied game total from the closest-to-50c Polymarket US TOTAL market on this event."""
    best_line: float | None = None
    best_dist = 999.0
    for m in event.get("markets") or []:
        smt = str(m.get("sportsMarketType") or "").lower()
        if "total" not in smt or "player" in smt:
            continue
        ln = m.get("line")
        bid_v = _quote_float(m.get("bestBidQuote"))
        ask_v = _quote_float(m.get("bestAskQuote"))
        if ln is None or bid_v is None or ask_v is None:
            continue
        try:
            mid = 0.5 * (bid_v + ask_v)
            dist = abs(mid - 0.5)
            if dist < best_dist:
                best_dist = dist
                best_line = float(ln)
        except Exception:
            continue
    return best_line


def _extract_event_home_win_prob(event: dict[str, Any]) -> float | None:
    """Extract implied home win probability from the event's Moneyline market for mild game-script scaling."""
    for m in event.get("markets") or []:
        smt = str(m.get("sportsMarketType") or "").lower()
        if "moneyline" not in smt or "player" in smt:
            continue
        bid_v = _quote_float(m.get("bestBidQuote"))
        ask_v = _quote_float(m.get("bestAskQuote"))
        if bid_v is not None and ask_v is not None and 0.05 <= bid_v < ask_v <= 0.95:
            # Polymarket US NFL moneyline YES is away team (first team in slug); home = 1 - mid
            return round(1.0 - 0.5 * (bid_v + ask_v), 4)
    return None


def run_nfl_props_snapshot(
    event_slugs: Sequence[str] | None = None,
    config_path: str | Path = DEFAULT_PROPS_CONFIG,
    ledger_path: Path = DEFAULT_PROPS_LEDGER,
    dates_filter: Sequence[str] | None = None,
    top_n: int = 20,
    max_events: int = 8,
    skip_book_check: bool = False,
) -> list[dict[str, Any]]:
    """Scan live Polymarket US NFL player-prop markets, log qualifying paper trades & surface inversions."""
    cfg = load_model_config(config_path)
    proj_cfg = cfg.get("projection", {})
    pt = cfg.get("paper_trading", {})
    model_ver = str(cfg["model_version"])
    theta = float(pt.get("taker_fee_theta", DEFAULT_TAKER_FEE_THETA))
    blend_w = float(pt.get("market_blend_weight", 0.28))
    sharp_blend_w = float(pt.get("sharp_model_blend_weight", 0.30))
    sharp_gap_pct = float(pt.get("sharp_injury_gap_pct", 12.0))
    min_ev = float(pt.get("min_fee_adj_ev_pct", 2.5))
    min_maker_ev = float(pt.get("min_maker_ev_pct", 5.0))
    min_edge_c = float(pt.get("min_edge_cents", 2.0))
    max_spread_c = float(pt.get("max_spread_cents", 4.0))
    max_maker_spread_c = float(pt.get("max_maker_spread_cents", max_spread_c))
    min_px = float(pt.get("min_price", 0.18))
    max_px = float(pt.get("max_price", 0.82))
    min_depth_usd = float(pt.get("min_book_depth_usd", 200.0))
    max_gap_pct = float(pt.get("max_raw_disagreement_pct", 18.0))
    stake_check_inj = bool(pt.get("stake_check_injury", False))
    quarantined_prop_types = {str(x).strip().upper() for x in (pt.get("quarantined_prop_types") or []) if str(x).strip()}
    bankroll = float(pt.get("default_bankroll_usd", 1000.0))
    k_mult = float(pt.get("kelly_fraction", 0.20))
    max_bet = float(pt.get("max_bet_pct", 0.02))
    max_exp = float(pt.get("max_slate_exposure", 0.12))
    max_per_player = int(pt.get("max_props_per_player", 2))
    pause_s = float(pt.get("bbo_pause_seconds", 0.25))
    env_scale_strength = float(proj_cfg.get("game_total_scale_strength", 0.0))
    spread_script_strength = float(proj_cfg.get("spread_script_strength", 0.0))
    use_pos_def = bool(proj_cfg.get("use_position_defense", False))

    df_players = fetch_and_cache_nfl_player_weeks()
    if use_pos_def:
        pos_opp_mults, opp_mults = compute_position_defense_multipliers(
            df_players,
            shrinkage=float(proj_cfg.get("opp_defense_shrinkage", 0.45)),
            clip_min=float(proj_cfg.get("opp_defense_clip_min", 0.80)),
            clip_max=float(proj_cfg.get("opp_defense_clip_max", 1.25)),
        )
    else:
        pos_opp_mults = {}
        opp_mults = compute_opponent_defense_multipliers(
            df_players,
            shrinkage=float(proj_cfg.get("opp_defense_shrinkage", 0.45)),
            clip_min=float(proj_cfg.get("opp_defense_clip_min", 0.80)),
            clip_max=float(proj_cfg.get("opp_defense_clip_max", 1.25)),
        )
    known_nfl = set(df_players["team"].dropna().astype(str).unique())
    sharp_props, sharp_src = load_live_sharp_nfl_props()

    # Wire live ESPN NFL injury reports for both player exclusions AND defense/teammate funnel modifiers
    raw_inj: dict[str, list[dict[str, Any]]] = {}
    inj_by_player: dict[str, dict[str, Any]] = {}
    try:
        from betting_analyst.pregame_intel import _fetch_espn_injuries_cached

        raw_inj = _fetch_espn_injuries_cached("NFL") or {}
        for _tc, plist in raw_inj.items():
            for item in plist:
                pnorm = normalize_player_name(item.get("name", ""))
                if pnorm:
                    inj_by_player[pnorm] = item
    except Exception:
        raw_inj = {}
        inj_by_player = {}

    prop_regimes = load_nfl_prop_regimes()
    use_inj_ctx = bool(proj_cfg.get("use_live_injury_modifiers", True))

    client = PolymarketUS()  # Keyless public client ONLY
    events: list[dict[str, Any]] = []
    now_check_dt = datetime.now(timezone.utc)
    if event_slugs:
        for sl in event_slugs:
            ev = client.events.retrieve_by_slug(sl).get("event", {})
            if not (ev and ev.get("markets")):
                continue
            raw_st = ev.get("startTime") or ev.get("startDate")
            try:
                st_dt = datetime.fromisoformat(str(raw_st).replace("Z", "+00:00")) if raw_st else None
                if st_dt is not None and st_dt.tzinfo is None:
                    st_dt = st_dt.replace(tzinfo=timezone.utc)
            except Exception:
                st_dt = None
            if st_dt is None or now_check_dt >= st_dt:
                continue
            events.append(ev)
    else:
        events = fetch_live_pm_us_events("NFL", dates_filter=dates_filter, max_events=max_events)

    # Load downstream NFL game-model projections (from latest full-slate snapshot when available)
    # so player-prop pace/total & script adjustments flow from our own NFL game simulator rather
    # than relying solely on Polymarket's own Total/ML midpoint.
    model_nfl_env: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    try:
        snap_dir = Path("data/snapshots")
        if snap_dir.exists():
            snaps = sorted(snap_dir.glob("slate_snapshots_*.jsonl"))
            for sf in snaps[-2:]:
                for ln in sf.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    if str(rec.get("sport") or "").upper() != "NFL":
                        continue
                    a_t = str(rec.get("away_team") or "").upper()
                    h_t = str(rec.get("home_team") or "").upper()
                    if a_t and h_t:
                        p_tot = float(rec["proj_total"]) if rec.get("proj_total") is not None else None
                        p_wp = float(rec["model_home_prob"]) if rec.get("model_home_prob") is not None else None
                        model_nfl_env[(a_t, h_t)] = (p_tot, p_wp)
    except Exception:
        model_nfl_env = {}

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"\n[Polymarket US NFL Props] Model={model_ver} | Loaded {len(events)} NFL events | SharpProps={sharp_src} | ESPNInj={len(inj_by_player)} | Regimes={len(prop_regimes)} | ModelEnvs={len(model_nfl_env)} @ {now_utc}")

    candidates: list[dict[str, Any]] = []
    all_inversions: list[dict[str, Any]] = []
    skipped_injured = 0

    for ev in events:
        teams = _extract_event_teams(ev)
        if not teams:
            continue
        away_c = resolve_pm_us_team("NFL", teams[0], known_nfl)
        home_c = resolve_pm_us_team("NFL", teams[1], known_nfl)
        if not away_c or not home_c:
            continue

        mkt_total = _extract_event_game_total(ev)
        mkt_home_wp = _extract_event_home_win_prob(ev)
        mod_tot, mod_wp = model_nfl_env.get((away_c, home_c), (None, None))
        if mod_tot is not None and mkt_total is not None:
            ev_total = 0.65 * mod_tot + 0.35 * mkt_total
            env_src = "model_sim"
        elif mod_tot is not None:
            ev_total = mod_tot
            env_src = "model_sim"
        else:
            ev_total = mkt_total
            env_src = "market_mid"

        if mod_wp is not None and mkt_home_wp is not None:
            ev_home_wp = 0.65 * mod_wp + 0.35 * mkt_home_wp
        elif mod_wp is not None:
            ev_home_wp = mod_wp
        else:
            ev_home_wp = mkt_home_wp

        game_env_m = 1.0
        if ev_total is not None and env_scale_strength > 0.0:
            # Scale offensive volume mildly by game total relative to ~44.5 NFL baseline
            game_env_m = float(np.clip(1.0 + env_scale_strength * ((ev_total - 44.5) / 44.5), 0.88, 1.12))

        props = parse_pm_us_nfl_player_props(ev, away_c, home_c)
        if not props:
            continue
        invs = detect_inverted_prop_rungs(props)
        all_inversions.extend(invs)

        # Keep best single rung per (player, prop_type)
        best_per_player_prop: dict[tuple[str, str], dict[str, Any]] = {}

        for p in props:
            spread_c = (p["yes_ask"] - p["yes_bid"]) * 100.0
            if spread_c > max_maker_spread_c:
                continue

            inj_rec = inj_by_player.get(p["player_norm"])
            if inj_rec and float(inj_rec.get("miss_prob", 0.0)) >= 0.70:
                skipped_injured += 1
                continue

            # Restrict to player rows on one of the two teams playing (handles mid-season trades!)
            p_sub = df_players[(df_players["player_norm"] == p["player_norm"]) & (df_players["team"].isin([away_c, home_c]))]
            if p_sub.empty:
                continue
            last_row = p_sub.sort_values(["season", "week"]).iloc[-1]
            player_team = str(last_row["team"])
            player_pos = str(last_row.get("position") or "").upper()
            # Focus on current team stint if >= 3 games (e.g. Kirk Cousins' 4-game MIN stint!)
            stint_sub = p_sub[p_sub["team"] == player_team]
            if len(stint_sub) >= 3 or (p["stat_col"] in {"passing_yards", "passing_tds", "interceptions", "attempts", "completions"} and len(stint_sub) >= 2):
                p_sub = stint_sub

            opp_team = home_c if player_team == away_c else away_c
            if use_pos_def and player_pos in {"QB", "RB", "WR", "TE"}:
                opp_m = pos_opp_mults.get((opp_team, player_pos, p["stat_col"]), opp_mults.get((opp_team, p["stat_col"]), 1.0))
            else:
                opp_m = opp_mults.get((opp_team, p["stat_col"]), 1.0)
            # Combine game-total environment with position-aware team-script adjustment:
            # RBs rush MORE when leading (+wp_delta), whereas QBs scramble & pass MORE when trailing (-wp_delta).
            prop_env = 1.0 if p["prop_type"] == "INT" else game_env_m
            if ev_home_wp is not None and spread_script_strength > 0.0 and p["prop_type"] != "INT":
                team_wp = ev_home_wp if player_team == home_c else (1.0 - ev_home_wp)
                wp_delta = team_wp - 0.50  # +favorite, -underdog
                if p["prop_type"] in {"RUSH_YDS", "RUSH_ATT"}:
                    if player_pos == "QB":
                        prop_env *= float(np.clip(1.0 - 0.65 * spread_script_strength * wp_delta, 0.93, 1.09))
                    else:
                        prop_env *= float(np.clip(1.0 + spread_script_strength * wp_delta, 0.92, 1.08))
                elif p["prop_type"] in {"PASS_YDS", "PASS_ATT", "PASS_COMP", "REC", "REC_YDS"}:
                    prop_env *= float(np.clip(1.0 - 0.5 * spread_script_strength * wp_delta, 0.94, 1.06))
                elif p["prop_type"] in {"ANYTIME_TD", "PASS_TD", "PPR_FPTS"}:
                    prop_env *= float(np.clip(1.0 + 0.6 * spread_script_strength * wp_delta, 0.94, 1.06))

            # Position-specific ESPN defensive injury & teammate-out modifiers
            inj_ctx_m, ctx_notes = (
                compute_live_prop_injury_modifiers(
                    raw_inj,
                    df_players,
                    player_team=player_team,
                    opp_team=opp_team,
                    player_pos=player_pos,
                    player_norm=p["player_norm"],
                    prop_type=p["prop_type"],
                )
                if use_inj_ctx
                else (1.0, [])
            )
            # Optional team-level OC/QB regime-change override (e.g. mid-season playcaller swap)
            reg_info = prop_regimes.get(player_team) or {}
            reg_decay = float(reg_info["recent_decay"]) if reg_info.get("recent_decay") is not None else None
            if reg_info.get("note"):
                ctx_notes.append(f"Regime: {reg_info['note']}")

            proj = project_player_prop_prob(
                p_sub,
                stat_col=p["stat_col"],
                dist_family=p["dist_family"],
                line=p["line"],
                opp_multiplier=opp_m,
                proj_cfg=proj_cfg,
                game_env_multiplier=prop_env,
                injury_context_multiplier=inj_ctx_m,
                regime_override_decay=reg_decay,
            )
            if proj is None:
                continue

            mid_yes = 0.5 * (p["yes_bid"] + p["yes_ask"])
            raw_yes = proj["prob_yes"]

            for side, s_bid, price_paid, mid_side, raw_p in (
                ("YES", p["yes_bid"], p["yes_ask"], mid_yes, raw_yes),
                (
                    "NO",
                    round(1.0 - p["yes_ask"], 4),
                    round(1.0 - p["yes_bid"], 4),
                    round(1.0 - mid_yes, 4),
                    round(1.0 - raw_yes, 5),
                ),
            ):
                if not (min_px <= price_paid <= max_px):
                    continue
                sharp_info = lookup_sharp_player_prop_prob(sharp_props, p["player_norm"], p["prop_type"], p["line"], side) if sharp_props else None
                sharp_p = float(sharp_info["sharp_prob"]) if sharp_info else None
                sharp_books = list(sharp_info.get("books", [])) if sharp_info else []
                sharp_tier1 = bool(sharp_info.get("has_tier1", False)) if sharp_info else False

                if sharp_p is not None:
                    anchor = sharp_p if sharp_tier1 else (0.70 * sharp_p + 0.30 * mid_side)
                    blended_p = blend_with_market(raw_p, anchor, model_weight=sharp_blend_w)
                else:
                    blended_p = blend_with_market(raw_p, mid_side, model_weight=blend_w)

                ev_pct, fee_c = polymarket_us_fee_adj_ev_pct(blended_p, price_paid, theta=theta)
                edge_c = (blended_p - (price_paid + fee_c)) * 100.0
                maker_bid = _compute_maker_bid(s_bid, price_paid, tick=p["tick"])
                maker_ev_pct, _ = polymarket_us_fee_adj_ev_pct(blended_p, maker_bid, theta=0.0)
                maker_edge_c = (blended_p - maker_bid) * 100.0
                wide_maker_only = spread_c > max_spread_c
                if wide_maker_only:
                    if maker_ev_pct < min_maker_ev or maker_edge_c < min_edge_c:
                        continue
                else:
                    if ev_pct < min_ev or edge_c < min_edge_c:
                        continue
                raw_gap = abs(raw_p - mid_side) * 100.0
                raw_sharp_gap = abs(raw_p - sharp_p) * 100.0 if sharp_p is not None else 0.0
                prop_type_u = str(p["prop_type"] or "").strip().upper()
                is_prop_quarantined = prop_type_u in quarantined_prop_types
                is_gap_quarantined = raw_gap > max_gap_pct or (sharp_p is not None and raw_sharp_gap > sharp_gap_pct)
                quarantine_reason = (
                    f"NFL Prop {prop_type_u} quarantined (monitor-only; $0 stake)"
                    if is_prop_quarantined
                    else (f"Raw prop prob vs market/sharp gap ({raw_gap:.1f}%)" if is_gap_quarantined else None)
                )
                tier = (
                    "CHECK INJURY"
                    if (is_prop_quarantined or is_gap_quarantined)
                    else ("A+ (Strong)" if ev_pct >= 6.0 else ("A (Solid)" if ev_pct >= 3.5 else "B (Lean)"))
                )

                sel_lbl = f"{p['player_raw']} {p['prop_type']} {'>=' if side == 'YES' else '<'}{p['line']:g} ({side})"
                inj_mp = float(inj_rec.get("miss_prob", 0.0)) if inj_rec else 0.0
                note_parts: list[str] = []
                if inj_rec and inj_mp >= 0.15:
                    note_parts.append(f"{inj_rec.get('status', 'Q')}: {inj_rec.get('comment', '')}".strip(": "))
                if ctx_notes:
                    note_parts.extend(ctx_notes)
                if proj.get("right_skew_trap") and side == "YES":
                    note_parts.append(f"Right-skew (Mean {proj['proj_mean']:.1f} > Med {proj['proj_median']:.1f})")
                inj_note = " | ".join(x for x in note_parts if x)

                # Sample-size, injury & regime-shift uncertainty
                n_g = max(1, int(proj["n_games"]))
                prop_unc = round(
                    float(
                        np.clip(
                            0.08 / math.sqrt(n_g)
                            + (0.04 if inj_mp >= 0.15 else 0.0)
                            + (0.03 if proj.get("regime_shifted") else 0.0),
                            0.015,
                            0.14,
                        )
                    ),
                    4,
                )
                cand = {
                    "trade_id": f"{model_ver}__{p['market_slug']}__{side}",
                    "model_version": model_ver,
                    "sport": "NFL_PROPS",
                    "snapshot_utc": now_utc,
                    "event_slug": p["event_slug"],
                    "event_date": p["event_date"],
                    "start_time": p["start_time"],
                    "market_slug": p["market_slug"],
                    "market_type": p["prop_type"],
                    "stat_col": p["stat_col"],
                    "player_name": p["player_raw"],
                    "player_norm": p["player_norm"],
                    "player_pos": player_pos,
                    "player_team": player_team,
                    "opp_team": opp_team,
                    "away_team": away_c,
                    "home_team": home_c,
                    "line": p["line"],
                    "side": side,
                    "selection": sel_lbl,
                    "yes_bid": p["yes_bid"],
                    "yes_ask": p["yes_ask"],
                    "spread_cents": round(spread_c, 2),
                    "price_paid": price_paid,
                    "fee_per_contract": fee_c,
                    "effective_cost": round(price_paid + fee_c, 4),
                    "maker_bid_price": maker_bid,
                    "maker_ev_pct": round(maker_ev_pct, 2),
                    "maker_only_spread": wide_maker_only,
                    "market_mid_prob": round(mid_side, 4),
                    "raw_model_prob": round(raw_p, 4),
                    "model_uncertainty": prop_unc,
                    "sharp_prob": round(sharp_p, 4) if sharp_p is not None else None,
                    "sharp_books": sharp_books,
                    "sharp_has_tier1": sharp_tier1,
                    "blended_prob": round(blended_p, 4),
                    "pregame_notes": inj_note,
                    "quarantine_reason": quarantine_reason,
                    "edge_cents": round(edge_c, 2),
                    "fee_adj_ev_pct": round(ev_pct, 2),
                    "proj_mean": proj["proj_mean"],
                    "proj_median": proj["proj_median"],
                    "skew_ratio": proj["skew_ratio"],
                    "right_skew_trap": proj["right_skew_trap"],
                    "regime_shifted": proj["regime_shifted"],
                    "opp_mult": proj["opp_mult"],
                    "game_env_mult": proj["game_env_mult"],
                    "inj_ctx_mult": proj["inj_ctx_mult"],
                    "n_games": proj["n_games"],
                    "recent_last4": proj["recent_last4"],
                    "confidence_tier": tier,
                    "tick": p["tick"],
                    "status": "PENDING",
                }
                k_key = (p["player_norm"], p["prop_type"])
                prev = best_per_player_prop.get(k_key)
                if prev is None or max(cand["fee_adj_ev_pct"], cand["maker_ev_pct"] * 0.6) > max(prev["fee_adj_ev_pct"], prev["maker_ev_pct"] * 0.6):
                    best_per_player_prop[k_key] = cand

        # Limit max props per individual player to avoid over-concentrated correlation
        by_player: dict[str, list[dict[str, Any]]] = {}
        for c in best_per_player_prop.values():
            by_player.setdefault(c["player_norm"], []).append(c)
        for p_list in by_player.values():
            p_list.sort(key=lambda x: -x["fee_adj_ev_pct"])
            candidates.extend(p_list[:max_per_player])

    if skipped_injured:
        print(f"[Props Injury Filter] Excluded {skipped_injured} props on ESPN OUT/IR/Doubtful players")
    if all_inversions:
        print(f"[Inverted Rungs Detected] {len(all_inversions)} ladder pricing anomalies found:")
        for inv in all_inversions[:5]:
            print(
                f"  [!] {inv['player']} {inv['prop_type']}: >={inv['easier_line']:g} @ {inv['easier_ask']*100:.1f}c "
                f"is {inv['saving_cents']:.1f}c CHEAPER than >={inv['harder_line']:g} @ {inv['harder_ask']*100:.1f}c"
            )

    if not candidates:
        print("No Polymarket US NFL player props cleared configured fee-adjusted EV thresholds.")
        return []

    candidates.sort(key=lambda c: (0 if c["confidence_tier"] != "CHECK INJURY" else 1, -c["fee_adj_ev_pct"]))

    verified: list[dict[str, Any]] = []
    skipped_thin = 0
    for c in candidates[: max(top_n + 8, 24)]:
        if not skip_book_check:
            try:
                bb, ba, yd, nd = _fetch_pm_us_bbo_and_depth(client, c["market_slug"], pause_s=pause_s)
                side_depth = yd if c["side"] == "YES" else nd
                c["top3_book_depth_usd"] = side_depth
                if bb is not None and ba is not None and 0.02 <= bb < ba <= 0.98:
                    c["yes_bid"] = round(bb, 4)
                    c["yes_ask"] = round(ba, 4)
                    live_sp = (ba - bb) * 100.0
                    if live_sp > max_maker_spread_c:
                        skipped_thin += 1
                        continue
                    live_px = ba if c["side"] == "YES" else round(1.0 - bb, 4)
                    live_bid = bb if c["side"] == "YES" else round(1.0 - ba, 4)
                    live_mid = 0.5 * (bb + ba) if c["side"] == "YES" else round(1.0 - 0.5 * (bb + ba), 4)
                    if c.get("sharp_prob") is not None:
                        anchor = float(c["sharp_prob"]) if c.get("sharp_has_tier1") else (0.70 * float(c["sharp_prob"]) + 0.30 * live_mid)
                        blended_p = blend_with_market(c["raw_model_prob"], anchor, model_weight=sharp_blend_w)
                    else:
                        blended_p = blend_with_market(c["raw_model_prob"], live_mid, model_weight=blend_w)
                    ev_pct, fee_c = polymarket_us_fee_adj_ev_pct(blended_p, live_px, theta=theta)
                    edge_c = (blended_p - (live_px + fee_c)) * 100.0
                    maker_bid = _compute_maker_bid(live_bid, live_px, tick=c.get("tick", 0.01))
                    maker_ev_pct, _ = polymarket_us_fee_adj_ev_pct(blended_p, maker_bid, theta=0.0)
                    maker_edge_c = (blended_p - maker_bid) * 100.0
                    live_wide = live_sp > max_spread_c
                    if live_wide:
                        if maker_ev_pct < min_maker_ev or maker_edge_c < min_edge_c:
                            continue
                    elif ev_pct < min_ev or edge_c < min_edge_c:
                        continue
                    c.update(
                        {
                            "spread_cents": round(live_sp, 2),
                            "price_paid": live_px,
                            "fee_per_contract": fee_c,
                            "effective_cost": round(live_px + fee_c, 4),
                            "maker_bid_price": maker_bid,
                            "maker_ev_pct": round(maker_ev_pct, 2),
                            "maker_only_spread": live_wide,
                            "market_mid_prob": round(live_mid, 4),
                            "blended_prob": round(blended_p, 4),
                            "edge_cents": round(edge_c, 2),
                            "fee_adj_ev_pct": round(ev_pct, 2),
                        }
                    )
                if min_depth_usd > 0 and side_depth < min_depth_usd:
                    skipped_thin += 1
                    continue
            except Exception:
                c["top3_book_depth_usd"] = None
        verified.append(c)

    if skipped_thin:
        print(f"[Props Liquidity Filter] Filtered out {skipped_thin} thin/wide-spread prop markets (<${min_depth_usd:.0f} depth or >{max_spread_c:.1f}c spread)")

    if not verified:
        print("No Polymarket US NFL player props passed live /book liquidity verification.")
        return []

    verified.sort(key=lambda c: (0 if c["confidence_tier"] != "CHECK INJURY" else 1, -c["fee_adj_ev_pct"]))

    # Portfolio Kelly sizing (CHECK INJURY gets $0 when stake_check_injury is False)
    staked_list = [c for c in verified if stake_check_inj or c["confidence_tier"] != "CHECK INJURY"]
    game_counts: dict[str, int] = {}
    for c in staked_list:
        game_counts[c["event_slug"]] = game_counts.get(c["event_slug"], 0) + 1

    raw_k = []
    for c in staked_list:
        k = polymarket_us_kelly(c["blended_prob"], c["price_paid"], theta=theta, fraction=k_mult)
        if game_counts[c["event_slug"]] > 1:
            k /= 1.0 + 0.25 * (game_counts[c["event_slug"]] - 1)
        raw_k.append(min(k, max_bet))
    tot_k = sum(raw_k)
    if tot_k > max_exp and tot_k > 0:
        raw_k = [x * (max_exp / tot_k) for x in raw_k]

    k_map = {c["trade_id"]: k for c, k in zip(staked_list, raw_k)}
    for c in verified:
        k = k_map.get(c["trade_id"], 0.0)
        stake = round(bankroll * k, 2)
        c["kelly_pct"] = round(k * 100.0, 2)
        c["paper_stake_usd"] = stake
        c["paper_contracts"] = round(stake / c["effective_cost"], 2) if (stake > 0 and c["effective_cost"] > 0) else 0.0
        c["maker_contracts"] = round(stake / c["maker_bid_price"], 2) if (stake > 0 and c["maker_bid_price"] > 0) else 0.0

    existing = _load_ledger(ledger_path)
    existing_ids = {r["trade_id"] for r in existing}
    added = 0
    for c in verified:
        if c["trade_id"] not in existing_ids:
            existing.append(c)
            existing_ids.add(c["trade_id"])
            added += 1
    existing = enforce_monotonic_prop_ladder(existing)
    _save_ledger(ledger_path, existing)
    print(f"[Props Paper Ledger] Logged {added} new NFL prop paper trades (total: {len(existing)}) -> {ledger_path}\n")
    print(format_props_card(verified, top_n=top_n))
    return verified


def enforce_monotonic_prop_ladder(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure same-(event, player, prop_type, side) PENDING rows are strictly monotonic in line.

    For YES (`>= X`): `raw_model_prob` and `blended_prob` must be non-increasing as `X` increases.
    For NO (`< X`): `raw_model_prob` and `blended_prob` must be non-decreasing as `X` increases.
    Also drops stale older-snapshot PENDING rungs for the same `(event_slug, player_norm, market_type)`
    when a newer snapshot logged the same player+prop (prevents mixed-timestamp ladder inversions).
    """
    latest_snap: dict[tuple[str, str, str], str] = {}
    for r in rows:
        if r.get("status") != "PENDING" or str(r.get("sport") or "").upper() != "NFL_PROPS":
            continue
        k = (str(r.get("event_slug") or ""), str(r.get("player_norm") or "").lower(), str(r.get("market_type") or "").upper())
        if not k[0] or not k[1] or not k[2]:
            continue
        ts = str(r.get("snapshot_utc") or "")
        if ts > latest_snap.get(k, ""):
            latest_snap[k] = ts

    out: list[dict[str, Any]] = []
    for r in rows:
        if r.get("status") == "PENDING" and str(r.get("sport") or "").upper() == "NFL_PROPS":
            k = (str(r.get("event_slug") or ""), str(r.get("player_norm") or "").lower(), str(r.get("market_type") or "").upper())
            best_ts = latest_snap.get(k, "")
            r_ts = str(r.get("snapshot_utc") or "")
            if best_ts and r_ts and r_ts < best_ts:
                try:
                    dt_best = datetime.fromisoformat(best_ts.replace("Z", "+00:00"))
                    dt_r = datetime.fromisoformat(r_ts.replace("Z", "+00:00"))
                    if (dt_best - dt_r).total_seconds() > 1800:
                        continue
                except Exception:
                    pass
        out.append(r)

    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for r in out:
        if r.get("status") != "PENDING" or str(r.get("sport") or "").upper() != "NFL_PROPS":
            continue
        if r.get("line") is None:
            continue
        gk = (
            str(r.get("event_slug") or ""),
            str(r.get("player_norm") or "").lower(),
            str(r.get("market_type") or "").upper(),
            str(r.get("side") or "YES").upper(),
        )
        groups.setdefault(gk, []).append(r)

    for (_ev, _pl, _mt, side), grp in groups.items():
        if len(grp) < 2:
            continue
        grp.sort(key=lambda x: float(x["line"]))
        if side == "YES":
            for pk in ("raw_model_prob", "blended_prob"):
                cap = 1.0
                for item in grp:
                    val = item.get(pk)
                    if val is None:
                        continue
                    v = min(cap, float(val))
                    item[pk] = round(v, 4)
                    cap = v
        else:
            for pk in ("raw_model_prob", "blended_prob"):
                flr = 0.0
                for item in grp:
                    val = item.get(pk)
                    if val is None:
                        continue
                    v = max(flr, float(val))
                    item[pk] = round(v, 4)
                    flr = v
    return out



def format_props_card(trades: Sequence[dict[str, Any]], top_n: int = 15) -> str:
    if not trades:
        return "No qualifying NFL player props."
    lines = [
        f"{'TIER':<12} {'PROP':<10} {'SELECTION':<34} {'PAY':>6} {'MKR':>6} {'FAIR':>6} {'EV%':>7} {'PAPER$':>7}",
        "-" * 104,
    ]
    for t in trades[:top_n]:
        mkr = float(t.get("maker_bid_price", t["price_paid"]))
        lines.append(
            f"{t['confidence_tier']:<12} {t['market_type']:<10} {t['selection'][:34]:<34} "
            f"{t['price_paid']*100:>5.1f}c {mkr*100:>5.1f}c {t['blended_prob']*100:>5.1f}c "
            f"{t['fee_adj_ev_pct']:>+6.2f}% ${t['paper_stake_usd']:>6.2f}"
        )
        dep = f"BookTop3: ${t['top3_book_depth_usd']:,.0f}" if t.get("top3_book_depth_usd") is not None else "Book: n/a"
        med_s = f"/Med={t['proj_median']:.1f}" if t.get("proj_median") is not None else ""
        ctx_s = f" | Ctx: {t['pregame_notes']}" if t.get("pregame_notes") else ""
        lines.append(
            f"   -> {t['player_team']} vs {t['opp_team']} | ProjAvg={t['proj_mean']:.1f}{med_s} (OppMult={t['opp_mult']:.2f}x, Last4={t['recent_last4']}) | "
            f"Raw={t['raw_model_prob']*100:.1f}% vs Mid={t['market_mid_prob']*100:.1f}% | MakerEV={t['maker_ev_pct']:+.1f}% | {dep}{ctx_s}"
        )
    return "\n".join(lines)


def capture_props_close(ledger_path: Path = DEFAULT_PROPS_LEDGER, pause_s: float = 0.25) -> int:
    """Capture live Polymarket US closing BBO for PENDING player-prop paper trades."""
    records = _load_ledger(ledger_path)
    if not records:
        print(f"No prop paper trades found in {ledger_path}.")
        return 0
    client = PolymarketUS()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    updated = 0
    for r in records:
        if r.get("status") != "PENDING":
            continue
        try:
            bb, ba, _, _ = _fetch_pm_us_bbo_and_depth(client, r["market_slug"], pause_s=pause_s)
            if bb is None or ba is None:
                continue
            close_mid_yes = 0.5 * (bb + ba)
            close_mid_side = close_mid_yes if r["side"] == "YES" else (1.0 - close_mid_yes)
            r["closing_yes_bid"] = round(bb, 4)
            r["closing_yes_ask"] = round(ba, 4)
            r["closing_mid_prob"] = round(close_mid_side, 4)
            r["clv_cents"] = round((close_mid_side - float(r["effective_cost"])) * 100.0, 2)
            r["maker_clv_cents"] = round((close_mid_side - float(r.get("maker_bid_price", r["price_paid"]))) * 100.0, 2)
            r["closing_captured_utc"] = now_utc
            updated += 1
        except Exception:
            continue
    _save_ledger(ledger_path, records)
    print(f"[Props CLV] Captured closing BBO for {updated} pending NFL prop trades @ {now_utc}")
    return updated


def grade_nfl_prop_trades(
    ledger_path: Path = DEFAULT_PROPS_LEDGER,
    refresh_stats: bool = False,
) -> int:
    """Grade completed NFL player-prop paper trades against actual `nflreadpy` weekly boxscores."""
    records = _load_ledger(ledger_path)
    pending = [r for r in records if r.get("status") == "PENDING"]
    if not pending:
        print(f"No pending NFL prop trades in {ledger_path.name}.")
        return 0

    df_p = fetch_and_cache_nfl_player_weeks(force_refresh=refresh_stats)
    # Build lookup by (game_date, player_norm) -> row dict
    box_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for _, row in df_p.iterrows():
        gd = str(row.get("game_date") or "")
        if gd:
            box_lookup[(gd, str(row["player_norm"]))] = row.to_dict()

    graded = 0
    for r in records:
        if r.get("status") != "PENDING":
            continue
        box = box_lookup.get((str(r["event_date"]), str(r["player_norm"])))
        if box is None:
            continue
        stat_col = str(r["stat_col"])
        actual_val = float(box.get(stat_col, 0.0))
        line = float(r["line"])
        yes_hit = actual_val >= line - 1e-9
        outcome = int(yes_hit if r["side"] == "YES" else (not yes_hit))

        stake = float(r.get("paper_stake_usd", 0.0))
        contracts = float(r.get("paper_contracts", 0.0))
        pnl = (contracts * 1.0 - stake) if outcome == 1 else -stake

        maker_bid = float(r.get("maker_bid_price", r["price_paid"]))
        maker_c = float(r.get("maker_contracts", (stake / maker_bid) if (stake > 0 and maker_bid > 0) else 0.0))
        maker_pnl = (maker_c * 1.0 - stake) if outcome == 1 else -stake

        p_mod = float(np.clip(r["blended_prob"], 1e-4, 1.0 - 1e-4))
        r["actual_stat"] = round(actual_val, 2)
        r["actual_outcome"] = outcome
        r["status"] = "WON" if outcome == 1 else "LOST"
        r["paper_pnl_usd"] = round(pnl, 2)
        r["maker_paper_pnl_usd"] = round(maker_pnl, 2)
        r["brier"] = round((p_mod - outcome) ** 2, 5)
        r["log_loss"] = round(-(outcome * math.log(p_mod) + (1 - outcome) * math.log(1.0 - p_mod)), 5)
        graded += 1

    _save_ledger(ledger_path, records)
    print(f"[Props Grade] Graded {graded} completed NFL player-prop paper trades in {ledger_path.name}.")
    return graded


def diagnose_props_ledger(ledger_path: Path = DEFAULT_PROPS_LEDGER) -> str:
    """Summarize player-prop paper performance by prop type, YES/NO side, and confidence tier."""
    records = _load_ledger(ledger_path)
    if not records:
        return f"No player-prop paper trades logged yet at {ledger_path}."
    settled = [r for r in records if r.get("status") in {"WON", "LOST"}]
    pending = [r for r in records if r.get("status") == "PENDING"]
    with_clv = [r for r in records if r.get("clv_cents") is not None]

    lines = [
        f"\nPOLYMARKET US NFL PLAYER-PROPS DIAGNOSIS ({ledger_path.name})",
        "=" * 94,
        f"Total logged: {len(records)} | Pending: {len(pending)} | Settled: {len(settled)} | With CLV: {len(with_clv)}",
    ]
    if not settled:
        lines.append("No prop games have settled yet — run `capture-close` before kickoff and `grade --refresh` after games finish.")
        return "\n".join(lines)

    def _row(lbl: str, items: list[dict[str, Any]]) -> str:
        staked = sum(float(x.get("paper_stake_usd", 0.0)) for x in items)
        pnl = sum(float(x.get("paper_pnl_usd", 0.0)) for x in items)
        mkr = sum(float(x.get("maker_paper_pnl_usd", x.get("paper_pnl_usd", 0.0))) for x in items)
        roi = (pnl / staked) * 100.0 if staked > 0 else 0.0
        m_roi = (mkr / staked) * 100.0 if staked > 0 else 0.0
        wr = 100.0 * sum(1 for x in items if x["status"] == "WON") / len(items)
        exp = 100.0 * statistics.mean(float(x["blended_prob"]) for x in items)
        br = statistics.mean(float(x["brier"]) for x in items)
        clvs = [float(x["clv_cents"]) for x in items if x.get("clv_cents") is not None]
        clv_s = f"{statistics.mean(clvs):+.2f}c" if clvs else "n/a"
        return (
            f"  {lbl:<16} | N={len(items):>3d} | Win={wr:>5.1f}% (Exp {exp:>5.1f}%) | "
            f"Taker=${pnl:>+7.2f} ({roi:>+6.1f}%) | Maker=${mkr:>+7.2f} ({m_roi:>+6.1f}%) | Brier={br:.4f} | CLV={clv_s}"
        )

    lines.append("\nBy Prop Type:")
    for pt in sorted({str(r["market_type"]) for r in settled}):
        lines.append(_row(pt, [r for r in settled if r["market_type"] == pt]))

    lines.append("\nBy Side (YES vs NO):")
    for sd in ("YES", "NO"):
        sub = [r for r in settled if r["side"] == sd]
        if sub:
            lines.append(_row(sd, sub))

    lines.append("\nBy Confidence Tier:")
    for tier in ("A+ (Strong)", "A (Solid)", "B (Lean)", "CHECK INJURY"):
        sub = [r for r in settled if r["confidence_tier"] == tier]
        if sub:
            lines.append(_row(tier, sub))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Read-Only Polymarket US NFL Player-Prop Scanner & CLV CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_snap = sub.add_parser("snapshot", help="Scan live Polymarket US NFL player props & log paper trades.")
    p_snap.add_argument("--event-slug", nargs="*", default=None, help="Specific event slug(s) e.g. nfl-min-ne-2026-12-10")
    p_snap.add_argument("--config", type=str, default=str(DEFAULT_PROPS_CONFIG))
    p_snap.add_argument("--ledger", type=str, default=str(DEFAULT_PROPS_LEDGER))
    p_snap.add_argument("--date", nargs="*", default=None)
    p_snap.add_argument("--top", type=int, default=15)
    p_snap.add_argument("--max-events", type=int, default=6)

    p_close = sub.add_parser("capture-close", help="Capture closing Polymarket US BBO for pending prop trades.")
    p_close.add_argument("--ledger", type=str, default=str(DEFAULT_PROPS_LEDGER))

    p_grade = sub.add_parser("grade", help="Grade settled player-prop paper trades from nflreadpy boxscores.")
    p_grade.add_argument("--ledger", type=str, default=str(DEFAULT_PROPS_LEDGER))
    p_grade.add_argument("--refresh", action="store_true", help="Refresh nflreadpy player cache before grading")

    p_diag = sub.add_parser("diagnose", help="Print player-prop PnL, Maker-vs-Taker & calibration report.")
    p_diag.add_argument("--ledger", type=str, default=str(DEFAULT_PROPS_LEDGER))

    args = parser.parse_args(argv)
    if args.cmd == "snapshot":
        run_nfl_props_snapshot(
            event_slugs=args.event_slug,
            config_path=args.config,
            ledger_path=Path(args.ledger),
            dates_filter=args.date,
            top_n=args.top,
            max_events=args.max_events,
        )
    elif args.cmd == "capture-close":
        capture_props_close(Path(args.ledger))
    elif args.cmd == "grade":
        grade_nfl_prop_trades(Path(args.ledger), refresh_stats=args.refresh)
    elif args.cmd == "diagnose":
        print(diagnose_props_ledger(Path(args.ledger)))


if __name__ == "__main__":
    main()
