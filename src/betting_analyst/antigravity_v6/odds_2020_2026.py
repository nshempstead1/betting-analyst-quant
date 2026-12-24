"""Ordinary Historical Sportsbook & Discovery Lab Odds Loader (2020-01-01 through 2026-12-21).

STRICT SAFETY & ISOLATION:
- Hard ceiling `MAX_ORDINARY_DATE = "2026-12-21"` (strictly BEFORE 2026-12-22 prospective holdout).
- NEVER reads `prospective_holdout/`, `data/holdout/`, `sportsdataio_trial/`, or peer workspaces.
- Joins `past_close_odds_*.jsonl` & `nflverse_schedules` / `nfl_games.csv` by canonical `game_id`
  (with NHL `YYYY_NNNNN` <-> `YYYY0NNNNN` normalization) and enforces US 2-way vig bounds
  (`0.0 <= vig <= 0.25`) + `SPORT_LINE_BOUNDS`.
- Joins audited price-only Discovery Lab exports (`dlab_price_only_2025.parquet` & `dlab_price_only_2026.parquet`).
- NEVER substitutes closing odds for missing opening odds or vice versa.
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from betting_analyst.antigravity_v5.historical_odds_2020_2025 import (
    CACHE_ROOT,
    _extract_past_close_book,
    _f,
    _valid_two_way_vig,
    american_to_decimal,
    apply_slippage_decimal,
    expected_value_per_unit,
    pair_novig_and_vig,
    settle_bet_pnl,
    settle_ml,
    settle_spread,
    settle_total,
)

MAX_ORDINARY_DATE = "2026-12-21"
RW_ROOT = pathlib.Path("/opt/quant-lab-v2/raw_warehouse")
DLAB_2025_APPROVED = pathlib.Path("/opt/quant-lab-v2/data/approved_price_exports/dlab_price_only_2025.parquet")
DLAB_2026_APPROVED = pathlib.Path("/opt/quant-lab-v2/data/approved_price_exports/dlab_price_only_2026.parquet")
DLAB_RAW_ROOT = pathlib.Path("/opt/quant-lab-v2/data/sportsdataio_discovery")

_NFL_ABBR_CANON = {"LA": "LAR", "STL": "LAR", "SD": "LAC", "OAK": "LV", "WSH": "WAS", "JAC": "JAX"}
_NBA_ABBR_CANON = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX", "BRK": "BKN", "CHO": "CHA"}
_NHL_ABBR_CANON = {"LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL", "WAS": "WSH", "VEG": "VGK", "ARI": "UTA"}


def _norm_team(name: Any, sport: str) -> str:
    s = re.sub(r"[^a-z0-9]+", " ", str(name or "").lower()).strip()
    up = s.upper()
    if sport == "NFL":
        return _NFL_ABBR_CANON.get(up, up)
    if sport == "NBA":
        return _NBA_ABBR_CANON.get(up, up)
    if sport == "NHL":
        return _NHL_ABBR_CANON.get(up, up)
    return s


def _clean_gid(v: Any) -> str:
    return re.sub(r"\.0$", "", str(v or "").strip())


def _load_nfl_close_by_gid(max_date: str = MAX_ORDINARY_DATE) -> Dict[str, Dict[str, Any]]:
    """Load official NFL closing odds by canonical `game_id` from `nfl_games.csv` (2016–2026)."""
    out: Dict[str, Dict[str, Any]] = {}
    nfl_csv = CACHE_ROOT / "nfl_games.csv"
    if nfl_csv.exists():
        ndf = pd.read_csv(nfl_csv, low_memory=False)
        for _, r in ndf.iterrows():
            gd = str(r.get("game_date") or "")[:10]
            if not gd or gd > max_date:
                continue
            gid = _clean_gid(r.get("game_id"))
            if not gid:
                continue
            ml_h, ml_a = _f(r.get("home_moneyline")), _f(r.get("away_moneyline"))
            p_nv, vig = pair_novig_and_vig(ml_h, ml_a)
            if not _valid_two_way_vig(vig):
                ml_h = ml_a = p_nv = vig = None
            sp_home = _f(r.get("market_spread_home"))
            if sp_home is not None and abs(sp_home) > 30.0:
                sp_home = None
            sp_ho = _f(r.get("home_spread_odds")) or (-110.0 if sp_home is not None else None)
            sp_ao = _f(r.get("away_spread_odds")) or (-110.0 if sp_home is not None else None)
            tot = _f(r.get("market_total"))
            if tot is not None and not (24.0 <= tot <= 75.0):
                tot = None
            ov_o = _f(r.get("over_odds")) or (-110.0 if tot is not None else None)
            un_o = _f(r.get("under_odds")) or (-110.0 if tot is not None else None)
            if p_nv is None and sp_home is None and tot is None:
                continue
            out[gid] = {
                "close_ml_home": ml_h, "close_ml_away": ml_a, "close_p_home_novig": p_nv, "close_vig_ml": vig,
                "close_spread_home": sp_home, "close_spread_home_odds": sp_ho, "close_spread_away_odds": sp_ao,
                "close_total_line": tot, "close_over_odds": ov_o, "close_under_odds": un_o,
                "close_book": "nflverse_closing_consensus",
            }
    return out


def _load_past_close_by_gid(sport: str) -> Dict[str, Any]:
    """Load `past_close_odds_<sport>.jsonl` indexed by canonical `game_id` / `espn_id`."""
    sp = sport.upper()
    pco = CACHE_ROOT / f"past_close_odds_{sp.lower()}.jsonl"
    if not pco.exists():
        return {}
    by_id: Dict[str, Any] = {}
    with pco.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            olist = rec.get("odds")
            if not olist:
                continue
            for k in (rec.get("game_id"), rec.get("espn_id")):
                if k is None:
                    continue
                ks = _clean_gid(k)
                if not ks:
                    continue
                by_id[ks] = olist
                if sp == "NHL" and len(ks) == 10 and ks[4] == "0":
                    by_id[f"{ks[:4]}_{ks[5:]}"] = olist
    return by_id


def _load_dlab_consensus_prices(sport: str, max_date: str = MAX_ORDINARY_DATE) -> pd.DataFrame:
    """Load audited Discovery Lab pregame consensus odds across BOTH 2025 AND 2026 (strictly <= max_date)."""
    sp = sport.upper()
    frames = []
    for p in (DLAB_2025_APPROVED, DLAB_2026_APPROVED):
        if p.exists():
            df = pd.read_parquet(p)
            sub = df[(df["sport"] == sp) & (df["price_regime"] == "CONSENSUS_DLAB_PREGAME") & (df["game_date"] <= max_date)]
            if len(sub):
                frames.append(sub)
    if not frames:
        return pd.DataFrame()
    dlab_prices = pd.concat(frames, ignore_index=True)

    mpath = DLAB_RAW_ROOT / "manifests/active_manifest.json"
    if not mpath.exists():
        return pd.DataFrame()
    dman = json.loads(mpath.read_text(encoding="utf-8"))
    team_rows = []
    for d in dman["datasets"]:
        if str(d.get("sport", "")).upper() == sp and str(d.get("table") or d.get("dataset")) == "pregame_odds":
            raw = pd.read_parquet(DLAB_RAW_ROOT / d["object_path"], columns=["game_id", "home_team", "away_team"])
            for _, r in raw.iterrows():
                gid = str(r["game_id"]).strip()
                team_rows.append({
                    "dlab_gid": f"dlab_{sp.lower()}_{gid}",
                    "home_key": _norm_team(r["home_team"], sp),
                    "away_key": _norm_team(r["away_team"], sp),
                })
    if not team_rows:
        return pd.DataFrame()
    tdf = pd.DataFrame(team_rows).drop_duplicates(subset=["dlab_gid"])
    m1 = dlab_prices.merge(tdf, left_on="game_id", right_on="dlab_gid", how="left")
    out = m1.dropna(subset=["home_key", "away_key"]).copy()
    if not len(out):
        return pd.DataFrame()
    out = out.rename(columns={
        "ml_home": "dlab_ml_home", "ml_away": "dlab_ml_away", "p_home_novig": "dlab_p_home_novig",
        "spread_home": "dlab_spread_home", "spread_home_odds": "dlab_spread_home_odds",
        "spread_away_odds": "dlab_spread_away_odds", "total_line": "dlab_total_line",
        "over_odds": "dlab_over_odds", "under_odds": "dlab_under_odds",
        "quote_timestamp_utc": "dlab_quote_utc",
    })
    keep = [
        "game_date", "home_key", "away_key",
        "dlab_ml_home", "dlab_ml_away", "dlab_p_home_novig",
        "dlab_spread_home", "dlab_spread_home_odds", "dlab_spread_away_odds",
        "dlab_total_line", "dlab_over_odds", "dlab_under_odds", "dlab_quote_utc",
    ]
    return out[keep].drop_duplicates(subset=["game_date", "home_key", "away_key"], keep="last")


def attach_historical_odds_2020_2026(
    df: pd.DataFrame,
    sport: str,
    *,
    max_date: str = MAX_ORDINARY_DATE,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Attach clean Open, Close, and Discovery Lab pregame consensus odds through `max_date`."""
    sp = sport.upper()
    work = df.copy()
    work["game_date"] = work["game_date"].astype(str).str.slice(0, 10)
    work = work[work["game_date"] <= max_date].reset_index(drop=True)
    work["gid_clean"] = work["game_id"].map(_clean_gid)
    work["home_key"] = work["home_team"].map(lambda x: _norm_team(x, sp))
    work["away_key"] = work["away_team"].map(lambda x: _norm_team(x, sp))

    sb_cols = [
        "open_ml_home", "open_ml_away", "open_p_home_novig", "open_vig_ml",
        "open_spread_home", "open_spread_home_odds", "open_spread_away_odds",
        "open_total_line", "open_over_odds", "open_under_odds", "open_book",
        "close_ml_home", "close_ml_away", "close_p_home_novig", "close_vig_ml",
        "close_spread_home", "close_spread_home_odds", "close_spread_away_odds",
        "close_total_line", "close_over_odds", "close_under_odds", "close_book",
    ]
    rec_rows: List[Dict[str, Any]] = []
    if sp == "NFL":
        nfl_map = _load_nfl_close_by_gid(max_date)
        for gid in work["gid_clean"]:
            rec = nfl_map.get(gid) or {}
            rec_rows.append({c: rec.get(c) for c in sb_cols})
    else:
        by_id = _load_past_close_by_gid(sp)
        for gid in work["gid_clean"]:
            olist = by_id.get(gid)
            if olist is None and sp == "NHL" and "_" in gid:
                olist = by_id.get(gid.replace("_", "0"))
            if olist is None:
                rec_rows.append({c: None for c in sb_cols})
                continue
            op = _extract_past_close_book(olist, "open", sport=sp)
            cl = _extract_past_close_book(olist, "close", sport=sp)
            rec_rows.append({
                "open_ml_home": op["ml_home"], "open_ml_away": op["ml_away"],
                "open_p_home_novig": op["p_ml_home_novig"], "open_vig_ml": op["vig_ml"],
                "open_spread_home": op["spread_home"], "open_spread_home_odds": op["spread_home_odds"],
                "open_spread_away_odds": op["spread_away_odds"], "open_total_line": op["total_line"],
                "open_over_odds": op["over_odds"], "open_under_odds": op["under_odds"], "open_book": op["book"],
                "close_ml_home": cl["ml_home"], "close_ml_away": cl["ml_away"],
                "close_p_home_novig": cl["p_ml_home_novig"], "close_vig_ml": cl["vig_ml"],
                "close_spread_home": cl["spread_home"], "close_spread_home_odds": cl["spread_home_odds"],
                "close_spread_away_odds": cl["spread_away_odds"], "close_total_line": cl["total_line"],
                "close_over_odds": cl["over_odds"], "close_under_odds": cl["under_odds"], "close_book": cl["book"],
            })

    sb_df = pd.DataFrame(rec_rows, index=work.index)
    for c in sb_cols:
        work[c] = sb_df[c]

    # Attach Discovery Lab 2025 + 2026 pregame consensus
    dlab = _load_dlab_consensus_prices(sp, max_date)
    if len(dlab):
        work = work.merge(dlab, on=["game_date", "home_key", "away_key"], how="left")
    else:
        for col in [
            "dlab_ml_home", "dlab_ml_away", "dlab_p_home_novig",
            "dlab_spread_home", "dlab_spread_home_odds", "dlab_spread_away_odds",
            "dlab_total_line", "dlab_over_odds", "dlab_under_odds", "dlab_quote_utc",
        ]:
            work[col] = np.nan

    # Supplement 2025 Discovery Lab directly by canonical game_id (from replay_2025_v3!)
    if DLAB_2025_APPROVED.exists():
        d25 = pd.read_parquet(DLAB_2025_APPROVED)
        d25 = d25[(d25["sport"] == sp) & (d25["price_regime"] == "CONSENSUS_DLAB_PREGAME")].copy()
        if len(d25):
            d25["gid_clean"] = d25["game_id"].map(_clean_gid)
            d25_sub = d25[[
                "gid_clean", "ml_home", "ml_away", "p_home_novig",
                "spread_home", "spread_home_odds", "spread_away_odds",
                "total_line", "over_odds", "under_odds", "quote_timestamp_utc",
            ]].drop_duplicates(subset=["gid_clean"])
            m = work.merge(d25_sub, on="gid_clean", how="left", suffixes=("", "_d25"))
            for dst_c, src_c in [
                ("dlab_ml_home", "ml_home"), ("dlab_ml_away", "ml_away"), ("dlab_p_home_novig", "p_home_novig"),
                ("dlab_spread_home", "spread_home"), ("dlab_spread_home_odds", "spread_home_odds"),
                ("dlab_spread_away_odds", "spread_away_odds"), ("dlab_total_line", "total_line"),
                ("dlab_over_odds", "over_odds"), ("dlab_under_odds", "under_odds"),
                ("dlab_quote_utc", "quote_timestamp_utc"),
            ]:
                if src_c in m.columns:
                    work[dst_c] = work[dst_c].where(work[dst_c].notna(), m[src_c].values)

    stats = {}
    for yr in ("2024", "2025", "2026"):
        sub = work[work["game_date"].str.startswith(yr)]
        stats[yr] = {
            "games": int(len(sub)),
            "open_ml": int(sub["open_p_home_novig"].notna().sum()),
            "close_ml": int(sub["close_p_home_novig"].notna().sum()),
            "dlab_ml": int(sub["dlab_p_home_novig"].notna().sum()),
            "open_spread": int(sub["open_spread_home"].notna().sum()),
            "close_spread": int(sub["close_spread_home"].notna().sum()),
            "dlab_spread": int(sub["dlab_spread_home"].notna().sum()),
            "open_total": int(sub["open_total_line"].notna().sum()),
            "close_total": int(sub["close_total_line"].notna().sum()),
            "dlab_total": int(sub["dlab_total_line"].notna().sum()),
        }
    return work, stats
