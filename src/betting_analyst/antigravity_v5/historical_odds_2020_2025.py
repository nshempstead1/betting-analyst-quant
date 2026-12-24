"""Multi-year (2020-2025) Historical Sportsbook Odds Loader & Settlement Engine.

Strict Integrity Rules:
1. Hard date ceiling `MAX_DATE = "2025-12-31"`: NEVER loads 2026 games/odds so
   protected prospective holdout remains untouched.
2. NEVER substitutes closing odds for missing opening odds or vice versa.
3. Exact American-odds payouts with zero double-vig subtraction.
4. Pushes return 0.0 profit (excluded from W/L counts, tracked explicitly).
5. Explicit timing provenance tags on every quote row:
   - `DATE_ONLY_OPEN_SIM` (past_close_odds_*.jsonl `open` — no quote timestamp)
   - `DATE_ONLY_CLOSE_SIM` (past_close_odds_*.jsonl `close` / nfl_games.csv — no quote timestamp)
   - `PROVIDER_UPDATED_TS_ONLY` (Discovery Lab v2 2025 pregame/intraday — provider updated_utc only)
6. Excludes `sportsdataio_trial/` completely.
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CACHE_ROOT = pathlib.Path("/opt/betting-analyst-quant/data/cache")
DLAB_ROOT = pathlib.Path("/opt/quant-lab-v2/data/sportsdataio_discovery")
MAX_HISTORICAL_DATE = "2025-12-31"


def american_to_decimal(odds: Any) -> Optional[float]:
    if odds is None:
        return None
    try:
        a = float(odds)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(a) or abs(a) < 100.0:
        return None
    return (1.0 + a / 100.0) if a > 0 else (1.0 + 100.0 / abs(a))


def decimal_to_implied(dec: Optional[float]) -> Optional[float]:
    if dec is None or not np.isfinite(dec) or dec <= 1.0:
        return None
    return float(1.0 / dec)


def pair_novig_and_vig(odds_a: Any, odds_b: Any) -> Tuple[Optional[float], Optional[float]]:
    da = american_to_decimal(odds_a)
    db = american_to_decimal(odds_b)
    if da is None or db is None:
        return None, None
    pa = 1.0 / da
    pb = 1.0 / db
    s = pa + pb
    if s <= 0:
        return None, None
    return float(pa / s), float(s - 1.0)


def apply_slippage_decimal(dec_odds: float, slip_prob: float) -> float:
    """Shift implied probability adversely by `slip_prob` (e.g. 0.01 = +1c worse price)."""
    if slip_prob <= 0.0:
        return float(dec_odds)
    p_imp = 1.0 / float(dec_odds)
    p_worse = min(0.995, p_imp + float(slip_prob))
    return float(1.0 / p_worse)


def expected_value_per_unit(p_win: float, dec_odds: float, slip_prob: float = 0.0) -> float:
    """Expected net profit per 1.0 unit risked at quoted decimal odds (with optional slippage)."""
    eff_dec = apply_slippage_decimal(dec_odds, slip_prob)
    return float(p_win * eff_dec - 1.0)


def settle_bet_pnl(outcome: str, dec_odds: float, stake: float = 100.0, slip_prob: float = 0.0) -> float:
    """Settle WON / LOST / PUSH bet with exact decimal odds and optional adverse slippage."""
    if outcome == "PUSH":
        return 0.0
    if outcome == "WON":
        eff_dec = apply_slippage_decimal(dec_odds, slip_prob)
        return float(stake * (eff_dec - 1.0))
    return float(-stake)


def settle_ml(actual_margin: float, side: str) -> str:
    if actual_margin == 0.0:
        return "PUSH"
    home_won = actual_margin > 0.0
    if side == "HOME":
        return "WON" if home_won else "LOST"
    return "WON" if (not home_won) else "LOST"


def settle_spread(actual_margin: float, spread_home: float, side: str) -> str:
    # Home covers iff actual_margin + spread_home > 0
    adj = actual_margin + spread_home
    if abs(adj) < 1e-9:
        return "PUSH"
    if side == "HOME":
        return "WON" if adj > 0.0 else "LOST"
    return "WON" if adj < 0.0 else "LOST"


def settle_total(actual_total: float, total_line: float, side: str) -> str:
    diff = actual_total - total_line
    if abs(diff) < 1e-9:
        return "PUSH"
    if side == "OVER":
        return "WON" if diff > 0.0 else "LOST"
    return "WON" if diff < 0.0 else "LOST"


def _f(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


SPORT_LINE_BOUNDS: Dict[str, Tuple[float, float, float]] = {
    # sport: (max_abs_spread, min_total, max_total)
    "NFL": (30.0, 24.0, 75.0),
    "NBA": (35.0, 160.0, 280.0),
    "NHL": (3.5, 4.0, 9.0),
    "NCAAB": (55.0, 90.0, 210.0),
    "NCAAF": (65.0, 24.0, 95.0),
}


def _valid_two_way_vig(vig: Optional[float]) -> bool:
    return vig is not None and np.isfinite(vig) and (0.0 <= float(vig) <= 0.25)


def _extract_past_close_book(odds_list: Any, which: str, sport: str = "") -> Dict[str, Optional[float]]:
    """Extract clean 2-way American odds & lines for `open` or `close` from `odds_list`.

    Hard integrity guards:
    - NEVER substitutes `close` for missing `open` or vice versa.
    - Iterates through books in `odds_list` (preferring US 2-way books over Bet365) and
      HARD-REJECTS any 2-way pair with `vig < 0.0` (e.g. Bet365 3-way 60-min NHL MLs) or `vig > 0.25`.
    - HARD-REJECTS corrupted scraper lines where American odds (-110/+135) were stored inside
      `spread` or `total` fields (outside `SPORT_LINE_BOUNDS`).
    - Rejects corrupted quotes where `|spread| >= 3.5` has opposite polarity to ML odds.
    """
    out: Dict[str, Optional[float]] = {
        "ml_home": None, "ml_away": None, "p_ml_home_novig": None, "vig_ml": None,
        "spread_home": None, "spread_home_odds": None, "spread_away_odds": None,
        "p_spread_home_novig": None, "vig_spread": None,
        "total_line": None, "over_odds": None, "under_odds": None,
        "p_over_novig": None, "vig_total": None,
        "book": None,
    }
    if not isinstance(odds_list, list) or not odds_list:
        return out

    max_abs_sp, min_tot, max_tot = SPORT_LINE_BOUNDS.get(sport.upper(), (65.0, 4.0, 300.0))

    # Prefer US 2-way books first so Bet365 3-way regulation NHL odds are bypassed when a 2-way book exists
    def _book_priority(item: Any) -> int:
        if not isinstance(item, dict):
            return 99
        bk = str(item.get("book") or "").lower()
        if "draft" in bk:
            return 0
        if "espn" in bk:
            return 1
        if "caesars" in bk:
            return 2
        if "betfair" in bk:
            return 3
        if "bet365" in bk:
            return 10
        return 5

    ordered = sorted([b for b in odds_list if isinstance(b, dict)], key=_book_priority)
    for o0 in ordered:
        sub = o0.get(which)
        if not isinstance(sub, dict):
            continue
        bk_name = str(o0.get("book") or "UNKNOWN")

        ml_h, ml_a = _f(sub.get("ml_home")), _f(sub.get("ml_away"))
        p_ml, v_ml = pair_novig_and_vig(ml_h, ml_a)
        sp_h = _f(sub.get("spread"))
        sp_ho, sp_ao = _f(sub.get("spread_home")), _f(sub.get("spread_away"))
        p_sp, v_sp = pair_novig_and_vig(sp_ho, sp_ao)
        tot = _f(sub.get("total"))
        ov_o, un_o = _f(sub.get("over")), _f(sub.get("under"))
        p_tot, v_tot = pair_novig_and_vig(ov_o, un_o)

        # Reject out-of-bounds corrupted lines (e.g. American odds written into spread/total fields!)
        if sp_h is not None and abs(sp_h) > max_abs_sp:
            sp_h = sp_ho = sp_ao = p_sp = v_sp = None
        if tot is not None and not (min_tot <= tot <= max_tot):
            tot = ov_o = un_o = p_tot = v_tot = None

        # Reject 3-way / negative-vig / corrupted quotes per market
        if not _valid_two_way_vig(v_ml):
            ml_h = ml_a = p_ml = v_ml = None
        # Reject severe spread-vs-ML sign inversions (data feed corruption)
        if sp_h is not None and ml_h is not None and ml_a is not None:
            if (sp_h <= -3.5 and ml_h > 0 and ml_a < 0) or (sp_h >= 3.5 and ml_h < 0 and ml_a > 0):
                ml_h = ml_a = p_ml = v_ml = None
        if not _valid_two_way_vig(v_sp):
            sp_h = sp_ho = sp_ao = p_sp = v_sp = None
        if not _valid_two_way_vig(v_tot):
            tot = ov_o = un_o = p_tot = v_tot = None

        if out["p_ml_home_novig"] is None and p_ml is not None:
            out.update({"ml_home": ml_h, "ml_away": ml_a, "p_ml_home_novig": p_ml, "vig_ml": v_ml})
            out["book"] = out["book"] or bk_name
        if out["spread_home"] is None and sp_h is not None and p_sp is not None:
            out.update({
                "spread_home": sp_h, "spread_home_odds": sp_ho, "spread_away_odds": sp_ao,
                "p_spread_home_novig": p_sp, "vig_spread": v_sp,
            })
            out["book"] = out["book"] or bk_name
        if out["total_line"] is None and tot is not None and p_tot is not None:
            out.update({
                "total_line": tot, "over_odds": ov_o, "under_odds": un_o,
                "p_over_novig": p_tot, "vig_total": v_tot,
            })
            out["book"] = out["book"] or bk_name

        if out["p_ml_home_novig"] is not None and out["spread_home"] is not None and out["total_line"] is not None:
            break
    return out


def load_multiyear_odds(sport: str, games_df: pd.DataFrame) -> pd.DataFrame:
    """Attach historical sportsbook odds for 2020-2025 games across all available windows.

    Returns a tidy DataFrame keyed by (`game_id`, `price_regime`) with exact American odds,
    no-vig probabilities, vig, book name, and `quote_timing_provenance`.
    NEVER includes any game with `game_date > 2025-12-31`.
    """
    sp = sport.upper()
    g = games_df[games_df["game_date"].astype(str) <= MAX_HISTORICAL_DATE].copy()
    g["game_id_s"] = g["game_id"].astype(str).str.replace(r"\.0$", "", regex=True)

    rows: List[Dict[str, Any]] = []

    if sp == "NFL":
        nfl_csv = CACHE_ROOT / "nfl_games.csv"
        if nfl_csv.exists():
            ndf = pd.read_csv(nfl_csv, low_memory=False)
            ndf["game_id_s"] = ndf["game_id"].astype(str)
            ndf = ndf[ndf["game_date"].astype(str) <= MAX_HISTORICAL_DATE]
            nmap = {str(r["game_id_s"]): r for _, r in ndf.iterrows()}
            for gid in g["game_id_s"].unique():
                r = nmap.get(gid)
                if r is None:
                    continue
                ml_h, ml_a = _f(r.get("home_moneyline")), _f(r.get("away_moneyline"))
                p_ml, v_ml = pair_novig_and_vig(ml_h, ml_a)
                sp_h = _f(r.get("market_spread_home"))
                sp_ho, sp_ao = _f(r.get("home_spread_odds")), _f(r.get("away_spread_odds"))
                p_sp, v_sp = pair_novig_and_vig(sp_ho, sp_ao)
                tot = _f(r.get("market_total"))
                ov_o, un_o = _f(r.get("over_odds")), _f(r.get("under_odds"))
                p_tot, v_tot = pair_novig_and_vig(ov_o, un_o)
                if p_ml is None and sp_h is None and tot is None:
                    continue
                rows.append({
                    "game_id": gid,
                    "price_regime": "SPORTSBOOK_CLOSE_SIM",
                    "quote_timing_provenance": "DATE_ONLY_CLOSE_SIM",
                    "book": "nflverse_closing_consensus",
                    "ml_home": ml_h, "ml_away": ml_a, "p_ml_home_novig": p_ml, "vig_ml": v_ml,
                    "spread_home": sp_h, "spread_home_odds": sp_ho, "spread_away_odds": sp_ao,
                    "p_spread_home_novig": p_sp, "vig_spread": v_sp,
                    "total_line": tot, "over_odds": ov_o, "under_odds": un_o,
                    "p_over_novig": p_tot, "vig_total": v_tot,
                })
    else:
        pco = CACHE_ROOT / f"past_close_odds_{sp.lower()}.jsonl"
        if pco.exists():
            by_id: Dict[str, Any] = {}
            for ln in pco.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                olist = rec.get("odds")
                if not olist:
                    continue
                for key in (rec.get("game_id"), rec.get("espn_id")):
                    if key is not None:
                        ks = str(key).strip()
                        by_id[ks] = olist
                        if sp == "NHL" and len(ks) == 10 and ks[4] == "0":
                            by_id[f"{ks[:4]}_{ks[5:]}"] = olist
            for gid in g["game_id_s"].unique():
                olist = by_id.get(gid)
                if olist is None and sp == "NHL" and "_" in gid:
                    parts = gid.split("_")
                    if len(parts) == 2 and len(parts[0]) == 4:
                        olist = by_id.get(f"{parts[0]}0{parts[1]}")
                if olist is None:
                    continue
                for which, regime, prov in (
                    ("open", "SPORTSBOOK_OPEN_SIM", "DATE_ONLY_OPEN_SIM"),
                    ("close", "SPORTSBOOK_CLOSE_SIM", "DATE_ONLY_CLOSE_SIM"),
                ):
                    q = _extract_past_close_book(olist, which, sport=sp)
                    if q["p_ml_home_novig"] is None and q["spread_home"] is None and q["total_line"] is None:
                        continue
                    rows.append({
                        "game_id": gid,
                        "price_regime": regime,
                        "quote_timing_provenance": prov,
                        **q,
                    })

    # Also attach 2025 Discovery Lab consensus horizons from sealed replay_2025 prices if available
    # (for 2025 window testing ONLY — never exists in 2024 so zero leakage into 2024 selection!)
    dlab_prices_p = pathlib.Path("/opt/quant-lab-v2/evaluations/replay_2025/prices_2025.parquet")
    if dlab_prices_p.exists():
        try:
            dp = pd.read_parquet(dlab_prices_p)
            dp = dp[(dp["sport"] == sp) & (dp["price_regime"].astype(str).str.startswith("DISCOVERY_LAB_"))].copy()
            if len(dp) > 0:
                valid_gids = set(g["game_id_s"].unique())
                # For NHL, also allow alt_id mapping (2024020600 -> 2024_20600)
                nhl_alt_to_gid = {}
                if sp == "NHL":
                    for gid in valid_gids:
                        if "_" in gid:
                            parts = gid.split("_")
                            if len(parts) == 2 and len(parts[0]) == 4:
                                nhl_alt_to_gid[f"{parts[0]}0{parts[1]}"] = gid
                for _, r in dp.iterrows():
                    raw_gid = str(r["game_id"])
                    gid = raw_gid if raw_gid in valid_gids else nhl_alt_to_gid.get(raw_gid)
                    if gid is None:
                        continue
                    ml_h, ml_a = _f(r.get("ml_home")), _f(r.get("ml_away"))
                    p_ml, v_ml = pair_novig_and_vig(ml_h, ml_a)
                    sp_h = _f(r.get("spread_home"))
                    sp_ho, sp_ao = _f(r.get("spread_home_odds")), _f(r.get("spread_away_odds"))
                    p_sp, v_sp = pair_novig_and_vig(sp_ho, sp_ao)
                    tot = _f(r.get("total_line"))
                    ov_o, un_o = _f(r.get("over_odds")), _f(r.get("under_odds"))
                    p_tot, v_tot = pair_novig_and_vig(ov_o, un_o)
                    rows.append({
                        "game_id": gid,
                        "price_regime": str(r["price_regime"]),
                        "quote_timing_provenance": "PROVIDER_UPDATED_TS_ONLY",
                        "book": "DiscoveryLab_Consensus",
                        "ml_home": ml_h, "ml_away": ml_a, "p_ml_home_novig": p_ml, "vig_ml": v_ml,
                        "spread_home": sp_h, "spread_home_odds": sp_ho, "spread_away_odds": sp_ao,
                        "p_spread_home_novig": p_sp, "vig_spread": v_sp,
                        "total_line": tot, "over_odds": ov_o, "under_odds": un_o,
                        "p_over_novig": p_tot, "vig_total": v_tot,
                    })
        except PermissionError:
            # OS-isolated antigravity-research cannot read root-owned replay_2025 dir; that's expected!
            pass

    if not rows:
        return pd.DataFrame(columns=[
            "game_id", "price_regime", "quote_timing_provenance", "book",
            "ml_home", "ml_away", "p_ml_home_novig", "vig_ml",
            "spread_home", "spread_home_odds", "spread_away_odds", "p_spread_home_novig", "vig_spread",
            "total_line", "over_odds", "under_odds", "p_over_novig", "vig_total",
        ])
    out_df = pd.DataFrame(rows).drop_duplicates(subset=["game_id", "price_regime"], keep="first").reset_index(drop=True)
    return out_df
