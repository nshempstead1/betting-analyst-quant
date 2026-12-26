"""Attach historical CLOSING lines to a games frame for benchmarking only (local data, never committed).

Input: the per-sport JSONL written by `espn_odds.py` (one row per game: {"game_id", "espn_id", "odds":[book rows]}).
Output columns, in the exact conventions `model_lab.evaluate_config_walk_forward` expects:

  market_total            closing total points
  market_spread_home      closing HOME handicap (negative when the home team is favoured):
                          home covers when margin_home + market_spread_home > 0
  market_fair_prob_home   no-vig closing moneyline probability of a home win (proportional de-vig)

These are used ONLY to score predictions (and to fit the spread/total cover-probability temperature on
earlier folds, which is how the evaluator is built); they are never model features. ESPN odds are third-party
data: the JSONL stays outside the repo.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BOOK_PRIORITY = ("Draft Kings", "ESPN BET", "Caesars", "William Hill", "bet365", "Bet365")


def american_to_prob(a: float | None) -> float | None:
    if a is None or not np.isfinite(a) or a == 0:
        return None
    return 100.0 / (a + 100.0) if a > 0 else -a / (-a + 100.0)


def devig_home(ml_home: float | None, ml_away: float | None) -> float | None:
    ph, pa = american_to_prob(ml_home), american_to_prob(ml_away)
    if ph is None or pa is None or ph + pa <= 0:
        return None
    return ph / (ph + pa)


def _num(x: Any) -> float | None:
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _plausible(spread: float | None, total: float | None, ml_h: float | None, ml_a: float | None) -> bool:
    """Reject junk that ESPN sometimes returns in the line fields (odds prices such as -110 stored as a line)."""
    if None in (spread, total, ml_h, ml_a):
        return False
    return 30.0 <= total <= 300.0 and abs(spread) <= 60.0 and abs(ml_h) >= 100 and abs(ml_a) >= 100


def pick_close(books: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Best closing line for a game.

    Order: a plausible `close` snapshot (any book, by priority) first; otherwise the book's top-level
    spread/total/moneylines (ESPN's final pre-game numbers) if plausible; otherwise None. The source is
    recorded because the `close` snapshot is null or junk for older seasons, while the top-level fields
    are always populated; on recent seasons the two agree exactly.
    """
    def prio(b: dict[str, Any]) -> int:
        return BOOK_PRIORITY.index(b.get("book")) if b.get("book") in BOOK_PRIORITY else len(BOOK_PRIORITY)

    for source in ("close", "top"):
        cands = []
        for b in books:
            snap = (b.get("close") or {}) if source == "close" else b
            vals = tuple(_num(snap.get(k)) for k in ("spread", "total", "ml_home", "ml_away"))
            if _plausible(*vals):
                cands.append((prio(b), b, vals))
        if cands:
            cands.sort(key=lambda t: t[0])
            _, best, (sp, tot, mh, ma) = cands[0]
            return {"market_book": best.get("book"), "market_source": source, "market_total": tot,
                    "market_spread_home_raw": sp, "market_fair_prob_home": devig_home(mh, ma)}
    return None


def load_close_frame(jsonl_path: Path) -> pd.DataFrame:
    rows = []
    for line in Path(jsonl_path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        pc = pick_close(r.get("odds") or [])
        if pc:
            rows.append({"game_id": str(r["game_id"]), **pc})
    return pd.DataFrame(rows)


def attach_market(games: pd.DataFrame, jsonl_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Left-join closing lines onto `games` (by game_id) and orient the spread sign from the data itself.

    ESPN's spread sign convention is verified empirically rather than assumed: the closing handicap must
    correlate NEGATIVELY with the home margin when expressed as `market_spread_home`
    (home favoured => negative handicap => home wins by more). If the raw sign is the opposite it is flipped.
    """
    close = load_close_frame(jsonl_path)
    out = games.copy()
    out["_gid"] = out["game_id"].astype(str)
    merged = out.merge(close, left_on="_gid", right_on="game_id", how="left", suffixes=("", "_m")).drop(columns=["_gid", "game_id_m"], errors="ignore")
    have = merged["market_spread_home_raw"].notna()
    info: dict[str, Any] = {"games": int(len(merged)), "with_closing_line": int(have.sum()), "coverage_pct": round(100.0 * float(have.mean()), 1) if len(merged) else 0.0}
    sign = 1.0
    if have.sum() >= 100:
        corr = float(np.corrcoef(merged.loc[have, "margin_home"], merged.loc[have, "market_spread_home_raw"])[0, 1])
        info["raw_spread_vs_margin_corr"] = round(corr, 4)
        sign = 1.0 if corr < 0 else -1.0  # want market_spread_home to correlate negatively with margin_home
    info["spread_sign_applied"] = sign
    merged["market_spread_home"] = merged["market_spread_home_raw"] * sign
    info["books"] = merged.loc[have, "market_book"].value_counts().to_dict()
    info["sources"] = merged.loc[have, "market_source"].value_counts().to_dict()
    if have.sum() >= 100:
        info["spread_vs_margin_corr_after"] = round(float(np.corrcoef(merged.loc[have, "margin_home"], merged.loc[have, "market_spread_home"])[0, 1]), 4)
        info["fair_prob_vs_homewin_corr"] = round(float(merged.loc[have & merged["market_fair_prob_home"].notna()].pipe(lambda d: np.corrcoef(d["home_win"], d["market_fair_prob_home"])[0, 1])), 4)
    return merged.drop(columns=["market_spread_home_raw"]), info
