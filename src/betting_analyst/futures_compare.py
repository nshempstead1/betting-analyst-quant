"""Compare Polymarket US team futures against sportsbook outright odds (The Odds API v4).

Read-only. The API key is read from the server process environment (THE_ODDS_API_KEY) and is never
returned, logged, or echoed. De-vigs each book's outright market, finds the best price per book,
and lines it up against Polymarket US bid/ask (fee-adjusted).
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Sequence

ODDS_API_BASE = "https://api.the-odds-api.com/v4"
CACHE_TTL_SECONDS = 300.0
_CACHE: dict[str, tuple[float, Any]] = {}

# Polymarket US slugs for a team's futures, keyed by Odds API futures-market kind.
BEARS_PM_SLUGS: dict[str, str] = {
    "super_bowl": "tec-nfl-champ-2027-02-14-w-chibea",
    "nfc_champion": "tec-nfl-nfcchamp-2027-01-31-w-chi",
    "nfc_north": "tec-nfl-nfcnorth-2027-01-10-w-chi",
}
TEAM_PM_SLUGS: dict[str, dict[str, str]] = {"chicago bears": BEARS_PM_SLUGS}


def american_to_prob(price: float) -> float:
    price = float(price)
    if price >= 100:
        return 100.0 / (price + 100.0)
    if price <= -100:
        return -price / (-price + 100.0)
    raise ValueError(f"invalid American odds: {price}")


def prob_to_american(p: float) -> float:
    p = float(p)
    if not 0.0 < p < 1.0:
        raise ValueError("probability must be in (0,1)")
    return round(-100.0 * p / (1.0 - p)) if p >= 0.5 else round(100.0 * (1.0 - p) / p)


def classify_futures_key(sport_key: str, title: str = "") -> str | None:
    s = f"{sport_key} {title}".lower()
    if "nfl" not in s and "americanfootball_nfl" not in s:
        return None
    if "super_bowl" in s or "super bowl" in s:
        return "super_bowl"
    if "nfc" in s and "north" in s:
        return "nfc_north"
    if "nfc" in s and ("champion" in s or "winner" in s or "conference" in s):
        return "nfc_champion"
    return None


def parse_outrights(events: Sequence[dict[str, Any]], team: str) -> list[dict[str, Any]]:
    """One row per book: team's price, raw implied prob, de-vigged prob (proportional), overround."""
    rows: list[dict[str, Any]] = []
    want = team.strip().lower()
    for ev in events or []:
        for book in ev.get("bookmakers", []) or []:
            for mkt in book.get("markets", []) or []:
                outs = mkt.get("outcomes", []) or []
                if len(outs) < 2:
                    continue
                probs = []
                mine = None
                for o in outs:
                    try:
                        p = american_to_prob(o["price"])
                    except (KeyError, ValueError, TypeError):
                        continue
                    probs.append(p)
                    if str(o.get("name", "")).strip().lower() == want:
                        mine = (float(o["price"]), p)
                total = sum(probs)
                if mine is None or total <= 0:
                    continue
                rows.append(
                    {
                        "book": str(book.get("key") or book.get("title") or "?"),
                        "american": mine[0],
                        "implied": round(mine[1], 4),
                        "devig": round(mine[1] / total, 4),
                        "overround": round(total, 3),
                        "last_update": book.get("last_update") or mkt.get("last_update"),
                    }
                )
    return rows


def summarize_books(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_books": 0}
    best = max(rows, key=lambda r: r["american"])
    devigs = sorted(r["devig"] for r in rows)
    mid = devigs[len(devigs) // 2] if len(devigs) % 2 else (devigs[len(devigs) // 2 - 1] + devigs[len(devigs) // 2]) / 2
    return {
        "n_books": len(rows),
        "best_book": best["book"],
        "best_american": best["american"],
        "best_implied": best["implied"],
        "consensus_devig": round(mid, 4),
        "consensus_devig_american": prob_to_american(mid) if 0 < mid < 1 else None,
    }


def pm_leg(bid: float | None, ask: float | None, fee_per_contract: float = 0.0) -> dict[str, Any]:
    out: dict[str, Any] = {"bid": bid, "ask": ask}
    if ask is not None and 0 < ask < 1:
        allin = ask + fee_per_contract
        out["ask_american"] = prob_to_american(ask)
        out["ask_all_in"] = round(allin, 4)
        out["ask_all_in_american"] = prob_to_american(min(max(allin, 0.001), 0.999))
    if bid is not None and 0 < bid < 1:
        out["bid_american"] = prob_to_american(bid)
    return out


def compare_leg(books: dict[str, Any], pm: dict[str, Any]) -> dict[str, Any]:
    """Edge figures vs the best book price and the de-vigged consensus."""
    res: dict[str, Any] = {}
    if books.get("n_books") and pm.get("ask_all_in"):
        res["pm_all_in_minus_best_book_implied"] = round(pm["ask_all_in"] - books["best_implied"], 4)
        res["pm_all_in_minus_consensus_devig"] = round(pm["ask_all_in"] - books["consensus_devig"], 4)
        res["verdict"] = (
            "pm_cheaper_than_best_book" if pm["ask_all_in"] < books["best_implied"] else "best_book_cheaper_than_pm"
        )
    return res


def _cached(key: str, fn: Callable[[], Any]) -> Any:
    now = time.time()
    hit = _CACHE.get(key)
    if hit and now - hit[0] < CACHE_TTL_SECONDS:
        return hit[1]
    val = fn()
    _CACHE[key] = (now, val)
    return val


def _http_get(path: str, params: dict[str, Any]) -> Any:
    import requests

    key = os.getenv("THE_ODDS_API_KEY")
    if not key:
        raise RuntimeError("THE_ODDS_API_KEY is not set in the server process environment.")
    resp = requests.get(f"{ODDS_API_BASE}{path}", params={"apiKey": key, **params}, timeout=15)
    resp.raise_for_status()
    return resp.json()


def discover_futures(fetch_sports: Callable[[], Sequence[dict[str, Any]]] | None = None) -> dict[str, str]:
    """kind -> Odds API sport key for NFL futures that exist right now."""
    sports = (fetch_sports or (lambda: _cached("sports", lambda: _http_get("/sports", {"all": "true"}))))()
    found: dict[str, str] = {}
    for s in sports or []:
        kind = classify_futures_key(str(s.get("key", "")), str(s.get("title", "")))
        if kind and s.get("has_outrights", True) and s.get("active", True):
            found.setdefault(kind, str(s["key"]))
    return found


def build_comparison(
    team: str,
    pm_books: dict[str, dict[str, Any]],
    fetch_sports: Callable[[], Sequence[dict[str, Any]]] | None = None,
    fetch_outrights: Callable[[str], Sequence[dict[str, Any]]] | None = None,
    fee_per_contract: Callable[[float], float] | None = None,
) -> dict[str, Any]:
    slugs = TEAM_PM_SLUGS.get(team.strip().lower(), {})
    keys = discover_futures(fetch_sports)
    def _default_outrights(sk: str) -> Any:
        last: Exception | None = None
        for regions in ("us,us2,eu,uk", "us,us2", "us"):
            try:
                return _cached(
                    f"odds:{sk}:{regions}",
                    lambda r=regions: _http_get(f"/sports/{sk}/odds", {"regions": r, "markets": "outrights", "oddsFormat": "american"}),
                )
            except Exception as exc:  # noqa: BLE001
                last = exc
                code = getattr(getattr(exc, "response", None), "status_code", None)
                if code not in (400, 404, 422):
                    break
        raise last if last else RuntimeError("no regions tried")

    fetch_outrights = fetch_outrights or _default_outrights
    legs: dict[str, Any] = {}
    for kind, slug in slugs.items():
        pmb = pm_books.get(slug) or {}
        ask = pmb.get("yes_ask")
        fee = fee_per_contract(ask) if (fee_per_contract and ask) else 0.0
        leg: dict[str, Any] = {"polymarket_slug": slug, "polymarket": pm_leg(pmb.get("yes_bid"), ask, fee)}
        sk = keys.get(kind)
        if sk:
            try:
                rows = parse_outrights(fetch_outrights(sk), team)
            except Exception as exc:  # noqa: BLE001 - report status only, never key material
                code = getattr(getattr(exc, "response", None), "status_code", None)
                body = ""
                try:
                    body = str(getattr(getattr(exc, "response", None), "text", ""))[:160].replace(os.getenv("THE_ODDS_API_KEY", "\u0000"), "***")
                except Exception:  # noqa: BLE001
                    body = ""
                rows, leg["books_error"] = [], f"{type(exc).__name__} status={code} {body}".strip()
            leg["odds_api_key"] = sk
            leg["books"] = sorted(rows, key=lambda r: -r["american"])
            leg["books_summary"] = summarize_books(rows)
            leg["comparison"] = compare_leg(leg["books_summary"], leg["polymarket"])
        else:
            leg["books_note"] = "no matching outright market on The Odds API right now"
        legs[kind] = leg
    return {"ok": True, "team": team, "legs": legs, "odds_api_futures_found": keys}
