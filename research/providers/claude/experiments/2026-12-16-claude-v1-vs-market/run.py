"""claude_v1 against sportsbook closing and opening odds, on the games already scored once.

Fixed before any result was seen:
- Predictions are the saved one-time out-of-sample ones; nothing is refitted or retuned.
- One book per game, first available of: ESPN BET, DraftKings, Caesars, Bet365, then any other.
- Moneyline fair probability removes the margin with the power method.
- Primary: log loss of claude_v1 minus the closing moneyline. Secondary: margin and total error
  against the closing spread and total, and the weight claude_v1 earns in a walk-forward pool.
- Betting check: one unit at the OPENING price whenever claude_v1 shows at least 3% expected
  value, win probabilities straight from the model. Reported whatever the sign.

    PYTHONPATH=.:src python <this file> <odds dir> <predictions dir> NBA NHL NCAAB
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.providers.claude.evaluation.oos_export import log_loss_vec, week_clusters
from research.providers.claude.evaluation.stats import clustered_paired_bootstrap, market_add_value
from research.providers.claude.models.price import no_vig

ORDER = ("espn bet", "draft", "caesars", "bet365")
# ESPN's 2022-23 files hold prices in the line fields, so a line outside these ranges is not a line.
SPREAD_MAX = {"nba": 30, "nhl": 4, "ncaab": 60}
TOTAL_RANGE = {"nba": (180, 280), "nhl": (4, 9), "ncaab": (90, 210)}
OUT = Path(__file__).with_name("results.json")


def pick(odds: list[dict]) -> dict | None:
    usable = [o for o in odds if all(valid(o["close"].get(k) or o.get(k)) for k in ("ml_home", "ml_away"))] or odds
    rank = lambda o: next((i for i, n in enumerate(ORDER) if n in o["book"].lower()), len(ORDER))  # noqa: E731
    return min(usable, key=rank) if usable else None


def valid(a: object) -> bool:
    return isinstance(a, (int, float)) and abs(a) >= 100


def fair(h: object, a: object) -> float:
    if not (valid(h) and valid(a)):
        return np.nan
    raw = sum(-x / (100 - x) if x < 0 else 100 / (100 + x) for x in (h, a))
    return no_vig(h, a) if 1.0 < raw < 1.2 else np.nan


def payout(a: float) -> float:
    return 100 / -a if a < 0 else a / 100


def load(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        o = pick(r["odds"])
        if not o:
            continue
        c, op = o["close"], o["open"]
        get = lambda k: c.get(k) if c.get(k) is not None else o.get(k)  # noqa: E731
        sport = path.stem
        lines = lambda k, ok: next((float(v) for v in (c.get(k), o.get(k)) if isinstance(v, (int, float)) and ok(v)), None)  # noqa: E731
        spread = lines("spread", lambda v: abs(v) <= SPREAD_MAX[sport])
        total = lines("total", lambda v: TOTAL_RANGE[sport][0] <= v <= TOTAL_RANGE[sport][1])
        rows.append({"game_id": r["game_id"], "book": o["book"], "close_p": fair(get("ml_home"), get("ml_away")), "open_p": fair(op.get("ml_home"), op.get("ml_away")),
                     "close_spread": spread, "close_total": total, "open_h": op.get("ml_home"), "open_a": op.get("ml_away")})
    return pd.DataFrame(rows)


def score(sport: str, odds: Path, preds: Path) -> dict:
    p = pd.read_csv(preds / f"claude_v1_{sport.lower()}_oos.csv", dtype={"game_id": str})
    g = pd.read_csv(f"data/cache/{sport.lower()}_games.csv", usecols=["game_id", "margin_home", "total_points"], dtype={"game_id": str})
    d = p.merge(g, on="game_id", validate="one_to_one").merge(load(odds / f"{sport.lower()}.jsonl"), on="game_id", how="left", validate="one_to_one")
    for c in ("close_spread", "close_total"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    weeks_of = lambda x: week_clusters(x["game_date"])  # noqa: E731
    res: dict = {"scored_games": len(d), "books": d["book"].value_counts().head(5).to_dict()}
    m = d[d["close_p"].notna()].reset_index(drop=True)
    y, w = m["home_win"].to_numpy(), weeks_of(m)
    ll = {k: log_loss_vec(m[c].to_numpy(), y) for k, c in (("claude_v1", "p_home"), ("current", "current"), ("closing_line", "close_p"))}
    res["moneyline"] = {"n": len(m), "log_loss": {k: round(float(v.mean()), 5) for k, v in ll.items()},
                        "PRIMARY_claude_minus_close": clustered_paired_bootstrap(ll["claude_v1"] - ll["closing_line"], w),
                        "current_minus_close": clustered_paired_bootstrap(ll["current"] - ll["closing_line"], w),
                        "add_value_to_close": market_add_value(m["p_home"].to_numpy(), m["close_p"].to_numpy(), y, w)}
    o = d[d["open_p"].notna()].reset_index(drop=True)
    yo, wo = o["home_win"].to_numpy(), weeks_of(o)
    res["vs_open"] = {"n": len(o), "open_log_loss": round(float(log_loss_vec(o["open_p"].to_numpy(), yo).mean()), 5),
                      "claude_minus_open": clustered_paired_bootstrap(log_loss_vec(o["p_home"].to_numpy(), yo) - log_loss_vec(o["open_p"].to_numpy(), yo), wo),
                      "add_value_to_open": market_add_value(o["p_home"].to_numpy(), o["open_p"].to_numpy(), yo, wo)}
    for name, actual, ours, line in (("margin", "margin_home", "margin", -d["close_spread"]), ("total", "total_points", "total", d["close_total"])):
        ok = line.notna() & ((line.abs() > 0) | (name == "margin"))
        if sport == "NHL" and name == "margin":
            continue  # the puck line is always 1.5, so it is not a margin forecast
        s = d[ok]
        a, b = (s[actual] - s[ours]).abs(), (s[actual] - line[ok]).abs()
        res[name] = {"n": len(s), "claude_v1": round(float(a.mean()), 3), "closing_line": round(float(b.mean()), 3),
                     "claude_minus_close": clustered_paired_bootstrap((a - b).to_numpy(), weeks_of(s))}
    bets, weeks = [], []
    for r, wk in zip(o.itertuples(), wo):
        for prob, price, won in ((r.p_home, r.open_h, r.home_win), (1 - r.p_home, r.open_a, 1 - r.home_win)):
            if prob * (1 + payout(price)) - 1 >= 0.03:
                bets.append(payout(price) if won else -1.0)
                weeks.append(wk)
    b = clustered_paired_bootstrap(-np.array(bets), np.array(weeks))
    res["bets_at_open_3pct"] = {"n": len(bets), "roi_pct": round(100 * float(np.mean(bets)), 2), "ci95_pct": [round(-100 * b["ci95"][1], 2), round(-100 * b["ci95"][0], 2)]}
    return res


if __name__ == "__main__":
    odds_dir, pred_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for sp in sys.argv[3:]:
        out[sp] = score(sp, odds_dir, pred_dir)
        OUT.write_text(json.dumps(out, indent=2) + "\n")
        print(sp, json.dumps(out[sp], indent=1), flush=True)
