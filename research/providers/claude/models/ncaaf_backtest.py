"""College football model against real past Polymarket US moneyline trades, season 2026.

Same rules as the other sports' Polymarket backtest:
- Decision time: 60 minutes before kickoff. Use the last 10 trades in the 2 hours before that;
  skip the market with fewer than 3, or if they span more than 6 cents.
- Buying price for the first team: the highest of those trades and at least 1 cent above the last.
  For the second team: 1 minus the lowest, and at least 1 cent worse than the last.
- Bet 100 contracts when forecast - price - fee is at least 3 cents. Fee 0.0695 x p x (1 - p).
- One bet per game at most. Forecasts use only games played before the game.

    PYTHONPATH=.:src python -m research.providers.claude.models.ncaaf_backtest <games.csv> <trades dir>

<trades dir> holds YYYYMMDD.csv.gz files filtered from the exchange's public Time & Sales files.
Nothing per-game is written to the repository.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from research.providers.claude.models import ncaaf as N

FEE, MIN_EDGE, SEASON = 0.0695, 0.03, 2026


def polymarket_games() -> pd.DataFrame:
    """Every finished single-game event of the season: slug, kickoff and the two mascots, first team first."""
    rows = []
    for offset in range(0, 3000, 100):
        ev = requests.get("https://gateway.polymarket.us/v1/events", params={"series_id": N.PM_SERIES, "closed": "true", "limit": 100, "offset": offset}, timeout=30).json().get("events", [])
        for e in ev:
            t = e.get("teams") or []
            if len(t) == 2 and e.get("startTime") and N.re.search(r"-\d{4}-\d{2}-\d{2}$", str(e.get("slug"))):
                rows.append({"slug": e["slug"], "start": pd.Timestamp(e["startTime"]), "first": N._key(t[0].get("alias")), "second": N._key(t[1].get("alias"))})
        if len(ev) < 100:
            break
        time.sleep(0.3)
    return pd.DataFrame(rows).drop_duplicates("slug")


def espn_games() -> pd.DataFrame:
    rows = []
    for st, wk in N.ALL_WEEKS:
        rows += [N._event_row(e) for e in N._week(SEASON, st, wk)]
        time.sleep(0.2)
    d = pd.DataFrame(rows)
    d["start"] = pd.to_datetime(d["start_utc"])
    return d[d["final"]]


def trades(folder: Path, slugs: set[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, list] = {s: [] for s in slugs}
    for f in sorted(folder.glob("2*.csv.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                ts, slug, px, _ = line.rstrip("\n").split(",", 3)
                if slug in out:
                    out[slug].append((ts, float(px)))
    return {s: pd.DataFrame(v, columns=["ts", "px"]).assign(ts=lambda d: pd.to_datetime(d["ts"].str.replace(r"(\.\d{6})\d*", r"\1", regex=True), utc=True, format="ISO8601")) for s, v in out.items() if v}


def main(games_csv: str, trades_dir: str, odds_jsonl: str | None = None, min_edge: float = MIN_EDGE) -> dict:
    """With `odds_jsonl` the forecast is the sportsbook's closing moneyline with the cut removed, not our model.

    That closing price is set up to an hour after our decision time, so that version sees a little of the
    future: read it as the most a "buy what is cheaper than the sportsbook" rule could have made.
    """
    games = N.load_games(games_csv)
    pred, _ = N.forecasts(games, N.params())
    games = games.join(pred, rsuffix="_hat")
    if odds_jsonl:
        games = N.with_lines(games, odds_jsonl)
        games = games[games["market_p_home"].notna()].assign(p_home=lambda d: d["market_p_home"])
    games["espn_id"] = games["game_id"].astype(str).str.rsplit("_", n=1).str[-1]
    espn = espn_games().merge(games[["espn_id", "p_home", "home_score", "away_score"]], on="espn_id", suffixes=("", "_g"))
    pm = polymarket_games()
    matched = []
    for r in pm.itertuples():
        hit = espn[(abs((espn["start"] - r.start).dt.total_seconds()) <= 5400)
                   & (espn.apply(lambda e: {N._key(e["home_mascot"]), N._key(e["away_mascot"])} == {r.first, r.second}, axis=1))]
        if len(hit) == 1:
            e = hit.iloc[0]
            first_is_home = N._key(e["home_mascot"]) == r.first
            matched.append({"ml": "aec-" + r.slug, "start": r.start, "p_first": e["p_home"] if first_is_home else 1 - e["p_home"],
                            "first_won": float((e["home_score"] > e["away_score"]) == first_is_home)})
    m = pd.DataFrame(matched)
    tr = trades(Path(trades_dir), set(m["ml"]))
    rows = []
    for r in m.itertuples():
        t = tr.get(r.ml)
        if t is None:
            continue
        cut = r.start - pd.Timedelta(minutes=60)
        w = t[(t["ts"] <= cut) & (t["ts"] >= cut - pd.Timedelta(hours=2))].sort_values("ts").tail(10)
        if len(w) < 3 or w["px"].max() - w["px"].min() > 0.06:
            continue
        last, hi, lo = w["px"].iloc[-1], w["px"].max(), w["px"].min()
        buy_first, buy_second = max(hi, last + 0.01), max(1 - lo, 1 - last + 0.01)
        if not (0.02 <= buy_first <= 0.98 and 0.02 <= buy_second <= 0.98):
            continue
        row = {"week": r.start.isocalendar()[0] * 100 + r.start.isocalendar()[1], "p": r.p_first, "mid": (hi + lo) / 2, "y": r.first_won, "bet": 0, "cost": 0.0, "profit": 0.0}
        for prob, price, won in ((r.p_first, buy_first, r.first_won), (1 - r.p_first, buy_second, 1 - r.first_won)):
            fee = FEE * price * (1 - price)
            if prob - price - fee >= min_edge:
                row |= {"bet": 1, "cost": 100 * (price + fee), "profit": 100 * (won - price - fee)}
                break
        rows.append(row)
    d = pd.DataFrame(rows)
    ll = lambda p: N._ll(d[p].to_numpy(), d["y"].to_numpy())  # noqa: E731
    b = d[d["bet"] == 1]
    rng = np.random.default_rng(20261218)
    wk = b["week"].to_numpy()
    ids = np.unique(wk)
    boots = []
    for _ in range(4000):
        pick = rng.choice(ids, len(ids))
        pr = sum(b.loc[wk == i, "profit"].sum() for i in pick)
        co = sum(b.loc[wk == i, "cost"].sum() for i in pick)
        boots.append(pr / co if co else 0.0)
    return {"forecast": "sportsbook closing moneyline" if odds_jsonl else "our model", "min_edge": min_edge, "season": SEASON, "polymarket_games": int(len(pm)), "matched_to_results": int(len(m)), "with_usable_prices": int(len(d)),
            "model_log_loss": round(float(ll("p").mean()), 4), "polymarket_log_loss": round(float(ll("mid").mean()), 4),
            "model_minus_polymarket": round(float((ll("p") - ll("mid")).mean()), 4), "ci95": N._boot(ll("p") - ll("mid"), d["week"].to_numpy()),
            "bets": int(len(b)), "win_rate": round(float((b["profit"] > 0).mean()), 4), "roi_pct": round(100 * float(b["profit"].sum() / b["cost"].sum()), 2),
            "roi_ci95_pct": [round(100 * float(v), 2) for v in np.quantile(boots, [0.025, 0.975])]}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], sys.argv[2], *(sys.argv[3:4]), **({"min_edge": float(sys.argv[4])} if len(sys.argv) > 4 else {})), indent=1))
