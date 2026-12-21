"""Independent check of time-matched sportsbook estimates on saved pregame comparisons."""

import json
import re
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
from betting_analyst.ev_scanner import TEAM_NAME_TO_ABBR

from pricing import buy

root = Path("/var/lib/edge-comparison")


def clean(s):
    s = (
        unicodedata.normalize("NFKD", s)
        .encode("ascii", "ignore")
        .decode()
        .lower()
        .strip()
    )
    return re.sub("[^a-z0-9]", "", re.sub(r"\bstate\b", "st", s))


def code(s, name):
    return clean(TEAM_NAME_TO_ABBR.get(s, {}).get(name.lower(), name))


def implied(v):
    return 100 / (v + 100) if v > 0 else v / (v - 100)


def books():
    quotes = defaultdict(list)
    for f in sorted(
        Path("/opt/quant-lab-v2/data/forward_tape/pinnacle").glob("20*/*.jsonl")
    ):
        for ln in f.open():
            row = json.loads(ln)
            t = datetime.fromisoformat(row["captured_utc"])
            sp = row["sport"]
            teams = {}
            for m in row["matchups"]:
                if m.get("isLive") or not m.get("startTime"):
                    continue
                parts = {
                    r["alignment"]: code(sp, r["name"])
                    for r in m["participants"]
                    if r.get("alignment") in ("away", "home")
                }
                if len(parts) != 2:
                    continue
                start = datetime.fromisoformat(m["startTime"])
                if t < start:
                    teams[m["id"]] = (parts["away"], parts["home"], start)
            for m in row["markets_p0"]:
                if (
                    m.get("matchupId") not in teams
                    or m.get("status") != "open"
                    or m.get("period") != 0
                    or m.get("side") is not None
                ):
                    continue
                kind = {"moneyline": "ML", "total": "TOTAL", "spread": "SPREAD"}.get(
                    m.get("type")
                )
                if not kind:
                    continue
                p = {v.get("designation"): v for v in m.get("prices", [])}
                a, b = ("over", "under") if kind == "TOTAL" else ("away", "home")
                if set(p) != {a, b} or not p[a].get("price") or not p[b].get("price"):
                    continue
                line = p[a].get("points") if kind != "ML" else None
                if kind != "ML" and (
                    line is None
                    or p[b].get("points") != (-line if kind == "SPREAD" else line)
                ):
                    continue
                away, home, start = teams[m["matchupId"]]
                pa, pb = (implied(p[k]["price"]) for k in (a, b))
                quotes[sp, away, home, kind, line].append((start, t, pa / (pa + pb)))
    return quotes


def main():
    q = books()
    h = json.loads((root / "history.json").read_text())
    out = []
    for s in ["NFL", "NHL", "NBA", "NCAAB", "NCAAF"]:
        data = pd.read_csv(
            root / "cache" / (s.lower() + "_games.csv"),
            usecols=["game_date", "away_team", "home_team", "away_score", "home_score"],
        ).dropna()
        data = data.drop_duplicates(
            ["game_date", "away_team", "home_team"], keep=False
        ).set_index(["game_date", "away_team", "home_team"])
        for g in h.values():
            if g["sport"] != s or not g.get("teams"):
                continue
            key = (g["date"], *g["teams"])
            if key not in data.index:
                continue
            result = data.loc[key]
            kind = g["market_type"]
            line = g["line"]
            a, hp = result.away_score, result.home_score
            margin = a + hp - line if kind == "TOTAL" else a - hp + (line or 0)
            if margin == 0 or a == hp:
                continue
            start = datetime.fromisoformat(g["start"])
            stamp = datetime.fromisoformat(g.get("checked", g["captured"]))
            if not stamp <= datetime.fromisoformat(g["captured"]) < start:
                continue
            if (
                not g.get("ask")
                or not g.get("bid")
                or not 0 < g["ask"] - g["bid"] <= 0.080001
            ):
                continue
            match = [
                (t, p)
                for dt, t, p in q[s, *map(clean, g["teams"]), kind, line]
                if abs((dt - start).total_seconds()) <= 900
                and 0 <= (stamp - t).total_seconds() <= 2100
            ]
            if not match:
                continue
            dt, p = max(match)
            if len({v for t, v in match if t == dt}) > 1:
                continue
            codex = g["probabilities"]["codex"]
            mid = (g["ask"] + g["bid"]) / 2
            out.append(
                {
                    "event": str(key),
                    "sport": s,
                    "kind": kind,
                    "date": g["date"],
                    "bid": g["bid"],
                    "ask": g["ask"],
                    "win": int(margin > 0),
                    "mid": mid,
                    "worker": codex,
                    "sharp": p,
                    "blend": 0.8 * p + 0.2 * codex,
                }
            )
    d = pd.DataFrame(out)
    print(d.groupby(["sport", "kind"]).size())
    rows = []
    for sport, g in [("All", d), *list(d.groupby("sport"))]:
        for m in ("worker", "sharp", "blend"):
            fills = []
            stressed = []
            games = defaultdict(list)
            for r in g.itertuples():
                p = getattr(r, m)
                yes = p > r.mid
                price = r.ask if yes else 1 - r.bid
                if not 0.12 <= price <= 0.88:
                    continue
                t = buy(price, r.win == yes)
                if (p if yes else 1 - p) - price - float(
                    t["fee"] / t["quantity"]
                ) < 0.02 - 1e-9:
                    continue
                fills.append(t)
                games[r.event].append(t)
                stressed.append(buy(round(price + 0.02, 6), r.win == yes))
            best = max(
                games, key=lambda k: sum(v["net"] for v in games[k]), default=None
            )
            remaining = [v for k, group in games.items() if k != best for v in group]

            def roi(items):
                return (
                    float(sum(f["net"] for f in items) / sum(f["spent"] for f in items))
                    if items
                    else None
                )

            rows.append(
                {
                    "sport": sport,
                    "model": m,
                    "lines": len(g),
                    "priced": len(fills),
                    "games": len(games),
                    "stress": roi(stressed),
                    "without_best_game": roi(remaining),
                    "roi": float(
                        sum(f["net"] for f in fills) / sum(f["spent"] for f in fills)
                    )
                    if fills
                    else None,
                    "brier_gap": ((g[m] - g.win) ** 2 - (g.mid - g.win) ** 2).mean(),
                }
            )
    r = pd.DataFrame(rows)
    print(r.round(4).to_string(index=False))
    r.to_csv("reference.csv", index=False)


if __name__ == "__main__":
    main()
