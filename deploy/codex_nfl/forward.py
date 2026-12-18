"""Nightly public schedule refresh. Store forecasts before kickoff and grade only recorded pairs."""

import io
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build


def slug(g):
    def norm(t):
        return {"LA": "lar", "JAC": "jax"}.get(t, t.lower())

    return "aec-nfl-" + norm(g.away_team) + "-" + norm(g.home_team) + "-" + g.gameday


def forecasts(d, now):
    today = now.date().isoformat()
    history = d[(d.gameday < today) & d.home_score.notna() & d.away_score.notna()]
    future = d[
        (d.gameday >= today)
        & (d.gameday <= (now + pd.Timedelta(days=9)).date().isoformat())
        & d.home_score.isna()
    ].copy()
    if future.empty:
        return {}
    # Group pending fixtures on one date so placeholder outcomes cannot update any forecast.
    future["original_day"] = future.gameday
    future["gameday"] = today
    future["home_score"] = 1
    future["away_score"] = 0
    r = build(pd.concat([history, future], ignore_index=True), today, True)
    p = r.set_index("game_id").form
    return {
        slug(g): float(p[g.game_id])
        for g in d[d.game_id.isin(future.game_id)].itertuples()
        if np.isfinite(p[g.game_id])
    }


def assess(rows, winners):
    outcomes = {"codex": [], "ensemble": []}
    for slug_id, outcome in winners.items():
        candidates = []
        for r in rows.get(slug_id, []):
            obs = pd.Timestamp(r["observed"])
            lead = (pd.Timestamp(r["start"]) - obs).total_seconds()
            if (
                not r.get("exchange")
                or not 0 <= (obs - pd.Timestamp(r["exchange"])).total_seconds() <= 120
            ):
                continue
            if not 0 <= (obs - pd.Timestamp(r["modelTime"])).total_seconds() <= 3600:
                continue
            if r.get("codex") is None or r.get("form") is None:
                continue
            candidates.append((lead, r))
        first = next((r for t, r in candidates if 3540 < t <= 3600), None)
        second = next((r for t, r in candidates if 3480 < t <= 3540), None)
        if not first or not second or first["start"] != second["start"]:
            continue

        def cost(price):
            return price + np.ceil(6.95 * price * (1 - price) - 1e-9) / 100

        for name, p in [
            ("codex", first["codex"]),
            ("ensemble", 0.6 * first["codex"] + 0.4 * first["form"]),
        ]:
            away = p > (first["bestBid"] + first["bestAsk"]) / 2

            def offer(r, away=away):
                return (
                    (r["bestAsk"], r["askSize"])
                    if away
                    else (1 - r["bestBid"], r["bidSize"])
                )

            a, qty = offer(first)
            b, size = offer(second)
            if min(qty, size) < 1 or (p if away else 1 - p) - cost(a) < 0.02 - 1e-9:
                continue
            outcomes[name].append((cost(b), int(away == outcome)))
    return {
        k: {
            "priced": len(v),
            "roi": sum(y for c, y in v) / sum(c for c, y in v) - 1 if v else None,
        }
        for k, v in outcomes.items()
    }


def main():
    now = datetime.now(UTC)
    data = subprocess.check_output(
        [
            "/usr/bin/curl",
            "-q",
            "-fsS",
            "--max-time",
            "30",
            "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv",
        ]
    )
    d = pd.read_csv(io.BytesIO(data))
    p = forecasts(d, now)
    assert all(0 < x < 1 for x in p.values())
    results = {
        slug(g): g.away_score > g.home_score
        for g in d.dropna(subset=["home_score", "away_score"]).itertuples()
        if g.home_score != g.away_score and g.gameday < now.date().isoformat()
    }
    rows = {}
    for path in sorted(Path(".").glob("20*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            rows.setdefault(r["slug"], []).append(r)
    for name, obj in [
        ("form", p),
        (
            "report",
            {
                "asof": now.isoformat(),
                "markets": len(rows),
                "scores": assess(rows, results),
            },
        ),
    ]:
        tmp = Path(name + ".tmp")
        tmp.write_text(json.dumps(obj, allow_nan=False))
        os.replace(tmp, name + ".json")
    print("forecasts", len(p), "recorded", len(rows))


if __name__ == "__main__":
    main()
