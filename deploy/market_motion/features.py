"""Strict pregame inputs for historical Kalshi contracts. Away or over is positive."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SPORTS = ["NFL", "NBA", "NHL", "NCAAB", "NCAAF"]


def read_quotes(row):
    path = Path("bars", row.ticker + ".json")
    if not path.exists():
        return {}
    bars = json.loads(path.read_text())
    inv = row.kind == "ml" or (row.kind == "spread" and row.line > 0)
    pts = {}
    for k, (bid, ask, vol) in bars.items():
        if not bid or not ask or not 0 < float(bid) < float(ask) < 1:
            continue
        b, a = float(bid), float(ask)
        if inv:
            b, a = 1 - a, 1 - b
        pts[int(k)] = (b, a, float(vol or 0))
    prior = min((k for k in pts if 60 <= k <= 65), default=None)
    if prior is None:
        return {}
    b, a, _ = pts[prior]
    if a - b > 0.080001:
        return {}
    mid = (a + b) / 2
    out = {
        "quote_age": prior - 60,
        "bid60": b,
        "ask60": a,
        "mid60": mid,
        "width": a - b,
    }
    for start in (90, 75, 65):
        sample = [pts[k] for k in sorted(pts, reverse=True) if 60 <= k <= start]
        mids = np.array([(u + v) / 2 for u, v, _ in sample])
        out["move" + str(start)] = mid - mids[0]
        out["range" + str(start)] = np.ptp(mids)
        out["volume" + str(start)] = np.log1p(sum(q[2] for q in sample))
        out["changes" + str(start)] = np.count_nonzero(np.diff(mids))
        out["n" + str(start)] = len(sample)
    for t in [59, 58, 15]:
        if t in pts:
            out[f"bid{t}"], out[f"ask{t}"] = pts[t][:2]
    return out


def prepare():
    d = pd.read_parquet("../core/next/predictions.parquet")
    keys = ["sport", "game_id", "kind", "line"]
    x = d[d.venue == "Kalshi quotes"][
        keys
        + ["key", "day", "start", "ticker", "end", "worker", "hybrid", "win", "away"]
    ].copy()
    pm = d[d.venue == "PM prints"][keys + ["t60", "p60", "p360", "q60", "q360", "n60"]]
    x = x.merge(pm, on=keys, how="left", validate="1:1")
    assert (
        x.start - pd.to_datetime(x.end, unit="s", utc=True)
    ).dt.total_seconds().min() >= 3600
    frames = []
    for s in SPORTS:
        past = pd.read_csv(
            f"../../r3/results/{s}/data.csv", dtype={"game_id": str}
        ).copy()
        past["sport"] = s
        past["experience"] = np.log1p(past.away_prior_games) - np.log1p(
            past.home_prior_games
        )
        for col, target in [
            ("rot_missed_pts_pre", "absent"),
            ("goalie_gsax_pre", "goalie"),
            ("qb_value_pre", "qb"),
        ]:
            if "home_" + col in past:
                past[target] = past["away_" + col] - past["home_" + col]
        frames.append(
            past.reindex(
                columns=[
                    "sport",
                    "game_id",
                    "game_date",
                    "neutral_site",
                    "elo_prob_home",
                    "rest_diff_home",
                    "ridge_total_exp",
                    "ridge_margin_home",
                    "experience",
                    "absent",
                    "goalie",
                    "qb",
                ]
            )
        )
    x = x.merge(pd.concat(frames), on=["sport", "game_id"], validate="m:1", how="left")
    assert (x.day == x.game_date).all()
    x = (
        pd.concat([x, pd.DataFrame([read_quotes(r) for r in x.itertuples()])], axis=1)
        .dropna(subset=["mid60"])
        .copy()
    )
    x["age"] = (x.start - x.t60).dt.total_seconds() / 60 - 60
    assert x.age.dropna().between(0, 30).all()
    x["external"] = x.p60 - x.mid60
    x["trend"] = x.p60 - x.p360
    x["liquidity"] = np.log1p(x.q60)
    x["known"] = x.p60.notna().astype(int)
    x["disagree"] = x.worker - x.mid60
    x["hybrid_gap"] = x.hybrid - x.mid60
    x["fav"] = x.mid60 - 0.5
    x["tail"] = x.fav**3
    x["rest"] = -x.rest_diff_home.clip(-7, 7)
    x["elo"] = 0.5 - x.elo_prob_home
    scale = x.sport.map({"NFL": 14, "NBA": 13, "NCAAB": 12, "NCAAF": 17, "NHL": 2})
    x["matchup"] = (
        np.where(
            x.kind == "total", x.ridge_total_exp - x.line, x.line - x.ridge_margin_home
        )
        / scale
    )
    x["strength"] = np.where(x.kind == "total", x.elo.abs(), x.elo)
    x["traded"] = x.volume65 - x.volume90
    x["pressure"] = x.move65 * x.volume65
    x["reversal"] = x.move90 - x.move65
    x["widthmove"] = x.move90 * x.width
    x["event_side"] = x.kind + "_" + x.sport
    x.to_parquet("inputs.parquet", index=False)
    print(
        x.groupby("kind").agg(
            n=("key", "size"), cross=("known", "sum"), later=("bid59", "count")
        )
    )


if __name__ == "__main__":
    prepare()
