"""Fit the claude_v3 weights on games before November 2025, then score it once on later games. See RULES.md.

    PYTHONPATH=.:src python <this file> <data dir>
"""

import gzip
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from research.providers.claude.evaluation.oos_export import log_loss_vec, week_clusters
from research.providers.claude.evaluation.stats import clustered_paired_bootstrap

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location("pm", HERE.parent.parent / "2026-12-16-polymarket-backtest" / "run.py")
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)
SPLIT, SPORTS = "2025-11-01", ("NBA", "NFL", "NHL", "NCAAB")


def lo(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def blend(model, line, w):
    return 1 / (1 + np.exp(-(lo(line) + w * (lo(model) - lo(line)))))


def fit_weight(d: pd.DataFrame) -> dict:
    y, a, b, weeks = d["home_win"].to_numpy(float), d["p_home"].to_numpy(), d["market_fair_prob_home"].to_numpy(), week_clusters(d["game_date"])

    def best(i) -> float:
        return float(minimize_scalar(lambda w: log_loss_vec(blend(a[i], b[i], w), y[i]).mean(), bounds=(-2, 3), method="bounded").x)

    groups, rng = [np.flatnonzero(weeks == k) for k in np.unique(weeks)], np.random.default_rng(7)
    sims = [best(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])) for _ in range(500)]
    w, se = best(np.arange(len(y))), float(np.std(sims))
    return {"games": len(d), "raw": round(w, 4), "se": round(se, 4), "weight": round(max(0.0, w - se**2 / w) if w > 0 else 0.0, 4)}


def prices_at_start(markets: dict, data: Path) -> None:
    want = {s.encode(): v | {"last": []} for s, v in markets.items()}
    for f in pm.trade_files(data):
        with gzip.open(f, "rb") as h:
            for raw in h:
                p = raw.rstrip().split(b",")
                v = want.get(p[1])
                if v is not None and 0 < v["start"] - datetime.fromisoformat(p[0].decode()).timestamp() <= 900:
                    v["last"].append(float(p[2]))
    markets.clear()
    for s, v in want.items():
        t = v.pop("last")[-10:]
        if len(t) >= 3 and max(t) - min(t) <= 0.06 + 1e-9:
            buy, sell = max(max(t), t[-1] + 0.01), min(min(t), t[-1] - 0.01)
            if buy <= 0.98 and sell >= 0.02:
                markets[s.decode()] = v | {"mid": (max(t) + min(t)) / 2, "ask": {"YES": buy, "NO": 1 - sell}}


def main(data: Path) -> None:
    out_path = HERE.with_name("results.json")
    if out_path.exists():
        sys.exit("Already scored once.")
    res, slugs, pooled = {}, pm.all_slugs(data), []
    for sp in SPORTS:
        old = pd.read_pickle(data / "v3" / f"diag_{sp}.pkl")
        assert old["game_date"].max() < SPLIT
        fit = fit_weight(old)
        games = pm.load_sport(sp, data)
        saved = pd.read_csv((data if sp == "NFL" else data / "v2") / f"claude_v1_{sp.lower()}_oos.csv", dtype={"game_id": str})
        g = games.drop_duplicates("gid").set_index("gid").join(saved.set_index("game_id")["p_home"], how="inner")
        g = g[(g["game_date"] >= SPLIT) & g["market_fair_prob_home"].notna()].sort_values("game_date")
        y, weeks = g["home_win"].to_numpy(float), week_clusters(g["game_date"])
        g["v3"] = blend(g["p_home"], g["market_fair_prob_home"], fit["weight"])
        ll = {k: log_loss_vec(g[c].to_numpy(), y) for k, c in (("claude_v2", "p_home"), ("claude_v3", "v3"), ("line", "market_fair_prob_home"))}
        markets, _ = pm.match(sp, games, slugs)
        markets = {k: v for k, v in markets.items() if v["kind"] == "ML"}
        prices_at_start(markets, data)
        rows = []
        for v in markets.values():
            if v["gid"] not in g.index:
                continue
            r = g.loc[v["gid"]]
            for side in ("YES", "NO"):
                home = v["first_is_home"] == (side == "YES")
                ask = v["ask"][side]
                cost = ask + pm.THETA * ask * (1 - ask)
                rows.append({"sport": sp, "gid": v["gid"], "game_date": r["game_date"], "side": side, "won": float(r["home_win"] == (1 if home else 0)), "cost": cost, "mid": v["mid"] if side == "YES" else 1 - v["mid"],
                             **{k: r[c] if home else 1 - r[c] for k, c in (("claude_v2", "p_home"), ("claude_v3", "v3"))}})
        b = pd.DataFrame(rows)
        b["profit"] = b["won"] - b["cost"]
        pooled.append(b)
        res[sp] = {"weight_fit_before_nov_2025": fit, "games": len(g), "log_loss": {k: round(float(v.mean()), 5) for k, v in ll.items()},
                   "v3_minus_v2": clustered_paired_bootstrap(ll["claude_v3"] - ll["claude_v2"], weeks), "v3_minus_line": clustered_paired_bootstrap(ll["claude_v3"] - ll["line"], weeks),
                   "polymarket_games": len(b) // 2, "typical_gap_to_polymarket": {k: round(float((b[k] - b["mid"]).abs().mean()), 4) for k in ("claude_v2", "claude_v3")},
                   "taker_at_start": {k: {f"edge_over_{int(100 * e)}c": pm.returns(b[b[k] - b["cost"] > e]) for e in (0, 0.01, 0.02)} for k in ("claude_v2", "claude_v3")}}
        print(sp, json.dumps(res[sp]), flush=True)
    b = pd.concat(pooled).sort_values("game_date")
    b.to_csv(data / "v3" / "bets.csv", index=False)
    res["ALL"] = {"taker_at_start": {k: {f"edge_over_{int(100 * e)}c": pm.returns(b[b[k] - b["cost"] > e]) for e in (0, 0.01, 0.02)} for k in ("claude_v2", "claude_v3")}}
    print("ALL", json.dumps(res["ALL"]))
    out_path.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
