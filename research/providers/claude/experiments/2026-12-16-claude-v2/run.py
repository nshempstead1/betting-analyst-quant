"""One-time scoring of claude_v2 (claude_v1 plus EARLIER closing lines) on the shared cohort.

Fixed before running:
- The change and its settings were chosen on the first 45% of games only. No sport-specific choices.
- Same rows, refit points and training rows as claude_v1. The NFL is unchanged, so it is not rerun.
- Primary: log loss of claude_v2 minus claude_v1. It replaces claude_v1 in a sport only if the
  95% interval is entirely below zero.
- Secondary: against the closing and opening moneyline, margin and total error, and one-unit bets
  at the opening moneyline whenever the model shows at least 3% expected value.

    PYTHONPATH=.:src python <this file> <claude_v1 predictions dir> <odds dir> NBA NHL NCAAB
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.providers.claude.evaluation.oos_export import WARMUP_FRAC, brier_vec, log_loss_vec, week_clusters
from research.providers.claude.evaluation.stats import calibration_line, clustered_paired_bootstrap
from research.providers.claude.models.game_model import ClaudeGameModel
from research.providers.claude.models.tune_ratings import load_games

HERE = Path(__file__).resolve()
OUT = HERE.with_name("results.json")
spec = importlib.util.spec_from_file_location("market_test", HERE.parents[1] / "2026-12-16-claude-v1-vs-market" / "run.py")
market = importlib.util.module_from_spec(spec)
spec.loader.exec_module(market)


def walk_forward(sport: str, df: pd.DataFrame) -> pd.DataFrame:
    model = ClaudeGameModel(sport, past_lines=True)
    work, n = model.prepare(df), len(df)
    start = max(300, int(n * WARMUP_FRAC))
    step = max(100, (n - start) // 6)
    parts = []
    for cut in range(start, n, step):
        model.fit(work.iloc[:cut])
        te = work.iloc[cut : min(n, cut + step)]
        parts.append(model.predict(te).assign(game_id=te["game_id"].astype(str)))
    return pd.concat(parts)


def score(sport: str, v1_dir: Path, odds: Path, keep: Path) -> dict:
    df = load_games(sport)
    old = pd.read_csv(v1_dir / f"claude_v1_{sport.lower()}_oos.csv", dtype={"game_id": str})
    new = old[["game_id"]].merge(walk_forward(sport, df), on="game_id", validate="one_to_one")
    g = old[["game_id"]].merge(df.assign(game_id=df["game_id"].astype(str)), on="game_id", validate="one_to_one")
    y, weeks = g["home_win"].to_numpy(), week_clusters(g["game_date"])
    boot = lambda d: clustered_paired_bootstrap(np.asarray(d, dtype=float), weeks)  # noqa: E731
    err = lambda f, c, a: (g[a] - f[c]).abs()  # noqa: E731
    a, b = log_loss_vec(new["p_home"].to_numpy(), y), log_loss_vec(old["p_home"].to_numpy(), y)
    res = {"games": len(g), "log_loss": {"claude_v2": round(float(a.mean()), 5), "claude_v1": round(float(b.mean()), 5)},
           "brier": {"claude_v2": round(float(brier_vec(new["p_home"].to_numpy(), y).mean()), 5), "claude_v1": round(float(brier_vec(old["p_home"].to_numpy(), y).mean()), 5)},
           "PRIMARY_v2_minus_v1": boot(a - b), "calibration": calibration_line(new["p_home"].to_numpy(), y)}
    for name, actual in (("margin", "margin_home"), ("total", "total_points")):
        res[f"{name}_error"] = {"claude_v2": round(float(err(new, name, actual).mean()), 3), "claude_v1": round(float(err(old, name, actual).mean()), 3),
                                "v2_minus_v1": boot(err(new, name, actual) - err(old, name, actual))}
    new.assign(game_date=g["game_date"], home_win=y, current=old["current"]).to_csv(keep / f"claude_v1_{sport.lower()}_oos.csv", index=False)
    res["vs_market"] = market.score(sport, odds, keep)  # its "claude_v1" key means the model under test
    return res


if __name__ == "__main__":
    v1_dir, odds_dir = Path(sys.argv[1]), Path(sys.argv[2])
    keep_dir = v1_dir / "v2"
    keep_dir.mkdir(exist_ok=True)
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for sp in sys.argv[3:]:
        if sp in out:
            sys.exit(f"{sp} was already scored; the test is one-time.")
        out[sp] = score(sp, v1_dir, odds_dir, keep_dir)
        OUT.write_text(json.dumps(out, indent=2) + "\n")
        print(sp, "done", flush=True)
