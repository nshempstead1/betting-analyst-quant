"""One-time scoring of claude_v1 against the current models on the shared cohort.

Fixed before running:
- The model and its settings were chosen on the first 45% of games only.
- Same rows, same refit points and same training rows as the shared lab.
- Primary test: log loss of the home-win probability, claude_v1 minus the current model.
- Secondary: margin error, total error, and a plain 50/50 average of the two models.
- NFL only: comparison with the closing line.

    PYTHONPATH=.:src python <this file> NFL NBA NHL NCAAB
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import betting_analyst.model_lab as lab
from research.providers.claude.evaluation.oos_export import (
    FINAL, WARMUP_FRAC, brier_vec, export_oos, load_config, log_loss_vec, sha256_file, week_clusters,
)
from research.providers.claude.evaluation.stats import calibration_line, clustered_paired_bootstrap, market_add_value
from research.providers.claude.models.game_model import FEATURE_CONFIG, ClaudeGameModel
from research.providers.claude.models.tune_ratings import load_games

OUT = Path(__file__).with_name("results.json")
MC_SIMS = 4000


def incumbent(sport: str, df: pd.DataFrame) -> pd.DataFrame:
    preds: list[pd.DataFrame] = []
    original = lab.ConfigurableEnsemble.predict_frame

    def recording(self, frame):
        res = original(self, frame)
        preds.append(res.assign(game_id=frame["game_id"].to_numpy())[["game_id", "pred_margin_home", "pred_total"]])
        return res

    lab.ConfigurableEnsemble.predict_frame = recording
    try:
        frame, _ = export_oos(df, load_config(f"configs/models/{FEATURE_CONFIG[sport]}.json"), mc_sims=MC_SIMS)
    finally:
        lab.ConfigurableEnsemble.predict_frame = original
    return frame.merge(pd.concat(preds).drop_duplicates("game_id", keep="last"), on="game_id", validate="one_to_one")


def walk_forward(sport: str, df: pd.DataFrame) -> pd.DataFrame:
    model = ClaudeGameModel(sport)
    work = model.prepare(df)
    n = len(work)
    start = max(300, int(n * WARMUP_FRAC))
    step = max(100, (n - start) // 6)
    parts = []
    for cut in range(start, n, step):
        model.fit(work.iloc[:cut])
        te = work.iloc[cut : min(n, cut + step)]
        p = model.predict(te).assign(game_id=te["game_id"])
        if sport == "NFL":
            p["cover"] = [model.cover_prob(m, q, l) for m, q, l in zip(p["margin"], p["p_home"], te["market_spread_home"])]
            p["over"] = [model.over_prob(t, l) for t, l in zip(p["total"], te["market_total"])]
        parts.append(p)
    return pd.concat(parts)


def score(sport: str) -> dict:
    t0 = time.time()
    df = load_games(sport)
    inc = incumbent(sport, df)
    ours = inc[["game_id"]].merge(walk_forward(sport, df), on="game_id", validate="one_to_one")
    g = inc[["game_id"]].merge(df, on="game_id", validate="one_to_one")
    y, weeks = g["home_win"].to_numpy(), week_clusters(g["game_date"])
    boot = lambda d: clustered_paired_bootstrap(np.asarray(d, dtype=float), weeks)  # noqa: E731
    p, q = ours["p_home"].to_numpy(), inc[FINAL].to_numpy()
    both = (p + q) / 2
    lp, lq, lb = (log_loss_vec(v, y) for v in (p, q, both))
    margin, total = g["margin_home"], g["total_points"]
    res = {
        "games": len(g),
        "data_sha256": sha256_file(f"data/cache/{sport.lower()}_games.csv"),
        "log_loss": {"claude_v1": round(float(lp.mean()), 5), "current": round(float(lq.mean()), 5), "average": round(float(lb.mean()), 5)},
        "brier": {"claude_v1": round(float(brier_vec(p, y).mean()), 5), "current": round(float(brier_vec(q, y).mean()), 5)},
        "accuracy": {"claude_v1": round(float(((p > 0.5) == y).mean()), 4), "current": round(float(((q > 0.5) == y).mean()), 4)},
        "calibration": calibration_line(p, y),
        "PRIMARY_log_loss_claude_minus_current": boot(lp - lq),
        "log_loss_average_minus_current": boot(lb - lq),
        "margin_mae": {"claude_v1": round(float((margin - ours["margin"]).abs().mean()), 3), "current": round(float((margin - inc["pred_margin_home"]).abs().mean()), 3)},
        "total_mae": {"claude_v1": round(float((total - ours["total"]).abs().mean()), 3), "current": round(float((total - inc["pred_total"]).abs().mean()), 3)},
        "margin_error_claude_minus_current": boot((margin - ours["margin"]).abs() - (margin - inc["pred_margin_home"]).abs()),
        "total_error_claude_minus_current": boot((total - ours["total"]).abs() - (total - inc["pred_total"]).abs()),
    }
    if sport == "NFL":
        mkt = g["market_fair_prob_home"].to_numpy()
        line_m, line_t = -g["market_spread_home"], g["market_total"]
        cover, over = np.sign(margin - line_m), np.sign(total - line_t)
        a, b = (cover != 0).to_numpy(), (over != 0).to_numpy()
        res["vs_closing_line"] = {
            "line_log_loss": round(float(log_loss_vec(mkt, y).mean()), 5),
            "log_loss": boot(lp - log_loss_vec(mkt, y)),
            "margin_error": boot((margin - ours["margin"]).abs() - (margin - line_m).abs()),
            "total_error": boot((total - ours["total"]).abs() - (total - line_t).abs()),
            "add_value": market_add_value(p, mkt, y, weeks),
            "cover_log_loss_minus_coin": boot_sub(log_loss_vec(ours["cover"].to_numpy()[a], (cover[a] > 0).to_numpy().astype(int)) - np.log(2), weeks[a]),
            "over_log_loss_minus_coin": boot_sub(log_loss_vec(ours["over"].to_numpy()[b], (over[b] > 0).to_numpy().astype(int)) - np.log(2), weeks[b]),
        }
    res["runtime_sec"] = round(time.time() - t0, 1)
    if os.environ.get("CLAUDE_OOS_DIR"):  # optional per-game dump for diagnostics
        ours.assign(game_date=g["game_date"], home_win=y, current=q).to_csv(Path(os.environ["CLAUDE_OOS_DIR"]) / f"claude_v1_{sport.lower()}_oos.csv", index=False)
    return res


def boot_sub(d: np.ndarray, weeks: np.ndarray) -> dict:
    return clustered_paired_bootstrap(d, weeks)


if __name__ == "__main__":
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for sport in sys.argv[1:]:
        if sport in out:
            sys.exit(f"{sport} was already scored; the test is one-time.")
        out[sport] = score(sport)
        OUT.write_text(json.dumps(out, indent=2) + "\n")
        print(sport, json.dumps(out[sport], indent=1), flush=True)
