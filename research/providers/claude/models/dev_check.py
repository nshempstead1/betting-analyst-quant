"""Development check. Uses the first 45% of games only; the scoring cohort is never read.

    PYTHONPATH=.:src python research/providers/claude/models/dev_check.py NFL alpha=300 ...
"""

import json
import sys

import numpy as np
import pandas as pd

from betting_analyst.model_lab import ConfigurableEnsemble
from research.providers.claude.evaluation.oos_export import brier_vec, log_loss_vec
from research.providers.claude.models.game_model import FEATURE_CONFIG, ClaudeGameModel
from research.providers.claude.models.tune_ratings import load_games


def dev_frame(sport: str) -> pd.DataFrame:
    df = load_games(sport)
    return df.iloc[: max(300, int(0.45 * len(df)))].copy()


def dev_run(sport: str, incumbent: bool = False, folds: int = 4, prepared: pd.DataFrame | None = None, **kw) -> dict:
    m = ClaudeGameModel(sport, **kw)
    dev = dev_frame(sport)
    work = m.prepare(dev) if prepared is None else prepared
    n = len(work)
    edges = np.linspace(int(0.5 * n), n, folds + 1).astype(int)
    parts, inc = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m.fit(work.iloc[:a])
        parts.append(m.predict(work.iloc[a:b]).join(m._views(work.iloc[a:b])))
        if incumbent:
            cfg = json.loads(open(f"configs/models/{FEATURE_CONFIG[sport]}.json").read())
            e = ConfigurableEnsemble(cfg).fit(dev.iloc[:a])
            inc.append(e.predict_frame(dev.iloc[a:b]))
    p = pd.concat(parts)
    ok = (work.loc[p.index, "home_prior_games"] >= 4) & (work.loc[p.index, "away_prior_games"] >= 4)
    p, g = p[ok], work.loc[p.index][ok]
    y = g["home_win"].to_numpy()
    out = {"n": len(p), "ll": log_loss_vec(p.p_home, y).mean(), "brier": brier_vec(p.p_home, y).mean(),
           "margin_mae": (g.margin_home - p.margin).abs().mean(), "total_mae": (g.total_points - p.total).abs().mean(),
           "core_margin_mae": (g.margin_home - p.m_core).abs().mean(), "core_total_mae": (g.total_points - p.t_core).abs().mean(),
           "w": m.weights.round(2).tolist(), "mw": m.m_weights.round(2).tolist(), "tw": m.t_weights.round(2).tolist(), "slope": round(m.slope, 2)}
    if incumbent:
        q = pd.concat(inc)[ok]
        out["inc_ll"] = log_loss_vec(q.prob_ensemble, y).mean()
        out["inc_margin_mae"], out["inc_total_mae"] = (g.margin_home - q.pred_margin_home).abs().mean(), (g.total_points - q.pred_total).abs().mean()
        out["avg_ll"] = log_loss_vec((p.p_home + q.prob_ensemble) / 2, y).mean()
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in out.items()}


if __name__ == "__main__":
    kw = {k: float(v) for k, v in (a.split("=") for a in sys.argv[2:])}
    print(sys.argv[1], json.dumps(dev_run(sys.argv[1], incumbent=True, **kw)))
