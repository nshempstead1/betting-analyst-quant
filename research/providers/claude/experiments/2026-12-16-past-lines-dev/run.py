"""Older games only: does learning from EARLIER closing lines help NBA, NHL and college?

results.json was produced before the option was built into the model; this is the same test using it.

    PYTHONPATH=.:src python <this file> NBA
"""

import json
import sys

import numpy as np
import pandas as pd

from research.providers.claude.evaluation.oos_export import log_loss_vec, week_clusters
from research.providers.claude.evaluation.stats import clustered_paired_bootstrap
from research.providers.claude.models.dev_check import dev_frame
from research.providers.claude.models.game_model import ClaudeGameModel


def run(sport: str, dev: pd.DataFrame, past_lines: bool, folds: int = 4) -> pd.DataFrame:
    m = ClaudeGameModel(sport, past_lines=past_lines)
    w, n = m.prepare(dev), len(dev)
    edges = np.linspace(n // 2, n, folds + 1).astype(int)
    return pd.concat([m.fit(w.iloc[:a]).predict(w.iloc[a:b]) for a, b in zip(edges[:-1], edges[1:])])


if __name__ == "__main__":
    sport = sys.argv[1]
    dev = dev_frame(sport)
    old, new = run(sport, dev, False), run(sport, dev, True)
    g = dev.loc[old.index]
    ok = ((g.home_prior_games >= 4) & (g.away_prior_games >= 4) & g.market_fair_prob_home.notna()).to_numpy()
    y, weeks = g.home_win.to_numpy()[ok], week_clusters(g.game_date[ok])
    a, b = (log_loss_vec(p.p_home.to_numpy()[ok], y) for p in (new, old))
    print(json.dumps({"n": int(ok.sum()), "now": round(float(b.mean()), 5), "with_past_lines": round(float(a.mean()), 5),
                      "change": clustered_paired_bootstrap(np.asarray(a - b), weeks)}))
