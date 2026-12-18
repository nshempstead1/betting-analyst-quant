"""NFL schedule-only rolling challengers. Prices never enter team ratings."""

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression


def build(s, asof="2026-12-14", live=False):
    d = (
        s[s.home_score.notna() & s.away_score.notna() & (s.gameday <= asof)]
        .sort_values("gameday")
        .copy()
    )
    teams = defaultdict(lambda: np.zeros(4))
    features = {}
    season = None
    for day, g in d.groupby("gameday"):
        if g.season.iloc[0] != season:
            season = g.season.iloc[0]
            for t in teams.values():
                t *= 0.67
        updates = []
        for r in g.itertuples():
            a, h = [
                teams[{"STL": "LA", "OAK": "LV", "SD": "LAC"}.get(t, t)]
                for t in (r.away_team, r.home_team)
            ]
            home = int(r.location != "Neutral")
            elo = expit((a[0] - h[0] - 45 * home) * np.log(10) / 400)
            rest = np.clip(r.away_rest - r.home_rest, -7, 7)
            features[r.game_id] = [
                logit(elo),
                home,
                rest,
                *list(a[1:] - h[1:]),
                int(r.div_game) * logit(elo),
            ]
            margin = r.away_score - r.home_score
            surprise = (1 if margin > 0 else 0 if margin < 0 else 0.5) - elo
            adj = np.clip(margin, -28, 28) + h[1] - a[1] + 2 * home
            updates.append((a, h, 20 * surprise, adj, margin))
        for a, h, delta, adj, margin in updates:
            a[:2] += [delta, 0.095 * adj]
            h[:2] -= [delta, 0.095 * adj]
            for t, sign in [(a, 1), (h, -1)]:
                t[2:] = t[2:] * [0.8, 0.94] + np.clip(
                    sign * margin, -24, 24
                ) * np.array([0.2, 0.06])
    d = d[d.home_score != d.away_score].copy()
    x = np.array([features[k] for k in d.game_id])
    d["elo"] = expit(x[:, 0])
    d["win"] = (d.away_score > d.home_score).astype(int)
    for year in sorted(d.season.unique())[-2:] if live else range(2006, 2027):
        tr = (d.season < year) & (d.season >= year - 10)
        te = d.season == year
        if te.any():
            fit = LogisticRegression(max_iter=300).fit(x[tr], d.loc[tr, "win"])
            d.loc[te, "form"] = fit.predict_proba(x[te])[:, 1]
    d = d[d.season >= 2006].copy()
    if live:
        return d
    ref = pd.read_csv("../current/NFL.csv")
    d = d.merge(
        ref[["game_id", "prob_final_hybrid", "home_win"]], how="left", validate="1:1"
    )
    d["codex"] = 1 - d.prob_final_hybrid
    assert (d.win == 1 - d.home_win)[d.codex.notna()].all()
    d["ensemble"] = 0.6 * d.codex + 0.4 * d.form
    return d


if __name__ == "__main__":
    build(pd.read_csv("schedule.csv")).to_csv("games.csv", index=False)
