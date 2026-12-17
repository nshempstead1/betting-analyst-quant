"""Dynamic opponent adjustment in points per 100 possessions and tempo residuals."""

import json
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from research.openai.dynamic import dynamic_features

from .model import ROOT


def latent(d, g):
    # Estimate offense and defense innovations against opposing units, shrink across seasons.
    state = defaultdict(lambda: np.array([0.0, 0.0, 0.0, 80.0, 80.0, 12.0]))
    season = {}
    out = []
    for day, group in d.groupby("game_date", sort=False):
        changes = []
        for r in group.itertuples():
            for team in (r.home_team, r.away_team):
                if season.get(team, r.season) != r.season:
                    state[team] = state[team] * [0.63, 0.63, 0.68, 0.40, 0.40, 0.40] + [
                        0,
                        0,
                        0,
                        28,
                        28,
                        4,
                    ]
                season[team] = r.season
            h, a = state[r.home_team], state[r.away_team]
            home = h[0] - a[1]
            away = a[0] - h[1]
            out.append(
                [
                    home - away,
                    home + away,
                    h[2] + a[2],
                    h[0] - a[0],
                    h[1] - a[1],
                    (home - away) * (h[2] + a[2]),
                ]
            )
            i = int(r.game_id.split("_")[-1])
            if i not in g.index or not np.isfinite(g.at[i, "pace"]):
                continue
            pace = g.at[i, "pace"]
            shift = 2.5 * (1 - r.neutral_site)
            eh = g.at[i, "home_score_reg"] * 100 / pace - (107 + home + shift)
            ea = g.at[i, "away_score_reg"] * 100 / pace - (107 + away - shift)
            gap = pace - 68 - h[2] - a[2]
            for name, t, other, o, v in [
                (r.home_team, h, a, eh, ea),
                (r.away_team, a, h, ea, eh),
            ]:
                gain = t[3:] / (t[3:] + other[[4, 3, 5]] + [155.0, 155.0, 18.0])
                changes.append(
                    (
                        name,
                        np.r_[
                            gain * np.clip([o, -v, gap], [-25, -25, -9], [25, 25, 9]),
                            np.array([0.55, 0.55, 0.1]) - t[3:] * gain,
                        ],
                    )
                )
        for team, update in changes:
            state[team] += update
    return np.array(out)


def run():
    from .model import sha

    if (
        sha(ROOT / "data.csv")
        != "35357de575f4c6104108b4521c9f4fded2ba54c8beaf9ccb1226feb522018438"
    ):
        raise ValueError("Wrong development data")
    d = pd.read_csv(ROOT / "data.csv")
    g = pd.read_csv("games.csv", index_col="id")
    x = latent(d, g)
    pieces = []
    for kind, i, j, *_ in json.loads((ROOT / "folds.json").read_text()):
        if kind != "outer":
            continue
        tr = d.iloc[:i]
        te = d.iloc[i:j]
        te = te[
            (te.home_prior_games >= 4)
            & (te.away_prior_games >= 4)
            & (te.index >= int(0.45 * len(d)))
        ]
        subset = pd.concat([tr, te])
        X = np.c_[dynamic_features(subset).values, x[subset.index]]
        y = tr[["margin_home", "total_points"]].values
        m = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=350)).fit(
            X[:i], y
        )
        residual = y - m.predict(X[:i])
        mu = m.predict(X[i:])
        p = 1 - np.searchsorted(np.sort(residual[:, 0]), -mu[:, 0], side="right") / i
        pieces.append(
            pd.DataFrame(
                {
                    "game_id": te.game_id,
                    "efficiency": p,
                    "efficiency_margin": mu[:, 0],
                    "efficiency_total": mu[:, 1],
                }
            )
        )
    pd.concat(pieces).to_csv("efficiency.csv", index=False)


if __name__ == "__main__":
    run()
