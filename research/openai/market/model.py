"""V4. Only shared development IDs. No same-day participation or market inputs."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from research.openai.dynamic import dynamic_features
from research.openai.forecast import sha

ROOT = Path("development")


def prior(d, g, players):
    # Reconstitute available players from past participation only.
    boxes = {}
    for (i, t), b in players.groupby(["game_id", "team_id"]):
        if abs(b.minutes.sum() - 200 - 25 * (g.at[i, "periods"] - 2)) <= 8:
            boxes[i, t] = dict(zip(b.athlete_id, b.minutes))
    history = defaultdict(list)
    lines = []
    for day, group in d.groupby("game_date", sort=False):
        updates = []
        for r in group.itertuples():
            i = int(r.game_id.split("_")[-1])
            byside = []
            for side, sign in [("home", 1), ("away", -1)]:
                team = getattr(r, side + "_team")
                past = history[team]
                recent = [q for q in past[-15:] if q[0] == r.season]
                active = [box for _, box, _, _, _ in recent if box]
                previous = [q[1] for q in past[-50:] if q[0] < r.season and q[1]][-10:]

                def rotation(period):
                    w = defaultdict(float)
                    for game in period:
                        for k, v in game.items():
                            w[k] += v / len(period) / 200
                    return w

                w = rotation(active[-4:])
                old = rotation(previous)
                u = rotation(active[-12:])
                player = (
                    [
                        sum(x * x for x in w.values()),
                        sum(x for k, x in w.items() if k in old) if old else np.nan,
                        sum(abs(u[k] - w.get(k, 0)) for k in u),
                        sum(x for k, x in u.items() if k not in active[-1]),
                    ]
                    if active
                    else [np.nan] * 4
                )
                plays = [q[2:] for q in recent if np.isfinite(q[2])]
                pace = np.mean(plays, axis=0) if plays else [np.nan] * 3
                byside.append(np.r_[pace, player])
                if i in g.index:
                    t = g.at[i, side + "_team_id"]
                    a, b = g.at[i, "home_score_reg"], g.at[i, "away_score_reg"]
                    z = g.at[i, "pace"]
                    updates.append(
                        (
                            team,
                            (
                                r.season,
                                boxes.get((i, t)),
                                z,
                                sign * (a - b) / z,
                                (a + b) / z,
                            ),
                        )
                    )
            h, a = byside
            lines.append(
                np.r_[h[:3] - a[:3], h[:3] + a[:3], h[3:] - a[3:], h[3:] + a[3:]]
            )
        for team, obs in updates:
            history[team].append(obs)
    return np.array(lines)


def forecast():
    data = ROOT / "data.csv"
    if sha(data) != "35357de575f4c6104108b4521c9f4fded2ba54c8beaf9ccb1226feb522018438":
        raise ValueError()
    d = pd.read_csv(data)
    g = pd.read_csv("games.csv", index_col="id")
    players = pd.read_parquet("minutes.parquet")
    extra = prior(d, g, players)
    np.save("extra.npy", extra)
    records = []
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
        assert tr.game_date.max() < te.game_date.min()
        subset = pd.concat([tr, te])
        X = dynamic_features(subset).values
        new = extra[subset.index]
        row = te[["game_id", "game_date"]].copy()
        for name, k in [("control", 0), ("pace", 6), ("rotation", 14)]:
            Z = np.column_stack([X, new[:, :k]])
            y = tr[["margin_home", "total_points"]].values
            m = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=350)).fit(
                Z[:i], y
            )
            residual = y - m.predict(Z[:i])
            pred = m.predict(Z[i:])
            row[name] = (
                np.searchsorted(np.sort(residual[:, 0]), -pred[:, 0], side="right") / i
            )
            row[name] = 1 - row[name]
            row[name + "_margin"] = pred[:, 0]
            row[name + "_total"] = pred[:, 1]
        records.append(row)
    result = pd.concat(records)
    v3 = pd.read_csv("v3.csv")
    assert result.game_id.tolist() == v3.game_id.tolist()
    np.testing.assert_allclose(result.control, v3.empirical, atol=1e-10)
    result.to_csv("independent.csv", index=False)
    print(len(result), sha(Path("independent.csv")))


if __name__ == "__main__":
    forecast()
