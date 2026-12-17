"""Exploratory opponent-adjusted dynamic margin and scoring environment."""

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .forecast import features


def states(d):
    """Independent diagonal Kalman approximation. Apply innovations at date close."""
    teams = defaultdict(lambda: np.array([0.0, 0.0, 100.0, 49.0]))
    seasons = {}
    rows = []
    for day, g in d.groupby("game_date", sort=False):
        updates = []
        for r in g.itertuples():
            for t in (r.home_team, r.away_team):
                if seasons.get(t, r.season) != r.season:
                    teams[t] = teams[t] * [0.72, 0.55, 0.52, 0.30] + [0, 0, 24, 20]
                seasons[t] = r.season
            h, a = teams[r.home_team], teams[r.away_team]
            m = h[0] - a[0] + 3.4 * (1 - r.neutral_site)
            total = 146 + h[1] + a[1]
            rows.append([m, total, h[2] + a[2], abs(m) * m / 100])
            delta = np.array([r.margin_home - m, r.total_points - total])
            for tm, side in [(r.home_team, 1), (r.away_team, -1)]:
                s = teams[tm]
                gain = s[2:] / (h[2:] + a[2:] + [132.0, 260.0])
                updates.append(
                    (tm, np.r_[gain * delta * [side, 1], 1.0 - gain * s[2:]])
                )
        for tm, step in updates:
            teams[tm] += step
    return np.array(rows)


def dynamic_features(d):
    x = features(d)
    x[["filter_margin", "filter_total", "filter_var", "filter_tail"]] = states(d)
    for col in ["ortg_ridge", "cur_ortg_ridge", "pace_ridge"]:
        x[col + "_sum"] = d[col + "_home"] + d[col + "_away"]
    for col in ["net_rtg_ewma", "sos_elo", "conf_rating", "luck", "prior_win_pct"]:
        x[col + "_diff"] = d["home_" + col] - d["away_" + col]
    x["elo_tail"] = d.elo_diff_home * d.elo_diff_home.abs() / 400
    return x


def fit_dynamic(train, test):
    if train.game_date.max() >= test.game_date.min():
        raise ValueError("date overlap")
    x = dynamic_features(pd.concat([train, test]))
    cols = ["margin_home", "total_points", "actual_pace"]
    model = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=350))
    model.fit(x.iloc[: len(train)], train[cols])
    return model.predict(x.iloc[len(train) :]), train[cols].values - model.predict(
        x.iloc[: len(train)]
    )
