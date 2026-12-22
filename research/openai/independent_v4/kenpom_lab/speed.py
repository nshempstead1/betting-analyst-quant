"""Post-forecast diagnostics. Future residual labels are never returned to training."""

import pandas as pd, numpy as np


def response(g):
    # Anchor at a common team game. Compare three-game rating changes with the
    # next three games' signed score surprises. All ratings were frozen pregame.
    frames = []
    for team, key, sign in [
        ("home_team", "home_strength", 1),
        ("away_team", "away_strength", -1),
    ]:
        x = g[["game_date", "season", team, key, "external_" + key]].copy()
        x.columns = ["day", "season", "team", "kal", "kp"]
        x["residual"] = sign * (
            g.margin_home - 0.685 * g.net - 3.1 * (1 - g.neutral_site)
        )
        frames.append(x)
    x = pd.concat(frames, ignore_index=True).sort_values(["season", "team", "day"])
    x = x[~x.duplicated(["season", "team", "day"], keep=False)]
    rows = []
    for _, t in x.groupby(["season", "team"]):
        # Non-overlapping seven-game windows. No crossing season boundaries.
        for i in range(0, len(t) - 6, 7):
            w = t.iloc[i : i + 7]
            if (pd.Timestamp(w.day.iloc[-1]) - pd.Timestamp(w.day.iloc[0])).days > 42:
                continue
            signal = w.residual.iloc[4:7].mean()
            if abs(signal) < 4:
                continue
            direction = np.sign(signal)

            def first(col):
                v = (w[col].values[:4] - w[col].iloc[0]) * direction
                hit = np.where(v >= 1.5)[0]
                return int(hit[0]) if len(hit) else 4

            a, b = first("kal"), first("kp")
            rows.append(
                dict(
                    anchor=w.day.iloc[3],
                    direction=int(direction),
                    kalman_step=a,
                    external_step=b,
                    kalman_first=a < b,
                    external_first=b < a,
                    neither=a == b == 4,
                )
            )
    return pd.DataFrame(rows)
