"""Exploratory all-sport transfer check, with frozen V4 forecasts and labels."""

from pool import *
from state import K

out = []
for s in SPORTS:
    g = read(O / f"{s}-gate.csv")
    # Freeze a single weight before the first game of a season.
    grid = np.arange(0.0, 1.01, 0.05)
    o = logit(g.open_p_home.values)
    z = logit(g.full.values) - o
    pred = expit(o[:, None] + z[:, None] * grid)
    cost = loss(g.y.values[:, None], pred)
    for season, x in g.groupby("season"):
        prior = (
            pd.to_datetime(g.game_date)
            < pd.Timestamp(x.game_date.min()) - pd.Timedelta(days=1)
        ).values
        if prior.sum() < 100:
            continue
        stop()
        w = (
            softmax(-0.6 * (cost[prior] - cost[prior, :1]).sum(axis=0) - 4 * grid)
            @ grid
        )
        p = expit(o[x.index] + z[x.index] * w)
        out.append(
            dict(
                sport=s,
                season=season,
                frozen_weight=w,
                train_n=prior.sum(),
                **score(x, x.open_p_home, p),
            )
        )
pd.DataFrame(out).to_csv(K / "season_transfer.csv", index=False, float_format="%.7f")
print("completed", len(out), "prior-season-only checks")
