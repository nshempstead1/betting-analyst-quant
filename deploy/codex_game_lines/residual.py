"""Learn deviations from the market using previous games only."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit


def residual(g):
    day = pd.to_datetime(g.day)
    boundary = day[g.phase == "later"].min()
    offset = logit(g.mid.to_numpy())
    # Away side for spreads and ML, over for totals.
    z = np.column_stack(
        [
            np.ones(len(g)),
            offset,
            (g.worker - g.mid) * 5,
            (g.hybrid - g.mid) * 5,
            np.sign(g.line),
            np.tanh((g.away - 0.5) * 3),
        ]
    )
    z = np.clip(z, -2, 2)
    out = offset.copy()
    y = g.win.to_numpy()
    for month in sorted(day.dt.to_period("M").unique()):
        tr = (
            (day < min(month.start_time, boundary) - pd.Timedelta(days=2))
            & (g.venue == "PM prints")
        ).to_numpy()
        te = (day.dt.to_period("M") == month).to_numpy()
        if tr.sum() < 60:
            continue

        def objective(beta, tr=tr):
            pred = offset[tr] + z[tr] @ beta
            return np.sum(np.logaddexp(0, pred) - y[tr] * pred) + 20 * (beta @ beta)

        fit = minimize(objective, np.zeros(z.shape[1]), method="L-BFGS-B")
        assert fit.success
        out[te] += z[te] @ fit.x
    return expit(out)
