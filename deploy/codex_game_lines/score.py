"""Prequential backtest using frozen market lines and independent forecasts."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from residual import residual
from study import SPORTS, evaluate


def calibrate(group):
    # Only one observation per game in training. Freeze weights before the first later period.
    days = pd.to_datetime(group.day)
    boundary = days[group.phase == "later"].min()
    base = group.mid.to_numpy()
    z = group[["worker", "ridge", "hybrid"]].to_numpy() - base[:, None]
    y = group.win.to_numpy() - base
    out = base.copy()
    for month in sorted(days.dt.to_period("M").unique()):
        tr = (
            (days < min(month.start_time, boundary) - pd.Timedelta(days=2))
            & (group.venue == "PM prints")
        ).to_numpy()
        test = (days.dt.to_period("M") == month).to_numpy()
        if tr.sum() < 40:
            continue
        a, b = z[tr], y[tr]

        def objective(w, a=a, b=b):
            return np.sum((a @ w - b) ** 2) + 1.5 * (w @ w)

        fit = minimize(
            objective,
            np.zeros(3),
            bounds=[(0, 1)] * 3,
            method="SLSQP",
            constraints={"type": "ineq", "fun": lambda w: 1 - w.sum()},
        )
        assert fit.success
        out[test] += z[test] @ fit.x
    return out


def run():
    d = pd.read_parquet("../refreshed.parquet")
    forecasts = pd.concat(
        [pd.read_parquet(s + ".parquet").assign(sport=s) for s in SPORTS]
    )
    cols = ["key", "game_id", "sport", "venue", "line", "day", "kind"]
    d = d.merge(forecasts, on=cols, how="left", validate="1:1")
    for _, g in d.groupby(["sport", "kind"]):
        d.loc[g.index, "adaptive"] = calibrate(g)
        d.loc[g.index, "residual"] = residual(g)
    d["anchor"] = 0.7 * d.mid + 0.3 * d.hybrid
    d["agreement"] = np.median(d[["worker", "hybrid", "mid"]].to_numpy(), axis=1)
    methods = [
        "residual",
        "agreement",
        "worker",
        "ridge",
        "hybrid",
        "anchor",
        "adaptive",
    ]
    for col in methods:
        assert d[col].between(0, 1).all()
    rows = []
    for venue, v in d.groupby("venue"):
        for s in [*SPORTS, "ALL"]:
            for k in ["ml", "spread", "total", "all"]:
                for phase in ["early", "later", "all"]:
                    x = v if s == "ALL" else v[v.sport == s]
                    if k != "all":
                        x = x[x.kind == k]
                    if phase != "all":
                        x = x[x.phase == phase]
                    for method in methods:
                        rows.append(evaluate(x, method, phase, s, k))
    r = pd.DataFrame(rows)
    ref = pd.read_csv("../refreshed.csv")
    keys = ["venue", "sport", "kind", "phase", "method"]

    def control(frame):
        return frame[frame.method == "worker"].set_index(keys).sort_index()

    pd.testing.assert_frame_equal(control(r), control(ref), atol=1e-7)
    d.to_parquet("predictions.parquet")
    r.to_csv("rebuild.csv", index=False, float_format="%.7f")
    full = pd.concat([ref, r[r.method != "worker"]], ignore_index=True)
    assert not full.duplicated(keys).any()
    full.to_json("scores.json", orient="records", double_precision=7)


if __name__ == "__main__":
    run()
