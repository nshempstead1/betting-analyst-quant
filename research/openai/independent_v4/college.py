"""Replay the published sequential Kalman on whole dates with altered state priors."""

from base import *
import sys, importlib.util
import pandas as pd, numpy as np
from scipy.special import logit, expit
from scipy.optimize import minimize_scalar

p = T / "out/legacy.py"
assert sha(p) == "6150219fde1b1bf40ad918ea1e84ba80308e053ee23a3a518a55d935c3e42533"
spec = importlib.util.spec_from_file_location("legacy", p)
mod = importlib.util.module_from_spec(spec)
sys.modules["legacy"] = mod
spec.loader.exec_module(mod)
d = (
    pd.read_csv(T / "dev/NCAAB/data.csv", dtype={"game_id": str})
    .sort_values(["game_date", "game_id"])
    .reset_index(drop=True)
)
trace = {}


def snapshot(frame, event, arg):
    if event == "return" and frame.f_code is mod.OpenAIKalmanNCAAB.fit.__code__:
        for k in ["hist_raw_p", "hist_dates", "hist_y"]:
            trace[k] = frame.f_locals[k]


def run(name, config):
    stop()
    path = O / (name + ".csv")
    if path.exists():
        return
    start = time.monotonic()
    sys.setprofile(snapshot)
    try:
        mod.OpenAIKalmanNCAAB(**config).fit(d)
    finally:
        sys.setprofile(None)
    assert np.array_equal(
        d.game_date, pd.to_datetime(trace["hist_dates"]).strftime("%Y-%m-%d")
    )
    assert np.array_equal(trace["hist_y"], d.home_score > d.away_score)
    z = logit(np.asarray(trace["hist_raw_p"]))
    y = np.asarray(trace["hist_y"])
    rows = []
    for k, a, b, *_ in json.loads((T / "dev/NCAAB/folds.json").read_text()):
        if k != "outer":
            continue
        mask = (
            pd.to_datetime(d.game_date)
            >= pd.Timestamp(d.game_date.min()) + pd.Timedelta(days=45)
        ).values & (np.arange(len(y)) < a)

        def obj(t):
            v = z[mask] / t
            return (
                np.mean(
                    np.logaddexp(0, v) - y[mask] * v + 2 * (expit(v) - y[mask]) ** 2
                )
                + 0.06 * (t - 1) ** 2
            )

        temp = minimize_scalar(obj, bounds=(0.93, 1.15), method="bounded").x
        rows.append(
            pd.DataFrame({"game_id": d.game_id[a:b], name: expit(z[a:b] / temp)})
        )
    pd.concat(rows).to_csv(path.with_suffix(".tmp"), index=False)
    path.with_suffix(".tmp").replace(path)
    print(name, round(time.monotonic() - start, 1))


if __name__ == "__main__":
    for name, config in [
        ("reset", dict(carry=0.4)),
        ("fast", dict(drift=0.006)),
        ("stable", dict(drift=0.0005)),
        ("shrink", dict(team_precision=12.0)),
    ]:
        run(name, config)
