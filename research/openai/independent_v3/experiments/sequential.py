"""Observe pre-update probabilities from the frozen legacy fit, without editing it."""

from experiments.legacy import mod, d, O, D, stop, json, pd, time
import sys
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize_scalar

trace = {}


def snapshot(frame, event, arg):
    if event == "return" and frame.f_code is mod.OpenAIKalmanNCAAB.fit.__code__:
        for k in ["hist_raw_p", "hist_dates", "hist_y"]:
            trace[k] = frame.f_locals[k]


start = time.monotonic()
stop()
sys.setprofile(snapshot)
try:
    mod.OpenAIKalmanNCAAB().fit(d)
finally:
    sys.setprofile(None)
assert np.array_equal(
    d.game_date, pd.to_datetime(trace["hist_dates"]).strftime("%Y-%m-%d")
)
assert np.array_equal(trace["hist_y"], d.m > 0)
z = logit(np.asarray(trace["hist_raw_p"]))
y = np.asarray(trace["hist_y"])
rows = []
for name, a, b, *_ in json.loads((D / "NCAAB/folds.json").read_text()):
    if name != "outer":
        continue
    mask = np.asarray(
        pd.to_datetime(d.game_date)
        >= pd.Timestamp(d.game_date.min()) + pd.Timedelta(days=45)
    ) & (np.arange(len(y)) < a)

    def objective(temp):
        v = z[mask] / temp
        return (
            np.mean(np.logaddexp(0, v) - y[mask] * v + 2 * (expit(v) - y[mask]) ** 2)
            + 0.06 * (temp - 1) ** 2
        )

    temp = minimize_scalar(objective, bounds=(0.93, 1.15), method="bounded").x
    rows.append(
        pd.DataFrame(dict(game_id=d.game_id[a:b], sequential=expit(z[a:b] / temp)))
    )
pd.concat(rows).to_csv(O / "sequential.csv", index=False)
print("Sequential complete", time.monotonic() - start)
