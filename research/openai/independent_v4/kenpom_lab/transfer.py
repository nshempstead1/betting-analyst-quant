"""KP02. Private out-of-fold residual transfer. Source https://kenpom.com."""

from pool import O, read, adjust, loss, stop
import pandas as pd
import numpy as np
from scipy.special import expit, logit
from pathlib import Path


def test(d):
    d = d.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    assert d.game_id.is_unique and d.age.ge(1).all()
    base = logit(d.open_p_home.to_numpy())
    independent = logit(d.kalman.to_numpy()) - base
    external = logit(d.dynamic.to_numpy()) - logit(d.kalman.to_numpy())
    x = np.column_stack(
        [independent, external, external * np.minimum(1, (d.age.to_numpy() - 1) / 7)]
    )
    assert np.isfinite(x).all()
    y = d.y.to_numpy()
    t = pd.to_datetime(d.game_date)
    rows = []
    for period in sorted(t.dt.to_period("M").unique()):
        stop()
        past = t < period.start_time - pd.Timedelta(days=1)
        now = t.dt.to_period("M") == period
        if past.sum() < 500:
            continue
        r = dict(period=str(period), n=int(now.sum()), train=int(past.sum()))
        for k, name in enumerate(
            ["opening", "independent", "dynamic_increment", "age_interaction"]
        ):
            v = base[now].copy()
            if k:
                v += x[now, :k] @ adjust(x[past, :k], y[past], base[past], 60)
            r[name] = float(loss(y[now], expit(v)).mean())
        rows.append(r)
    assert rows
    return pd.DataFrame(rows)


if __name__ == "__main__":
    (p,) = (O / "kp").glob("official-*/private_predictions.csv")
    x = read(p)
    a = test(x)
    # Alter the held-back month's input labels without changing earlier outputs.
    y = x.copy()
    y.loc[y.game_date.str.startswith(a.period.iloc[-1]), "y"] = 1 - y.y
    pd.testing.assert_frame_equal(a.iloc[:-1], test(y).iloc[:-1])
    with (O / "kp/private_kp02_transfer.csv").open("x") as f:
        a.to_csv(f, index=False)
    print("KP02 private table and prefix check complete")
