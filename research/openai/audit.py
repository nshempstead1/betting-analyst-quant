"""Run on authorized development inputs. Fail on prefix or ledger mismatches."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .dynamic import dynamic_features, states
from .validation import blocks, loss


def audit(root, run):
    d = pd.read_csv(root / "data.csv", dtype={"game_id": str})
    ledger = pd.read_csv(run / "ledger.csv", dtype={"game_id": str})
    assert ledger.prediction_id.is_unique
    assert (ledger.game_date > ledger.fit_through).all()
    ix = d.game_date >= "2026-11-25"
    changed = d.copy()
    changed.loc[ix, ["margin_home", "total_points"]] = [-200.0, 300.0]
    baseline = states(d)
    alt = states(changed)
    np.testing.assert_equal(
        baseline[d.game_date <= "2026-11-25"], alt[d.game_date <= "2026-11-25"]
    )
    assert not np.array_equal(baseline[-1], alt[-1])
    print("prefix PASS", sum(d.game_date <= "2026-11-25"))
    # Ablate filter columns while retaining identical extra pregame variables.
    data = d.set_index("game_id")
    pred = []
    for cut, frame in ledger.groupby("fit_through", sort=False):
        tr = data[data.game_date <= cut]
        te = data.loc[frame.game_id]
        feats = dynamic_features(pd.concat([tr, te]))
        x = feats.loc[:, ~feats.columns.str.startswith("filter_")]
        model = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=350))
        model.fit(x.iloc[: len(tr)], tr.margin_home)
        sd = (tr.margin_home.values - model.predict(x.iloc[: len(tr)])).std()
        pred.extend(ndtr(model.predict(x.iloc[len(tr) :]) / sd))
    y = data.loc[ledger.game_id].home_win.values
    vs = loss(np.array(pred), y)
    delta = loss(ledger.gaussian.values, y) - vs
    print(
        "Gaussian without filter",
        vs.mean(),
        "with",
        loss(ledger.gaussian.values, y).mean(),
        "delta",
        delta.mean(),
        blocks(ledger.game_date.values, delta),
    )
    c = feats.corr().abs()
    print(c.where(np.triu(np.ones(c.shape), 1).astype(bool)).stack().nlargest(4))


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
