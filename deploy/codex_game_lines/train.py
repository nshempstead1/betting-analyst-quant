"""Expanding-window, sport-specific score and moneyline rebuild."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from betting_analyst.model_lab import derive_sport_features
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def predict(s):
    root = Path("../../../r3")
    d = pd.read_csv(root / "results" / s / "data.csv", dtype={"game_id": str})
    cfg = json.loads(
        (
            Path("../current/" + s + ".json")
            if s in ("NFL", "NBA")
            else root / "configs" / f"{s}-openai.json"
        ).read_text()
    )
    features = cfg["features"]
    x = derive_sport_features(d.copy(), "NFL" if s == "NCAAF" else s)[features].replace(
        [np.inf, -np.inf], np.nan
    )
    assert not x.isna().all().any()
    lines = pd.read_parquet("../refreshed.parquet")
    lines = lines.loc[
        lines.sport == s, ["game_id", "day", "kind", "line", "venue", "key"]
    ].copy()
    ids = pd.Index(d.game_id)
    assert ids.is_unique
    idx = ids.get_indexer(lines.game_id)
    assert (idx >= 0).all() and (d.game_date.to_numpy()[idx] == lines.day).all()
    day = pd.to_datetime(d.game_date)
    months = day.dt.to_period("M")
    begin = pd.Period(lines.day.min(), "M") - 16
    targets = [
        (d.away_score - d.home_score).to_numpy(),
        (d.home_score + d.away_score).to_numpy(),
    ]
    residuals = np.full((2, 2, len(d)), np.nan)
    for m in sorted(months[months >= begin].unique()):
        if Path("/opt/quant-lab-v2/state/STOP").exists():
            raise SystemExit("Stopped")
        tr = (day < m.start_time - pd.Timedelta(days=2)).to_numpy()
        te = (months == m).to_numpy()
        if tr.sum() < 300:
            continue
        prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        a = prep.fit_transform(x[tr]).clip(-5, 5)
        b = prep.transform(x[te]).clip(-5, 5)
        w = np.exp2(-(m.start_time - day[tr]).dt.days.to_numpy() / 730)
        ix = lines.index[te[idx]]
        pos = np.flatnonzero(te).searchsorted(ids.get_indexer(lines.loc[ix, "game_id"]))
        for j, y in enumerate(targets):
            use = (lines.loc[ix, "kind"] == "total").to_numpy() == bool(j)
            sub = ix[use]
            threshold = lines.loc[sub, "line"].to_numpy() * (1 if j else -1)
            base = Ridge(alpha=200).fit(a, y[tr], sample_weight=w).predict(b)
            tree = (
                HistGradientBoostingRegressor(
                    max_iter=45,
                    learning_rate=0.055,
                    max_leaf_nodes=7,
                    min_samples_leaf=55,
                    l2_regularization=40,
                    early_stopping=False,
                    random_state=31,
                )
                .fit(a, y[tr], sample_weight=w)
                .predict(b)
            )
            for k, (name, mu) in enumerate(
                [("ridge", base), ("hybrid", 0.65 * base + 0.35 * tree)]
            ):
                hist = residuals[j, k, tr]
                hist = np.sort(hist[np.isfinite(hist)])
                if len(sub):
                    assert len(hist) > 100, (s, m, len(hist))
                    cutoff = threshold - mu[pos[use]]
                    cdf = (
                        np.searchsorted(hist, cutoff, "left")
                        + np.searchsorted(hist, cutoff, "right")
                    ) / 2
                    lines.loc[sub, name] = (len(hist) - cdf + 1) / (len(hist) + 2)
                residuals[j, k, te] = y[te] - mu
            if j == 0 and len(sub):
                ml = lines.loc[sub, "kind"] == "ml"
                log = (
                    LogisticRegression(C=0.015, max_iter=300)
                    .fit(a, y[tr] > 0, sample_weight=w)
                    .predict_proba(b)[:, 1]
                )
                lines.loc[sub[ml], "hybrid"] = (
                    0.5 * lines.loc[sub[ml], "hybrid"] + 0.5 * log[pos[use][ml]]
                )
    assert lines[["ridge", "hybrid"]].notna().all().all()
    lines.to_parquet(s + ".parquet")
    print(s, len(lines), len(x), len(features))


if __name__ == "__main__":
    predict(sys.argv[1])
