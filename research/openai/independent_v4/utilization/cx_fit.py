"""Daily sufficient-statistic ridge fits using only dated, eligible rows."""

from inventory import *
import numpy as np, pandas as pd, time
from scipy.special import ndtr
from refit_2025 import fit, predict


def model(G, k):
    # augmented rows = [1, raw inputs, margin,total]; center on prior data only.
    cov = G[1:, 1:] - np.outer(G[1:, 0], G[0, 1:]) / G[0, 0]
    avg = G[0, 1:] / G[0, 0]
    var = cov.diagonal()[:k] / G[0, 0]
    sd = np.sqrt(var.clip(1e-12))
    A = cov[:k, :k] / np.outer(sd, sd)
    b = cov[:k, -2:] / sd[:, None]
    weights = np.linalg.solve(A + 40 * np.eye(k), b)
    err = cov[-2:, -2:] - b.T @ weights - weights.T @ b + weights.T @ A @ weights
    return dict(
        center=avg[:k].tolist(),
        scale=sd.tolist(),
        weights=np.vstack([avg[-2:], weights]).tolist(),
        cov=(err / (G[0, 0] - 1)).tolist(),
    )


def train(s, out):
    t = time.monotonic()
    d = O / s
    dest = d / out
    dest.mkdir()
    meta = json.loads((d / "features.json").read_text())
    assert sha(d / "features.npy") == meta["sha256"]
    g = pd.read_parquet(d / "history.parquet")
    assert (
        sha(d / "history.parquet")
        == json.loads((d / "source.json").read_text())["sha256"]
    )
    x = np.load(d / "features.npy")
    N = len(g)
    offset = int((g.day < "2025").sum())
    arms = dict(score=4, event=6, uncertainty=8, rotation=12)
    if s == "NCAAB":
        arms["kenpom"] = 18
    z = g.iloc[offset:].copy()
    z["row"] = np.arange(len(z)) + offset
    data = []
    for lead in range(3):
        a = z[["game_id", "day", "row"]].copy()
        a["lead"] = lead
        a["asof"] = (pd.to_datetime(a.day) - pd.Timedelta(days=lead)).dt.strftime(
            "%Y-%m-%d"
        )
        a["index_x"] = a.row + lead * len(z)
        data.append(a)
    targets = pd.concat(data, ignore_index=True)
    valid = (g.home_score != g.away_score).to_numpy()
    y = np.column_stack(
        [g.home_score - g.away_score, g.home_score + g.away_score]
    ).astype(float)
    rows = np.column_stack([np.ones(N), x[:N], y])[valid]
    dates = g.day.to_numpy()[valid]
    outframes = []
    folds = []
    final = {}
    for method in ["expanding", "fixed"]:
        work = targets if method == "expanding" else targets[targets.day >= "2026"]
        G = np.zeros((rows.shape[1],) * 2)
        lo = 0
        for day, idx in work.groupby("asof", sort=True).groups.items():
            check()
            cap = min(day, "2026-01-01") if method == "fixed" else day
            end = (dt.date.fromisoformat(cap) - dt.timedelta(days=1)).isoformat()
            stop = dates.searchsorted(end)
            assert dates[stop - 1] < end and stop >= lo
            G += rows[lo:stop].T @ rows[lo:stop]
            lo = stop
            w = work.loc[idx].copy()
            w["method"] = method
            w["cutoff"] = dates[stop - 1]
            for arm, k in arms.items():
                m = model(G, k)
                if not folds:
                    ref = fit(rows[:stop, 1 : 1 + k], rows[:stop, -2:])
                    np.testing.assert_allclose(m["weights"], ref["weights"], atol=1e-6)
                mu, p = predict(m, x[w.index_x, :k])
                sd = np.sqrt(np.diag(m["cov"]))
                w[arm] = p
                for j, l in enumerate(["M", "T"]):
                    w[arm + l] = mu[:, j]
                    w[arm + l + "sd"] = sd[j]
                folds.append(
                    dict(
                        day=day,
                        method=method,
                        arm=arm,
                        examples=int(stop),
                        through=dates[stop - 1],
                        artifact_hash=hashlib.sha256(
                            json.dumps(m, sort_keys=True).encode()
                        ).hexdigest(),
                    )
                )
                if method == "fixed":
                    final[arm] = m
            outframes.append(w)
    z = pd.concat(outframes, ignore_index=True)
    assert not z.duplicated(["method", "game_id", "lead"]).any()
    pred = z[(z.method == "expanding") & (z.lead == 0)].sort_values("row")
    base = pd.read_parquet(d / "baseline/forecasts.parquet")
    assert list(base.game_id) == list(pred.game_id)
    np.testing.assert_allclose(pred.score, base.p_home, atol=1e-7)
    # Close and hash the private prediction archive before evaluation.
    z.to_parquet(dest / "predictions.parquet", index=False)
    dump(dest / "folds.json", folds)
    dump(dest / "fixed.json", final)
    summary = dict(
        experiment="REBUILD-2526-01-CX",
        version="CX-U03.1-" + s,
        utc=now(),
        duration=time.monotonic() - t,
        features={a: meta["names"][:k] for a, k in arms.items()},
        training_start=dates[0],
        last_game=dates[-1],
        last_fit=pred.cutoff.max(),
        input_sha256=sha(d / "history.parquet"),
        matrix_sha256=sha(d / "features.npy"),
        artifact_sha256=sha(dest / "fixed.json"),
        forecast_sha256=sha(dest / "predictions.parquet"),
        folds_sha256=sha(dest / "folds.json"),
        folds=len(folds),
        score_baseline_parity=True,
        unique_evaluation_games=len(pred),
        expanding_year_counts=pred.day.str[:4].value_counts().to_dict(),
    )
    dump(dest / "training.json", summary)
    print(s, len(pred), len(folds), round(summary["duration"], 2))


if __name__ == "__main__":
    train(*sys.argv[1:])
