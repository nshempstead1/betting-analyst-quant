"""Join frozen forecasts only after the independent export."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .forecast import sha
from .validation import blocks, discrete, loss, scores, stack


def evaluate(root, run, lines, out):
    manifest = json.loads((run / "manifest.json").read_text())
    for key, path in [
        ("dataset", root / "data.csv"),
        ("folds", root / "folds.json"),
        ("ledger", run / "ledger.csv"),
        ("distributions", run / "distributions.jsonl"),
    ]:
        if sha(path) != manifest[key]:
            raise ValueError(key + " mismatch")

    def read(path):
        frame = pd.read_csv(path, dtype={"game_id": str})
        if not frame.game_id.is_unique:
            raise ValueError("duplicate games")
        return frame.set_index("game_id")

    ledger = read(run / "ledger.csv")
    all_games = read(root / "data.csv")
    eligible = all_games.iloc[max(300, int(0.45 * len(all_games))) :]
    eligible = eligible[
        (eligible.home_prior_games >= 4) & (eligible.away_prior_games >= 4)
    ]
    offset = len(ledger) - len(eligible)
    if offset < 0:
        raise ValueError("missing predictions")
    ledger = ledger.iloc[offset:]
    d = eligible
    if (
        not ledger.index.equals(d.index)
        or not d.game_date.equals(ledger.game_date)
        or not d.game_date.is_monotonic_increasing
    ):
        raise ValueError("date mismatch")
    x = ledger[["historical", "elo", "gaussian", "empirical", "probability"]].rename(
        columns={"probability": "possession"}
    )
    for provider in ["incumbent", "claude", "gemini"]:
        info = json.loads((root / (provider + ".json")).read_text())
        path = root / (provider + ".csv")
        if (
            sha(path) != info["predictions_sha256"]
            or info["data_sha256"] != manifest["dataset"]
            or info["folds_sha256"] != manifest["folds"]
            or info["simulations"] != manifest["n"]
        ):
            raise ValueError("incompatible baseline")
        frame = read(path)
        if not frame.game_date.equals(d.game_date) or not np.array_equal(
            frame.home_win, d.home_win
        ):
            raise ValueError("unaligned results")
        x[provider] = frame.prob_final_hybrid
    out.mkdir(exist_ok=False)
    odds = read(lines).reindex(d.index)
    (out / "sources.json").write_text(
        json.dumps(dict(**manifest, closing_sha=sha(lines)), indent=2)
    )
    y = d.home_win.to_numpy()
    dates = d.game_date.to_numpy()
    tables = []
    bins = []

    def report(scope, models, truth, days, base):
        ref = loss(models[base].values, truth)
        for k in models:
            p = models[k].values
            row, cal = scores(p, truth)
            delta = loss(p, truth) - ref
            lo, hi = blocks(days, delta)
            tables.append(
                dict(
                    scope=scope,
                    model=k,
                    **row,
                    reference=base,
                    delta=delta.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
            bins.append(cal.assign(scope=scope, model=k))

    report("full", x, y, dates, "incumbent")
    cols = ["incumbent", "claude", "gemini", "possession"]
    x[cols].sub(y, axis=0).corr().to_csv(out / "correlation.csv")
    x[cols].corr().to_csv(out / "agreement.csv")

    def compare(frame, scope, base):
        ix = d.index.isin(frame.index)
        blend, w = stack(frame.values, y[ix], dates[ix])
        blend.index = frame.index
        results = frame.join(blend).dropna()
        use = d.index.isin(results.index)
        report(scope, results, y[use], dates[use], base)
        pd.DataFrame(w, columns=["first_day", *frame.columns]).to_csv(
            out / (scope + "_weights.csv"), index=False
        )

    compare(x[cols], "stack", "incumbent")
    close = x.assign(close=odds.close_p).dropna()
    ok = d.index.isin(close.index)
    report("retrospective", close, y[ok], dates[ok], "close")
    compare(close[cols + ["close"]], "close_stack", "close")
    groups = {
        "month": d.game_date.str[:7],
        "neutral": d.neutral_site,
        "conference": d.home_conf.eq(d.away_conf)
        & ~d.home_conf.isin(["", "Unknown", "UNK"]),
        "early": d.min_season_games < 10,
        "home_favorite": odds.close_p.ge(0.5).where(odds.close_p.notna()),
        "large": odds.close_spread.abs().ge(10).where(odds.close_spread.notna()),
        "probability": (x.possession * 10).astype(int).clip(upper=9),
    }
    diagnostic = []
    for name, group in groups.items():
        for val in group.dropna().unique():
            m = (group == val).values
            for model in cols:
                p = x[model].values[m]
                diagnostic.append(
                    [
                        name,
                        val,
                        model,
                        m.sum(),
                        p.mean(),
                        y[m].mean(),
                        loss(p, y[m]).mean(),
                    ]
                )
    pd.DataFrame(
        diagnostic,
        columns=["group", "value", "model", "n", "forecast", "outcome", "loss"],
    ).to_csv(out / "slices.csv", index=False)
    for target, obs, line, sign in [
        ("margin", d.margin_home, odds.close_spread, 1),
        ("total", d.total_points, odds.close_total, -1),
    ]:
        metrics = []
        contracts = []
        with (run / "distributions.jsonl").open() as stream:
            for _ in range(offset):
                next(stream)
            for row, actual, threshold, day in zip(
                stream, obs, line, dates, strict=True
            ):
                item = json.loads(row)
                if item["id"] != ledger.prediction_id.iloc[len(metrics)]:
                    raise ValueError("distribution alignment")
                dist = item[target]
                k, v, c = discrete(dist["pmf"], actual)
                l, h = dist["interval90"]
                metrics.append((dist["mean"] - actual, c, l <= actual <= h, h - l))
                if np.isfinite(threshold):
                    a = k + sign * threshold
                    p = v[a > 0].sum()
                    push = v[a == 0].sum()
                    outcome = actual + sign * threshold
                    contracts.append(
                        [day, p, push, int(outcome > 0), int(outcome == 0)]
                    )
        e, c, cov, width = np.array(metrics).T
        print(
            target,
            "MAE RMSE CRPS coverage width",
            np.round(
                [
                    abs(e).mean(),
                    np.sqrt((e * e).mean()),
                    c.mean(),
                    cov.mean(),
                    width.mean(),
                ],
                5,
            ),
        )
        simple = ledger["ridge_" + target] - obs
        print("ridge", abs(simple).mean(), np.sqrt((simple**2).mean()))
        f = pd.DataFrame(contracts, columns=["date", "win", "push", "outcome", "void"])
        print("push predicted actual", f.push.mean(), f.void.mean())
        g = f[(f.void == 0) & (f.push < 1)]
        report(
            target + "_close_line",
            pd.DataFrame(
                {"possession": g.win / (1 - g.push), "coin": np.full(len(g), 0.5)}
            ),
            g.outcome.values,
            g.date.values,
            "coin",
        )
    pd.DataFrame(tables).to_csv(out / "results.csv", index=False, float_format="%.7f")
    pd.concat(bins).to_csv(out / "reliability.csv", float_format="%.6f")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
