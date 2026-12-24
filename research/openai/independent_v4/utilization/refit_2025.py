"""REPLAY-2025-02-CX: expanding daily U02 fundamental refits for CY 2025.

Input is a single, owner-approved U02 history.parquet, never a production
artifact or evaluation ledger. Each historical date uses information through
day minus two. Results have date precision only and are descriptive.
"""

import argparse
from collections import defaultdict, deque
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

SPORTS = ("NBA", "NCAAB", "NFL", "NCAAF", "NHL")
COLUMNS = ["day", "game_id", "h", "a", "home_score", "away_score"]
PROVENANCE = "DATE_ONLY_RECONSTRUCTION"


# Verbatim from Codex utilization/study.py (state) and u02.py (fit, predict)
# at 0686c45f. Importing their full modules initializes the private warehouse
# and DuckDB. Keep this runner offline; use just the four fundamental features.
def state(g, extra, boundary):
    # Leave an entire calendar day between the last result and the forecast.
    d = defaultdict(lambda: np.zeros(5))
    last = {}
    pending = deque()
    X = []
    snap = None

    def snapshot():
        return dict(
            state={str(k): v.tolist() for k, v in d.items()},
            last={str(k): v for k, v in last.items()},
            pending=[list(v) for v in pending],
        )

    for r in g.itertuples():
        day = dt.date.fromisoformat(r.day).toordinal()
        while pending and pending[0][0] < day - 1:
            t, h, a, m, total, e = pending.popleft()
            for k in (h, a):
                d[k] *= 2 ** (-(t - last.get(k, t)) / 200)
                last[k] = t
            event_err = None if e is None else e - (d[h][3] - d[a][3])
            err = m - (d[h][0] - d[a][0])
            for k, sg in [(h, 1), (a, -1)]:
                v = d[k]
                v[0] += 0.10 * sg * err
                v[1] = 0.8 * v[1] + 0.2 * total
                v[2] = 0.8 * v[2] + 0.2
                if e is not None:
                    v[3] += 0.10 * sg * event_err
                    v[4] = 0.82 * v[4] + 0.18
        if r.Index == boundary:
            snap = snapshot()
        x, y = [d[k] * 2 ** (-(day - last.get(k, day)) / 200) for k in (r.h, r.a)]
        row = [x[0] - y[0], x[1] + y[1], x[2] + y[2], abs(x[0] - y[0])]
        if extra:
            row += [x[3] - y[3], x[4] + y[4]]
        X.append(row)
        e = float(r.eh - r.ea) if extra and np.isfinite(r.eh - r.ea) else None
        pending.append(
            (
                day,
                r.h,
                r.a,
                float(r.home_score - r.away_score),
                float(r.home_score + r.away_score),
                e,
            )
        )
    return np.array(X), snap


def fit(x, y):
    c = x.mean(0)
    scale = x.std(0).clip(1e-6)
    z = np.column_stack([np.ones(len(x)), (x - c) / scale])
    b = np.linalg.solve(z.T @ z + np.diag([0] + [40] * len(c)), z.T @ y)
    return dict(
        center=c.tolist(),
        scale=scale.tolist(),
        weights=b.tolist(),
        cov=np.cov((y - z @ b).T).tolist(),
    )


def predict(m, x, k=None):
    mu = (
        np.column_stack([np.ones(len(x)), (x - m["center"]) / m["scale"]])
        @ m["weights"]
    )
    if k is not None:
        ok = np.isfinite(k)
        mu[ok, 0] = 0.75 * mu[ok, 0] + 0.25 * (0.68 * k[ok] + 2.6)
    return mu, ndtr(mu[:, 0] / np.sqrt(m["cov"][0][0])).clip(0.001, 0.999)


def _digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _ordered(history):
    g = history.loc[:, COLUMNS].copy()
    if g.isna().any().any():
        raise ValueError("incomplete U02 history")
    g["day"] = g.day.astype(str)
    if not g.day.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("day must be YYYY-MM-DD")
    pd.to_datetime(g.day, format="%Y-%m-%d", errors="raise")
    g = g.loc[g.day < "2026-01-01"].copy()
    for field in ("h", "a", "game_id"):
        g[field] = g[field].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        if g[field].eq("").any():
            raise ValueError("missing identifier")
    if g.game_id.duplicated().any() or g.h.eq(g.a).any():
        raise ValueError("duplicate game or same-team fixture")
    for field in ("home_score", "away_score"):
        values = g[field].astype(float)
        if not np.isfinite(values).all() or values.lt(0).any():
            raise ValueError("invalid historical score")
        g[field] = values
    if g.home_score.eq(g.away_score).any():
        raise ValueError("expected prefiltered, non-tied U02 history")
    return g.sort_values(["day", "game_id"]).reset_index(drop=True)


def refit(history, sport, release_id):
    if sport not in SPORTS or not release_id.strip():
        raise ValueError("sport and source release are required")
    g = _ordered(history)
    days = g.day.to_numpy()
    if not g.day.str.startswith("2025-").any() or not (days < "2025-01-01").any():
        raise ValueError("need both prior-season history and CY 2025 games")
    # state() queues outcomes and only incorporates entries older than D-1.
    x, _ = state(g, False, -1)
    y = np.column_stack((g.home_score - g.away_score, g.home_score + g.away_score))
    version = f"codex_{sport.lower()}_fundamental_U02_CY2025_refit"
    forecasts, folds = [], []
    for day, games in g.loc[g.day >= "2025-01-01"].groupby("day", sort=True):
        embargo = (dt.date.fromisoformat(day) - dt.timedelta(days=1)).isoformat()
        stop = int(days.searchsorted(embargo, side="left"))
        if stop < 2 or days[stop - 1] >= embargo:
            raise ValueError(f"insufficient lagged training history for {day}")
        model = fit(x[:stop], y[:stop])
        variance = np.diag(model["cov"])
        if not np.isfinite(variance).all() or (variance <= 0).any():
            raise ValueError(f"degenerate residual variance on {day}")
        params = json.dumps(model, sort_keys=True, allow_nan=False).encode()
        model_hash = hashlib.sha256(params).hexdigest()
        mu, p = predict(model, x[games.index])
        if not np.isfinite(mu).all() or not np.isfinite(p).all():
            raise ValueError(f"invalid predictions for {day}")
        folds.append(dict(game_date=day, train_cutoff_date=days[stop - 1],
                          train_games=stop, predictions=len(games), model_sha256=model_hash))
        forecasts.append(pd.DataFrame(dict(
            agent="codex", sport=sport, model_version=version, model_family="FUNDAMENTAL",
            game_id=games.game_id.to_numpy(), game_date=day, train_cutoff_date=days[stop - 1],
            p_home=p, pred_margin=mu[:, 0], pred_total=mu[:, 1],
            pred_margin_sigma=float(np.sqrt(variance[0])), pred_total_sigma=float(np.sqrt(variance[1])),
            model_sha256=model_hash, input_release_id=release_id, timing_provenance=PROVENANCE,
        )))
    result = pd.concat(forecasts, ignore_index=True)
    counts = result.game_date.str[:7].value_counts()
    return result, dict(
        agent="codex", sport=sport, model_version=version, model_family="FUNDAMENTAL",
        timing_provenance=PROVENANCE, verification_tier="HISTORICALLY_RECONSTRUCTED",
        validated_for_profitability=False, input_release_id=release_id,
        input_columns=COLUMNS, source_history_games=len(g), predictions=len(result),
        monthly_counts={f"2025-{m:02}": int(counts.get(f"2025-{m:02}", 0)) for m in range(1, 13)},
        coverage="Only games supplied by U02 history; no tied games or backfill.",
        fit_policy="Daily expanding, entire previous calendar day embargoed from state and fit",
        folds=folds,
    )


def run(sport, history, release_id, out, expected_sha256=None):
    if history.name != "history.parquet" or not history.is_file():
        raise ValueError("explicit U02 history.parquet path required")
    if out.exists():
        raise FileExistsError(out)
    before = _digest(history)
    if expected_sha256 is not None and before != expected_sha256:
        raise ValueError("history hash differs from the declared receipt")
    data = pd.read_parquet(history, columns=COLUMNS, engine="pyarrow",
                           filters=[("day", "<", "2026-01-01")])
    if before != _digest(history):
        raise ValueError("history changed during read")
    result, receipt = refit(data, sport, release_id)
    out.mkdir(mode=0o700)
    target = out / "forecasts.parquet"
    result.to_parquet(target, engine="pyarrow", index=False)
    receipt.update(history_sha256=before, code_sha256=_digest(Path(__file__)),
                   forecast_sha256=_digest(target), recorded_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    with (out / "receipt.json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, sort_keys=True, allow_nan=False, indent=2)
        handle.write("\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sport", required=True, choices=SPORTS)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--out", type=Path, required=True, help="new private directory under an existing parent")
    parser.add_argument("--expected-sha256", help="history_sha256 from the original U02 receipt")
    receipt = run(**vars(parser.parse_args()))
    print(receipt["model_version"], receipt["predictions"], PROVENANCE)
