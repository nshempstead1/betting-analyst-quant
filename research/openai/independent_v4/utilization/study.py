"""U01. Independent chronological distribution models. No external model imports."""

from sources import *
from scipy.special import logit, ndtr
from collections import defaultdict, deque
import re


def digest(v):
    return hashlib.sha256(
        json.dumps(v, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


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


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return dict(
        n=len(p),
        log_loss=float(-np.mean(np.where(y, np.log(p), np.log1p(-p)))),
        ece10=float(
            sum(abs((p - y)[(p * 10).astype(int) == i].sum()) for i in range(10))
            / len(y)
        ),
        brier=float(np.mean((p - y) ** 2)),
    )


def run(s, commit):
    assert re.fullmatch("[a-f0-9]{40}", commit)
    inp = Inputs(s)
    g = inp.games()
    n = int((g.season < inp.last).sum())
    assert g.day[:n].max() < g.day[n:].min() and g.season[n:].eq(inp.last).all()
    base = dict(
        inventory_sha256=sha(O / "inventory.json"),
        release_id=json.loads(M.read_text())["release_id"],
        manifest_sha256=sha(M),
        sport=s,
        code_commit=commit,
        code_sha256={
            f: sha(Path(f))
            for f in ["inventory.py", "sources.py", "study.py", "run.sh"]
        },
        unique_historical_games=len(g),
        seasons=inp.years,
        training_examples=n,
        training_cutoff=g.day[n - 1],
        evaluation_start=g.day[n],
        evaluation_end=g.day.iloc[-1],
        training_game_hash=digest(g.game_id[:n].tolist()),
        state_cutoff="game_day minus 2 calendar days inclusive",
        exclusion_policy="U01-1",
    )
    Y = np.column_stack(
        [g.home_score - g.away_score, g.home_score + g.away_score]
    ).astype(float)
    y = Y[n:, 0] > 0
    path = O / (s + "-" + now().replace(":", ""))
    path.mkdir()
    feat = [
        "rating_difference",
        "weighted_total_sum",
        "total_mass",
        "absolute_rating_gap",
    ]
    pred = {}

    def emit(arm, fit, inf, model, results, exclude):
        check()
        dest = path / (arm + ".json")
        dump(dest, model)
        receipt = dict(
            **base,
            experiment_id="U01-" + s + "-" + arm,
            run_id=path.name + "-" + arm,
            recorded_utc=now(),
            model_version="U01.1-" + s + "-" + arm,
            source_files_read=inp.log,
            observations_processed=sum(v["rows"] for v in inp.log.values()),
            features_generated=inf,
            features_used_training=fit,
            features_used_inference=inf,
            exclusions=exclude,
            model_artifact_hash=sha(dest),
            evaluation_results=results,
        )
        dump(path / (arm + ".receipt.json"), receipt)
        print(s, arm, results)

    dropped = dict(
        schedule_outside_window_incomplete_duplicate_tie_or_invalid=sum(
            v["rows"] for v in inp.log.values()
        )
        - len(g)
    )
    for arm in ["raw_only", "enhanced"]:
        extra = arm == "enhanced"
        if extra:
            g = inp.enhanced(g)
            dropped["no_valid_event_update"] = int((g.eh - g.ea).isna().sum())
            feat += [
                dict(
                    NBA="points_per_100_segments",
                    NCAAB="points_per_100_segments",
                    NHL="independent_xg",
                    NFL="down_success",
                    NCAAF="down_success",
                )[s]
                + "_difference",
                "event_mass",
            ]
            if s == "NHL":
                info = inp.shot
                base["shot_submodel"] = info
                base["seasons"] = [2022] + inp.years
                base["unique_historical_games"] += info["games"]
        X, snap = state(g, extra, n)
        center = X[:n].mean(0)
        scale = X[:n].std(0).clip(1e-6)
        Z = np.column_stack([np.ones(len(g)), (X - center) / scale])
        B = np.linalg.solve(
            Z[:n].T @ Z[:n] + np.diag([0] + [35] * len(feat)), Z[:n].T @ Y[:n]
        )
        mu = Z @ B
        cov = np.cov((Y[:n] - mu[:n]).T)
        p = ndtr(mu[n:, 0] / np.sqrt(cov[0, 0]))
        pred[arm] = p
        model = dict(
            state=snap,
            features=feat,
            center=center.tolist(),
            scale=scale.tolist(),
            weights=B.tolist(),
            covariance=cov.tolist(),
            shot=getattr(inp, "shot", None),
        )
        results = metrics(y, p)
        results.update(
            zip(["margin_mae", "total_mae"], np.abs(mu[n:] - Y[n:]).mean(0).tolist())
        )
        emit(arm, feat, feat, model, results, dropped)
    g = inp.prices(g)
    q = g.q.to_numpy(float)[n:]
    mask = np.isfinite(q)
    assert mask.any()
    dropped["evaluation_without_unique_valid_consensus"] = int((~mask).sum())
    blend = expit(0.8 * logit(q[mask]) + 0.2 * logit(p[mask].clip(1e-6, 1 - 1e-6)))
    results = {
        k: metrics(y[mask], v[mask]) for k, v in {**pred, "consensus": q}.items()
    }
    results["market_informed"] = metrics(y[mask], blend)
    results["simple_home_rate"] = metrics(
        y[mask], np.full(mask.sum(), np.mean(Y[:n, 0] > 0))
    )

    def diff(a, b, dates):
        def loss(v):
            return -np.log(np.where(y[mask], v, 1 - v).clip(1e-6))

        delta = loss(a) - loss(b)
        blocks = pd.Series(delta - delta.mean()).groupby(np.array(dates)).sum()
        radius = 1.96 * np.linalg.norm(blocks) / len(delta)
        return [float(delta.mean() + i * radius) for i in [0, -1, 1]]

    dates = g.day[n:][mask]
    results["day_clustered_delta_95"] = {
        "blend_minus_market": diff(blend, q[mask], dates),
        "enhanced_minus_raw": diff(p[mask], pred["raw_only"][mask], dates),
    }
    results["paired_games_hash"] = digest(g.game_id[n:][mask].tolist())
    base["market_manifest_sha256"] = sha(D)
    emit(
        "market_informed",
        feat,
        feat + ["pregame_no_vig_home"],
        dict(enhanced_sha256=sha(path / "enhanced.json"), log_odds_market_weight=0.8),
        results,
        dropped,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
