"""Independent frozen distribution fits. All live inputs reconstructed separately."""

from history import *
from study import state, digest, metrics, ndtr, logit
from replay import frozen
import csv, re, unicodedata
from collections import defaultdict
from bisect import bisect_right

ROOT = L / "data/kenpom_official/archive_pit"
ARMS = ["fundamental", "enhanced", "informed"]


def norm(v):
    v = unicodedata.normalize("NFKD", v).encode("ascii", "ignore").decode().lower()
    return re.sub("[^a-z0-9]", "", re.sub(r"\bst\.$", "state", v))


def kp(g, log):
    records = defaultdict(list)
    teams = defaultdict(set)
    for side, k in [("home_location", "h"), ("away_location", "a")]:
        for name, t in g[[side, k]].drop_duplicates().values:
            teams[norm(name)].add(t)
    for y in sorted(set(g.day.str[:4].astype(int))):
        if y < 2025:
            continue
        for f in sorted(ROOT.glob("kenpom_pit_" + str(y) + "-*.csv")):
            day = f.stem[-10:]
            if (
                day > g.day.max()
                or day
                < (pd.Timestamp(g.day.min()) - pd.Timedelta(days=9)).date().isoformat()
            ):
                continue
            check()
            rows = list(csv.DictReader(f.read_text(encoding="utf-8-sig").splitlines()))
            log[f.name] = dict(
                sha256=sha(f),
                rows=len(rows),
                fields=["ArchiveDate", "Team", "AdjEM", "Preseason", "Provenance"],
                release_id="official_pit_" + day,
            )
            for r in rows:
                assert (
                    r["ArchiveDate"] == day
                    and r["Preseason"] == "False"
                    and r["Provenance"] == "OFFICIAL_KENPOM_API"
                    and not any(re.search("final|change", k, re.I) for k in r)
                )
                ids = teams.get(norm(r["Team"]), set())
                if len(ids) == 1:
                    records[next(iter(ids))].append((day, float(r["AdjEM"])))

    def val(t, day):
        a = records[t]
        d = dt.date.fromisoformat(day)
        limit = (d - dt.timedelta(days=2)).isoformat()
        j = bisect_right(a, (limit, float("inf"))) - 1
        if (
            j < 0
            or (d - dt.date.fromisoformat(a[j][0])).days > 8
            or (j and a[j - 1][0] == a[j][0])
        ):
            return np.nan
        return a[j][1]

    return np.array([val(h, t) - val(a, t) for h, a, t in g[["h", "a", "day"]].values])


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


def weight(y, q, p):
    x = logit(p) - logit(q)
    w = 0.2
    for _ in range(12):
        a = expit(logit(q) + w * x)
        w = np.clip(
            w - ((a - y) @ x + 18 * (w - 0.2)) / ((a * (1 - a)) @ (x * x) + 18),
            0.05,
            0.6,
        )
    return float(w)


def blend(q, p, w):
    return expit((1 - w) * logit(q) + w * logit(p))


def names(s):
    return [
        "opponent_strength_difference",
        "decayed_total_sum",
        "volume_mass",
        "absolute_strength_gap",
        dict(
            NBA="points_per_100_segments",
            NCAAB="points_per_100_segments",
            NHL="original_xg",
            NFL="down_success",
            NCAAF="down_success",
        )[s]
        + "_adjusted_gap",
        "event_mass",
    ]


def train(s, commit):
    assert re.fullmatch("[0-9a-f]{40}", commit)
    day = "2026-12-22"
    i = History(s, day)
    g = i.games()
    raw = i.log.copy()
    d = O / (s + "-" + now().replace(":", ""))
    d.mkdir()
    if s == "NHL":
        i.curve()
    g = i.enhanced(g)
    events = i.log.copy()
    kval = kp(g, i.log) if s == "NCAAB" else None
    enh = i.log.copy()
    g = i.prices(g)
    # Inference state uses no prices. Store only prior observations.
    fields = [
        "day",
        "game_id",
        "season",
        "h",
        "a",
        "eh",
        "ea",
        "home_score",
        "away_score",
    ]
    if s == "NCAAB":
        fields += ["home_location", "away_location"]
    g[fields].to_parquet(d / "history.parquet", index=False)
    X, _ = state(g, True, -1)
    y = np.column_stack(
        (g.home_score - g.away_score, g.home_score + g.away_score)
    ).astype(float)
    won = y[:, 0] > 0
    train = g.season.to_numpy() < i.last
    test = g.season.to_numpy() == i.last
    assert g.day[train].max() < g.day[test].min()
    q = g.q.to_numpy(float)
    paired = np.isfinite(q) & test
    split = sorted(g.day[paired])[int(paired.sum() * 0.4)]
    first = paired & (g.day < split).to_numpy()
    late = paired & (g.day >= split).to_numpy()
    old, desc = frozen(s)

    def key(x):
        return x.split("_")[-1] if s in ["NCAAB", "NCAAF"] else x

    lookup = {(key(t.game_id), t.game_date): float(t.p_home) for t in old.itertuples()}
    incumbent = np.array(
        [lookup.get((k, t), np.nan) for k, t in g[["game_id", "day"]].values]
    )
    same = late & np.isfinite(incumbent)
    assert same.any()
    frozen_fits = {}
    pred = {}
    for arm, width in [("fundamental", 4), ("enhanced", 6)]:
        x = X[:, :width]
        m = fit(x[train], y[train])
        frozen_fits[arm] = m
        pred[arm] = predict(m, x, kval if width == 6 else None)[1]
    w = weight(won[first], q[first], pred["enhanced"][first])
    pred["informed"] = blend(q, pred["enhanced"], w)
    pred.update(
        consensus=q, incumbent=incumbent, simple=np.full(len(g), won[train].mean())
    )

    def score(mask):
        return {
            k: metrics(won[mask], p[mask])
            for k, p in pred.items()
            if np.isfinite(p[mask]).all()
        }

    results = score(same)
    delta = np.where(
        won[same],
        np.log(q[same] / pred["informed"][same]),
        np.log((1 - q[same]) / (1 - pred["informed"][same])),
    )
    rad = (
        1.96
        * np.linalg.norm(
            pd.Series(delta - delta.mean()).groupby(g.day[same].values).sum()
        )
        / len(delta)
    )
    detail = dict(
        matched=results,
        market_only_intersection=score(late),
        frozen_file=desc,
        paired_game_hash=digest(g.game_id[same].tolist()),
        logloss_delta_interval=[float(delta.mean() - rad), float(delta.mean() + rad)],
        coverage=int(paired.sum()),
        test_games=int(test.sum()),
        first_test=g.day[test].min(),
        market_test_from=split,
        market_calibration_games=int(first.sum()),
        market_test_weight=w,
    )
    # Production-independent challenger refit. Only prior season held-out forecasts calibrate the market layer.
    finalw = weight(won[paired], q[paired], pred["enhanced"][paired])
    for arm in ARMS:
        width = 4 if arm == "fundamental" else 6
        feats = names(s)[:width]
        infer = feats.copy()
        if kval is not None and width == 6:
            infer += ["official_AdjEM_gap_if_both_lagged_2_to_8_days"]
        if arm == "informed":
            infer += ["pregame_no_vig_probability"]
        src = {"fundamental": raw, "enhanced": enh, "informed": i.log}[arm]
        v = "codex_" + s.lower() + "_" + arm + "_U02_1"
        obj = dict(
            version=v,
            fit=fit(X[:, :width], y),
            shot=i.shot if width == 6 else None,
            weight=finalw if arm == "informed" else None,
        )
        file = d / (arm + ".json")
        dump(file, obj)
        rec = dict(
            experiment_id="RL-CX-" + v,
            run_id=d.name + "-" + arm,
            sport=s,
            family=arm,
            version=v,
            code_commit=commit,
            raw_manifest_sha256=i.release,
            source_files_read=src,
            observations_processed=sum(r["rows"] for r in src.values()),
            unique_historical_games=len(g),
            seasons=i.years,
            training_examples=len(g),
            features_generated=infer,
            features_used_training=feats
            + (["calibration_logit_gap"] if arm == "informed" else []),
            features_used_inference=infer,
            training_cutoff=g.day.max(),
            history_sha256=sha(d / "history.parquet"),
            historical_fit_cutoff=g.day[train].max(),
            historical_training_examples=int(train.sum()),
            historical_artifact_hash=digest(
                dict(
                    fit=frozen_fits["fundamental" if width == 4 else "enhanced"],
                    weight=w if arm == "informed" else None,
                    shot=i.shot if width == 6 else None,
                )
            ),
            model_artifact_hash=sha(file),
            evaluation_results=detail,
            exclusions=dict(
                policy="complete unique non-tied prior games, approved columns only, two calendar day state lag, no uncertain projections",
                missing_event_updates=int(g.eh.isna().sum()) if width == 6 else None,
            ),
            recorded_utc=now(),
        )
        if width == 6 and i.shot:
            rec["shot_fit"] = {k: v for k, v in i.shot.items() if k != "coefficients"}
        if width == 6 and kval is not None:
            rec["kp_pairs"] = int(np.isfinite(kval).sum())
        if arm == "informed":
            rec.update(
                market_calibration_examples=int(paired.sum()),
                market_source_sha256=sha(D),
                fundamental_share=finalw,
            )
        dump(d / (arm + ".receipt"), rec)
    print(
        s,
        d.name,
        len(g),
        int(same.sum()),
        [round(v["log_loss"], 5) for v in results.values()],
        rec.get("kp_pairs"),
    )


if __name__ == "__main__":
    train(*sys.argv[1:])
