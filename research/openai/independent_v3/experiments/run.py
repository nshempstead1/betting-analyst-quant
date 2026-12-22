from experiments.cache import *
from models.fit import forecast, market
from models.law import support, law, summarize, anchor, settle

Q = Path(os.environ["Q"])


def mapped(s, d):
    q = pd.read_parquet(
        Q,
        columns=[
            "sport",
            "game_id",
            "game_date",
            "start",
            "kind",
            "line",
            "quote_age",
            "mid60",
            "move90",
            "bid60",
            "ask60",
            "ticker",
        ],
    )
    q = q[(q.sport == s) & q.mid60.notna()].copy()
    q["cutoff"] = q.start - pd.Timedelta(hours=1)
    q["bar_end"] = q.cutoff - pd.to_timedelta(q.quote_age, unit="min")
    assert (
        (q.bar_end <= q.cutoff).all()
        and (q.cutoff < q.start).all()
        and q.quote_age.between(0, 5).all()
    )
    assert q.start.dt.second.eq(0).all() and q.mid60.between(0.001, 0.999).all()
    assert not q.duplicated(["game_id", "kind"]).any()
    assert q.merge(d, on=["game_id", "game_date"]).shape[0] == len(q)
    return q


def run(s):
    start = time.monotonic()
    d, digest = data(s)
    foldpath = D / s / "folds.json"
    features = np.load(O / (s + ".npz"))
    assert str(features["stamp"]) == digest + sha(Path("models/graph.py"))
    q = mapped(s, d)
    dates = pd.to_datetime(d.game_date).values.astype("datetime64[D]").astype(int)
    Y = d[["m", "t"]].to_numpy()
    rows = []
    cfg = []
    lut = {}
    for name, a, b, *_ in json.loads(foldpath.read_text()):
        if name != "outer":
            continue
        stop()
        assert dates[a - 1] < dates[a] and (b == len(d) or dates[b - 1] < dates[b])
        r = d.iloc[a:b][["game_id", "season", "game_date", "m", "t"]].copy()
        r["fold"] = a
        r["elo"] = features["elo"][a:b]
        r["early"] = features["early"][a:b]
        r["vol"] = features["vol"][a:b]
        r["y"] = np.where(r.m == 0, np.nan, (r.m > 0).astype(float))
        for key in ["slow", "multi", "full"]:
            p, mu, scale, se, lev, c = forecast(
                features[key],
                Y,
                dates,
                a,
                b,
                SPEC[s][2],
                features["vol"],
                features["early"],
            )
            r[key] = p
            cfg.append(
                dict(
                    model=key,
                    outer=a,
                    train_start=d.game_date.iat[
                        dates.searchsorted(dates[c["cal_start"]] - 540)
                        if c["rolling"]
                        else 0
                    ],
                    cal_from=d.game_date.iat[c["cal_start"]],
                    train_end=d.game_date.iat[a - 1],
                    test_start=d.game_date.iat[a],
                    test_end=d.game_date.iat[b - 1],
                    **c,
                )
            )
        r["se"] = se
        r["leverage_sd"] = lev
        r["scale"] = scale
        r["mu_m"], r["mu_t"] = mu.T
        r["disagreement"] = r[["slow", "multi", "full"]].std(axis=1)
        if s == "NCAAB":
            v = pd.read_csv(O / f"legacy{a}.csv", dtype={"game_id": str})
            assert np.array_equal(v.game_id, r.game_id)
            r["kalman"] = v.kalman.values
        rows.append(r)
        u, w = support(d.iloc[:a], s)
        lut[a] = (u, w, w @ u, np.cov(Y[:a].T))
        np.savez(O / f"{s}-{a}.npz", u=u, prior=w, center=w @ u, cov=lut[a][-1])
    r = pd.concat(rows, ignore_index=True)
    ml = q[q.kind == "ml"].copy()
    ml["mid"] = 1 - ml.mid60
    r = r.merge(
        ml[["game_id", "mid", "move90", "cutoff", "bar_end", "ticker"]],
        how="left",
        on="game_id",
        validate="1:1",
    )
    assert r.game_date.is_monotonic_increasing and r.mid.count() == len(ml)
    matched = r.mid.notna()
    g = r[matched]
    r.loc[matched, ["blend", "residual", "past", "beta", "momentum"]] = market(
        pd.to_datetime(g.game_date).values.astype("datetime64[D]").astype(int),
        g.y.values,
        g.full.values,
        g.mid.values,
        -g.move90.values,
    )
    r.to_csv(O / f"{s}.csv", index=False)
    levels = {
        k: list(zip(z.kind, z.line, z.mid60))
        for k, z in q[q.kind != "ml"].groupby("game_id")
    }
    stats = []
    lines = []
    for i, x in enumerate(r.itertuples()):
        if i % 200 == 0:
            stop()
        u, w, c, cov = lut[x.fold]
        weights = law(u, w, c, cov, np.array([x.mu_m, x.mu_t]), x.scale, x.full)
        for method in ["full", "blend", "residual"]:
            p = getattr(x, method)
            if not np.isfinite(p):
                continue
            v = weights if method == "full" else anchor(weights, u[:, 0], p)
            stats.append(dict(game_id=x.game_id, model=method, **summarize(u, v)))
            for kind, line, price in levels.get(x.game_id, []):
                if kind == "spread":
                    z = -u[:, 0]
                    label = -x.m
                    threshold = -line
                else:
                    z = u[:, 1]
                    label = x.t
                    threshold = line
                outcome = settle(z, threshold, v)
                lines.append(
                    dict(
                        game_id=x.game_id,
                        model=method,
                        kind=kind,
                        line=line,
                        price=price,
                        y=float(label > threshold) if label != threshold else np.nan,
                        prob=outcome["win"] / (1 - outcome["push"]),
                        push=outcome["push"],
                    )
                )
    pd.DataFrame(stats).to_csv(O / f"{s}-laws.csv", index=False)
    pd.DataFrame(lines).to_csv(O / f"{s}-lines.csv", index=False)
    meta = dict(
        data=digest,
        quotes=sha(Q),
        folds=sha(foldpath),
        seconds=time.monotonic() - start,
        feature_seconds=float(features["runtime"]),
        config=cfg,
        rows=len(r),
        timed=len(g),
    )
    (O / f"{s}.json").write_text(json.dumps(meta))
    print(s, len(r), len(g), round(meta["seconds"], 1))


if __name__ == "__main__":
    for sport in SPEC:
        run(sport)
