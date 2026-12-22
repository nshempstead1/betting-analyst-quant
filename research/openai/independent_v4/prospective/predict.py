"""Offline prospective adapter. Exactly one scheduled date per call."""

from common import *
from collections import defaultdict
from zoneinfo import ZoneInfo
import hashlib, sys, time, io, csv
import pandas as pd, numpy as np
from scipy.special import logit, expit
from models.graph import graph, prepare, SPEC
from models.fit import forecast, adjust
from models.law import law, settle, summarize
import candidate, pool

keys = "game_id game_date season home_team away_team neutral_site scheduled_start_utc observed_utc open_p_home open_spread_home open_total".split()
cols = """game_id game_date season home_team away_team neutral_site home_score away_score actual_margin actual_total home_win provider model_version train_cutoff_date p_home pred_margin pred_total pred_margin_sd pred_total_sd p_home_cover p_over open_p_home open_spread_home open_total close_p_home close_spread_home close_total scheduled_start_utc prediction_utc feature_availability_utc data_cutoff_utc quote_utc model_sha256 spread_push total_push""".split()


def validate(rows, day):
    assert rows and len({x["game_id"] for x in rows}) == len(rows)
    for x in rows:
        assert (
            set(x) == set(keys)
            and x["game_date"] == day
            and x["home_team"] != x["away_team"]
            and x["neutral_site"] in (0, 1)
        )
        t = utc(x["scheduled_start_utc"])
        assert t.astimezone(ZoneInfo("America/New_York")).date().isoformat() == day
        assert utc(x["observed_utc"]) <= utc(now()) < t
        assert x["open_p_home"] is None or 0.001 < x["open_p_home"] < 0.999
        for k in keys[-2:]:
            assert x[k] is None or np.isfinite(x[k])


def digest(v):
    return hashlib.sha256(encode(v).encode()).hexdigest()


def sources(s, a):
    paths = [
        Path("predict.py"),
        Path("common.py"),
        Path("run.sh"),
        *[T / f"code/models/{k}.py" for k in ("fit", "graph", "law")],
        T / f"dev/{s}/data.csv",
        T / f"dev/{s}/folds.json",
        T / f"out/{s}-{a}.npz",
        T / f"out/{s}.csv",
        T / f"out/submission/predictions/{s.lower()}_codex_full.csv",
        O / f"{s}-gate.csv",
        *[O.parent / f"code/{k}.py" for k in ("base", "pool", "candidate")],
    ]
    if s == "NHL":
        paths.append(O / "candidate.json")
    if s == "NCAAB":
        paths.extend([T / "out/legacy.py", O.parent / "code/college.py"])
    return {p.name: sha(p) for p in paths}


def gates(d):
    delta = logit(d.full) - logit(d.open_p_home)
    return np.column_stack(
        [
            np.ones(len(d)),
            d.early.clip(0, 1),
            (d.se * 20).clip(0, 2),
            (d.disagreement * 10).clip(0, 2),
            (d.vol - 1).clip(-1, 2),
            abs(delta).clip(0, 2),
            (d.quality * 10).clip(0, 2),
        ]
    )


def generate(s, day, rows):
    a = [
        r[1]
        for r in json.loads((T / f"dev/{s}/folds.json").read_text())
        if r[0] == "outer"
    ][-1]
    files = sources(s, a)
    if Path("pins.json").exists():
        assert files == json.loads(Path("pins.json").read_text())[s]
    h = prepare(pool.read(T / f"dev/{s}/data.csv"), s)
    cutoff = h.game_date.max()
    assert (
        cutoff == "2026-12-14" and (pd.Timestamp(day) - pd.Timestamp(cutoff)).days >= 2
    )
    f = pd.DataFrame(rows)
    conf = {}
    for r in h.itertuples():
        for k in ("home", "away"):
            conf[getattr(r, k + "_team")] = getattr(r, k + "_conf", None)
    for k in ["home", "away"]:
        assert set(f[k + "_team"]) <= set(conf)
        if s == "NCAAB":
            f[k + "_conf"] = f[k + "_team"].map(conf)
    d = pd.concat([h, f], ignore_index=True)
    assert (
        d.game_id.is_unique
        and d.iloc[len(h) :][["home_score", "away_score"]].isna().all().all()
    )
    z = graph(d, s)
    dates = pd.to_datetime(d.game_date).values.astype("datetime64[D]").astype(int)
    hist = pool.read(
        T / f"out/{s}.csv",
        usecols=["game_id", "game_date", "early", "full", "y", "fold"],
    )
    assert hist.game_date.max() <= cutoff
    n = len(rows)
    ps = []
    for key in ["slow", "multi", "full"]:
        p, mu, scale, se, *_ = forecast(
            z[key],
            h[["m", "t"]].to_numpy(),
            dates,
            a,
            len(d),
            SPEC[s][2],
            z["vol"],
            z["early"],
        )
        ps.append(p[-n:])
    np.testing.assert_allclose(p[:-n], hist[hist.fold == a].full, rtol=0, atol=1e-12)
    dis = np.std(ps, axis=0, ddof=1)
    g = hist.merge(
        pool.read(
            T / f"out/submission/predictions/{s.lower()}_codex_full.csv",
            usecols=["game_id", "open_p_home"],
        ),
        validate="1:1",
    )
    g = g[g.open_p_home.between(0.001, 0.999)]
    delta = logit(g.full) - logit(g.open_p_home)
    beta, _ = adjust(
        np.column_stack([delta, g.early * delta]),
        g.y.values,
        logit(g.open_p_home.values),
        [0, 0],
        np.array([18.0, 25.0]),
    )
    train = pool.read(O / f"{s}-gate.csv")
    assert train.game_date.max() <= cutoff
    coef = pool.adjust(
        gates(train) * (logit(train.full) - logit(train.open_p_home)).values[:, None],
        train.y.values,
        logit(train.open_p_home.values),
        18,
    )
    if s == "NCAAB":
        from college import mod, d as old

        model = mod.OpenAIKalmanNCAAB().fit(old)
    if s == "NHL":
        info = json.loads((O / "candidate.json").read_text())
        state = defaultdict(float)
        for r in h.itertuples():
            u, v = r.home_team, r.away_team
            innovation = (
                r.raw_game_xg5_home - r.raw_game_xg5_away - 0.35 * (state[u] - state[v])
            )
            for t, sg in [(u, 1), (v, -1)]:
                state[t] = 0.88 * state[t] + sg * 0.12 * innovation
    dist = dict(np.load(T / f"out/{s}-{a}.npz"))
    out = []
    for i, x in enumerate(rows):
        stop()
        j = i - n
        q = x["open_p_home"]
        early = z["early"][j]
        home = x["home_team"]
        away = x["away_team"]

        def emit(version, prob, **kw):
            assert 0 < prob < 1 and np.isfinite(list(kw.values())).all()
            r = x.copy()
            seen = r.pop("observed_utc")
            out.append(
                dict(
                    **r,
                    provider="codex",
                    model_version=version,
                    model_sha256=digest([version, files]),
                    train_cutoff_date=cutoff,
                    p_home=prob,
                    feature_availability_utc=seen,
                    data_cutoff_utc=seen,
                    quote_utc=seen if any(x[k] != None for k in keys[-3:]) else None,
                    **kw,
                )
            )

        fund = p[j]
        methods = {"full": fund}
        if s == "NCAAB":
            fund = model.predict_game(
                away=away,
                home=home,
                neutral_site=bool(x["neutral_site"]),
                event_date=day,
            )["hybrid_home_prob"]
            emit("codex_ncaab_kalman_v4_shadow1", fund)
        if q is not None:
            base = logit(q)
            diff = logit(p[j]) - base
            methods.update(
                informed=expit(base + 0.2 * diff),
                residual_open=expit(base + diff * (beta[0] + early * beta[1])),
            )
            frame = pd.DataFrame(
                [
                    dict(
                        full=fund,
                        open_p_home=q,
                        early=early,
                        se=se[j],
                        disagreement=dis[j],
                        vol=z["vol"][j],
                        quality=0.0,
                    )
                ]
            )
            w = np.clip((gates(frame) @ coef)[0], 0, 1)
            emit(
                f"codex_{s.lower()}_gate_v4_shadow1",
                expit(base + w * (logit(fund) - base)),
            )
            if s == "NHL":
                emit(
                    info["version"],
                    candidate.predict(info, day, q, state[home] - state[away]),
                )
        for method, prob in methods.items():
            target = mu[j].copy()
            lines = [
                None if x["open_spread_home"] is None else -x["open_spread_home"],
                x["open_total"],
            ]
            if method != "full":
                for l, k in enumerate(lines):
                    if k is not None:
                        target[l] = 0.8 * k + 0.2 * target[l]
            u = dist["u"]
            weights = law(
                u, dist["prior"], dist["center"], dist["cov"], target, scale[j], prob
            )
            v = summarize(u, weights)
            more = {}
            for l, (value, push) in enumerate(
                [("p_home_cover", "spread_push"), ("p_over", "total_push")]
            ):
                if lines[l] is not None:
                    st = settle(u[:, l], lines[l], weights)
                    more[value] = st["win"] / (1 - st["push"])
                    more[push] = st["push"]
            emit(
                f"codex_{s.lower()}_{method}_3.1.0",
                prob,
                pred_margin=v["margin"],
                pred_total=v["total"],
                pred_margin_sd=v["msd"],
                pred_total_sd=v["tsd"],
                **more,
            )
    assert files == sources(s, a)
    return out, files


def main(s, day):
    start = time.monotonic()
    b = batch(s, day)
    path = b / "predictions.csv"
    if path.exists():
        raise FileExistsError("already sealed")
    raw = (b / "slate.json").read_bytes()
    rows = json.loads(raw)
    validate(rows, day)
    out, files = generate(s, day, rows)
    stop()
    assert raw == (b / "slate.json").read_bytes()
    when = now()
    assert all(
        (utc(r["scheduled_start_utc"]) - utc(when)).total_seconds() > 60 for r in out
    )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for r in out:
        writer.writerow(dict(r, prediction_utc=when))
    save(path, buf.getvalue())
    assert path.read_bytes() == buf.getvalue().encode()
    receipt = dict(
        files=files,
        predictions=sha(path),
        slate=sha(b / "slate.json"),
        runtime_s=round(time.monotonic() - start, 3),
        recorded_utc=now(),
    )
    save(b / "receipt.json", encode(receipt))
    print(s, len(rows), len(out), receipt["runtime_s"], receipt["recorded_utc"])


if __name__ == "__main__":
    main(*sys.argv[1:])
