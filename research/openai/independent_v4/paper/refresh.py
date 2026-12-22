from predict import *
from schedule import slate, cache
from datetime import timedelta

store = O.parent / "paper/data"


def history(s, day):
    original = prepare(pool.read(T / f"dev/{s}/data.csv"), s)
    fields = "game_id season game_date home_team away_team home_score away_score home_win neutral_site".split()
    fields += (
        "went_ot raw_game_shots_home raw_game_shots_away raw_game_xg_home raw_game_xg_away raw_game_xg5_home raw_game_xg5_away"
        if s == "NHL"
        else "actual_pace" + (" home_conf away_conf" if s == "NCAAB" else "")
    ).split()
    cachefile = cache(s)
    before = sha(cachefile)
    extra = pool.read(cachefile, usecols=fields)
    assert sha(cachefile) == before
    extra = extra[
        (extra.game_date > original.game_date.max()) & (extra.game_date < day)
    ]
    assert extra.game_id.is_unique and extra.game_date.max() == str(
        pd.Timestamp(day).date() - timedelta(days=1)
    ), "prior day cache missing"
    assert (
        extra.drop(columns=["home_conf", "away_conf"], errors="ignore")
        .notna()
        .all()
        .all()
    ), extra.isna().sum().to_dict()
    extra = prepare(extra, s)
    h = pd.concat([original, extra], ignore_index=True)
    assert h.game_id.is_unique
    return h, len(extra), digest(extra.to_csv(index=False))


def refresh(s, day):
    stop()
    h, nextra, hh = history(s, day)
    n, rows = slate(s, day)
    rows = [
        r
        for r in rows
        if (utc(r["scheduled_start_utc"]) - utc(now())).total_seconds() > 90
    ]
    print(s, h.game_date.max(), nextra, n, len(rows))
    if not rows:
        return
    validate(rows, day)
    a = [
        r[1]
        for r in json.loads((T / f"dev/{s}/folds.json").read_text())
        if r[0] == "outer"
    ][-1]
    lawpath = T / f"out/{s}-{a}.npz"
    files = {
        p.name: sha(p)
        for p in [
            Path("refresh.py"),
            Path("schedule.py"),
            lawpath,
            T / f"dev/{s}/data.csv",
            T / f"dev/{s}/folds.json",
            *[T / f"code/models/{k}.py" for k in ("fit", "graph", "law")],
        ]
    }
    pins = json.loads((O.parent / "forecast/code/pins.json").read_text())[s]
    assert all(files[k] == pins[k] for k in files if k in pins)
    files["append"] = hh
    f = pd.DataFrame(rows)
    if s == "NCAAB":
        conf = {}
        for r in h.itertuples():
            conf.update({r.home_team: r.home_conf, r.away_team: r.away_conf})
        for k in ["home", "away"]:
            f[k + "_conf"] = f[k + "_team"].map(conf)
    d = pd.concat([h, f], ignore_index=True)
    assert d.game_id.is_unique and h.game_date.max() < day
    z = graph(d, s)
    dates = pd.to_datetime(d.game_date).values.astype("datetime64[D]").astype(int)
    p, mu, scale, *_ = forecast(
        z["full"],
        h[["m", "t"]].to_numpy(),
        dates,
        a,
        len(d),
        SPEC[s][2],
        z["vol"],
        z["early"],
    )
    ref = pool.read(T / f"out/{s}.csv", usecols=["fold", "full"])
    ref = ref[ref.fold == a].full
    np.testing.assert_allclose(p[: len(ref)], ref, rtol=0, atol=1e-12)
    dist = dict(np.load(lawpath))
    u = dist["u"]
    out = []
    for j, x in enumerate(rows, -len(rows)):
        q = x["open_p_home"]
        target = mu[j].copy()
        prob = p[j]
        if q is not None:
            prob = expit(0.8 * logit(q) + 0.2 * logit(prob))
            for l, k in enumerate(["open_spread_home", "open_total"]):
                if x[k] is not None:
                    target[l] = 0.8 * x[k] * (-1 if l == 0 else 1) + 0.2 * target[l]
        w = law(u, dist["prior"], dist["center"], dist["cov"], target, scale[j], prob)

        def pmf(i):
            return {
                str(int(t)): float(w[u[:, i] == t].sum()) for t in np.unique(u[:, i])
            }

        v = (
            "codex_"
            + s.lower()
            + ("_informed" if q is not None else "_full")
            + "_paper_v4.1"
        )
        out.append(
            dict(
                **x,
                model_version=v,
                model_sha256=digest([v, files]),
                p_home=prob,
                independent_p_home=p[j],
                margin=pmf(0),
                total=pmf(1),
                history_through=h.game_date.max(),
                data_cutoff_utc=x["observed_utc"],
                provider="codex",
                sport=s,
            )
        )
    stop()
    t = now()
    assert all(utc(t) < utc(x["scheduled_start_utc"]) for x in out)
    b = store / f"{s}-{day}"
    dest = b / (t + ".json")
    save(
        dest,
        encode(
            dict(
                prediction_utc=t, scheduled=n, added=nextra, inputs=files, forecasts=out
            )
        ),
    )
    save(
        dest.with_suffix(".receipt"), encode(dict(recorded_utc=now(), sha256=sha(dest)))
    )
    print("sealed", t, len(out), sum(x["open_p_home"] != None for x in out))


if __name__ == "__main__":
    refresh(*sys.argv[1:])
