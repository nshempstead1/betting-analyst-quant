"""Contract v2. Historical forecasts only. Close columns attached after freezing."""

from experiments.cache import *
from models.law import law, summarize, settle
from models.fit import market, loss
from experiments.evaluate import scores, paired
from scipy.special import logit
from sklearn.metrics import roc_auc_score

SNAP = Path(
    "/opt/quant-v2-independent-audit/quant-v2-independent-audit/market_snapshots"
)
tier = "HISTORICALLY_RECONSTRUCTED"


def opens(r):
    g = r[r.open_p_home.between(0.001, 0.999)]
    if len(g):
        predictions = market(
            pd.to_datetime(g.game_date).values.astype("datetime64[D]").astype(int),
            g.y.values,
            g.full.values,
            g.open_p_home.values,
            g.early.values * (logit(g.full.values) - logit(g.open_p_home.values)),
        )
        r.loc[g.index, ["informed", "residual_open"]] = predictions[:, :2]
    return r


def contract(s, method, g):
    rows = []
    lut = {}
    for i, x in enumerate(g.itertuples()):
        if i % 250 == 0:
            stop()
        if x.fold not in lut:
            lut[x.fold] = dict(np.load(O / f"{s}-{x.fold}.npz"))
        a = lut[x.fold]
        u = a["u"]
        target = np.array([x.mu_m, x.mu_t])
        if method != "full":
            market_target = np.array([-x.open_spread_home, x.open_total])
            target = np.where(
                np.isfinite(market_target), 0.8 * market_target + 0.2 * target, target
            )
        p = getattr(x, method)
        w = law(u, a["prior"], a["center"], a["cov"], target, x.scale, p)
        v = summarize(u, w)

        def bet(z, k):
            if not np.isfinite(k):
                return np.nan, np.nan
            b = settle(z, k, w)
            return b["win"] / (1 - b["push"]), b["push"]

        cover, ps = bet(u[:, 0], -x.open_spread_home)
        over, pt = bet(u[:, 1], x.open_total)
        rows.append(
            dict(
                p_home=p,
                pred_margin=v["margin"],
                pred_total=v["total"],
                pred_margin_sd=v["msd"],
                pred_total_sd=v["tsd"],
                p_home_cover=cover,
                p_over=over,
                spread_push=ps,
                total_push=pt,
                p_tie=v["tie"],
                margin_low=v["mlo"],
                margin_high=v["mhi"],
                total_low=v["tlo"],
                total_high=v["thi"],
                expected_home=v["home"],
                expected_away=v["away"],
            )
        )
    df = (
        g[
            [
                "game_id",
                "game_date",
                "season",
                "home_team",
                "away_team",
                "neutral_site",
                "home_score",
                "away_score",
                "m",
                "t",
                "y",
                "train_cutoff_date",
                "open_p_home",
                "open_spread_home",
                "open_total",
            ]
        ]
        .rename(columns={"m": "actual_margin", "t": "actual_total", "y": "home_win"})
        .reset_index(drop=True)
    )
    df["provider"] = "codex"
    df["developer"] = "codex"
    df["model_version"] = f"codex_{s.lower()}_{method}_3.1.0"
    df["is_independent_provider_submission"] = True
    df["verification_tier"] = tier
    df["execution_tier"] = "NO_EXECUTION"
    return pd.concat([df, pd.DataFrame(rows)], axis=1)


def ci(day, v):
    z = (
        pd.DataFrame({"date": day.to_numpy(), "v": np.asarray(v)})
        .groupby("date")
        .v.agg(["sum", "size"])
        .values
    )
    n = len(z)
    k = np.random.default_rng(1337).integers(n, size=(600, n))
    b = z[k].sum(axis=1)
    l, h = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
    return dict(n_clusters=n, ci_lo=l, ci_hi=h)


def summary(df):
    y = df.home_win.values
    p = df.p_home.values
    br = ((y - p) ** 2).mean()
    out = dict(
        n_games=len(df),
        log_loss=loss(y, p).mean(),
        brier=br,
        brier_skill_score=1 - br / y.var(),
        accuracy=((p >= 0.5) == y).mean(),
        ece=np.abs(np.bincount((10 * p).astype(int), weights=y - p)).sum() / len(p),
        roc_auc=roc_auc_score(y, p),
        margin_mae=abs(df.pred_margin - df.actual_margin).mean(),
        total_mae=abs(df.pred_total - df.actual_total).mean(),
    )
    for tag in ["open", "close"]:
        k = tag + "_p_home"
        g = df.dropna(subset=[k])
        if not len(g):
            continue
        e = loss(g.home_win, g.p_home)
        m = loss(g.home_win, g[k])
        out["matched_open_market_ml" if tag == "open" else "matched_market_ml"] = dict(
            n_matched=len(g),
            market_log_loss=m.mean(),
            model_log_loss=e.mean(),
            ll_diff_model_minus_market=(e - m).mean(),
            ll_diff_ci=ci(g.game_date, e - m),
        )
        for field, price, sign in [
            ("margin", "spread_home", -1),
            ("total", "total", 1),
        ]:
            h = df.dropna(subset=[tag + "_" + price])
            if not len(h):
                continue
            a = h["actual_" + field]
            b = abs(h["pred_" + field] - a)
            v = abs(sign * h[tag + "_" + price] - a)
            out[
                ("matched_" if tag == "close" else "matched_open_")
                + price.split("_")[0]
            ] = dict(
                n_matched_incl_pushes=len(h),
                n_pushes=int((v < 1e-6).sum()),
                vegas_mae_incl_pushes=v.mean(),
                n_matched=len(h),
                model_mae=b.mean(),
                vegas_mae=v.mean(),
                mae_diff_model_minus_vegas=(b - v).mean(),
                ci=ci(h.game_date, b - v),
            )
    return out


if __name__ == "__main__":
    pkg = O / "submission"
    for folder in ["predictions", "statistical_tests"]:
        (pkg / folder).mkdir(parents=True, exist_ok=True)
    ex = []
    stats = {}
    results = []
    paired_lines = []
    for s in SPEC:
        start = time.monotonic()
        stats[s] = {"models": {}}
        d, digest = data(s)
        d["train_cutoff_date"] = d.game_date.map(
            dict(zip(d.game_date.unique()[1:], d.game_date.unique()[:-1]))
        )
        r = pd.read_csv(
            O / f"{s}.csv",
            dtype={"game_id": str},
            usecols=[
                "game_id",
                "game_date",
                "y",
                "full",
                "early",
                "scale",
                "fold",
                "mu_m",
                "mu_t",
            ],
        )
        r = r.merge(d, on=["game_id", "game_date"], validate="1:1").dropna(subset=["y"])
        path = SNAP / f"{s.lower()}_market_snapshots.csv"
        keys = ["game_id", "game_date", "home_team", "away_team"]
        raw = pd.read_csv(
            path,
            dtype={"game_id": str},
            usecols=keys + ["open_p_home", "open_spread_home", "open_total"],
        )
        r = opens(r.merge(raw, on=keys, how="left", validate="1:1"))
        assert r.game_date.is_monotonic_increasing
        frozen = {}
        for method in ["full", "informed", "residual_open"]:
            if method not in r:
                continue
            frozen[method] = contract(s, method, r.dropna(subset=[method]))
        close = pd.read_csv(
            path,
            dtype={"game_id": str},
            usecols=keys + ["close_p_home", "close_spread_home", "close_total"],
        )
        for method, df in frozen.items():
            df = df.merge(close, on=keys, how="left", validate="1:1")
            assert (
                df.game_id.is_unique
                and (df.train_cutoff_date < df.game_date).all()
                and df.p_home.between(0, 1).all()
            )
            k = "codex_" + method
            filename = f"predictions/{s.lower()}_{k}.csv"
            df.to_csv(pkg / filename, index=False)
            md = summary(df)
            stats[s]["models"][k] = md
            for tag in ["open", "close"]:
                g = df.dropna(subset=[tag + "_p_home"])
                if len(g):
                    results.append(
                        dict(
                            sport=s,
                            method=method,
                            vs=tag,
                            market=loss(g.home_win, g[tag + "_p_home"]).mean(),
                            **scores(
                                g.game_date, g.p_home, g.home_win, g[tag + "_p_home"]
                            ),
                        )
                    )
            ex.append(
                dict(
                    provider="codex",
                    developer="codex",
                    provider_key=k,
                    sport=s,
                    experiment_id=df.model_version.iloc[0],
                    model_version=df.model_version.iloc[0],
                    verification_tier=tier,
                    execution_tier="NO_EXECUTION",
                    is_independent_provider_submission=True,
                    predictions_file=filename,
                    sha256=sha(pkg / filename),
                    dataset=digest,
                    market_sha256=sha(path),
                    seconds_cumulative=time.monotonic() - start,
                )
            )
        print(s, len(r), r.open_p_home.count(), round(time.monotonic() - start, 2))
    (pkg / "experiment_manifest.json").write_text(
        json.dumps(dict(experiments=ex), indent=2, allow_nan=False)
    )
    (pkg / "statistical_tests/corrected_backtest_summary.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False)
    )
    pd.DataFrame(results).to_csv(O / "opening.csv", index=False, float_format="%.7f")
