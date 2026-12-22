from experiments.cache import *
from models.fit import loss, adjust, logit
from scipy.optimize import minimize
from scipy.special import expit


def paired(d, delta):
    weeks = pd.to_datetime(d).dt.to_period("W")
    a = (
        pd.DataFrame(dict(week=weeks.to_numpy(), x=np.asarray(delta)))
        .groupby("week")
        .x.agg(["sum", "size"])
        .values
    )
    n = len(a)
    ix = np.random.default_rng(2212).integers(n, size=(3000, n))
    boot = a[ix].sum(axis=1)
    lo, hi = np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975])
    return dict(weeks=n, delta=np.mean(delta), lo=lo, hi=hi)


def scores(d, p, y, b):
    p = np.clip(np.array(p), 0.0001, 0.9999)
    y = np.array(y)
    l = loss(y, p)
    delta = l - loss(y, b)
    X = np.column_stack([np.ones(len(y)), logit(p)])
    fit = minimize(
        lambda v: np.logaddexp(0, X @ v).sum() - y @ (X @ v), [0.0, 1.0], method="BFGS"
    )
    ece = np.sum(np.abs(np.bincount((p * 10).astype(int), weights=y - p))) / len(y)
    return dict(
        n=len(y),
        logloss=l.mean(),
        brier=((p - y) ** 2).mean(),
        ece=ece,
        intercept=fit.x[0],
        slope=fit.x[1],
        **paired(d, delta),
    )


def report():
    tables = {
        k: []
        for k in ["moneyline", "season", "lines", "coverage", "diagnostics", "folds"]
    }
    for s in SPEC:
        stop()
        d = pd.read_csv(O / f"{s}.csv", dtype={"game_id": str})
        if s == "NCAAB":
            d = d.merge(
                pd.read_csv(O / "sequential.csv", dtype={"game_id": str}),
                on="game_id",
                validate="1:1",
                how="left",
            )
            assert d.sequential.notna().all()
        clean = d.dropna(subset=["y"])
        laws = pd.read_csv(O / f"{s}-laws.csv", dtype={"game_id": str}).merge(
            d, on="game_id"
        )
        lines = pd.read_csv(O / f"{s}-lines.csv", dtype={"game_id": str}).merge(
            d[["game_id", "game_date"]], on="game_id"
        )
        for group, g in [
            ("development", clean),
            ("paired", clean.dropna(subset=["mid"])),
        ]:
            base = "mid" if group == "paired" else "slow"
            for model in (
                ["mid", "full", "blend", "residual"]
                if base == "mid"
                else ["elo", "slow", "multi", "full"]
                + (["kalman", "sequential"] if s == "NCAAB" else [])
            ):
                tables["moneyline"].append(
                    dict(
                        sport=s,
                        group=group,
                        model=model,
                        baseline=base,
                        **scores(g.game_date, g[model], g.y, g[base]),
                    )
                )
                for season, t in g.groupby("season"):
                    tables["season"].append(
                        dict(
                            sport=s,
                            group=group,
                            model=model,
                            season=season,
                            n=len(t),
                            loss=loss(t.y, t[model]).mean(),
                            delta=(loss(t.y, t[model]) - loss(t.y, t[base])).mean(),
                        )
                    )
        if s == "NCAAB":
            tables["moneyline"].append(
                dict(
                    sport=s,
                    group="legacy",
                    model="full",
                    baseline="kalman",
                    **scores(clean.game_date, clean.full, clean.y, clean.kalman),
                )
            )
            for method in ["full", "multi"]:
                tables["moneyline"].append(
                    dict(
                        sport=s,
                        group="daily",
                        model=method,
                        baseline="sequential",
                        **scores(
                            clean.game_date, clean[method], clean.y, clean.sequential
                        ),
                    )
                )
        for metric in ["early", "se", "leverage_sd", "vol", "disagreement"]:
            a = clean[metric]
            for part, ii in [
                ("low", a <= a.quantile(0.25)),
                ("high", a >= a.quantile(0.75)),
            ]:
                g = clean[ii]
                tables["diagnostics"].append(
                    dict(
                        sport=s,
                        metric=metric,
                        part=part,
                        n=len(g),
                        mae=abs(g.m - g.mu_m).mean(),
                        loss=loss(g.y, g.full).mean(),
                        delta=(loss(g.y, g.full) - loss(g.y, g.slow)).mean(),
                    )
                )
        for f, t in clean.groupby("fold"):
            tables["folds"].append(
                dict(
                    sport=s,
                    fold=f,
                    n=len(t),
                    prob_std=t.full.std(),
                    mean=t.full.mean(),
                    loss=loss(t.y, t.full).mean(),
                    vol=t.vol.mean(),
                    residual=(t.y - t.full).mean(),
                    drift_vs_initial=t.full.mean()
                    - clean[clean.fold == clean.fold.min()].full.mean(),
                )
            )
        for model, t in laws.groupby("model"):
            for v, col in [("m", "margin"), ("t", "total")]:
                e = t[v] - t[col]
                tables["coverage"].append(
                    dict(
                        sport=s,
                        model=model,
                        target=col,
                        n=len(t),
                        mae=abs(e).mean(),
                        rmse=np.sqrt((e**2).mean()),
                        coverage=t[v].between(t[v + "lo"], t[v + "hi"]).mean(),
                        width=(t[v + "hi"] - t[v + "lo"]).mean(),
                    )
                )
        for (kind, model), g in (
            lines[lines.game_id.isin(d[d.mid.notna()].game_id)]
            .dropna()
            .groupby(["kind", "model"])
        ):
            tables["lines"].append(
                dict(
                    sport=s,
                    kind=kind,
                    model=model,
                    **scores(g.game_date, g.prob, g.y, g.price),
                )
            )
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(O / f"{key}.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    report()
