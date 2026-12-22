"""Private personal modeling only. Any licensed results must credit https://kenpom.com."""

from state import *
from archive import Archive, load
from pool import read, score, correct, days, adjust, loss
from scipy.special import softmax
from datetime import date, timedelta
from collections import defaultdict
import sys, time

ATTRIBUTION = "Ratings data source: https://kenpom.com. Personal research only."


def starts(data):
    return {s: date.fromisoformat(g.game_date.min()) for s, g in data.groupby("season")}


def cohort():
    r = read(K / "base.csv")
    g = d[
        [
            "game_id",
            "season",
            "home_team",
            "away_team",
            "neutral_site",
            "home_win",
            "margin_home",
        ]
    ].merge(r, on="game_id", validate="1:1")
    ref = read(T / "out/NCAAB.csv", usecols=["game_id", "full"]).rename(
        columns={"full": "graph"}
    )
    g = g.merge(ref, on="game_id", validate="1:1")
    q = read(
        T / "out/submission/predictions/ncaab_codex_full.csv",
        usecols=["game_id", "open_p_home"],
    )
    g = g.merge(q, on="game_id", validate="1:1").rename(
        columns={"prob": "kalman", "home_win": "y"}
    )
    g = (
        g[g.open_p_home.between(0.001, 0.999)]
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )
    assert len(g) == 7067 and g.game_id.is_unique
    g["early"] = 1 / (1 + g.games / 12)
    g["bridge"] = 1 / (1 + g.links)
    g["same"] = (g.hc == g.ac).astype(float)
    g["conf_gap"] = g["same"] * logit(g.kalman)
    g["isolation"] = g.bridge * logit(g.kalman)
    g["market_gap"] = logit(g.kalman) - logit(g.open_p_home)
    g["graph_gap"] = logit(g.graph) - logit(g.open_p_home)
    return g


def conference(g):
    # Shrink conference-specific intercept and slope to pooled adjustment.
    levels = sorted(set(g.hc) | set(g.ac))
    z = np.array(
        [[int(a == k) - int(b == k) for k in levels] for a, b in zip(g.hc, g.ac)]
    )
    u = np.array([[int(a == k and b == k) for k in levels] for a, b in zip(g.hc, g.ac)])
    x = np.column_stack(
        [z, u * logit(g.kalman.values)[:, None], g.conf_gap, g.isolation]
    )
    off = logit(g.kalman.values)
    v = off.copy()
    for end, ix, _ in days(g):
        if end > 100:
            v[ix] += x[ix] @ adjust(x[:end], g.y.values[:end], off[:end], 80.0)
    return expit(v)


def baseline(g):
    g = g.copy()
    g["conference"] = conference(g)
    g["schedule"] = correct(g, "kalman", ["conf_gap", "isolation", "early", "bridge"])
    g["market_control"] = correct(
        g, "open_p_home", ["market_gap", "graph_gap", "early", "bridge", "var"]
    )
    return g


def align(g, archive):
    rows = []
    for x in g.itertuples():
        h, a = [
            archive.lookup(x.season, t, x.game_date) for t in [x.home_team, x.away_team]
        ]
        if not h or not a or any(v["pre"] is None or v["rate"] is None for v in (h, a)):
            continue
        diff = h["value"] - a["value"]
        rows.append(
            dict(
                game_id=x.game_id,
                external_home_strength=h["value"],
                external_away_strength=a["value"],
                external=diff,
                rate=h["rate"] - a["rate"],
                age=max(a["age"], h["age"]),
            )
        )
    if not rows:
        raise ValueError("no eligible intersection")
    u = g.merge(pd.DataFrame(rows), on="game_id", validate="1:1")
    u["ratings_only"] = ndtr(
        (u.external * 0.685 + 3.1 * (1 - u.neutral_site)) / 11.45
    ).clip(0.001, 0.999)
    u["gap"] = logit(u.ratings_only) - logit(u.kalman)
    u["signed_difference"] = u.external - u.net
    u["external_market"] = logit(u.ratings_only) - logit(u.open_p_home)
    return u.reset_index(drop=True)


def dynamic(g):
    z = g.gap.to_numpy()
    x = np.column_stack(
        [np.ones(len(g)), g.early, np.minimum(g["var"], 2), g.bridge, g.age / 7, g.same]
    )
    off = logit(g.kalman.values)
    w = np.zeros(len(g))
    corr = np.full(len(g), np.nan)
    for end, ix, _ in days(g):
        if end < 100:
            continue
        # covariances of paired probability errors computed only from past labels
        errors = g[["kalman", "ratings_only"]].values[:end] - g.y.values[:end, None]
        c = np.cov(errors.T)
        covweight = np.clip(
            (c[0, 0] - c[0, 1]) / max(c[0, 0] + c[1, 1] - 2 * c[0, 1], 1e-8), 0, 1
        )
        corr[ix] = c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])
        b = adjust(x[:end] * z[:end, None], g.y.values[:end], off[:end], 40)
        w[ix] = 0.5 * covweight + 0.5 * np.clip(x[ix] @ b, 0, 1)
    g["weight"] = w
    g["error_correlation"] = corr
    g["dynamic"] = expit(off + w * z)
    g["dynamic_trend"] = correct(
        g, "dynamic", ["rate", "signed_difference", "age", "conf_gap", "isolation"]
    )
    g["market_plus"] = correct(
        g,
        "open_p_home",
        [
            "market_gap",
            "graph_gap",
            "early",
            "bridge",
            "var",
            "external_market",
            "rate",
            "signed_difference",
        ],
    )
    return g


def evaluate(g, methods, reference):
    assert g.game_id.is_unique and g.game_date.is_monotonic_increasing
    assert g[methods].notna().all().all()
    out = []
    for method in methods:
        for b in reference:
            p = g[method].to_numpy()
            assert np.all((p > 0) & (p < 1))
            out.append(dict(method=method, reference=b, **score(g, g[b], p)))
    return pd.DataFrame(out)


def synthetic():
    # Random paths independent of games and results, solely to exercise the IO and fitting path.
    rng = np.random.default_rng(734)
    rows = []
    first = starts(d)
    for s, g in d.groupby("season"):
        for t in sorted(set(g.home_team) | set(g.away_team)):
            v = rng.normal(0, 8)
            for i in range(
                -1, (date.fromisoformat(g.game_date.max()) - first[s]).days + 1, 5
            ):
                stamp = (first[s] + timedelta(days=i)).isoformat()
                v += rng.normal()
                rows.append(
                    dict(
                        team=t,
                        season=s,
                        preseason=str(i < 0).lower(),
                        archive_date=stamp,
                        available_date=stamp,
                        adj_em=v,
                    )
                )
    return Archive(rows, first)


def run(a, path, synthetic_test=False):
    path.mkdir(exist_ok=True)
    g = baseline(align(cohort(), a))
    for name, mode, rho in [
        ("initialized", "init", 0.0),
        ("naive_measure", "measure", 0.0),
        ("tempered_measure", "measure", 0.75),
        ("combined", "enhanced", 0.75),
        ("correlated", "correlated", 0.25),
    ]:
        stop()
        file = path / (name + ".csv")
        if not file.exists():
            v = calibrated(replay(d, a, mode, rho), d)
            v[["game_id", "prob"]].to_csv(file.with_suffix(".tmp"), index=False)
            file.with_suffix(".tmp").replace(file)
        g = g.merge(
            read(file).rename(columns={"prob": name}),
            on="game_id",
            validate="1:1",
            how="left",
        )
        print("checkpoint", name)
    g = dynamic(g)
    result = evaluate(
        g,
        [
            "kalman",
            "graph",
            "conference",
            "schedule",
            "ratings_only",
            "initialized",
            "naive_measure",
            "tempered_measure",
            "combined",
            "correlated",
            "dynamic",
            "dynamic_trend",
            "open_p_home",
            "market_control",
            "market_plus",
        ],
        ["kalman", "open_p_home", "market_control"],
    )
    assert result.n.nunique() == 1 and result.n.iloc[0] == len(g)
    from speed import response

    # Forecast file and all training operations are finished before outcome diagnostics.
    lag = response(g)
    if synthetic_test:
        assert len(lag) > 0
        print(
            "SYNTHETIC schema checks only",
            len(g),
            "matched",
            len(result),
            "paired checks",
        )
        return
    lag.assign(source=source).to_csv(path / "private_response.csv", index=False)
    (path / "ATTRIBUTION.txt").write_text(ATTRIBUTION)
    result.assign(source=source).to_csv(path / "private_results.csv", index=False)
    g.assign(source=source).to_csv(path / "private_predictions.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "controls":
        g = baseline(cohort())
        evaluate(
            g,
            [
                "kalman",
                "graph",
                "conference",
                "schedule",
                "open_p_home",
                "market_control",
            ],
            ["kalman", "open_p_home"],
        ).to_csv(K / "controls.csv", index=False)
    elif sys.argv[1] == "fixture":
        run(synthetic(), K / "fixture", True)
    elif sys.argv[1] == "private":
        manifest = Path(sys.argv[2])
        a = load(manifest, starts(d))
        version = hashlib.sha256(
            manifest.read_bytes()
            + Path("state.py").read_bytes()
            + Path("study.py").read_bytes()
            + Path("archive.py").read_bytes()
        ).hexdigest()
        run(a, K / ("private-" + version))
    else:
        raise ValueError("unknown mode")
