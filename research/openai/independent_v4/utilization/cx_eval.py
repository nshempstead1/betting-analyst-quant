"""Offline assessment. All estimates conditional on historical calendar reconstruction."""

from inventory import *
from scipy.special import ndtr, expit, logit
import pandas as pd, numpy as np
import time

D = (
    L
    / "data/sportsdataio_discovery/manifests/releases/dlab_v2_20261224T001533Z_899705.json"
)
prices = L / "data/approved_price_exports"
pins = {
    2025: "258a3830f20907dd346f67b527a9f070f8692c8aed39ab0e02ce8ceb0d95690f",
    2026: "bbfbb40a6175f05b0c46f85df3506e18320f7799d7eafecf23e4241580746f76",
}


def cluster(v, date):
    v = np.asarray(v)
    a = float(v.mean())
    days = np.array(date)
    b = pd.Series(v - a).groupby(days).sum()
    if len(b) < 2:
        return [a, None, None]
    z = 1.96 * np.linalg.norm(b) * np.sqrt(len(b) / (len(b) - 1)) / len(v)
    return [a, float(a - z), float(a + z)]


def loss(y, p):
    return -np.log(np.where(y, p, 1 - p).clip(1e-7, 1))


def score(y, p):
    return dict(
        n=len(y),
        log_loss=float(loss(y, p).mean()),
        brier=float(((y - p) ** 2).mean()),
        ece10=float(
            sum(
                abs((p - y)[np.minimum(9, (10 * p).astype(int)) == k].sum())
                for k in range(10)
            )
            / len(y)
        ),
    )


def games(g, arms):
    y = (g.home_score > g.away_score).to_numpy()
    keep = (g.home_score != g.away_score).to_numpy()
    out = {}
    for j, a in enumerate(arms):
        p = g[a].to_numpy()
        ll = loss(y, p)
        row = score(y[keep], p[keep])
        row.update(
            margin_mae=float((g.home_score - g.away_score - g[a + "M"]).abs().mean()),
            total_mae=float((g.home_score + g.away_score - g[a + "T"]).abs().mean()),
            all_games=len(g),
            ties=int((~keep).sum()),
        )
        if j:
            row["delta_from_previous95"] = cluster(
                (ll - loss(y, g[arms[j - 1]].to_numpy()))[keep], g.day[keep]
            )
        out[a] = row
    return out


def bridge(s, g, year):
    f = prices / f"dlab_price_only_{year}.parquet"
    assert sha(f) == pins[year]
    q = pd.read_parquet(f, filters=[("sport", "=", s)])
    q.game_date = q.game_date.astype(str).str[:10]
    assert q.game_date.str.startswith(str(year)).all()
    audit = dict(
        export_sha256=sha(f),
        rows=len(q),
        independently_observed=int(q.observation_timestamp_utc.notna().sum()),
        coverage=[q.game_date.min(), q.game_date.max()],
    )
    assert not audit["independently_observed"]
    if year == 2026:
        (r,) = [
            r
            for r in json.loads(D.read_text())["datasets"]
            if r["sport"] == s and r["dataset"] == "pregame_odds"
        ]
        path = Path(r["object_path"])
        assert sha(path) == r["sha256"] and r["unscrambled_verified"]
        cols = ["game_id", "date_time_utc", "home_team", "away_team"]
        z = pd.read_parquet(path, columns=cols)
        audit["crosswalk"] = dict(
            hash=r["sha256"],
            release=D.stem,
            file=r["dataset_key"],
            rows=len(z),
            fields=cols,
        )
        z.game_id = "dlab_" + s.lower() + "_" + z.game_id.astype(str)
        z = z.rename(
            columns={
                "date_time_utc": "scheduled_start_utc",
                "home_team": "hn",
                "away_team": "an",
            }
        )
        z = z[~z.game_id.duplicated(False)]
        q = q.merge(z, on=["game_id", "scheduled_start_utc"], validate="m:1").drop(
            columns="game_id"
        )
        audit["confirmed_id_and_start"] = len(q)
        maps = {
            "NBA": {
                "NY": "NYK",
                "GS": "GSW",
                "NO": "NOP",
                "SA": "SAS",
                "WSH": "WAS",
                "UTAH": "UTA",
                "PHO": "PHX",
            },
            "NHL": {
                "NJ": "NJD",
                "TB": "TBL",
                "SJ": "SJS",
                "LA": "LAK",
                "VEG": "VGK",
                "MON": "MTL",
                "NAS": "NSH",
                "WAS": "WSH",
            },
            "NFL": {"WSH": "WAS", "LAR": "LA"},
        }.get(s, {})
        if s == "NCAAB":
            from cx_names import aliases

            maps = aliases(g, z)
            audit["verified_team_aliases"] = len(maps)
        k = ["day", "hn", "an"]
        g = g[k + ["game_id"]].copy()
        for col in ["hn", "an"]:
            q[col] = q[col].replace(maps)
            g[col] = g[col].replace(maps)
        q = q.rename(columns={"game_date": "day"})
        q = q.merge(g[~g.duplicated(k, False)], on=k, validate="m:1")
        q = q[~q.duplicated(["game_id", "price_regime"], False)]
    else:
        q = q.rename(columns={"game_date": "day"}).merge(
            g[["game_id", "day"]], on=["game_id", "day"], validate="m:1"
        )
    audit["fixture_matched"] = len(q)
    start, decision, tick = [
        pd.to_datetime(q[x + "_utc"], utc=True, format="mixed")
        for x in ["scheduled_start", "decision_timestamp", "quote_timestamp"]
    ]
    q["lead"] = (
        pd.to_datetime(q.day)
        - decision.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    ).dt.days
    age = (decision - tick).dt.total_seconds()
    ok = (decision < start) & (age >= 0) & q.lead.between(0, 2)
    audit.update(
        invalid_clock=int((~ok).sum()),
        older_than_5m=int((ok & (age > 300)).sum()),
        strict_executable=0,
    )
    q = q[ok & (age <= 300)].copy()
    assert not q.duplicated(["game_id", "price_regime"]).any()
    audit["descriptive_eligible"] = len(q)
    return q, audit


def dec(odds):
    a = odds.to_numpy(float)
    return 1 + np.where(a > 0, a / 100, 100 / np.abs(a))


def market(g, m, arms):
    fields = {
        "ML": ["ml_home", "ml_away"],
        "SPREAD": ["spread_home_odds", "spread_away_odds"],
        "TOTAL": ["over_odds", "under_odds"],
    }[m]
    valid = g[fields].astype(float).abs().ge(100).all(axis=1)
    if m != "ML":
        col = "spread_home" if m == "SPREAD" else "total_line"
        valid &= g[col].notna()
    z = g[valid].sort_values("decision_timestamp_utc")
    if not len(z):
        return dict(n=0, abstain="absent or invalid two-sided quote")
    home, away = map(lambda k: dec(z[k]), fields)
    fair = away / (home + away)
    if m == "ML":
        line = np.zeros(len(z))
    else:
        line = z[col].to_numpy(float) * (-1 if m == "SPREAD" else 1)
    actual = (
        z.home_score + z.away_score if m == "TOTAL" else z.home_score - z.away_score
    ).to_numpy()
    y = actual > line
    push = actual == line
    probs = {}
    for a in arms:
        if m == "ML":
            p = z[a].to_numpy()
        else:
            k = a + ("T" if m == "TOTAL" else "M")
            mu = z[k].to_numpy()
            sd = z[k + "sd"].to_numpy()
            win = ndtr((mu - np.floor(line) - 0.5) / sd)
            lose = ndtr((np.ceil(line) - 0.5 - mu) / sd)
            p = win / (win + lose)
        probs[a] = p.clip(0.001, 0.999)
    probs["informed"] = expit(0.8 * logit(fair) + 0.2 * logit(probs[arms[-1]]))
    keep = ~push
    out = dict(
        n=len(z),
        pushes=int(push.sum()),
        benchmark=score(y[keep], fair[keep]) if keep.any() else None,
    )
    for a, p in probs.items():
        info = score(y[keep], p[keep]) if keep.any() else {}
        if keep.any():
            info["delta_vs_market95"] = cluster(
                (loss(y, p) - loss(y, fair))[keep], z.day[keep]
            )
        ph = p * home - 1
        pa = (1 - p) * away - 1
        side = ph > pa
        play = (np.maximum(ph, pa) >= 0.04) & (ph != pa)
        win = side == y
        returns = np.where(
            push, 0, np.where(win, np.where(side, home, away), 0) - 1 - 0.01
        )[play]
        info.update(
            selections=len(returns),
            wins=int((play & win & keep).sum()),
            losses=int((play & ~win & keep).sum()),
            pushes=int((play & push).sum()),
            stake1=float(returns.sum()),
            stake100=float(returns.sum() * 100),
        )
        if len(returns):
            path = np.r_[0, returns.cumsum()]
            info.update(
                simulated_roi95=cluster(returns, z.day[play]),
                max_drawdown=float(max(np.maximum.accumulate(path) - path)),
            )
        out[a] = info
    return out


def evaluate(s):
    d = O / s
    v = d / "v1"
    summary = json.loads((v / "training.json").read_text())
    arms = list(sorted(summary["features"], key=lambda k: len(summary["features"][k])))
    assert sha(v / "predictions.parquet") == summary["forecast_sha256"]
    g = pd.read_parquet(d / "history.parquet")
    p = pd.read_parquet(v / "predictions.parquet").merge(
        g[["game_id", "day", "home_score", "away_score"]],
        on=["game_id", "day"],
        validate="m:1",
    )
    assert ((pd.to_datetime(p["asof"]) - pd.to_datetime(p.cutoff)).dt.days >= 2).all()
    X = np.load(d / "features.npy")
    out = {}
    for yr in [2025, 2026]:
        q, audit = bridge(s, g, yr)
        cells = {}
        for method in ["expanding"] + (["fixed"] if yr == 2026 else []):
            f = p[(p.method == method) & p.day.str.startswith(str(yr))]
            a = f[f.lead == 0]
            y = games(a, arms)
            kp = None
            if s == "NCAAB":
                b = a[X[a.index_x, 16] > 0]
                if len(b):
                    kp = games(b, ["rotation", "kenpom"])
            c = f.merge(q, on=["game_id", "day", "lead"], validate="1:m")
            assert len(c) == len(q)
            cells[method] = dict(
                all_games=y,
                kp_paired=kp,
                prices={
                    h: {k: market(w, k, arms) for k in ["ML", "SPREAD", "TOTAL"]}
                    for h, w in c.groupby("price_regime")
                },
            )
        out[str(yr)] = dict(coverage=audit, results=cells)
        print(
            s,
            yr,
            audit["fixture_matched"],
            len(q),
            [round(t["log_loss"], 5) for t in cells["expanding"]["all_games"].values()],
        )
    dump(v / "evaluation_v2.json", out)


if __name__ == "__main__":
    evaluate(sys.argv[1])
