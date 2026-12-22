"""Replay saved U01 models and compare only with our own frozen submission."""

from study import *

T = L / "data/artifacts/openai-independent-v3/out/submission/predictions"


def predict(artifact, x):
    z = (x - np.array(artifact["center"])) / artifact["scale"]
    mu = np.column_stack([np.ones(len(z)), z]) @ artifact["weights"]
    return ndtr(mu[:, 0] / np.sqrt(artifact["covariance"][0][0]))


def frozen(s):
    f = T / (s.lower() + "_codex_full.csv")
    cols = "game_id train_cutoff_date game_date home_team away_team p_home model_version".split()
    a = pd.read_csv(f, usecols=cols, dtype={"game_id": str})
    assert (a.train_cutoff_date < a.game_date).all() and a.game_id.is_unique
    return a, dict(file=f.name, sha256=sha(f), rows=len(a), fields=cols)


def replay(s, d):
    i = Inputs(s)
    g = i.games()
    n = int((g.season < i.last).sum())
    arm = {}
    for a in ["raw_only", "enhanced", "market_informed"]:
        f = d / (a + ".json")
        r = json.loads((d / (a + ".receipt.json")).read_text())
        m = json.loads(f.read_text())
        assert sha(f) == r["model_artifact_hash"]
        if a == "market_informed":
            g = i.prices(g)
            q = g.q.to_numpy(float)[n:]
            ok = np.isfinite(q)
            arm[a] = expit(
                0.8 * logit(q) + 0.2 * logit(arm["enhanced"].clip(1e-6, 1 - 1e-6))
            )
            arm["consensus"] = q
            ref = r["evaluation_results"][a]
        else:
            if a == "enhanced":
                if s == "NHL":
                    i.shot = m["shot"]
                    g = g.merge(
                        pd.concat([i.events(t) for t in i.years]),
                        on="game_id",
                        how="left",
                        validate="1:1",
                    )
                else:
                    g = i.enhanced(g)
            x, snap = state(g, a == "enhanced", n)
            assert digest(snap) == digest(m["state"])
            arm[a] = predict(m, x[n:])
            # Erase every final date label and event, require unchanged pregame forecasts.
            tmp = g.astype({"home_score": float, "away_score": float})
            mask = tmp.day == g.day.max()
            tmp.loc[mask, ["home_score", "away_score"]] = np.nan
            if a == "enhanced":
                tmp.loc[mask, ["eh", "ea"]] = np.nan
            np.testing.assert_array_equal(
                x[mask], state(tmp, a == "enhanced", n)[0][mask]
            )
            ok = np.ones(len(g) - n, dtype=bool)
            ref = r["evaluation_results"]
        for k, v in i.log.items():
            assert v == r["source_files_read"][k]
        y = (g.home_score > g.away_score).to_numpy()[n:]
        assert abs(metrics(y[ok], arm[a][ok])["log_loss"] - ref["log_loss"]) < 1e-12
    old, desc = frozen(s)
    sub = g.iloc[n:].copy()

    def key(v):
        return v.split("_")[-1] if s in ["NCAAB", "NCAAF"] else v

    sub["key"] = sub.game_id.map(key)
    old["key"] = old.game_id.map(key)
    j = sub[["key", "day"]].merge(
        old[["key", "game_date", "p_home"]], on="key", how="left", validate="1:1"
    )
    sel = (
        ok
        & (j.game_date == j.day).fillna(False).to_numpy(bool)
        & j.p_home.notna().to_numpy()
    )
    assert sel.any()
    return dict(
        frozen=desc,
        run=d.name,
        log_loss_reproduced=True,
        last_day_labels_removed_test=True,
        matched={
            k: metrics(y[sel], v[sel])
            for k, v in {**arm, "codex_full_3.1.0": j.p_home.to_numpy()}.items()
        },
        paired_hash=digest(sub.game_id[sel].tolist()),
        actual_input_files=i.log,
    )


def movement():
    m = json.loads(D.read_text())
    (r,) = [
        r
        for r in m["datasets"]
        if r["sport"] == "NFL" and r["dataset"] == "pregame_odds_line_movement"
    ]
    f = Path(r["object_path"])
    assert (
        sha(f) == r["sha256"]
        and r["pit_status"] == "VERIFIED_PREGAME"
        and r["confirmatory_backtest_eligible"]
        and r["unscrambled_verified"]
    )
    cols = "game_id home_team away_team sportsbook home_moneyline away_moneyline date_time_utc created_utc updated_utc".split()
    z = pd.read_parquet(f, columns=cols)
    t = pd.to_datetime(z.date_time_utc, utc=True)
    z["day"] = t.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    z["clock"] = pd.to_datetime(z.updated_utc, utc=True)
    z["lead"] = (t - z.clock).dt.total_seconds() / 60

    def price(a):
        return np.where(a > 0, 100 / (100 + a.abs()), a.abs() / (100 + a.abs()))

    h, a = price(z.home_moneyline.astype(float)), price(z.away_moneyline.astype(float))
    z["market"] = h / (h + a)
    z = z[
        (z.lead > 0)
        & (z.clock >= pd.to_datetime(z.created_utc, utc=True))
        & (z.sportsbook == "Consensus")
        & (z.home_moneyline.abs() >= 100)
        & (z.away_moneyline.abs() >= 100)
    ].copy()
    z = z.drop_duplicates(["game_id", "clock", "market"])
    z = z[~z.duplicated(["game_id", "clock"], False)].sort_values("clock")
    g = Inputs("NFL")
    games = g.games()
    old, desc = frozen("NFL")
    old = old.merge(
        games[["game_id", "home_score", "away_score"]], on="game_id", validate="1:1"
    )
    z = z.merge(
        old.drop(columns="game_id"),
        left_on=["day", "home_team", "away_team"],
        right_on=["game_date", "home_team", "away_team"],
        validate="m:1",
    )
    z = z[
        z.train_cutoff_date
        < z.clock.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    ]
    t = {}
    for k, b in [
        ("first_eligible", None),
        ("24h", 1440),
        ("6h", 360),
        ("1h", 60),
        ("15m", 15),
        ("5m", 5),
        ("last_eligible", 0),
    ]:
        v = z if b is None else z[z.lead >= b]
        t[k] = v.drop_duplicates(
            "game_id", keep="first" if b is None else "last"
        ).set_index("game_id")
    common = sorted(set.intersection(*(set(x.index) for x in t.values())))
    assert common
    metrics_by_time = {}
    for k, z in t.items():
        v = z.loc[common]
        y = (v.home_score > v.away_score).to_numpy()
        p = v.p_home.to_numpy()
        q = v.market.to_numpy()
        metrics_by_time[k] = dict(
            eligible=len(z),
            fundamental=metrics(y, p),
            consensus=metrics(y, q),
            reconstructed_blend=metrics(y, expit(0.8 * logit(q) + 0.2 * logit(p))),
        )
    return dict(
        experiment_id="DL02-NFL-2025",
        scope="retrospective consensus only, first eligible tick is not a verified opener, informed reconstructed, no frozen NFL informed export",
        paired_hash=digest(common),
        source=desc,
        labels=g.log,
        market=dict(
            release=m["release_id"],
            manifest_sha256=sha(D),
            sha256=r["sha256"],
            file=r["dataset_key"],
            rows=r["rows"],
            fields=cols,
        ),
        results=metrics_by_time,
    )


if __name__ == "__main__":
    for s in ["NCAAB", "NHL", "NBA", "NFL", "NCAAF"]:
        check()
        (d,) = O.glob(s + "-2026*")
        z = replay(s, d)
        print(s, z["matched"]["enhanced"]["n"])
        if not (d / "replay.json").exists():
            dump(d / "replay.json", z)
    z = movement()
    print("DL02", z["results"]["24h"])
    dump(O / "movement.json", z)
