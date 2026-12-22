from pool import *

rows = []
seasons = []
preds = []


def register(s, d, group, method, base, p):
    stop()
    rows.append(
        dict(sport=s, group=group, method=method, baseline=base, **score(d, d[base], p))
    )
    g = d[["game_id", "season", "game_date", "y", base]].copy()
    g["prediction"] = np.asarray(p)
    g["method"] = method
    g["group"] = group
    g["sport"] = s
    preds.append(g)
    for key, part in g.groupby("season"):
        seasons.append(
            dict(
                sport=s,
                group=group,
                method=method,
                baseline=base,
                season=key,
                **score(part, part[base], part.prediction),
            )
        )


def fit(s):
    start = time.monotonic()
    d = dataset(s)

    def register_gate(data, group):
        for k, p in gate(data).items():
            register(s, data, group, k, "open_p_home", p)
            if k in ["adaptive", "online", "forget"]:
                register(s, data, group + "_fixed", k, "fixed", p)
            data[k] = p

    register_gate(d, "primary")
    d.to_csv(O / f"{s}-gate.csv", index=False)
    t = d.dropna(subset=["mid"]).copy()
    if len(t) > 50:
        t["opener"] = t.open_p_home
        t["open_p_home"] = t.mid
        t["quality"] = abs(t.move90)
        register_gate(t, "hour")
        register(s, t, "hour", "opening_reference", "open_p_home", t.opener)
    if s == "NCAAB":
        for k in ["reset", "stable", "fast", "shrink", "graph"]:
            register(s, d, "kalman", k, "full", d[k])
        cols = ["reset", "stable", "fast", "shrink", "full"]
        errors = loss(d.y.to_numpy()[:, None], d[cols].to_numpy())
        q = np.empty(len(d))
        for end, ix, day in days(d):
            w = softmax(-0.35 * errors[:end].sum(0))
            q[ix] = expit(logit(d[cols].iloc[ix].to_numpy()) @ w)
        register(s, d, "kalman", "pooled", "full", q)
        d["full"] = q
        register_gate(d, "kalman_pool")
    if s in ["NFL", "NHL"]:
        v = read(O / f"{s.lower()}-state.csv")
        g = d.merge(v, on="game_id", validate="1:1")
        sets = (
            {
                "starter_mixture": ["save", "uncertainty", "concentration"],
                "shot_mix": ["xg", "five", "danger"],
            }
            if s == "NHL"
            else {"qb": ["latent"], "qb_mixture": ["latent", "certainty", "mixture"]}
        )
        sets["combined"] = list(v.columns[1:])
        for k, cols in sets.items():
            for b in ["open_p_home", "full"]:
                register(s, g, "state", k, b, correct(g, b, cols))
    if s == "NBA":
        v = read(O / "nba-state.csv")
        v = v[v.game_id.isin(v.game_id.value_counts().loc[lambda x: x == 2].index)]
        for lead in [360, 60]:
            g = d.merge(v[v.lead == lead], on="game_id", validate="1:1")
            for k, cols in [
                ("out", ["lost"]),
                ("usage", ["impact", "redistribution", "change"]),
                ("rotation", ["impact", "redistribution", "lost", "change"]),
            ]:
                register(
                    s,
                    g,
                    f"news{lead}",
                    k,
                    "open_p_home",
                    correct(g, "open_p_home", cols),
                )
                h = g.dropna(subset=["mid"])
                if len(h) > 70:
                    register(s, h, f"news{lead}", k, "mid", correct(h, "mid", cols))
    print(s, len(d), round(time.monotonic() - start, 1))


if __name__ == "__main__":
    for s in SPORTS:
        fit(s)
    pd.DataFrame(rows).to_csv(O / "scores.csv", index=False, float_format="%.8f")
    pd.DataFrame(seasons).to_csv(O / "seasons.csv", index=False, float_format="%.8f")
    pd.concat(preds).to_csv(O / "private.csv", index=False)
