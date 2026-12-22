"""Post-study NHL sensitivity and falsification. No independent confirmation here."""

from pool import *
from sports import games


def states(d, alpha):
    from collections import defaultdict

    z = defaultdict(lambda: np.zeros(3))
    rows = []
    for _, day in d.groupby("game_date"):
        stop()
        for x in day.itertuples():
            rows.append([x.game_id, *(z[x.home_team] - z[x.away_team])])
        for x in day.itertuples():
            prior = z[x.home_team] - z[x.away_team]
            info = np.array(
                [
                    x.raw_game_xg_home - x.raw_game_xg_away,
                    x.raw_game_xg5_home - x.raw_game_xg5_away,
                    x.raw_ext_home_hdxg - x.raw_ext_away_hdxg,
                ]
            )
            assert np.isfinite(info).all()
            for t, sg in [(x.home_team, 1), (x.away_team, -1)]:
                z[t] = (1 - alpha) * z[t] + sg * alpha * (info - 0.35 * prior)
    return pd.DataFrame(rows, columns=["game_id", "xg", "five", "danger"])


if __name__ == "__main__":
    rows = []
    d = dataset("NHL")
    close = read(
        T / "out/submission/predictions/nhl_codex_full.csv",
        usecols=["game_id", "close_p_home"],
    )
    for alpha in [0.12, 0.06, 0.24]:
        h = games("NHL")
        z = states(h, alpha)
        if alpha == 0.12:
            k = h.game_date.iloc[len(h) // 2]
            m = h.game_date >= k
            h.loc[m, "raw_game_xg_home"] = 200
            np.testing.assert_allclose(
                z.iloc[: sum(h.game_date <= k), 1:],
                states(h, alpha).iloc[: sum(h.game_date <= k), 1:],
                atol=1e-12,
                rtol=0,
            )
        g = d.merge(z, on="game_id", validate="1:1")
        for cols in [["xg", "five", "danger"], ["five"], ["danger"], ["xg"]]:
            p = correct(g, "open_p_home", cols)
            rows.append(
                dict(
                    alpha=alpha,
                    variant="+".join(cols),
                    sample="all",
                    **score(g, g.open_p_home, p),
                )
            )
            if alpha == 0.12 and len(cols) == 3:
                g["pred"] = p
                for title, subset, base in [
                    ("omit_2026", g[g.season < 2026], "open_p_home"),
                    ("2026_only", g[g.season == 2026], "open_p_home"),
                    ("hour", g.dropna(subset=["mid"]), "mid"),
                    (
                        "closing_eval_only",
                        g.merge(close, on="game_id").dropna(subset=["close_p_home"]),
                        "close_p_home",
                    ),
                ]:
                    rows.append(
                        dict(
                            alpha=alpha,
                            variant="symmetric",
                            sample=title,
                            **score(subset, subset[base], subset.pred),
                        )
                    )
                y = g.y.to_numpy()
                delta = loss(y, p) - loss(y, g.open_p_home.values)
                groups = pd.to_datetime(g.game_date).dt.to_period("W")
                v = (
                    pd.DataFrame({"week": groups, "delta": delta})
                    .groupby("week")
                    .delta.agg(["sum", "size"])
                )
                print(
                    "leave one week range",
                    ((delta.sum() - v["sum"]) / (len(g) - v["size"]))
                    .agg(["min", "max"])
                    .tolist(),
                )
                signed = (
                    np.random.default_rng(407).choice([-1.0, 1.0], (30000, len(v)))
                    @ v["sum"].values
                )
                print(
                    "two-sided week sign p",
                    (1 + (abs(signed) >= abs(delta.sum())).sum()) / 30001,
                )
                g.to_csv(O / "symmetric.csv", index=False)
    pd.DataFrame(rows).to_csv(O / "hockey.csv", index=False, float_format="%.8f")
