"""One frozen-weight NHL follow-up. Date-only research cannot certify a live prediction."""

from pool import *


def freeze(d):
    x = d.five.to_numpy()
    mu = x.mean()
    sd = x.std()
    z = np.clip((x - mu) / sd, -3, 3)[:, None]
    b = adjust(z, d.y.values, logit(d.open_p_home.values), 250.0)
    return dict(
        mean=float(mu),
        sd=float(sd),
        beta=float(b[0]),
        through=d.game_date.max(),
        n=len(d),
        version="nhl-five-v4.0-dev",
    )


def predict(info, date, opening, feature):
    if date <= info["through"] or not 0 < opening < 1 or not np.isfinite(feature):
        raise ValueError("invalid date or input")
    return float(
        expit(
            logit(opening)
            + info["beta"] * np.clip((feature - info["mean"]) / info["sd"], -3, 3)
        )
    )


if __name__ == "__main__":
    g = read(O / "symmetric.csv")
    rows = []
    for season in [2024, 2025, 2026]:
        c = freeze(g[g.season < season])
        x = g[g.season == season]
        v = [predict(c, r.game_date, r.open_p_home, r.five) for r in x.itertuples()]
        rows.append(
            dict(
                season=season,
                train_n=c["n"],
                coefficient=c["beta"],
                **score(x, x.open_p_home, v),
            )
        )
    pd.DataFrame(rows).to_csv(O / "static.csv", index=False, float_format="%.8f")
    write(O / "candidate.json", freeze(g))
    print(rows[-1])
