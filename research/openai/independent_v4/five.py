"""Exploratory follow-up. Neither the channel nor the forgetting rate was prespecified."""

from pool import *

g = read(O / "symmetric.csv")
g["fixed"] = expit(0.8 * logit(g.open_p_home) + 0.2 * logit(g.full))
p = correct(g, "open_p_home", ["five"])
g["prob"] = p
g[["game_id", "prob", "game_date"]].to_csv(O / "nhl-five.csv", index=False)
close = read(
    T / "out/submission/predictions/nhl_codex_full.csv",
    usecols=["game_id", "close_p_home"],
)
rows = []
for k, x, b in [
    ("all", g, "open_p_home"),
    ("omit_2026", g[g.season != 2026], "open_p_home"),
    ("fixed", g, "fixed"),
    (
        "close",
        g.merge(close, on="game_id").dropna(subset=["close_p_home"]),
        "close_p_home",
    ),
    ("hour", g.dropna(subset=["mid"]), "mid"),
] + [(str(s), x, "open_p_home") for s, x in g.groupby("season")]:
    rows.append(dict(sample=k, **score(x, x[b], x.prob)))
x = g.dropna(subset=["mid"])
rows.append(
    dict(sample="retarget_hour", **score(x, x.mid, correct(x, "mid", ["five"])))
)
week = pd.to_datetime(g.game_date).dt.to_period("W")
diff = loss(g.y, p) - loss(g.y, g.open_p_home)
v = diff.groupby(week).sum().values
signed = np.random.default_rng(407).choice([-1.0, 1.0], (40000, len(v))) @ v
print("sign-flip unadjusted", (1 + sum(abs(signed) >= abs(v.sum()))) / 40001)
print("Brier", np.mean((g.y - p) ** 2), np.mean((g.y - g.open_p_home) ** 2))
pd.DataFrame(rows).to_csv(O / "five.csv", index=False, float_format="%.8f")
