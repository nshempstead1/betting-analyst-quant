from pathlib import Path

import pandas as pd

g = pd.read_csv("games.csv")
g["date"] = g.game_date_time.str[:10]
g = g[g.date >= "2025-12-01"]
slugs = pd.Series(
    [
        s.strip()
        for s in Path("pm_slugs.txt").read_text().splitlines()
        if s.startswith("aec-cbb-")
    ]
)
s = slugs.str.extract("^aec-cbb-([a-z0-9]+)-([a-z0-9]+)-(....-..-..)$")
s.columns = ["away", "home", "date"]
s["slug"] = slugs
s = s[s.date.isin(g.date)].dropna()


def build(x, suffix):
    return (
        pd.concat(
            [
                pd.DataFrame({"key": x[side + suffix], "token": x.date + "_" + side})
                for side in ("away", "home")
            ]
        )
        .groupby("key")
        .token.apply(set)
    )


events = build(g, "_team_id")
codes = build(s, "")
pairs = {}
for k, days in codes.items():
    hits = sorted([(len(days & ts), i) for i, ts in events.items()], reverse=True)
    if hits[0][0] >= max(5, 0.72 * len(days)) and hits[0][0] >= hits[1][0] + 3:
        pairs[k] = hits[0][1]
print(len(codes), len(pairs), len(set(pairs.values())))
for side in ("home", "away"):
    s[side + "_team_id"] = s[side].map(pairs)
x = s.merge(g, on=["date", "home_team_id", "away_team_id"])
assert x.slug.is_unique and x.id.is_unique
print(len(x), x[["away", "away_team_abbrev", "home", "home_team_abbrev"]].head(6))
x[["id", "start", "slug"]].to_csv("links.csv", index=False)
