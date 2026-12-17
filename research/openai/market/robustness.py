"""Paired tests on constant coverage, restricted freshness and progression."""

import pandas as pd

from research.openai.validation import blocks, loss

d = pd.read_csv("efficiency.csv").merge(
    pd.read_csv("development/data.csv")[["game_id", "home_win", "game_date"]]
)
d["id"] = d.game_id.str[-9:].astype(int)
d = d.merge(pd.read_csv("links.csv"), validate="1:1")
schedule = pd.read_csv("start_times.csv").query("sport=='NCAAB'")
check = d.merge(schedule, left_on="id", right_on="espn_id", validate="1:1")
assert (
    len(d) == len(check)
    and (
        pd.to_datetime(check.start, utc=True)
        == pd.to_datetime(check.start_utc, utc=True)
    ).all()
)
assert (
    pd.to_datetime(d.start, utc=True)
    .dt.tz_convert("America/New_York")
    .dt.strftime("%Y-%m-%d")
    == d.game_date
).all()
ticks = pd.read_csv("ticks.csv")
common = ticks.groupby("id").horizon.nunique()
rows = []
for h, g in ticks.groupby("horizon"):
    x = d.merge(g, validate="1:1")
    for subset, frame in [
        ("fixed", x[x.id.isin(common[common == 4].index)]),
        ("fresh5", x[x.lead < h * 60 + 300]),
        ("multiple", x[x["count"] >= 2]),
    ]:
        u = loss(frame.efficiency.values, frame.home_win.values)
        v = loss(1 - frame.yes.values, frame.home_win.values)
        lo, hi = blocks(frame.game_date.values, u - v)
        rows.append([subset, h, len(frame), u.mean(), v.mean(), (u - v).mean(), lo, hi])
pd.DataFrame(
    rows, columns=["subset", "horizon", "n", "model", "trade", "delta", "lo", "hi"]
).to_csv("robust.csv", index=False, float_format="%.6f")
