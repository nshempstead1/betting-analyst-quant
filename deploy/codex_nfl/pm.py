import numpy as np
import pandas as pd

from evaluate import score

d = pd.read_parquet("../refreshed.parquet").query(
    'sport=="NFL" and venue=="PM prints" and kind=="ml"'
)
x = d.merge(
    pd.read_csv("games.csv")[
        ["game_id", "codex", "ensemble", "form", "season", "gameday"]
    ],
    on="game_id",
    validate="1:1",
)
assert len(x) == len(d) and np.allclose(x.codex, x.worker)
x["home"] = 1 - x.bid
x["later"] = x.exec_ask
x["later_home"] = 1 - x.exec_bid
out = []
for year, g in [("all", x), *list(x.groupby("season"))]:
    for model in ["codex", "form", "ensemble"]:
        out.append(
            dict(venue="PM prints", season=year, **score(g, model, True, pm=True))
        )
r = pd.concat([pd.read_csv("nfl.csv"), pd.DataFrame(out)])
r.to_csv("all.csv", index=False, float_format="%.7f")
print(r.tail(9).round(4).to_string(index=False))
