"""Measure one-hour disagreement without treating prints as fills."""

import numpy as np
import pandas as pd

from research.openai.validation import blocks

p = pd.read_csv("efficiency.csv")
p["id"] = p.game_id.str[-9:].astype(int)
d = p.merge(
    pd.read_csv("development/data.csv")[["game_id", "home_win", "game_date"]],
    validate="1:1",
).merge(pd.read_csv("ticks.csv").query("horizon == 60"), validate="1:1")
d["price"] = 1 - d.yes
d["gap"] = abs(d.efficiency - d.price)
rows = []
for lo, hi in [(0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 1.1)]:
    x = d[(d.gap >= lo) & (d.gap < hi)]
    model, market, observed = [
        np.where(x.efficiency > x.price, z, 1 - z)
        for z in (x.efficiency, x.price, x.home_win)
    ]
    lower, upper = blocks(x.game_date.values, observed - market)
    rows.append(
        [lo, len(x), model.mean(), market.mean(), observed.mean(), lower, upper]
    )
pd.DataFrame(
    rows,
    columns=[
        "min_gap",
        "n",
        "model",
        "market",
        "outcome",
        "residual_low",
        "residual_high",
    ],
).to_csv("gaps.csv", index=False, float_format="%.6f")
