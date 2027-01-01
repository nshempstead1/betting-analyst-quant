"""Checks run AFTER seeing results.json. They can weaken a result, never establish one.

    PYTHONPATH=.:src python <this file> <data dir>
"""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

import research.providers.claude.models.game_model as gm

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location("pm", HERE.with_name("run.py"))
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)
data, out = Path(sys.argv[1]), {}


def taker(b: pd.DataFrame, price: str = "ask", fee: bool = True, edge: float = 0.03) -> pd.DataFrame:
    b = b.assign(cost=b[price] + (b["fee"] if fee else 0))
    b = b.assign(profit=b["won"] - b["cost"])
    return b[b["model"] - b["ask"] - b["fee"] >= edge]


files = {f"{s} {v}": pd.read_csv(data / f"pm_backtest_{s.lower()}_{v}.csv", dtype={"gid": str}) for s, vs in pm.VERSIONS.items() for v in vs}
for name, b in files.items():
    ml = b[b["kind"] == "ML"]
    rest = ml.assign(cost=ml["bid"], profit=ml["won"] - ml["bid"])
    out[name] = {
        # Were the losses only our cautious prices? The same picks at the midpoint with no fee.
        "same_picks_at_midpoint_no_fee": pm.returns(taker(ml, "mid", fee=False)),
        # Do maker fills need the model? Every bid on both sides, ignoring the model.
        "maker_no_model": {"all": pm.returns(rest), "filled": pm.returns(rest[rest["through"] >= pm.SIZE]), "touched": pm.returns(rest[rest["through"] + rest["at"] > 0])},
        "maker_model_dislikes": pm.returns(rest[(rest["through"] >= pm.SIZE) & (rest["model"] < rest["bid"])]),
    }

b = files["NHL claude_v2"]
pick = taker(b[b["kind"] == "ML"])
out["NHL claude_v2 taker"] = {"by_month": {k: [len(g), round(100 * g["profit"].sum() / g["cost"].sum(), 1)] for k, g in pick.groupby(pick["game_date"].str[:7])},
                              "by_min_edge": {str(e): pm.returns(taker(b[b["kind"] == "ML"], edge=e)) for e in (0.01, 0.02, 0.03, 0.04, 0.05)},
                              "underdogs": pm.returns(pick[pick["ask"] < 0.5]), "favourites": pm.returns(pick[pick["ask"] >= 0.5])}

# Remove every goalie input: the backtest knew the actual starter, which may not be public an hour ahead.
class NoGoalie(gm.ClaudeGameModel):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.features = [f for f in self.features if "goalie" not in f]


gm.ROSTER = dict(gm.ROSTER, NHL=["fatigue_edge_home"])
pm.ClaudeGameModel = NoGoalie
read = pd.read_csv
pm.pd.read_csv = lambda *a, **k: read(*a, **k) if "oos" not in str(a[0]) else read(*a, **k).iloc[:0]  # skip the equality check
games = pm.load_sport("NHL", data)
markets, _ = pm.match("NHL", games, pm.all_slugs(data))
markets = {k: v for k, v in markets.items() if v["kind"] == "ML"}
pm.quotes(markets, data)
try:
    b = pm.bets_for("NHL", "claude_v2", games, markets, data)
except ValueError:  # max() of no saved rows
    pm.max = lambda *a, **k: max(*a, **({"default": 0} | k)) if len(a) == 1 else max(*a, **k)
    b = pm.bets_for("NHL", "claude_v2", games, markets, data)
s = pm.summarise(b)["ML"]
out["NHL claude_v2 without goalies"] = {k: s[k] for k in ("games", "log_loss", "model_minus_polymarket", "taker_3c", "taker_any_edge")}
HERE.with_name("followup.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=1))
