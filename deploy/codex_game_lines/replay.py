"""Recover scoring distributions from frozen dated worker runs."""

import fcntl
import json
import sys
from pathlib import Path

import dates
import pandas as pd
from dates import lab

sport = sys.argv[1]
root = Path("../../r3")
dest = root / "results" / sport
cfg = json.loads(
    (
        Path("current/" + sport + ".json")
        if "--updated" in sys.argv
        else root / "configs" / f"{sport}-openai.json"
    ).read_text()
)
if sport == "NCAAF":
    cfg["sport"] = "NFL"
df = pd.read_csv(
    dest / "data.csv", dtype={"game_id": str}, float_precision="round_trip"
)
ref = pd.read_csv(dest / "openai.csv", dtype={"game_id": str})
assert (
    dates.sha(dest / "data.csv")
    == json.loads((dest / "openai.json").read_text())["data_sha256"]
)
fn = "simulate_" + cfg["sport"].lower() + "_game"
old = getattr(lab, fn)
lines = {}
observed = []


def sim(*args, **kwargs):
    idx = kwargs["seed"] - 11
    gid = df.game_id.iloc[idx]
    kwargs["puck_lines_home" if sport == "NHL" else "spread_lines_home"] = lines.get(
        (gid, "spread"), ()
    )
    kwargs["total_lines"] = lines.get((gid, "total"), ())
    x = old(*args, **kwargs)
    for k, v in x["spreads"].items():
        observed.append((idx, "spread", float(k), v["away_cover_no_push"]))
    for k, v in x["totals"].items():
        observed.append((idx, "total", float(k), v["over_no_push"]))
    return x


setattr(lab, fn, sim)
with (dates.L / "state/serial_worker.lock").open("rb") as lock:
    dates.guard()
    fcntl.flock(lock, fcntl.LOCK_EX)
    dates.guard()
    from study import games, quotes, trades

    g = games()
    allq = pd.concat([trades(g), quotes(g)], ignore_index=True)
    for r in allq[(allq.sport == sport) & (allq.kind != "ml")].itertuples():
        lines.setdefault((r.game_id, r.kind), set()).add(
            -r.line if r.kind == "spread" else r.line
        )
    lines = {k: sorted(v) for k, v in lines.items()}
    dates.boundaries = []
    print(sport, len(df), len(lines), fn, flush=True)
    lab.evaluate_config_walk_forward(df.copy(), cfg, mc_sims_per_game=1500)
    pred = dates.predictions
    assert list(pred.game_id) == list(ref.game_id)
    delta = abs(pred.prob_final_hybrid.to_numpy() - ref.prob_final_hybrid.to_numpy())
    print("ML max,mean difference", delta.max(), delta.mean(), flush=True)
    assert json.loads((dest / "folds.json").read_text()) == dates.boundaries
    if "--updated" in sys.argv:
        pred.to_csv("current/" + sport + ".csv", index=False)
    x = pd.DataFrame(observed, columns=["idx", "kind", "line", "forecast"])
    x["game_id"] = x.idx.map(df.game_id)
    x = x[x.game_id.isin(ref.game_id)]
    x.to_parquet(
        ("current/" if "--updated" in sys.argv else "") + sport + ".parquet",
        index=False,
    )
    print("saved", len(x))
