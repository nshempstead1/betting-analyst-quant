"""One pre-stated test: the Claude repository's nfl_v4 against main's nfl_v4, same games.

Each model runs under its own code, because the Claude version needs its own market-rating
features and training targets. Both read the same snapshot and use the shared walk-forward
split. Primary metric: log loss of the final probability.

The Claude code is also public as the branch of closed PR #1.

    PYTHONPATH=.:src python <this file> --claude-root <checkout of the Claude code>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
DATA = ROOT / "data/cache/nfl_games.csv"
MC_SIMS = 8000


def export(code_root: Path, out: Path) -> None:
    """Child process: score `code_root`'s nfl_v4 with `code_root`'s own lab."""
    import betting_analyst.model_lab as lab
    import betting_analyst.stage3_ingest as ingest
    from research.providers.claude.evaluation.oos_export import export_oos

    assert Path(lab.__file__).is_relative_to(code_root), lab.__file__
    cfg = json.loads((code_root / "configs/models/nfl_v4.json").read_text())
    df = pd.read_csv(DATA)
    if hasattr(ingest, "compute_nfl_market_power"):
        power, _ = ingest.compute_nfl_market_power(df)
        df = df.merge(power, on="game_id", how="left", validate="one_to_one")
        assert df["mkt_power_margin_home"].notna().mean() > 0.9

    preds: list[pd.DataFrame] = []
    predict = lab.ConfigurableEnsemble.predict_frame

    def recording(self, frame):
        res = predict(self, frame)
        preds.append(res.assign(game_id=frame["game_id"].to_numpy())[["game_id", "pred_margin_home", "pred_total"]])
        return res

    lab.ConfigurableEnsemble.predict_frame = recording
    frame, _ = export_oos(df, cfg, mc_sims=MC_SIMS)
    frame = frame.merge(pd.concat(preds).drop_duplicates("game_id", keep="last"), on="game_id", validate="one_to_one")
    missing = [c for c in cfg["features"] if c not in lab.derive_sport_features(df, "NFL").columns]
    frame.to_pickle(out)
    print(json.dumps({"root": code_root.name, "games": len(frame), "features_missing": missing}))


def main(claude_root: Path) -> None:
    from research.providers.claude.evaluation.oos_export import FINAL, log_loss_vec, week_clusters
    from research.providers.claude.evaluation.stats import clustered_paired_bootstrap, market_add_value

    frames = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, root in (("main", ROOT), ("claude", claude_root)):
            out = Path(tmp) / f"{name}.pkl"
            env = {**os.environ, "PYTHONPATH": f"{root / 'src'}:{ROOT}"}
            subprocess.run([sys.executable, __file__, "--export", str(root), str(out)], check=True, env=env)
            frames[name] = pd.read_pickle(out)
    a, b = frames["main"], frames["claude"]
    assert a["game_id"].equals(b["game_id"]) and a["home_win"].equals(b["home_win"])

    raw = pd.read_csv(DATA).set_index("game_id").loc[a["game_id"]].reset_index()
    y, market = a["home_win"].to_numpy(), a["market_fair_prob_home"].to_numpy()
    weeks = week_clusters(a["game_date"])
    boot = lambda d: clustered_paired_bootstrap(np.asarray(d), weeks)  # noqa: E731
    loss = {k: log_loss_vec(f[FINAL].to_numpy(), y) for k, f in frames.items()}
    line = log_loss_vec(market, y)
    result: dict = {
        "games": len(a),
        "log_loss": {**{k: round(float(v.mean()), 5) for k, v in loss.items()}, "closing_line": round(float(line.mean()), 5)},
        "brier": {k: round(float(((f[FINAL] - y) ** 2).mean()), 5) for k, f in frames.items()},
        "claude_minus_main": boot(loss["claude"] - loss["main"]),
    }
    for k, f in frames.items():
        result[f"{k}_vs_line"] = {
            "log_loss": boot(loss[k] - line),
            "add_value": market_add_value(f[FINAL].to_numpy(), market, y, weeks),
            "margin_mae": round(float((raw["margin_home"] - f["pred_margin_home"]).abs().mean()), 3),
            "total_mae": round(float((raw["total_points"] - f["pred_total"]).abs().mean()), 3),
        }
    result["line_margin_mae"] = round(float((raw["margin_home"] + raw["market_spread_home"]).abs().mean()), 3)
    result["line_total_mae"] = round(float((raw["total_points"] - raw["market_total"]).abs().mean()), 3)
    for col, act in (("pred_margin_home", "margin_home"), ("pred_total", "total_points")):
        result[f"claude_minus_main_{col}_error"] = boot((raw[act] - b[col]).abs() - (raw[act] - a[col]).abs())
    ref = {"pred_margin_home": -raw["market_spread_home"], "pred_total": raw["market_total"]}
    for col, act in (("pred_margin_home", "margin_home"), ("pred_total", "total_points")):
        result[f"claude_minus_line_{col}_error"] = boot((raw[act] - b[col]).abs() - (raw[act] - ref[col]).abs())
    (Path(__file__).parent / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", nargs=2)
    ap.add_argument("--claude-root", type=Path)
    args = ap.parse_args()
    if args.export:
        export(Path(args.export[0]), Path(args.export[1]))
    else:
        main(args.claude_root.resolve())
