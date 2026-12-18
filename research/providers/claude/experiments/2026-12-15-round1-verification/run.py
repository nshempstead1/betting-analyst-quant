"""Round 1 verification: reproduce the baselines, then test the Round 1 claims.

  1. Reproduce each frozen incumbent at the shared setting (500 sims) on the 2026-12-15 snapshot.
  2. NFL only (the one sport with closing lines): does the model add information to the close?
  3. NFL: re-run every Round 1 variant at 8,000 sims and adjust for how many were tried.
  4. Answer OpenAI's hand-off question about where its XGBoost gain goes.
  5. Measure reliance on knowing the actual starting QB / goalie.

Run from the repository root with PYTHONPATH=.:src. Writes results.json beside this file.
"""

from __future__ import annotations

import copy
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from betting_analyst.stage3_ingest import DEFAULT_CACHE_DIR
from research.providers.claude.evaluation.oos_export import (
    FINAL,
    SCORED_MODELS,
    brier_vec,
    export_oos,
    load_config,
    log_loss_vec,
    sha256_file,
    week_clusters,
)
from research.providers.claude.evaluation.stats import (
    calibration_line,
    clustered_paired_bootstrap,
    market_add_value,
    reality_check,
)

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
CONFIGS = {"NFL": "nfl_v4", "NBA": "nba_v4", "NHL": "nhl_v4", "NCAAB": "ncaab_v6"}
SHARED = {  # (log loss, Brier, N) recorded in the lab's shared experiments.jsonl
    "NFL": (0.61835, 0.21482, 1046),
    "NBA": (0.60102, 0.20718, 2918),
    "NHL": (0.66963, 0.23862, 3166),
    "NCAAB": (0.52872, 0.17990, 7353),
}
ABLATIONS = {
    "NFL": ["home_qb_value_pre", "away_qb_value_pre", "qb_value_diff_home", "qb_elo_adj_home", "qb_delta_edge_home"],
    "NHL": ["home_goalie_gsax_pre", "away_goalie_gsax_pre", "goalie_gsax_diff_home"],
}


def override(base: dict, change: dict) -> dict:
    cfg = copy.deepcopy(base)
    for section in ("ensemble", "simulation"):
        cfg.setdefault(section, {}).update(change.get(section, {}))
    drop = set(change.get("drop", []))
    cfg["features"] = [f for f in cfg["features"] if f not in drop]
    cfg["features"] += [f for f in change.get("add", []) if f not in cfg["features"]]
    return cfg


def loss(frame: pd.DataFrame, model: str = FINAL) -> np.ndarray:
    return log_loss_vec(frame[model].to_numpy(), frame["home_win"].to_numpy())


def same_games(a: pd.DataFrame, b: pd.DataFrame) -> None:
    if not np.array_equal(a["game_id"].to_numpy(), b["game_id"].to_numpy()):
        raise RuntimeError("Cohorts differ")


def save(out: dict) -> None:
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    started = time.time()
    out: dict = {
        "experiment_id": "claude-round1-verification-2026-12-15",
        "python": platform.python_version(),
        "snapshot": "snapshot_2026-12-15",
        "baselines": {},
        "starter_ablation": {},
    }
    data, base_cfg = {}, {}
    for sport, name in CONFIGS.items():
        csv = DEFAULT_CACHE_DIR / f"{sport.lower()}_games.csv"
        cfg_path = Path(f"configs/models/{name}.json")
        data[sport], base_cfg[sport] = pd.read_csv(csv, low_memory=False), load_config(cfg_path)
        frame, lab = export_oos(data[sport], base_cfg[sport], mc_sims=500)
        wk = week_clusters(frame["game_date"])
        y = frame["home_win"].to_numpy()
        ll, br = loss(frame), brier_vec(frame[FINAL].to_numpy(), y)
        want = SHARED[sport]
        out["baselines"][sport] = {
            "config": name,
            "config_sha256": sha256_file(cfg_path),
            "data_sha256": sha256_file(csv),
            "n": len(frame),
            "dates": [str(frame["game_date"].min()), str(frame["game_date"].max())],
            "log_loss": round(float(ll.mean()), 5),
            "brier": round(float(br.mean()), 5),
            "ece": round(float(lab["models"][FINAL]["ece"]), 5),
            "calibration": calibration_line(frame[FINAL].to_numpy(), y),
            "matches_shared_record": bool(
                abs(ll.mean() - want[0]) < 2e-5 and abs(br.mean() - want[1]) < 2e-5 and len(frame) == want[2]
            ),
            "log_loss_by_component": {m: round(float(loss(frame, m).mean()), 5) for m in SCORED_MODELS},
            "final_vs_structural_elo": clustered_paired_bootstrap(ll - loss(frame, "structural_elo_ridge"), wk),
            "final_vs_linear_model": clustered_paired_bootstrap(ll - loss(frame, "linear_model"), wk),
        }
        print(sport, json.dumps(out["baselines"][sport]), flush=True)
        save(out)

    for sport, drop in ABLATIONS.items():
        full, _ = export_oos(data[sport], base_cfg[sport], mc_sims=2000)
        cut, _ = export_oos(data[sport], override(base_cfg[sport], {"drop": drop}), mc_sims=2000)
        same_games(full, cut)
        out["starter_ablation"][sport] = {
            "dropped": drop,
            "loss_increase_without_starter_features": clustered_paired_bootstrap(
                loss(cut) - loss(full), week_clusters(full["game_date"])
            ),
        }
        print(sport, "ablation", json.dumps(out["starter_ablation"][sport]), flush=True)
        save(out)

    base, _ = export_oos(data["NFL"], base_cfg["NFL"], mc_sims=8000)
    wk, y = week_clusters(base["game_date"]), base["home_win"].to_numpy()
    mkt = base["market_fair_prob_home"].to_numpy()
    out["nfl_vs_close"] = {
        "n": len(base),
        "market_log_loss": round(float(log_loss_vec(mkt, y).mean()), 5),
        "model_log_loss": round(float(loss(base).mean()), 5),
        "model_minus_market": clustered_paired_bootstrap(loss(base) - log_loss_vec(mkt, y), wk),
        "add_value": market_add_value(base[FINAL].to_numpy(), mkt, y, wk),
    }
    print("close", json.dumps(out["nfl_vs_close"]), flush=True)
    save(out)

    variants = {k: v for k, v in load_config(HERE / "nfl_round1_variants.json").items() if not k.startswith("_")}
    columns, rows = [], {}
    for name, change in variants.items():
        frame, _ = export_oos(data["NFL"], override(base_cfg["NFL"], change), mc_sims=8000)
        same_games(base, frame)
        d = loss(frame) - loss(base)
        columns.append(d)
        rows[name] = clustered_paired_bootstrap(d, wk)
        if name == "openai_r1_lambda12":
            out["openai_handoff"] = {
                m: clustered_paired_bootstrap(loss(frame, m) - loss(base, m), wk)
                for m in ("xgboost_model", "stacked_calibrated_ensemble", FINAL)
            }
        print(name, json.dumps(rows[name]), flush=True)
    check = reality_check(np.column_stack(columns), wk)
    check["best_variant"] = list(variants)[check.pop("best_index")]
    out["nfl_round1_sweep"] = {"mc_sims": 8000, "reality_check": check, "variants": rows}
    out["runtime_sec"] = round(time.time() - started, 1)
    save(out)
    print("reality check", json.dumps(check), flush=True)


if __name__ == "__main__":
    main()
