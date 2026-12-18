"""Round-2 walk-forward A/B: base config vs base + new r2 feature families (OFFLINE, read-only).

Uses the unchanged `model_lab.evaluate_config_walk_forward`; the only difference between base and
challenger is the list of feature columns. Per-game OOS probabilities are captured so the
log-loss / Brier differences get paired-bootstrap intervals.

    flock -x $LAB/data/artifacts/eval.lock python -m research.r2.run_r2_ab \
        --sport NBA --dev $LAB/data/immutable/snapshot_2026-12-15 \
        --base configs/models/nba_v6.json --variants all:V,P,F,D,T V:V P:P F:F D:D T:T \
        --mc-sims 500 --out <dir>

No network, no secrets, no final-holdout access (DEV snapshot only), no orders.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from betting_analyst import model_lab
from betting_analyst.r2_features import FAMILIES, TOTAL_FAMILIES, add_r2_features
from research.r2.market_join import attach_market


def _capture_hybrid(fn):
    """Wrap model_lab._eval_prob_metrics so the per-game arrays behind each metric block are kept."""
    calls: list[dict[str, Any]] = []

    def wrapper(probs, y, sport, *a, **k):
        out = fn(probs, y, sport, *a, **k)
        calls.append({"p": np.asarray(probs, dtype=float).copy(), "y": np.asarray(y, dtype=int).copy(), "ll": out.get("log_loss")})
        return out

    return wrapper, calls


def run_one(df: pd.DataFrame, cfg: dict[str, Any], mc_sims: int) -> dict[str, Any]:
    orig = model_lab._eval_prob_metrics
    wrapped, calls = _capture_hybrid(orig)
    model_lab._eval_prob_metrics = wrapped
    t0 = time.time()
    try:
        res = model_lab.evaluate_config_walk_forward(df, cfg, mc_sims_per_game=mc_sims)
    finally:
        model_lab._eval_prob_metrics = orig
    hyb = res["models"]["final_ml_plus_mc_hybrid"]
    pick = next((c for c in calls if c["ll"] == hyb["log_loss"]), None)
    res["_per_game"] = pick
    res["_seconds"] = round(time.time() - t0, 1)
    return res


def paired_bootstrap(base: dict[str, Any], chal: dict[str, Any], n_boot: int = 4000, seed: int = 7) -> dict[str, Any]:
    pb, pc = base["_per_game"], chal["_per_game"]
    if pb is None or pc is None or len(pb["y"]) != len(pc["y"]) or not np.array_equal(pb["y"], pc["y"]):
        return {"note": "per-game arrays unavailable or misaligned"}
    eps = 1e-6
    def ll(p, y):
        p = np.clip(p, eps, 1 - eps)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d_ll = ll(pc["p"], pc["y"]) - ll(pb["p"], pb["y"])          # negative = challenger better
    d_br = (pc["p"] - pc["y"]) ** 2 - (pb["p"] - pb["y"]) ** 2
    rng = np.random.default_rng(seed)
    n = len(d_ll)
    idx = rng.integers(0, n, size=(n_boot, n))
    bl, bb = d_ll[idx].mean(axis=1), d_br[idx].mean(axis=1)
    return {
        "n": int(n),
        "d_logloss": round(float(d_ll.mean()), 5), "d_logloss_ci95": [round(float(np.percentile(bl, 2.5)), 5), round(float(np.percentile(bl, 97.5)), 5)],
        "p_logloss_better": round(float((bl < 0).mean()), 3),
        "d_brier": round(float(d_br.mean()), 5), "d_brier_ci95": [round(float(np.percentile(bb, 2.5)), 5), round(float(np.percentile(bb, 97.5)), 5)],
        "p_brier_better": round(float((bb < 0).mean()), 3),
    }


def _market_summary(mb: dict[str, Any]) -> dict[str, Any]:
    sp, tot = mb.get("spread_ats") or {}, mb.get("total_ou") or {}
    return {
        "vegas_ml_log_loss": mb.get("vegas_ml_log_loss"), "vegas_ml_brier": mb.get("vegas_ml_brier"),
        "model_vs_vegas_ll_gap": mb.get("model_vs_vegas_ll_gap"),
        "spread_ats_n": sp.get("n_games"), "vegas_spread_mae": sp.get("vegas_spread_mae"),
        "total_ou_n": tot.get("n_games"), "vegas_total_mae": tot.get("vegas_total_mae"),
    }


def summarize(res: dict[str, Any]) -> dict[str, Any]:
    hyb = res["models"]["final_ml_plus_mc_hybrid"]
    dd = res.get("distribution_diagnostics") or {}
    return {
        "model_version": res["model_version"], "oos_games": res["oos_eval_games"], "oos_range": res["oos_date_range"], "n_features": res["n_features"],
        "ml_log_loss": hyb.get("log_loss"), "ml_brier": hyb.get("brier"), "ml_ece": hyb.get("ece"),
        "margin_mae": res.get("margin_mae"), "total_mae": res.get("total_mae"),
        "spread_ats_ll": res.get("spread_ats_ll"), "total_ou_ll": res.get("total_ou_ll"), "brier_skill_vs_market": res.get("brier_skill_vs_market"),
        "market": _market_summary(res.get("market_benchmark") or {}),
        "margin_pi50_cov_pct": dd.get("margin_pi50_cov_pct"), "margin_pi90_cov_pct": dd.get("margin_pi90_cov_pct"),
        "total_pi50_cov_pct": dd.get("total_pi50_cov_pct"), "total_pi90_cov_pct": dd.get("total_pi90_cov_pct"),
        "seconds": res.get("_seconds"),
    }


def build_challenger(base_cfg: dict[str, Any], tag: str, families: list[str], available: list[str]) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    sport = str(cfg["sport"]).lower()
    cols = [c for f in families for c in FAMILIES[f] if c in available]
    tot_cols = [c for f in families if f in TOTAL_FAMILIES for c in FAMILIES[f] if c in available]
    cfg["model_version"] = f"{sport}_r2_{tag.lower()}_v1"
    cfg["description"] = f"Round-2 research challenger: {base_cfg['model_version']} + r2 families {','.join(families)} ({len(cols)} columns). Research only."
    cfg["features"] = list(cfg["features"]) + cols
    if cfg.get("total_features"):
        cfg["total_features"] = list(cfg["total_features"]) + tot_cols
    cfg["r2"] = {"base": base_cfg["model_version"], "families": families, "columns": cols}
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sport", required=True, choices=["NBA", "NCAAB"])
    ap.add_argument("--dev", required=True, help="immutable DEV snapshot directory (never the holdout)")
    ap.add_argument("--base", required=True)
    ap.add_argument("--variants", nargs="+", required=True, help="tag:FAMILIES e.g. all:V,P,F,D,T  V:V  P:P")
    ap.add_argument("--mc-sims", type=int, default=500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--odds-dir", default=None, help="local dir with <sport>.jsonl closing lines (ESPN, never committed); benchmarking only")
    args = ap.parse_args(argv)

    if "holdout" in str(args.dev).lower():
        raise SystemExit("refusing: final holdout must never be used for development runs")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(Path(args.dev) / f"{args.sport.lower()}_games.csv", parse_dates=["game_date"])
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    market_info = None
    if args.odds_dir:
        df, market_info = attach_market(df, Path(args.odds_dir) / f"{args.sport.lower()}.jsonl")
        print(f"[{args.sport}] market join: {json.dumps(market_info)}", flush=True)
    aug = add_r2_features(df, args.sport)
    base_cfg = model_lab.load_model_config(args.base)
    results: dict[str, Any] = {"sport": args.sport, "dev": str(args.dev), "mc_sims": args.mc_sims, "rows": len(df), "market_join": market_info, "runs": {}}

    base_res = run_one(df, base_cfg, args.mc_sims)
    results["runs"]["base"] = {"summary": summarize(base_res)}
    print(f"[{args.sport}] base {base_cfg['model_version']}: {json.dumps(summarize(base_res))}", flush=True)
    (out / f"{args.sport.lower()}_results.json").write_text(json.dumps(results, indent=1))

    for spec in args.variants:
        tag, fams = spec.split(":")
        families = [f for f in fams.split(",") if f]
        cfg = build_challenger(base_cfg, tag, families, list(aug.columns))
        res = run_one(aug, cfg, args.mc_sims)
        results["runs"][tag] = {"summary": summarize(res), "paired_vs_base": paired_bootstrap(base_res, res), "families": families, "columns": cfg["r2"]["columns"],
                                "top_features": res.get("top_features")}
        (out / f"{args.sport.lower()}_challenger_{tag.lower()}.json").write_text(json.dumps(cfg, indent=1))
        print(f"[{args.sport}] {cfg['model_version']}: {json.dumps(results['runs'][tag]['summary'])}\n    paired: {json.dumps(results['runs'][tag]['paired_vs_base'])}", flush=True)
        (out / f"{args.sport.lower()}_results.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
