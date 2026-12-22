#!/usr/bin/env python3
"""Master Independent Forensic Audit & Backtesting Runner (Quant V2 — Phases 1–8 & 10).

Executes on the Hetzner server (`seeker-02`) in an isolated directory without touching
production configs, live trading, or running daemons. Checkpoints per job and per sport
so long runs are 100% resumable and logged continuously to progress.log.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parent
for p in (CODE_ROOT / "src", CODE_ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from betting_analyst.audit_verify import (  # noqa: E402
    calendar_block_bootstrap_ci,
    compute_calibration_stats,
    compute_independence_matrix,
    compute_predictive_metrics,
    parse_utc,
    polymarket_taker_fee_dollars,
    sha256_file,
    sha256_json,
    simulate_execution_tiers,
    validate_experiment_artifact,
)
from betting_analyst.model_arena import (  # noqa: E402
    _is_record_pregame_valid,
    discover_provider_configs,
    summarize_arena_bucket,
)
from betting_analyst.model_lab import (  # noqa: E402
    ConfigurableEnsemble,
    evaluate_config_walk_forward,
    load_model_config,
)
from betting_analyst.stage5_sim import (  # noqa: E402
    simulate_nba_game,
    simulate_ncaab_game,
    simulate_nfl_game,
    simulate_nhl_game,
)
from research.challengers import (  # noqa: E402
    ClaudeBayesianHierarchicalModel,
    GeminiMicrostructureModel,
    OpenAIStateSpaceModel,
)

PROD_ROOT = Path("/opt/betting-analyst-quant")
QUANT_LAB_ROOT = Path("/opt/quant-lab-v2")
CLAUDE_ENV_ROOT = Path("/root/quant-lab-claude-env")
AUDIT_BASE = Path("/opt/quant-v2-independent-audit")
PKG_DIR = AUDIT_BASE / "quant-v2-independent-audit"
PROGRESS_LOG = AUDIT_BASE / "progress.log"

SPORTS = ("NFL", "NBA", "NHL", "NCAAB", "NCAAF")
PROD_CONFIGS = {
    "NFL": PROD_ROOT / "configs/models/nfl_v6.json",
    "NBA": PROD_ROOT / "configs/models/nba_v8.json",
    "NHL": PROD_ROOT / "configs/models/nhl_v8.json",
    "NCAAB": PROD_ROOT / "configs/models/ncaab_v12.json",
    "NCAAF": PROD_ROOT / "configs/models/ncaaf_v4.json",
}
PRIOR_CLAIMS = {
    "NFL": {"model": "nfl_v6", "games": 1046, "log_loss": 0.61665, "margin_mae": 9.911, "vegas_mae": 9.937},
    "NBA": {"model": "nba_v8", "games": 2947, "log_loss": 0.59535},
    "NHL": {"model": "nhl_v8", "games": 3207, "log_loss": 0.66727},
    "NCAAB": {"model": "ncaab_v12", "games": 7514, "log_loss": 0.51109},
    "NCAAF": {"model": "ncaaf_v4", "games": 2413, "log_loss": 0.51720},
}


def log_progress(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    PROGRESS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with PROGRESS_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def ensure_pkg_dirs() -> None:
    for sub in (
        "predictions",
        "market_snapshots",
        "execution_results",
        "correlation_matrices",
        "calibration",
        "statistical_tests",
        "charts",
        "tests",
        "verification",
        "logs",
    ):
        (PKG_DIR / sub).mkdir(parents=True, exist_ok=True)


def american_to_prob(odds: Any) -> float | None:
    try:
        v = float(odds)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v) or v == 0 or abs(v) < 100:
        return None
    return (-v) / (-v + 100.0) if v < 0 else 100.0 / (v + 100.0)


def novig_pair(ml_h: Any, ml_a: Any) -> float | None:
    ph = american_to_prob(ml_h)
    pa = american_to_prob(ml_a)
    if ph is None or pa is None or (ph + pa) <= 0:
        return None
    return float(np.clip(ph / (ph + pa), 0.01, 0.99))


def load_market_snapshots_for_sport(sport: str, df_games: pd.DataFrame) -> pd.DataFrame:
    """Attach real historical OPENING and CLOSING multi-book market odds by exact game_id."""
    sp = sport.upper()
    out = pd.DataFrame({
        "game_id": df_games["game_id"].astype(str) if "game_id" in df_games.columns else df_games.index.astype(str),
        "game_date": pd.to_datetime(df_games["game_date"], errors="coerce").dt.strftime("%Y-%m-%d"),
        "home_team": df_games["home_team"].astype(str),
        "away_team": df_games["away_team"].astype(str),
        "open_p_home": np.nan,
        "open_spread_home": np.nan,
        "open_total": np.nan,
        "close_p_home": np.nan,
        "close_spread_home": np.nan,
        "close_total": np.nan,
        "n_books": 0,
        "close_p_dispersion": np.nan,
        "market_source": "none",
    })

    if sp == "NFL":
        # NFL cache carries nflverse closing lines directly (no opening lines in nflverse!)
        if "market_fair_prob_home" in df_games.columns:
            out["close_p_home"] = pd.to_numeric(df_games["market_fair_prob_home"], errors="coerce")
        elif {"home_moneyline", "away_moneyline"}.issubset(df_games.columns):
            out["close_p_home"] = [novig_pair(h, a) for h, a in zip(df_games["home_moneyline"], df_games["away_moneyline"])]
        if "market_spread_home" in df_games.columns:
            out["close_spread_home"] = pd.to_numeric(df_games["market_spread_home"], errors="coerce")
        if "market_total" in df_games.columns:
            out["close_total"] = pd.to_numeric(df_games["market_total"], errors="coerce")
        out.loc[out["close_p_home"].notna() | out["close_spread_home"].notna(), "market_source"] = "nflverse_closing"
        out.loc[out["close_p_home"].notna(), "n_books"] = 1
        return out

    # For NBA, NHL, NCAAB, NCAAF: parse multi-book open & close from past_close_odds_*.jsonl & espn_odds/*.jsonl
    odds_by_gid: dict[str, dict[str, Any]] = {}
    for cand_path in (
        PROD_ROOT / "data/cache" / f"past_close_odds_{sp.lower()}.jsonl",
        CLAUDE_ENV_ROOT / "espn_odds" / f"{sp.lower()}.jsonl",
    ):
        if not cand_path.exists():
            continue
        with cand_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                gid = str(rec.get("game_id") or "")
                if not gid or gid in odds_by_gid:
                    continue
                books = rec.get("odds") or []
                if not isinstance(books, list) or not books:
                    continue
                open_ps, close_ps = [], []
                open_sps, close_sps = [], []
                open_tots, close_tots = [], []
                for bk in books:
                    if not isinstance(bk, dict):
                        continue
                    op = bk.get("open") if isinstance(bk.get("open"), dict) else {}
                    cl = bk.get("close") if isinstance(bk.get("close"), dict) else bk
                    p_o = novig_pair(op.get("ml_home"), op.get("ml_away"))
                    p_c = novig_pair(cl.get("ml_home") or bk.get("ml_home"), cl.get("ml_away") or bk.get("ml_away"))
                    if p_o is not None:
                        open_ps.append(p_o)
                    if p_c is not None:
                        close_ps.append(p_c)
                    for key_s, dst in ((op.get("spread"), open_sps), (cl.get("spread") if cl.get("spread") is not None else bk.get("spread"), close_sps)):
                        if key_s is not None:
                            try:
                                v = float(key_s)
                                if np.isfinite(v) and abs(v) < 65:
                                    dst.append(v)
                            except (TypeError, ValueError):
                                pass
                    for key_t, dst in ((op.get("total"), open_tots), (cl.get("total") if cl.get("total") is not None else bk.get("total"), close_tots)):
                        if key_t is not None:
                            try:
                                v = float(key_t)
                                if np.isfinite(v) and 2.0 <= v <= 300.0:
                                    dst.append(v)
                            except (TypeError, ValueError):
                                pass

                odds_by_gid[gid] = {
                    "open_p_home": float(np.median(open_ps)) if open_ps else np.nan,
                    "close_p_home": float(np.median(close_ps)) if close_ps else np.nan,
                    "open_spread_home": float(np.median(open_sps)) if open_sps else np.nan,
                    "close_spread_home": float(np.median(close_sps)) if close_sps else np.nan,
                    "open_total": float(np.median(open_tots)) if open_tots else np.nan,
                    "close_total": float(np.median(close_tots)) if close_tots else np.nan,
                    "n_books": len(books),
                    "close_p_dispersion": float(np.std(close_ps)) if len(close_ps) >= 2 else np.nan,
                    "market_source": cand_path.name,
                }

    for i, gid in enumerate(out["game_id"]):
        info = odds_by_gid.get(gid)
        if info:
            for k, v in info.items():
                out.at[i, k] = v

    # Fallback NCAAF spread/total from df_games if missing in jsonl
    if sp == "NCAAF":
        if "market_spread_home" in df_games.columns:
            m_sp = pd.to_numeric(df_games["market_spread_home"], errors="coerce")
            out["close_spread_home"] = out["close_spread_home"].fillna(m_sp)
        if "market_total" in df_games.columns:
            m_tot = pd.to_numeric(df_games["market_total"], errors="coerce")
            out["close_total"] = out["close_total"].fillna(m_tot)

    return out


def walk_forward_configurable_predictions(
    df_raw: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    provider_label: str,
    warmup_frac: float = 0.45,
    n_refits: int = 8,
    min_prior_games: int = 4,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run whole-date chronological walk-forward for a ConfigurableEnsemble config and emit per-game CSV rows."""
    cfg_run = json.loads(json.dumps(cfg))
    cfg_run.setdefault("simulation", {})["n_sims"] = 0
    sport = str(cfg_run.get("sport") or "").strip().upper()
    work = df_raw.copy()
    work["_date_key"] = pd.to_datetime(work["game_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    work = work.dropna(subset=["_date_key", "home_team", "away_team", "home_score", "away_score"])
    sort_cols = ["_date_key", "game_id"] if "game_id" in work.columns else ["_date_key"]
    work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    req_all = list(cfg_run.get("features") or []) + list(cfg_run.get("total_features") or [])
    if len(work) >= 20 and any(str(c).startswith("kalman_") and c not in work.columns for c in req_all):
        from betting_analyst.ncaab_challengers import compute_sport_kalman_features

        work, _ = compute_sport_kalman_features(work, sport, overrides=cfg_run.get("kalman"))
    if len(work) >= 20 and any(str(c).startswith("k3_") and c not in work.columns for c in req_all):
        from betting_analyst.ncaab_challengers import compute_3sig_kalman_features

        work, _ = compute_3sig_kalman_features(work, sport, overrides=cfg_run.get("k3_kalman"))

    # Causal prior games count (strictly before game date)
    unique_dates = work["_date_key"].unique()
    t_cnt: dict[str, int] = {}
    min_pr = np.zeros(len(work), dtype=int)
    for d in unique_dates:
        idxs = np.where(work["_date_key"] == d)[0]
        for i in idxs:
            min_pr[i] = min(t_cnt.get(str(work.at[i, "home_team"]), 0), t_cnt.get(str(work.at[i, "away_team"]), 0))
        for i in idxs:
            h, a = str(work.at[i, "home_team"]), str(work.at[i, "away_team"])
            t_cnt[h] = t_cnt.get(h, 0) + 1
            t_cnt[a] = t_cnt.get(a, 0) + 1
    work["_min_prior"] = min_pr

    n = len(work)
    raw_start = max(40, int(n * warmup_frac))
    start_date = str(work.iloc[raw_start]["_date_key"])
    eval_dates = [str(d) for d in unique_dates if str(d) >= start_date]
    n_folds = max(1, min(int(n_refits), len(eval_dates)))
    fold_edges = np.linspace(0, len(eval_dates), n_folds + 1, dtype=int)

    rows: list[dict[str, Any]] = []
    for f in range(n_folds):
        d0 = eval_dates[fold_edges[f]]
        d1 = eval_dates[fold_edges[f + 1]] if f + 1 < n_folds else None
        tr = work[work["_date_key"] < d0]
        va = work[(work["_date_key"] >= d0) & (work["_date_key"] < d1)] if d1 is not None else work[work["_date_key"] >= d0]
        if len(tr) < 50 or len(va) == 0:
            continue
        ens = ConfigurableEnsemble(cfg_run).fit(tr)
        va_ok = va[va["_min_prior"] >= min_prior_games]
        if len(va_ok) == 0:
            continue
        pf = ens.predict_frame(va_ok)
        probs = pf["prob_ensemble"].to_numpy(dtype=float)
        margins = pf["pred_margin_home"].to_numpy(dtype=float)
        totals = pf["pred_total"].to_numpy(dtype=float)

        for pos, (idx, r) in enumerate(va_ok.iterrows()):
            hs = float(r["home_score"])
            as_ = float(r["away_score"])
            hw = int(r["home_win"]) if ("home_win" in r and pd.notna(r["home_win"])) else int(hs > as_)
            rows.append({
                "game_id": str(r["game_id"]) if "game_id" in r else str(idx),
                "game_date": str(r["_date_key"]),
                "season": r.get("season"),
                "home_team": str(r["home_team"]),
                "away_team": str(r["away_team"]),
                "neutral_site": int(float(r.get("neutral_site", 0) or 0) > 0.5),
                "home_score": hs,
                "away_score": as_,
                "actual_margin": hs - as_,
                "actual_total": hs + as_,
                "home_win": hw,
                "provider": provider_label,
                "model_version": str(cfg.get("model_version") or provider_label),
                "p_home": float(np.clip(probs[pos], 1e-4, 1.0 - 1e-4)),
                "pred_margin": float(margins[pos]),
                "pred_total": float(totals[pos]),
                "train_cutoff_date": d0,
            })

    pred_df = pd.DataFrame(rows)
    meta = {
        "model_version": str(cfg.get("model_version") or provider_label),
        "config_sha256": sha256_json(cfg),
        "n_refits": n_folds,
        "warmup_frac": warmup_frac,
    }
    return pred_df, meta


def run_simple_baselines(df: pd.DataFrame, sport: str, *, warmup_frac: float = 0.45, min_prior_games: int = 4) -> dict[str, pd.DataFrame]:
    """Expanding home win rate, simple causal Elo, and simple L2 logistic regression baselines."""
    work = df.copy()
    work["_date_key"] = pd.to_datetime(work["game_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    work = work.dropna(subset=["_date_key", "home_team", "away_team", "home_score", "away_score"])
    work = work.sort_values("_date_key", kind="mergesort").reset_index(drop=True)

    n = len(work)
    start_date = str(work.iloc[max(40, int(n * warmup_frac))]["_date_key"])
    unique_dates = work["_date_key"].unique()

    # Causal Elo + expanding home win rate + lagged rolling margin for simple logistic
    elo: dict[str, float] = {}
    gp: dict[str, int] = {}
    m_ewma: dict[str, float] = {}
    h_wins_cum, g_cum = 0.0, 0.0
    k_elo = {"NFL": 28.0, "NCAAF": 26.0, "NBA": 20.0, "NCAAB": 22.0, "NHL": 14.0}.get(sport.upper(), 20.0)
    hca_elo = {"NFL": 48.0, "NCAAF": 55.0, "NBA": 65.0, "NCAAB": 85.0, "NHL": 25.0}.get(sport.upper(), 60.0)

    home_rate_rows, elo_rows, log_feats = [], [], []
    for d in unique_dates:
        grp = work[work["_date_key"] == d]
        hr_now = (h_wins_cum / g_cum) if g_cum >= 20 else 0.55
        for idx, r in grp.iterrows():
            ht, at = str(r["home_team"]), str(r["away_team"])
            neut = 1 if float(r.get("neutral_site", 0) or 0) > 0.5 else 0
            eh = elo.get(ht, 1500.0)
            ea = elo.get(at, 1500.0)
            p_elo = 1.0 / (1.0 + 10.0 ** (-((eh - ea) + (0.0 if neut else hca_elo)) / 400.0))
            mp = min(gp.get(ht, 0), gp.get(at, 0))
            hs, as_ = float(r["home_score"]), float(r["away_score"])
            hw = int(r["home_win"]) if ("home_win" in r and pd.notna(r["home_win"])) else int(hs > as_)
            log_feats.append({
                "idx": int(idx),
                "game_id": str(r["game_id"]) if "game_id" in r else str(idx),
                "game_date": str(d),
                "season": r.get("season"),
                "home_team": ht,
                "away_team": at,
                "neutral_site": neut,
                "home_score": hs,
                "away_score": as_,
                "actual_margin": hs - as_,
                "actual_total": hs + as_,
                "home_win": hw,
                "min_prior": mp,
                "m_diff": m_ewma.get(ht, 0.0) - m_ewma.get(at, 0.0),
                "is_home": 1.0 - neut,
                "elo_diff": eh - ea,
            })
            if str(d) >= start_date and mp >= min_prior_games:
                base = {
                    "game_id": str(r["game_id"]) if "game_id" in r else str(idx),
                    "game_date": str(d),
                    "season": r.get("season"),
                    "home_team": ht,
                    "away_team": at,
                    "neutral_site": neut,
                    "home_score": hs,
                    "away_score": as_,
                    "actual_margin": hs - as_,
                    "actual_total": hs + as_,
                    "home_win": hw,
                    "train_cutoff_date": str(d),
                }
                home_rate_rows.append({**base, "provider": "baseline_home_rate", "model_version": "baseline_home_rate_v1", "p_home": float(np.clip(hr_now, 0.05, 0.95))})
                elo_rows.append({**base, "provider": "baseline_elo", "model_version": "baseline_elo_v1", "p_home": float(np.clip(p_elo, 0.01, 0.99))})

        # Update after all games on date d
        for _, r in grp.iterrows():
            ht, at = str(r["home_team"]), str(r["away_team"])
            neut = 1 if float(r.get("neutral_site", 0) or 0) > 0.5 else 0
            hs, as_ = float(r["home_score"]), float(r["away_score"])
            hw = int(r["home_win"]) if ("home_win" in r and pd.notna(r["home_win"])) else int(hs > as_)
            eh, ea = elo.get(ht, 1500.0), elo.get(at, 1500.0)
            pe = 1.0 / (1.0 + 10.0 ** (-((eh - ea) + (0.0 if neut else hca_elo)) / 400.0))
            elo[ht] = eh + k_elo * (hw - pe)
            elo[at] = ea - k_elo * (hw - pe)
            gp[ht] = gp.get(ht, 0) + 1
            gp[at] = gp.get(at, 0) + 1
            m_ewma[ht] = 0.85 * m_ewma.get(ht, 0.0) + 0.15 * (hs - as_)
            m_ewma[at] = 0.85 * m_ewma.get(at, 0.0) + 0.15 * (as_ - hs)
            h_wins_cum += hw
            g_cum += 1.0

    # Simple L2 logistic regression on causal m_diff + is_home + elo_diff (whole-date walk-forward)
    ldf = pd.DataFrame(log_feats)
    eval_dates = [str(d) for d in unique_dates if str(d) >= start_date]
    edges = np.linspace(0, len(eval_dates), min(10, len(eval_dates)) + 1, dtype=int)
    log_rows = []
    for f in range(len(edges) - 1):
        d0 = eval_dates[edges[f]]
        d1 = eval_dates[edges[f + 1]] if f + 1 < len(edges) - 1 else None
        tr = ldf[(ldf["game_date"] < d0) & (ldf["min_prior"] >= 2)]
        va = ldf[(ldf["game_date"] >= d0) & (ldf["game_date"] < d1)] if d1 else ldf[ldf["game_date"] >= d0]
        va = va[va["min_prior"] >= min_prior_games]
        if len(tr) < 40 or len(va) == 0:
            continue
        Xtr = tr[["m_diff", "is_home", "elo_diff"]].to_numpy(dtype=float)
        ytr = tr["home_win"].to_numpy(dtype=int)
        clf = LogisticRegression(C=0.5, max_iter=500).fit(Xtr, ytr)
        pva = clf.predict_proba(va[["m_diff", "is_home", "elo_diff"]].to_numpy(dtype=float))[:, 1]
        for pos, (_, r) in enumerate(va.iterrows()):
            log_rows.append({
                "game_id": r["game_id"],
                "game_date": r["game_date"],
                "season": r["season"],
                "home_team": r["home_team"],
                "away_team": r["away_team"],
                "neutral_site": r["neutral_site"],
                "home_score": r["home_score"],
                "away_score": r["away_score"],
                "actual_margin": r["actual_margin"],
                "actual_total": r["actual_total"],
                "home_win": int(r["home_win"]),
                "provider": "baseline_logistic",
                "model_version": "baseline_logistic_v1",
                "p_home": float(np.clip(pva[pos], 1e-4, 1.0 - 1e-4)),
                "train_cutoff_date": d0,
            })

    return {
        "baseline_home_rate": pd.DataFrame(home_rate_rows),
        "baseline_elo": pd.DataFrame(elo_rows),
        "baseline_logistic": pd.DataFrame(log_rows),
    }


def job_claims_and_arena() -> None:
    """Job 1: Phase 1 manifests, Phase 2 Arena forensics, Phase 2.6 MC convergence, Phase 5 claim reproduction."""
    log_progress("=== JOB 1 START: claims_and_arena ===")
    ensure_pkg_dirs()

    # 1. Dataset manifest & Provider availability & Model registry
    dataset_manifest: dict[str, Any] = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "datasets": {}}
    for sp in SPORTS:
        p = PROD_ROOT / "data/cache" / f"{sp.lower()}_games.csv"
        if p.exists():
            df = pd.read_csv(p, usecols=["game_date", "season", "home_team", "away_team"])
            dataset_manifest["datasets"][sp] = {
                "path": str(p),
                "rows": int(len(df)),
                "sha256": sha256_file(p),
                "min_date": str(df["game_date"].min()),
                "max_date": str(df["game_date"].max()),
                "seasons": sorted(pd.to_numeric(df["season"], errors="coerce").dropna().astype(int).unique().tolist()) if "season" in df.columns else [],
            }
    (PKG_DIR / "dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2), encoding="utf-8")

    # Provider configs discovered on server
    cfg_map = discover_provider_configs(quant_lab_root=QUANT_LAB_ROOT, sports=SPORTS)
    model_registry: dict[str, Any] = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "providers": {}}
    for sp in SPORTS:
        model_registry["providers"][sp] = {}
        for prov, cpath in (cfg_map.get(sp) or {}).items():
            try:
                cfg = load_model_config(cpath)
                model_registry["providers"][sp][prov] = {
                    "config_path": str(cpath),
                    "model_version": cfg.get("model_version"),
                    "config_sha256": sha256_json(cfg),
                    "engine_class": "ConfigurableEnsemble",
                    "n_features": len(cfg.get("features") or []),
                    "has_k3_kalman": bool(cfg.get("k3_kalman") or any(str(f).startswith("k3_") for f in (cfg.get("features") or []))),
                    "n_sims_config": (cfg.get("simulation") or cfg.get("monte_carlo") or {}).get("n_sims"),
                }
            except Exception as exc:
                model_registry["providers"][sp][prov] = {"config_path": str(cpath), "error": str(exc)}
    (PKG_DIR / "model_registry.json").write_text(json.dumps(model_registry, indent=2), encoding="utf-8")

    # 2. Historical Arena Forensics (Audit 2.2, 2.3, 2.4, 2.7)
    arena_archive = PROD_ROOT / "data/archives/fresh_start_2026-12-22/paper_trades/model_arena_ledger.jsonl"
    arena_audit: dict[str, Any] = {"archive_path": str(arena_archive)}
    if arena_archive.exists():
        recs = [json.loads(line) for line in arena_archive.read_text(encoding="utf-8").splitlines() if line.strip()]
        settled = [r for r in recs if r.get("status") in {"WON", "LOST"}]
        post_start_0 = 0
        post_start_15 = 0
        post_start_60 = 0
        post_start_by_sport: dict[str, int] = {}
        close_eq_snap = 0
        clv_zero_eq_snap = 0
        post_start_close = 0
        genuine_pregame_clv = 0
        by_prov_counts: dict[str, int] = {}
        for r in recs:
            p = str(r.get("provider") or "unknown")
            by_prov_counts[p] = by_prov_counts.get(p, 0) + 1
        for r in settled:
            sp = str(r.get("sport") or "UNK")
            snap = parse_utc(r.get("snapshot_utc"))
            st = parse_utc(r.get("start_time"))
            cls_dt = parse_utc(r.get("closing_captured_utc"))
            if snap and st and snap >= st:
                post_start_0 += 1
                post_start_by_sport[sp] = post_start_by_sport.get(sp, 0) + 1
                diff_m = (snap - st).total_seconds() / 60.0
                if diff_m >= 15.0:
                    post_start_15 += 1
                if diff_m >= 60.0:
                    post_start_60 += 1
            if cls_dt and snap and str(r.get("closing_captured_utc")) == str(r.get("snapshot_utc")):
                close_eq_snap += 1
                if r.get("clv_cents") is not None and float(r["clv_cents"]) == 0.0:
                    clv_zero_eq_snap += 1
            if cls_dt and st and cls_dt >= st:
                post_start_close += 1
            if cls_dt and snap and st and snap < st and cls_dt > snap and cls_dt < st:
                genuine_pregame_clv += 1

        # Also check 3-LLM ensemble completeness in historical ledger
        by_mkt: dict[tuple[str, str], set[str]] = {}
        for r in recs:
            by_mkt.setdefault((str(r.get("market_slug")), str(r.get("side"))), set()).add(str(r.get("provider")))
        ens_total = sum(1 for ps in by_mkt.values() if "ensemble_3llm" in ps)
        ens_incomplete = sum(1 for ps in by_mkt.values() if "ensemble_3llm" in ps and not {"claude", "openai", "gemini"}.issubset(ps))

        prov_summaries = {}
        for prov in sorted(by_prov_counts.keys()):
            precs = [r for r in recs if r.get("provider") == prov]
            prov_summaries[prov] = summarize_arena_bucket(precs)

        arena_audit.update({
            "total_rows": len(recs),
            "settled_rows": len(settled),
            "by_provider_row_counts": by_prov_counts,
            "post_start_settled_ge_0m": post_start_0,
            "post_start_settled_ge_15m": post_start_15,
            "post_start_settled_ge_60m": post_start_60,
            "post_start_by_sport": post_start_by_sport,
            "closing_eq_snapshot_settled": close_eq_snap,
            "clv_zero_with_closing_eq_snapshot": clv_zero_eq_snap,
            "post_start_closing_quote_settled": post_start_close,
            "genuine_distinct_pregame_clv_settled": genuine_pregame_clv,
            "genuine_clv_coverage_pct": round(100.0 * genuine_pregame_clv / max(len(settled), 1), 2),
            "ensemble_3llm_markets_emitted": ens_total,
            "ensemble_3llm_markets_incomplete_missing_llm": ens_incomplete,
            "provider_clean_pregame_summaries": prov_summaries,
        })

    # Real Polymarket historical backtest contracts (from /root/quant-lab-claude-env/pm_backtest_*.csv)
    pm_real_summary: dict[str, Any] = {}
    for pfile in sorted(CLAUDE_ENV_ROOT.glob("pm_backtest_*_claude_*.csv")):
        try:
            dfp = pd.read_csv(pfile)
            if not {"model", "ask", "bid", "won"}.issubset(dfp.columns):
                continue
            fee = pd.to_numeric(dfp["fee"], errors="coerce").fillna(0.0).to_numpy(dtype=float) if "fee" in dfp.columns else np.zeros(len(dfp))
            ask = pd.to_numeric(dfp["ask"], errors="coerce").to_numpy(dtype=float)
            bid = pd.to_numeric(dfp["bid"], errors="coerce").to_numpy(dtype=float)
            mod = pd.to_numeric(dfp["model"], errors="coerce").to_numpy(dtype=float)
            won = pd.to_numeric(dfp["won"], errors="coerce").to_numpy(dtype=int)
            thru = dfp["through"].astype(bool).to_numpy() if "through" in dfp.columns else np.zeros(len(dfp), dtype=bool)
            at_f = dfp["at"].astype(bool).to_numpy() if "at" in dfp.columns else np.zeros(len(dfp), dtype=bool)
            cls_p = pd.to_numeric(dfp["close"], errors="coerce").to_numpy(dtype=float) if "close" in dfp.columns else np.full(len(dfp), np.nan)

            res_f: dict[str, Any] = {"n_contracts": int(len(dfp)), "by_edge_threshold": {}}
            for thr in (0.01, 0.02, 0.03, 0.05, 0.075, 0.10):
                # Taker at ask + fee
                mt = (mod - (ask + fee)) >= thr
                # Maker at bid (hypothetical 100% fill vs realistic 'through' fill vs 'through OR at' fill)
                mm = (mod - bid) >= thr
                eff_ask = np.clip(ask + fee, 0.02, 0.99)
                b_px = np.clip(bid, 0.02, 0.99)
                t_roi = float(np.mean(np.where(won[mt] == 1, 1.0 / eff_ask[mt] - 1.0, -1.0)) * 100.0) if mt.any() else None
                m100_roi = float(np.mean(np.where(won[mm] == 1, 1.0 / b_px[mm] - 1.0, -1.0)) * 100.0) if mm.any() else None
                mm_thru = mm & thru
                m_thru_roi = float(np.mean(np.where(won[mm_thru] == 1, 1.0 / b_px[mm_thru] - 1.0, -1.0)) * 100.0) if mm_thru.any() else None
                mm_at = mm & (thru | at_f)
                m_at_roi = float(np.mean(np.where(won[mm_at] == 1, 1.0 / b_px[mm_at] - 1.0, -1.0)) * 100.0) if mm_at.any() else None
                clv_t = float(np.nanmean((cls_p[mt] - eff_ask[mt]) * 100.0)) if (mt.any() and np.isfinite(cls_p[mt]).any()) else None
                res_f["by_edge_threshold"][f"{thr*100:g}%"] = {
                    "taker_n": int(mt.sum()),
                    "taker_roi_pct": round(t_roi, 2) if t_roi is not None else None,
                    "taker_clv_cents": round(clv_t, 2) if clv_t is not None else None,
                    "maker_hyp100_n": int(mm.sum()),
                    "maker_hyp100_roi_pct": round(m100_roi, 2) if m100_roi is not None else None,
                    "maker_through_filled_n": int(mm_thru.sum()),
                    "maker_through_fill_rate": round(float(mm_thru.sum() / max(mm.sum(), 1)), 4),
                    "maker_through_roi_pct": round(m_thru_roi, 2) if m_thru_roi is not None else None,
                    "maker_at_or_through_n": int(mm_at.sum()),
                    "maker_at_or_through_roi_pct": round(m_at_roi, 2) if m_at_roi is not None else None,
                }
            pm_real_summary[pfile.name] = res_f
        except Exception as exc:
            pm_real_summary[pfile.name] = {"error": str(exc)}

    arena_audit["polymarket_historical_contracts"] = pm_real_summary
    (PKG_DIR / "execution_results" / "arena_and_pm_forensics.json").write_text(json.dumps(arena_audit, indent=2), encoding="utf-8")
    (PKG_DIR / "provider_availability.json").write_text(
        json.dumps(
            {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "github_committed_arena_ledger_llm_rows": 0,
                "server_archive_arena_ledger_row_counts": arena_audit.get("by_provider_row_counts", {}),
                "server_archive_incomplete_3llm_markets": arena_audit.get("ensemble_3llm_markets_incomplete_missing_llm"),
                "active_server_configs": model_registry["providers"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log_progress("Job 1: Arena forensics + real PM historical contracts complete.")

    # 3. Phase 2.1 & Phase 5 Reproduction of All 5 Production Models (legacy vs corrected!)
    repro_results: dict[str, Any] = {}
    total_eval_corrected = 0
    for sp in SPORTS:
        cfg_path = PROD_CONFIGS[sp]
        csv_path = PROD_ROOT / "data/cache" / f"{sp.lower()}_games.csv"
        if not cfg_path.exists() or not csv_path.exists():
            continue
        log_progress(f"Job 1: Reproducing {sp} ({cfg_path.name})...")
        cfg = load_model_config(cfg_path)
        df = pd.read_csv(csv_path)
        rep = evaluate_config_walk_forward(df, cfg, warmup_frac=0.45, n_refits=6, mc_sims_per_game=1500)
        total_eval_corrected += int(rep.get("oos_eval_games") or 0)
        hyb = (rep.get("models") or {}).get("final_ml_plus_mc_hybrid") or {}
        mb = rep.get("market_benchmark") or {}
        sp_b = mb.get("spread_ats") or {}
        tot_b = mb.get("total_ou") or {}
        repro_results[sp] = {
            "prior_claim": PRIOR_CLAIMS[sp],
            "reproduced_corrected": {
                "n_eval": rep.get("oos_eval_games"),
                "date_range": rep.get("oos_date_range"),
                "log_loss": hyb.get("log_loss"),
                "brier": hyb.get("brier"),
                "accuracy": hyb.get("accuracy_pct"),
                "margin_mae": rep.get("margin_mae"),
                "total_mae": rep.get("total_mae"),
                "model_margin_mae_matched": sp_b.get("model_margin_mae_matched"),
                "vegas_spread_mae_incl_pushes": sp_b.get("vegas_spread_mae"),
                "vegas_spread_mae_legacy_excl_pushes": sp_b.get("vegas_spread_mae_excl_pushes_legacy"),
                "vegas_spread_n_matched": sp_b.get("n_games_all_incl_pushes"),
                "vegas_spread_n_pushes": sp_b.get("n_pushes"),
                "model_minus_vegas_spread_mae": sp_b.get("model_minus_vegas_spread_mae"),
                "vegas_total_mae_incl_pushes": tot_b.get("vegas_total_mae"),
                "vegas_total_mae_legacy_excl_pushes": tot_b.get("vegas_total_mae_excl_pushes_legacy"),
                "market_log_loss_matched": mb.get("vegas_ml_log_loss"),
                "model_log_loss_matched": mb.get("model_ml_log_loss_matched"),
                "n_market_matched": mb.get("n_matched_ml"),
            },
        }
    repro_results["_summary"] = {
        "sum_of_5_reported_claims": sum(c["games"] for c in PRIOR_CLAIMS.values()),
        "sum_of_5_reproduced_corrected": total_eval_corrected,
        "explanation_17127_vs_20183": (
            "17,127 = sum of model_lab walk-forward eval games with warmup_frac=0.45 and min_prior_games>=4 "
            "(1046+2947+3207+7514+2413). 20,183 = sum of standalone winning_formula_lab.py eval games with "
            "warmup_frac=0.35 and no min_prior_games filter (1243+3483+3791+8882+2784)."
        ),
    }
    (PKG_DIR / "statistical_tests" / "claims_reproduction.json").write_text(json.dumps(repro_results, indent=2), encoding="utf-8")
    log_progress("Job 1: All 5 production claims reproduced & push-exclusion defect quantified.")

    # 4. Phase 2.6 Monte Carlo Convergence Experiment (5 seeds x {1000, 2500, 10000, 25000, 100000})
    mc_grid = (1000, 2500, 10000, 25000, 100000)
    seeds = (101, 202, 303, 404, 505)
    mc_cases = {
        "NFL": {"exp_away": 21.5, "exp_home": 24.5, "spread_lines_home": [-3.0], "total_lines": [46.0]},
        "NBA": {"exp_away": 111.0, "exp_home": 115.5, "spread_lines_home": [-4.5], "total_lines": [226.5]},
        "NHL": {"exp_away": 2.85, "exp_home": 3.25, "spread_lines_home": [-1.5], "total_lines": [6.0]},
        "NCAAB": {"exp_away": 69.5, "exp_home": 74.5, "spread_lines_home": [-5.0], "total_lines": [144.0]},
        "NCAAF": {"exp_away": 24.0, "exp_home": 30.5, "spread_lines_home": [-6.5], "total_lines": [54.5]},
    }
    mc_conv: dict[str, Any] = {}
    for sp, params in mc_cases.items():
        mc_conv[sp] = {}
        for ns in mc_grid:
            ml_ps, sp_ps, tot_ps = [], [], []
            t0 = time.perf_counter()
            for sd in seeds:
                if sp in {"NFL", "NCAAF"}:
                    res = simulate_nfl_game(
                        mean_home=params["exp_home"],
                        mean_away=params["exp_away"],
                        spread_lines_home=params["spread_lines_home"],
                        total_lines=params["total_lines"],
                        n_sims=ns,
                        seed=sd,
                    )
                elif sp == "NBA":
                    res = simulate_nba_game(
                        mean_home=params["exp_home"],
                        mean_away=params["exp_away"],
                        spread_lines_home=params["spread_lines_home"],
                        total_lines=params["total_lines"],
                        n_sims=ns,
                        seed=sd,
                    )
                elif sp == "NCAAB":
                    res = simulate_ncaab_game(
                        mean_home=params["exp_home"],
                        mean_away=params["exp_away"],
                        spread_lines_home=params["spread_lines_home"],
                        total_lines=params["total_lines"],
                        n_sims=ns,
                        seed=sd,
                    )
                else:
                    res = simulate_nhl_game(
                        lambda_home_reg=params["exp_home"],
                        lambda_away_reg=params["exp_away"],
                        puck_lines_home=params["spread_lines_home"],
                        total_lines=params["total_lines"],
                        n_sims=ns,
                        seed=sd,
                    )
                ml_ps.append(float(res["home_win_prob"]))
                sp_key = f"{params['spread_lines_home'][0]:+.1f}"
                tot_key = f"{params['total_lines'][0]:.1f}"
                sp_dict = res.get("spreads") or res.get("puck_lines") or {}
                sp_entry = sp_dict.get(sp_key) or next(iter(sp_dict.values()))
                tot_entry = (res.get("totals") or {}).get(tot_key) or next(iter((res.get("totals") or {}).values()))
                sp_ps.append(float(sp_entry.get("home_cover_no_push", sp_entry.get("home_cover", 0.5))))
                tot_ps.append(float(tot_entry.get("over_no_push", tot_entry.get("over", 0.5))))
            dt_ms = (time.perf_counter() - t0) * 1000.0 / len(seeds)
            mc_conv[sp][str(ns)] = {
                "mean_ms_per_game": round(dt_ms, 2),
                "ml_prob_mean": round(float(np.mean(ml_ps)), 5),
                "ml_prob_sd_pp": round(float(np.std(ml_ps, ddof=1) * 100.0), 4),
                "ml_prob_range_pp": round(float((max(ml_ps) - min(ml_ps)) * 100.0), 4),
                "spread_prob_sd_pp": round(float(np.std(sp_ps, ddof=1) * 100.0), 4),
                "total_prob_sd_pp": round(float(np.std(tot_ps, ddof=1) * 100.0), 4),
            }
    (PKG_DIR / "statistical_tests" / "mc_convergence.json").write_text(json.dumps(mc_conv, indent=2), encoding="utf-8")
    log_progress("=== JOB 1 COMPLETE ===")


def _run_lomo_and_stacking(
    preds_by_model: dict[str, pd.DataFrame],
    model_keys: list[str],
    *,
    market_col: str | None = None,
) -> dict[str, Any]:
    """Phase 3.3 Leave-One-Model-Out & Strictly-Earlier OOF Stacking Ensemble Evaluation."""
    avail = [k for k in model_keys if k in preds_by_model and len(preds_by_model[k]) > 0]
    if len(avail) < 2:
        return {"models": avail, "n_common_games": 0}

    merged: pd.DataFrame | None = None
    for k in avail:
        dfk = preds_by_model[k].copy()
        dfk["_key"] = dfk["game_date"].astype(str).str.slice(0, 10) + "|" + dfk["home_team"].astype(str) + "|" + dfk["away_team"].astype(str)
        dfk = dfk.drop_duplicates(subset=["_key"])
        if merged is None:
            keep = ["_key", "game_date", "home_win"] + ([market_col] if (market_col and market_col in dfk.columns) else [])
            base = dfk[keep].copy()
            base[f"p__{k}"] = np.clip(dfk["p_home"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
            merged = base
        else:
            merged = merged.merge(dfk[["_key", "p_home"]].rename(columns={"p_home": f"p__{k}"}), on="_key", how="inner")

    if merged is None or len(merged) < 60:
        return {"models": avail, "n_common_games": int(len(merged) if merged is not None else 0)}

    if market_col and market_col in merged.columns:
        merged = merged.dropna(subset=[market_col]).copy()
    merged = merged.sort_values("game_date", kind="mergesort").reset_index(drop=True)
    if len(merged) < 60:
        return {"models": avail, "n_common_games": int(len(merged))}

    y = merged["home_win"].to_numpy(dtype=int)
    dates = merged["game_date"].astype(str).tolist()
    P = {k: np.clip(merged[f"p__{k}"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4) for k in avail}

    def _score(p_vec: np.ndarray, ref_vec: np.ndarray | None = None) -> dict[str, Any]:
        pv = np.clip(p_vec, 1e-4, 1.0 - 1e-4)
        ll = -(y * np.log(pv) + (1 - y) * np.log(1 - pv))
        br = (pv - y) ** 2
        res = {"log_loss": round(float(ll.mean()), 6), "brier": round(float(br.mean()), 6)}
        if ref_vec is not None:
            rv = np.clip(ref_vec, 1e-4, 1.0 - 1e-4)
            ll_r = -(y * np.log(rv) + (1 - y) * np.log(1 - rv))
            ci = calendar_block_bootstrap_ci(dates, ll - ll_r, n_boot=500)
            res["ll_delta_vs_ref"] = ci["mean"]
            res["ll_delta_ci_95"] = [ci["ci_lo"], ci["ci_hi"]]
            res["p_value"] = ci["p_value"]
        return res

    # Strictly-earlier chronological OOF logit-stacking helper (first 30% dates train initial weights, expanding after)
    def _oof_stack(cols: list[str]) -> tuple[np.ndarray, dict[str, float]]:
        X_all = np.column_stack([logit(P[c]) for c in cols])
        u_dates = sorted(merged["game_date"].unique())
        split_i = max(1, int(len(u_dates) * 0.30))
        eval_u = u_dates[split_i:]
        edges = np.linspace(0, len(eval_u), min(8, len(eval_u)) + 1, dtype=int)
        preds_oof = np.full(len(merged), np.nan)
        last_w: dict[str, float] = {}
        for f in range(len(edges) - 1):
            d0 = eval_u[edges[f]]
            d1 = eval_u[edges[f + 1]] if f + 1 < len(edges) - 1 else None
            tr_m = merged["game_date"] < d0
            va_m = (merged["game_date"] >= d0) & (merged["game_date"] < d1) if d1 else (merged["game_date"] >= d0)
            if tr_m.sum() < 40 or va_m.sum() == 0:
                continue
            clf = LogisticRegression(C=0.25, max_iter=500).fit(X_all[tr_m], y[tr_m])
            preds_oof[va_m] = clf.predict_proba(X_all[va_m])[:, 1]
            coefs = clf.coef_[0]
            last_w = {c: round(float(w), 4) for c, w in zip(cols, coefs)}
        return preds_oof, last_w

    out: dict[str, Any] = {
        "models": avail,
        "n_common_games": int(len(merged)),
        "individual": {},
        "equal_all": {},
        "leave_one_out": {},
        "pairs": {},
        "oof_stacked": {},
    }

    eq_all = expit(np.mean([logit(P[k]) for k in avail], axis=0))
    out["equal_all"] = _score(eq_all)
    for k in avail:
        out["individual"][k] = _score(P[k], ref_vec=eq_all)

    # Leave-one-model-out (positive delta means removing k HURTS log-loss => k adds value!)
    for k in avail:
        sub_k = [x for x in avail if x != k]
        p_wo = expit(np.mean([logit(P[x]) for x in sub_k], axis=0))
        out["leave_one_out"][f"without_{k}"] = _score(p_wo, ref_vec=eq_all)

    # All 2-provider combinations
    for i in range(len(avail)):
        for j in range(i + 1, len(avail)):
            pair_p = expit(0.5 * (logit(P[avail[i]]) + logit(P[avail[j]])))
            out["pairs"][f"{avail[i]}+{avail[j]}"] = _score(pair_p, ref_vec=eq_all)

    # OOF regularized stacking (evaluated strictly on post-warmup 70% dates!)
    # Compare stacked vs equal_all AND vs EVERY individual provider on the EXACT SAME ok_s games!
    p_stack, last_w = _oof_stack(avail)
    ok_s = np.isfinite(p_stack)
    if ok_s.sum() >= 30:
        ys = y[ok_s]
        ds = [d for d, o in zip(dates, ok_s) if o]
        ll_st = -(ys * np.log(np.clip(p_stack[ok_s], 1e-4, 1 - 1e-4)) + (1 - ys) * np.log(1 - np.clip(p_stack[ok_s], 1e-4, 1 - 1e-4)))
        ll_eq = -(ys * np.log(np.clip(eq_all[ok_s], 1e-4, 1 - 1e-4)) + (1 - ys) * np.log(1 - np.clip(eq_all[ok_s], 1e-4, 1 - 1e-4)))
        ci_st = calendar_block_bootstrap_ci(ds, ll_st - ll_eq, n_boot=500)
        indiv_same_oof: dict[str, Any] = {}
        for k in avail:
            pk_s = np.clip(P[k][ok_s], 1e-4, 1 - 1e-4)
            ll_k = -(ys * np.log(pk_s) + (1 - ys) * np.log(1 - pk_s))
            br_k = (pk_s - ys) ** 2
            ci_k = calendar_block_bootstrap_ci(ds, ll_st - ll_k, n_boot=500)
            indiv_same_oof[k] = {
                "log_loss": round(float(ll_k.mean()), 6),
                "brier": round(float(br_k.mean()), 6),
                "delta_stacked_minus_model": ci_k["mean"],
                "ci_95": [ci_k["ci_lo"], ci_k["ci_hi"]],
                "p_value": ci_k["p_value"],
            }
        out["oof_stacked"] = {
            "n_oof_games": int(ok_s.sum()),
            "oof_date_range": f"{ds[0]}..{ds[-1]}",
            "stacked_log_loss": round(float(ll_st.mean()), 6),
            "stacked_brier": round(float(np.mean((np.clip(p_stack[ok_s], 1e-4, 1 - 1e-4) - ys) ** 2)), 6),
            "equal_all_log_loss_same_oof": round(float(ll_eq.mean()), 6),
            "delta_stacked_minus_equal": ci_st["mean"],
            "ci_95": [ci_st["ci_lo"], ci_st["ci_hi"]],
            "p_value": ci_st["p_value"],
            "individual_same_oof": indiv_same_oof,
            "final_fold_logit_weights": last_w,
        }

    # Market-only vs Market + each model vs Market + full ensemble (strictly OOF!)
    if market_col and market_col in merged.columns:
        P["_mkt"] = np.clip(merged[market_col].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
        mkt_res: dict[str, Any] = {}
        for tag, cols in [("market_plus_full_ensemble", ["_mkt"] + avail)] + [(f"market_plus_{k}", ["_mkt", k]) for k in avail]:
            ps, lw = _oof_stack(cols)
            ok = np.isfinite(ps)
            if ok.sum() < 30:
                continue
            ys = y[ok]
            ds = [d for d, o in zip(dates, ok) if o]
            pmk = P["_mkt"][ok]
            ll_comb = -(ys * np.log(np.clip(ps[ok], 1e-4, 1 - 1e-4)) + (1 - ys) * np.log(1 - np.clip(ps[ok], 1e-4, 1 - 1e-4)))
            ll_mkt = -(ys * np.log(pmk) + (1 - ys) * np.log(1 - pmk))
            ci = calendar_block_bootstrap_ci(ds, ll_comb - ll_mkt, n_boot=500)
            mkt_res[tag] = {
                "n_oof_games": int(ok.sum()),
                "market_only_ll": round(float(ll_mkt.mean()), 6),
                "combined_ll": round(float(ll_comb.mean()), 6),
                "delta_vs_market": ci["mean"],
                "ci_95": [ci["ci_lo"], ci["ci_hi"]],
                "p_value": ci["p_value"],
                "weights": lw,
            }
        out["market_incremental_value"] = mkt_res

    return out


def job_backtest_and_independence(sports_filter: list[str] | None = None) -> None:
    """Job 2: Full walk-forward backtests, independence matrices, LOMO ensembles, and 5-tier execution."""
    log_progress("=== JOB 2 START: backtest_and_independence ===")
    ensure_pkg_dirs()
    cfg_map = discover_provider_configs(quant_lab_root=QUANT_LAB_ROOT, sports=SPORTS)

    all_backtest_summary: dict[str, Any] = {}
    bt_summary_path = PKG_DIR / "statistical_tests" / "corrected_backtest_summary.json"
    if bt_summary_path.exists():
        try:
            all_backtest_summary = json.loads(bt_summary_path.read_text(encoding="utf-8"))
        except Exception:
            all_backtest_summary = {}

    target_sports = [s.upper() for s in sports_filter] if sports_filter else list(SPORTS)

    for sp in target_sports:
        t_sp = time.perf_counter()
        log_progress(f"Job 2 [{sp}]: Loading historical dataset & market snapshots...")
        csv_path = PROD_ROOT / "data/cache" / f"{sp.lower()}_games.csv"
        df_raw = pd.read_csv(csv_path)
        mkt_df = load_market_snapshots_for_sport(sp, df_raw)
        mkt_df.to_csv(PKG_DIR / "market_snapshots" / f"{sp.lower()}_market_snapshots.csv", index=False)

        # Merge opening & closing market snapshots onto df_raw by exact row order (same length!)
        df_aug = df_raw.copy()
        for col in ("open_p_home", "open_spread_home", "open_total", "close_p_home", "close_spread_home", "close_total", "n_books", "close_p_dispersion"):
            df_aug[col] = mkt_df[col].to_numpy()
        df_aug["spread_line"] = df_aug["close_spread_home"]
        df_aug["total_line"] = df_aug["close_total"]

        def _attach_market(pred_df: pd.DataFrame) -> pd.DataFrame:
            if pred_df is None or len(pred_df) == 0:
                return pd.DataFrame()
            key_cols = ["game_date", "home_team", "away_team"]
            m_sub = mkt_df.drop_duplicates(subset=key_cols)
            out = pred_df.merge(
                m_sub[key_cols + ["open_p_home", "open_spread_home", "open_total", "close_p_home", "close_spread_home", "close_total", "n_books"]],
                on=key_cols,
                how="left",
            )
            return out

        preds_map: dict[str, pd.DataFrame] = {}
        meta_map: dict[str, dict[str, Any]] = {}

        # A. Current Server Providers (Antigravity prod + Claude/OpenAI/Gemini server workspace configs)
        prov_cfgs = cfg_map.get(sp) or {}
        # Ensure incumbent/Antigravity uses exact production config
        prod_cfg = load_model_config(PROD_CONFIGS[sp])
        log_progress(f"Job 2 [{sp}]: Running prod_antigravity ({prod_cfg.get('model_version')})...")
        p_ag, m_ag = walk_forward_configurable_predictions(df_raw, prod_cfg, provider_label="prod_antigravity", n_refits=8)
        preds_map["prod_antigravity"] = _attach_market(p_ag)
        meta_map["prod_antigravity"] = m_ag

        for prov_k in ("claude", "openai", "gemini"):
            cpath = prov_cfgs.get(prov_k)
            if cpath and Path(cpath).exists():
                cfg_p = load_model_config(cpath)
                log_progress(f"Job 2 [{sp}]: Running current_{prov_k} ({cfg_p.get('model_version')})...")
                pp, mp = walk_forward_configurable_predictions(df_raw, cfg_p, provider_label=f"current_{prov_k}", n_refits=8)
                preds_map[f"current_{prov_k}"] = _attach_market(pp)
                meta_map[f"current_{prov_k}"] = mp

        # B. New Phase 4 Genuinely Differentiated Challengers
        log_progress(f"Job 2 [{sp}]: Running challenger_claude_bayes (Empirical-Bayes Hierarchical Student-t/Skellam)...")
        m_cb = ClaudeBayesianHierarchicalModel(sp)
        preds_map["challenger_claude_bayes"] = _attach_market(m_cb.run_walk_forward(df_aug, warmup_frac=0.45, n_refits=12))
        meta_map["challenger_claude_bayes"] = {"model_version": m_cb.model_version, "config_sha256": sha256_json(m_cb.hp), "architecture": m_cb.architecture}

        log_progress(f"Job 2 [{sp}]: Running challenger_openai_statespace (2D Multivariate Kalman State-Space)...")
        m_os = OpenAIStateSpaceModel(sp)
        preds_map["challenger_openai_statespace"] = _attach_market(m_os.run_walk_forward(df_aug, warmup_frac=0.45))
        meta_map["challenger_openai_statespace"] = {"model_version": m_os.model_version, "config_sha256": sha256_json(m_os.p), "architecture": m_os.architecture}

        log_progress(f"Job 2 [{sp}]: Running challenger_gemini_stat (Nonlinear Spline-GAM Pure Statistical)...")
        m_gs = GeminiMicrostructureModel(sp, use_opening_market=False)
        preds_map["challenger_gemini_stat"] = _attach_market(m_gs.run_walk_forward(df_aug, warmup_frac=0.45, n_refits=12))
        meta_map["challenger_gemini_stat"] = {"model_version": m_gs.model_version, "config_sha256": sha256_json({"use_open": False}), "architecture": m_gs.architecture}

        if df_aug["open_p_home"].notna().sum() >= 100:
            log_progress(f"Job 2 [{sp}]: Running challenger_gemini_mkt (Opening-Market Microstructure Residual)...")
            m_gm = GeminiMicrostructureModel(sp, use_opening_market=True)
            preds_map["challenger_gemini_mkt"] = _attach_market(m_gm.run_walk_forward(df_aug, warmup_frac=0.45, n_refits=12))
            meta_map["challenger_gemini_mkt"] = {"model_version": m_gm.model_version, "config_sha256": sha256_json({"use_open": True}), "architecture": m_gm.architecture}

        # C. Simple Baselines + Market Baselines + BartTorvik (NCAAB)
        log_progress(f"Job 2 [{sp}]: Running simple baselines (home_rate, elo, logistic)...")
        base_map = run_simple_baselines(df_raw, sp, warmup_frac=0.45)
        for bk, bdf in base_map.items():
            preds_map[bk] = _attach_market(bdf)
            meta_map[bk] = {"model_version": f"{bk}_v1", "config_sha256": sha256_json({"baseline": bk})}

        # NCAAB BartTorvik public probability baseline if available in dataset
        if sp == "NCAAB" and "bt_public_home_prob" in df_raw.columns and len(preds_map["prod_antigravity"]) > 0:
            bt_join = df_raw[["game_date", "home_team", "away_team", "bt_public_home_prob"]].copy()
            bt_join["game_date"] = pd.to_datetime(bt_join["game_date"], errors="coerce").dt.strftime("%Y-%m-%d")
            bt_join = bt_join.drop_duplicates(subset=["game_date", "home_team", "away_team"])
            bt_df = preds_map["prod_antigravity"][["game_id", "game_date", "season", "home_team", "away_team", "neutral_site", "home_score", "away_score", "actual_margin", "actual_total", "home_win", "open_p_home", "open_spread_home", "open_total", "close_p_home", "close_spread_home", "close_total"]].merge(bt_join, on=["game_date", "home_team", "away_team"], how="left")
            bt_df = bt_df.dropna(subset=["bt_public_home_prob"]).copy()
            if len(bt_df) >= 50:
                bt_df["p_home"] = np.clip(pd.to_numeric(bt_df["bt_public_home_prob"], errors="coerce"), 1e-4, 1.0 - 1e-4)
                bt_df["provider"] = "baseline_barttorvik"
                bt_df["model_version"] = "barttorvik_public_prob"
                bt_df["train_cutoff_date"] = bt_df["game_date"]
                preds_map["baseline_barttorvik"] = bt_df
                meta_map["baseline_barttorvik"] = {"model_version": "barttorvik_public_prob", "config_sha256": sha256_json({"source": "barttorvik"})}

        # Save EVERY model's per-game predictions CSV & compute predictive + calibration + season stability + execution!
        sport_metrics: dict[str, Any] = {}
        sport_exec: dict[str, Any] = {}
        sport_cal: dict[str, Any] = {}

        for mkey, pdf in preds_map.items():
            if pdf is None or len(pdf) == 0:
                continue
            p_out = PKG_DIR / "predictions" / f"{sp.lower()}_{mkey}.csv"
            pdf.to_csv(p_out, index=False)

            pm = compute_predictive_metrics(pdf, market_prob_col="close_p_home", n_boot=600)
            # Also evaluate vs OPENING market probability where available!
            if "open_p_home" in pdf.columns and pdf["open_p_home"].notna().sum() >= 20:
                pm_open = compute_predictive_metrics(pdf, market_prob_col="open_p_home", spread_col="open_spread_home", total_line_col="open_total", n_boot=600)
                pm["matched_open_market_ml"] = pm_open.get("matched_market_ml")
                pm["matched_open_spread"] = pm_open.get("matched_spread")
                pm["matched_open_total"] = pm_open.get("matched_total")

            # Season-level stability
            season_stab: dict[str, Any] = {}
            if "season" in pdf.columns:
                for seas, sgrp in pdf.groupby("season"):
                    if len(sgrp) >= 30:
                        ys = sgrp["home_win"].to_numpy(dtype=int)
                        ps = np.clip(sgrp["p_home"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
                        season_stab[str(int(seas)) if pd.notna(seas) else "UNK"] = {
                            "n_games": int(len(sgrp)),
                            "log_loss": round(float(log_loss(ys, ps, labels=[0, 1])), 5),
                            "brier": round(float(np.mean((ps - ys) ** 2)), 5),
                        }
            pm["by_season"] = season_stab
            pm["meta"] = meta_map.get(mkey, {})
            sport_metrics[mkey] = pm
            sport_cal[mkey] = {"ece": pm.get("ece"), "cal_intercept": pm.get("cal_intercept"), "cal_slope": pm.get("cal_slope"), "reliability_bins": pm.get("reliability_bins")}

            # 5-Tier Execution Simulation against OPENING odds (if available) and CLOSING odds!
            exec_entry: dict[str, Any] = {}
            if "open_p_home" in pdf.columns and pdf["open_p_home"].notna().sum() >= 30:
                exec_entry["vs_opening_odds"] = simulate_execution_tiers(pdf, entry_prob_col="open_p_home", close_prob_col="close_p_home", n_boot=500)
            if "close_p_home" in pdf.columns and pdf["close_p_home"].notna().sum() >= 30:
                exec_entry["vs_closing_odds"] = simulate_execution_tiers(pdf, entry_prob_col="close_p_home", close_prob_col="close_p_home", n_boot=500)
            sport_exec[mkey] = exec_entry

        # D. Phase 3.2 Pairwise Independence Matrices (Current Providers vs Differentiated Challengers!)
        cur_keys = [k for k in ("prod_antigravity", "current_claude", "current_openai", "current_gemini") if k in preds_map]
        chal_keys = [k for k in ("prod_antigravity", "challenger_claude_bayes", "challenger_openai_statespace", "challenger_gemini_stat", "challenger_gemini_mkt") if k in preds_map]

        ind_cur = compute_independence_matrix({k: preds_map[k] for k in cur_keys})
        ind_chal = compute_independence_matrix({k: preds_map[k] for k in chal_keys})
        (PKG_DIR / "correlation_matrices" / f"{sp.lower()}_current_providers.json").write_text(json.dumps(ind_cur, indent=2), encoding="utf-8")
        (PKG_DIR / "correlation_matrices" / f"{sp.lower()}_challengers.json").write_text(json.dumps(ind_chal, indent=2), encoding="utf-8")

        # E. Phase 3.3 Leave-One-Model-Out & OOF Stacking Ensembles
        mkt_ref_col = "open_p_home" if (df_aug["open_p_home"].notna().sum() >= 100) else ("close_p_home" if df_aug["close_p_home"].notna().sum() >= 100 else None)
        lomo_cur = _run_lomo_and_stacking(preds_map, cur_keys, market_col=mkt_ref_col)
        lomo_chal_stat = _run_lomo_and_stacking(
            preds_map,
            [k for k in ("prod_antigravity", "challenger_claude_bayes", "challenger_openai_statespace", "challenger_gemini_stat") if k in preds_map],
            market_col=mkt_ref_col,
        )
        lomo_close_check = _run_lomo_and_stacking(
            preds_map,
            [k for k in ("prod_antigravity", "challenger_claude_bayes", "challenger_openai_statespace", "challenger_gemini_stat") if k in preds_map],
            market_col="close_p_home" if df_aug["close_p_home"].notna().sum() >= 100 else None,
        )
        (PKG_DIR / "statistical_tests" / f"{sp.lower()}_lomo_ensemble.json").write_text(
            json.dumps({"current_providers": lomo_cur, "differentiated_challengers": lomo_chal_stat, "challengers_vs_close": lomo_close_check}, indent=2),
            encoding="utf-8",
        )
        (PKG_DIR / "execution_results" / f"{sp.lower()}_execution.json").write_text(json.dumps(sport_exec, indent=2), encoding="utf-8")
        (PKG_DIR / "calibration" / f"{sp.lower()}_calibration.json").write_text(json.dumps(sport_cal, indent=2), encoding="utf-8")

        all_backtest_summary[sp] = {
            "n_total_dataset_rows": int(len(df_raw)),
            "open_odds_coverage": int(df_aug["open_p_home"].notna().sum()),
            "close_odds_coverage": int(df_aug["close_p_home"].notna().sum()),
            "unavailable_benchmarks": {
                "pinnacle_historical_timestamped": "UNAVAILABLE (no paid Odds API historical backfill)",
                "circa_historical_timestamped": "UNAVAILABLE",
                "espn_fpi_bpi_historical_timestamped": "UNAVAILABLE",
                "kenpom_historical_point_in_time": "UNAVAILABLE (only Dec 2026 static/live snapshot; never applied to historical games)",
                "kalshi_historical_orderbook": "UNAVAILABLE",
            },
            "models": sport_metrics,
        }
        bt_summary_path.write_text(json.dumps(all_backtest_summary, indent=2), encoding="utf-8")
        log_progress(f"Job 2 [{sp}]: DONE in {time.perf_counter() - t_sp:.1f}s ({len(preds_map)} models exported).")

    log_progress("=== JOB 2 COMPLETE ===")


def job_bias_ablation_charts() -> None:
    """Job 3: Phase 7 bias segmentation, feature ablation studies, charts, manifests, and standalone verification."""
    log_progress("=== JOB 3 START: bias_ablation_charts ===")
    ensure_pkg_dirs()

    # 1. Phase 7 Bias Analysis across all 5 sports (Antigravity + 3 Differentiated Challengers)
    bias_out: dict[str, Any] = {}
    for sp in SPORTS:
        sp_bias: dict[str, Any] = {}
        df_raw = pd.read_csv(PROD_ROOT / "data/cache" / f"{sp.lower()}_games.csv")
        rest_cols = [c for c in ("home_rest_days", "away_rest_days", "home_is_b2b", "away_is_b2b", "rest_diff_home") if c in df_raw.columns]
        meta_join = df_raw[["game_date", "home_team", "away_team"] + rest_cols].copy()
        meta_join["game_date"] = pd.to_datetime(meta_join["game_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        meta_join = meta_join.drop_duplicates(subset=["game_date", "home_team", "away_team"])

        for mkey in ("prod_antigravity", "challenger_claude_bayes", "challenger_openai_statespace", "challenger_gemini_stat"):
            pfile = PKG_DIR / "predictions" / f"{sp.lower()}_{mkey}.csv"
            if not pfile.exists():
                continue
            pdf = pd.read_csv(pfile).merge(meta_join, on=["game_date", "home_team", "away_team"], how="left")
            y = pdf["home_win"].to_numpy(dtype=int)
            p = np.clip(pdf["p_home"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
            mkt = pd.to_numeric(pdf["close_p_home"], errors="coerce").to_numpy(dtype=float) if "close_p_home" in pdf.columns else np.full(len(pdf), np.nan)
            sp_h = pd.to_numeric(pdf["close_spread_home"], errors="coerce").to_numpy(dtype=float) if "close_spread_home" in pdf.columns else np.full(len(pdf), np.nan)
            tot_l = pd.to_numeric(pdf["close_total"], errors="coerce").to_numpy(dtype=float) if "close_total" in pdf.columns else np.full(len(pdf), np.nan)
            pred_t = pd.to_numeric(pdf["pred_total"], errors="coerce").to_numpy(dtype=float) if "pred_total" in pdf.columns else np.full(len(pdf), np.nan)
            act_t = pd.to_numeric(pdf["actual_total"], errors="coerce").to_numpy(dtype=float) if "actual_total" in pdf.columns else np.full(len(pdf), np.nan)

            def _seg(mask: np.ndarray) -> dict[str, Any]:
                n_s = int(mask.sum())
                if n_s < 10:
                    return {"n": n_s}
                ps, ys = p[mask], y[mask]
                ms = mkt[mask]
                mk_ok = np.isfinite(ms)
                return {
                    "n": n_s,
                    "mean_pred_home": round(float(ps.mean()), 4),
                    "actual_home_win": round(float(ys.mean()), 4),
                    "bias_pred_minus_actual_pp": round(float((ps.mean() - ys.mean()) * 100.0), 2),
                    "log_loss": round(float(log_loss(ys, ps, labels=[0, 1])), 5),
                    "mean_diff_vs_close_pp": round(float((ps[mk_ok] - ms[mk_ok]).mean() * 100.0), 2) if mk_ok.any() else None,
                }

            segs: dict[str, Any] = {
                "overall": _seg(np.ones(len(pdf), dtype=bool)),
                "neutral_site": _seg(pdf["neutral_site"].to_numpy(dtype=int) == 1),
                "non_neutral_home": _seg(pdf["neutral_site"].to_numpy(dtype=int) == 0),
                "model_home_fav": _seg(p >= 0.55),
                "model_away_fav": _seg(p <= 0.45),
                "model_heavy_fav_ge70": _seg(p >= 0.70),
                "model_large_dog_le30": _seg(p <= 0.30),
            }
            # Market probability bands & favorite/underdog preference
            if np.isfinite(mkt).sum() >= 30:
                segs["mkt_home_fav"] = _seg(np.isfinite(mkt) & (mkt >= 0.55))
                segs["mkt_home_dog"] = _seg(np.isfinite(mkt) & (mkt <= 0.45))
                segs["mkt_heavy_home_fav_ge70"] = _seg(np.isfinite(mkt) & (mkt >= 0.70))
                segs["mkt_large_home_dog_le30"] = _seg(np.isfinite(mkt) & (mkt <= 0.30))
                segs["mkt_band_45_55"] = _seg(np.isfinite(mkt) & (mkt > 0.45) & (mkt < 0.55))
                # Explicit away-team & underdog preference diagnostic!
                mk_ok = np.isfinite(mkt)
                p_edge_home = p[mk_ok] - mkt[mk_ok]
                segs["systematic_preference_vs_market"] = {
                    "n_matched": int(mk_ok.sum()),
                    "pct_picks_away_over_market": round(float((p_edge_home < -0.02).mean() * 100.0), 2),
                    "pct_picks_home_over_market": round(float((p_edge_home > 0.02).mean() * 100.0), 2),
                    "pct_picks_underdog_over_market": round(float((((mkt[mk_ok] < 0.5) & (p_edge_home > 0.02)) | ((mkt[mk_ok] > 0.5) & (p_edge_home < -0.02))).mean() * 100.0), 2),
                    "pct_picks_favorite_over_market": round(float((((mkt[mk_ok] > 0.5) & (p_edge_home > 0.02)) | ((mkt[mk_ok] < 0.5) & (p_edge_home < -0.02))).mean() * 100.0), 2),
                    "mean_home_bias_vs_market_pp": round(float(p_edge_home.mean() * 100.0), 3),
                }
            # Over / Under bias
            t_ok = np.isfinite(tot_l) & np.isfinite(pred_t) & np.isfinite(act_t)
            if t_ok.sum() >= 30:
                segs["totals_bias"] = {
                    "n": int(t_ok.sum()),
                    "mean_pred_minus_line": round(float((pred_t[t_ok] - tot_l[t_ok]).mean()), 3),
                    "mean_actual_minus_line": round(float((act_t[t_ok] - tot_l[t_ok]).mean()), 3),
                    "pct_lean_over": round(float((pred_t[t_ok] > tot_l[t_ok]).mean() * 100.0), 2),
                    "over_pick_hit_rate": round(float((act_t[t_ok & (pred_t > tot_l)] > tot_l[t_ok & (pred_t > tot_l)]).mean() * 100.0), 2) if (t_ok & (pred_t > tot_l)).any() else None,
                    "under_pick_hit_rate": round(float((act_t[t_ok & (pred_t < tot_l)] < tot_l[t_ok & (pred_t < tot_l)]).mean() * 100.0), 2) if (t_ok & (pred_t < tot_l)).any() else None,
                }
            # Rest / B2B segments
            if "home_is_b2b" in pdf.columns and "away_is_b2b" in pdf.columns:
                hb = pd.to_numeric(pdf["home_is_b2b"], errors="coerce").fillna(0).to_numpy()
                ab = pd.to_numeric(pdf["away_is_b2b"], errors="coerce").fillna(0).to_numpy()
                segs["home_b2b"] = _seg(hb > 0.5)
                segs["away_b2b"] = _seg(ab > 0.5)
            # Early vs late season (within each season by chronological tertile)
            if "season" in pdf.columns:
                rank_pct = pdf.groupby("season").cumcount() / np.maximum(pdf.groupby("season")["game_date"].transform("count") - 1, 1)
                segs["early_season_first_third"] = _seg(rank_pct.to_numpy() <= 0.33)
                segs["late_season_last_third"] = _seg(rank_pct.to_numpy() >= 0.67)

            sp_bias[mkey] = segs
        bias_out[sp] = sp_bias
    (PKG_DIR / "statistical_tests" / "bias_analysis.json").write_text(json.dumps(bias_out, indent=2), encoding="utf-8")
    log_progress("Job 3: Phase 7 bias segmentation complete.")

    # 2. Phase 7 Feature Ablation Suite across all 5 sports (strict whole-date walk-forward!)
    ablation_groups = {
        "no_k3_kalman": lambda f: str(f).startswith("k3_"),
        "no_score_luck_fade": lambda f: any(k in str(f).lower() for k in ("luck", "pdo", "pyth", "close_win")),
        "no_past_close_odds": lambda f: any(k in str(f).lower() for k in ("close", "market", "vegas", "odds", "implied", "bt_public")),
        "no_elo_ridge": lambda f: any(k in str(f).lower() for k in ("elo", "ridge", "kalman_")),
        "no_four_factors_eff": lambda f: any(k in str(f).lower() for k in ("efg", "tov", "orb", "ftr", "ortg", "drtg", "epa", "corsi", "xg", "shot")),
        "no_rest_fatigue_b2b": lambda f: any(k in str(f).lower() for k in ("rest", "b2b", "travel", "3in4", "4in6", "fatigue")),
        "no_hca_venue": lambda f: any(k in str(f).lower() for k in ("hca", "neutral", "altitude", "home_adv", "venue")),
        "no_sport_specific_qb_goalie_weather": lambda f: any(k in str(f).lower() for k in ("qb", "goalie", "wind", "temp", "dome", "weather", "sack", "inj")),
    }
    ablation_path = PKG_DIR / "statistical_tests" / "feature_ablations.json"
    ablation_out: dict[str, Any] = {}
    if ablation_path.exists():
        try:
            ablation_out = json.loads(ablation_path.read_text(encoding="utf-8"))
        except Exception:
            ablation_out = {}
    for sp in SPORTS:
        if sp in ablation_out and ablation_out[sp].get("ablations"):
            log_progress(f"Job 3 [{sp}]: Ablations already checkpointed, skipping.")
            continue
        log_progress(f"Job 3 [{sp}]: Running feature ablation suite...")
        cfg_base = load_model_config(PROD_CONFIGS[sp])
        df_sp = pd.read_csv(PROD_ROOT / "data/cache" / f"{sp.lower()}_games.csv")
        base_rep = evaluate_config_walk_forward(df_sp, cfg_base, warmup_frac=0.45, n_refits=4, mc_sims_per_game=500)
        base_hyb = (base_rep.get("models") or {}).get("final_ml_plus_mc_hybrid") or {}
        base_ll = float(base_hyb["log_loss"])
        base_br = float(base_hyb["brier"])
        sp_abl: dict[str, Any] = {
            "full_model": {
                "model_version": cfg_base.get("model_version"),
                "n_eval": base_rep.get("oos_eval_games"),
                "n_features": len(cfg_base.get("features") or []),
                "log_loss": base_ll,
                "brier": base_br,
                "margin_mae": base_rep.get("margin_mae"),
            },
            "ablations": {},
        }
        orig_feats = list(cfg_base.get("features") or [])
        for abl_name, pred_fn in ablation_groups.items():
            dropped = [f for f in orig_feats if pred_fn(f)]
            kept = [f for f in orig_feats if not pred_fn(f)]
            if not dropped or len(kept) < 3:
                sp_abl["ablations"][abl_name] = {"status": "NOT_APPLICABLE_OR_NO_MATCHING_FEATURES", "dropped": dropped}
                continue
            cfg_mod = json.loads(json.dumps(cfg_base))
            cfg_mod["features"] = kept
            if abl_name == "no_k3_kalman":
                cfg_mod["k3_kalman"] = None
            rep_a = evaluate_config_walk_forward(df_sp, cfg_mod, warmup_frac=0.45, n_refits=4, mc_sims_per_game=500)
            hyb_a = (rep_a.get("models") or {}).get("final_ml_plus_mc_hybrid") or {}
            a_ll = float(hyb_a["log_loss"])
            a_br = float(hyb_a["brier"])
            ll_delta = round(a_ll - base_ll, 6)
            br_delta = round(a_br - base_br, 6)
            # Positive delta => dropping feature WORSENED log-loss => feature HELPS!
            sp_abl["ablations"][abl_name] = {
                "dropped_features": dropped,
                "n_dropped": len(dropped),
                "n_eval": rep_a.get("oos_eval_games"),
                "log_loss_without": a_ll,
                "brier_without": a_br,
                "margin_mae_without": rep_a.get("margin_mae"),
                "ll_worsening_when_dropped": ll_delta,
                "brier_worsening_when_dropped": br_delta,
                "verdict": "HELPS" if ll_delta > 0.0005 else ("HURTS" if ll_delta < -0.0005 else "NEUTRAL"),
            }
        # Also test MC blending vs pure analytical (mc_blend_weight=0.0 vs prod)
        cfg_nomc = json.loads(json.dumps(cfg_base))
        cfg_nomc.setdefault("ensemble", {})["mc_blend_weight"] = 0.0
        rep_nomc = evaluate_config_walk_forward(df_sp, cfg_nomc, warmup_frac=0.45, n_refits=4, mc_sims_per_game=250)
        nomc_ll = float(((rep_nomc.get("models") or {}).get("final_ml_plus_mc_hybrid") or {})["log_loss"])
        sp_abl["ablations"]["no_mc_blend_pure_analytical"] = {
            "full_with_mc_ll": base_ll,
            "no_mc_analytical_ll": nomc_ll,
            "ll_worsening_when_dropped": round(nomc_ll - base_ll, 6),
        }
        ablation_out[sp] = sp_abl
        ablation_path.write_text(json.dumps(ablation_out, indent=2), encoding="utf-8")
    log_progress("Job 3: Phase 7 feature ablations complete.")

    # 3. Generate Clean Publication PNG Charts
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Chart A: Independence Heatmaps (Current Providers vs Differentiated Challengers on NCAAB + NBA)
        for sp in ("NCAAB", "NBA", "NFL", "NHL", "NCAAF"):
            c_path = PKG_DIR / "correlation_matrices" / f"{sp.lower()}_current_providers.json"
            n_path = PKG_DIR / "correlation_matrices" / f"{sp.lower()}_challengers.json"
            if not (c_path.exists() and n_path.exists()):
                continue
            jc = json.loads(c_path.read_text())
            jn = json.loads(n_path.read_text())
            fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
            for ax, jdata, title in (
                (axes[0], jc, f"{sp} — Current Server Providers (Raw Prob Corr)"),
                (axes[1], jn, f"{sp} — Differentiated Challengers (Raw Prob Corr)"),
            ):
                provs = jdata.get("providers") or []
                mat_d = (jdata.get("matrices") or {}).get("raw_prob_corr") or {}
                if len(provs) >= 2:
                    arr = np.array([[mat_d.get(a, {}).get(b) or 0.0 for b in provs] for a in provs], dtype=float)
                    im = ax.imshow(arr, vmin=0.70, vmax=1.00, cmap="RdYlGn_r")
                    short = [p.replace("prod_", "").replace("current_", "").replace("challenger_", "") for p in provs]
                    ax.set_xticks(range(len(short)))
                    ax.set_xticklabels(short, rotation=30, ha="right", fontsize=8)
                    ax.set_yticks(range(len(short)))
                    ax.set_yticklabels(short, fontsize=8)
                    for i in range(len(provs)):
                        for j in range(len(provs)):
                            ax.text(j, i, f"{arr[i, j]:.4f}", ha="center", va="center", fontsize=8, color="black")
                    fig.colorbar(im, ax=ax, fraction=0.046)
                ax.set_title(title, fontsize=10)
            fig.tight_layout()
            fig.savefig(PKG_DIR / "charts" / f"{sp.lower()}_independence_heatmap.png", dpi=150)
            plt.close(fig)

        # Chart B: Calibration Curves (All 5 sports)
        fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
        for ax, sp in zip(axes, SPORTS):
            cal_p = PKG_DIR / "calibration" / f"{sp.lower()}_calibration.json"
            if not cal_p.exists():
                continue
            cdata = json.loads(cal_p.read_text())
            ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect")
            for mk, lbl in (
                ("prod_antigravity", "Antigravity"),
                ("challenger_claude_bayes", "Claude Bayes"),
                ("challenger_openai_statespace", "OpenAI Kalman"),
                ("challenger_gemini_stat", "Gemini GAM"),
            ):
                bins = (cdata.get(mk) or {}).get("reliability_bins") or []
                if bins:
                    ax.plot([b["mean_pred"] for b in bins], [b["mean_actual"] for b in bins], marker="o", ms=3.5, label=lbl)
            ax.set_title(f"{sp} Calibration", fontsize=10)
            ax.set_xlabel("Predicted P(Home)")
            ax.set_ylabel("Observed Win Rate")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(PKG_DIR / "charts" / "calibration_curves_all_sports.png", dpi=150)
        plt.close(fig)

        # Chart C: Monte Carlo Convergence
        mc_p = PKG_DIR / "statistical_tests" / "mc_convergence.json"
        if mc_p.exists():
            mcd = json.loads(mc_p.read_text())
            fig, ax = plt.subplots(figsize=(8, 4.8))
            xs = [1000, 2500, 10000, 25000, 100000]
            for sp in SPORTS:
                ys = [mcd[sp][str(x)]["ml_prob_sd_pp"] for x in xs]
                ax.plot(xs, ys, marker="o", label=sp)
            ax.set_xscale("log")
            ax.set_xlabel("Monte Carlo Simulations per Game (log scale)")
            ax.set_ylabel("Seed-to-Seed ML Prob SD (percentage points)")
            ax.set_title("Phase 2.6 — Monte Carlo Convergence Across 5 Random Seeds")
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(PKG_DIR / "charts" / "mc_convergence.png", dpi=150)
            plt.close(fig)
        log_progress("Job 3: Charts generated in charts/.")
    except Exception as exc:
        log_progress(f"Job 3: Chart generation warning: {exc}")

    # 4. Build experiment_manifest.json + integrity_checks.json for standalone verification!
    bt_all = json.loads((PKG_DIR / "statistical_tests" / "corrected_backtest_summary.json").read_text())
    ds_man = json.loads((PKG_DIR / "dataset_manifest.json").read_text())
    git_rev = subprocess.check_output(["git", "-C", str(PROD_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    exp_list = []
    metric_rows = []
    validation_summary = {"total": 0, "passed": 0, "failed": 0, "failures": []}
    for sp in SPORTS:
        sp_d = bt_all.get(sp) or {}
        ds_sha = ((ds_man.get("datasets") or {}).get(sp) or {}).get("sha256", "unknown")
        for mkey, md in (sp_d.get("models") or {}).items():
            pred_rel = f"predictions/{sp.lower()}_{mkey}.csv"
            pred_abs = PKG_DIR / pred_rel
            if not pred_abs.exists():
                continue
            dfp = pd.read_csv(pred_abs)
            eid = f"audit_20261222_{sp.lower()}_{mkey}"
            is_ag_baseline = mkey.startswith("challenger_")
            exp_obj = {
                "experiment_id": eid,
                "utc_run_timestamp": now_iso,
                "verification_tier": "HISTORICALLY_RECONSTRUCTED",
                "sport": sp,
                "provider": "antigravity_research_baseline" if is_ag_baseline else (str(dfp["provider"].iloc[0]) if "provider" in dfp.columns and len(dfp) else mkey),
                "developer": "antigravity" if (is_ag_baseline or mkey == "prod_antigravity") else ("workspace_config" if mkey.startswith("current_") else "baseline"),
                "is_independent_provider_submission": False,
                "provider_key": mkey,
                "model_version": str((md.get("meta") or {}).get("model_version") or mkey),
                "git_commit": git_rev,
                "config_sha256": str((md.get("meta") or {}).get("config_sha256") or sha256_json({"model": mkey})),
                "dataset_sha256": ds_sha,
                "training_period": f"{ds_man['datasets'][sp]['min_date']}..{dfp['game_date'].max()}",
                "evaluation_period": f"{dfp['game_date'].min()}..{dfp['game_date'].max()}",
                "random_seeds": [42],
                "predictions_file": pred_rel,
                "metrics": {
                    "n_games": md.get("n_games"),
                    "log_loss": md.get("log_loss"),
                    "brier": md.get("brier"),
                    "margin_mae": md.get("margin_mae"),
                    "total_mae": md.get("total_mae"),
                },
            }
            val = validate_experiment_artifact(exp_obj, dfp)
            validation_summary["total"] += 1
            if val["passed"]:
                validation_summary["passed"] += 1
            else:
                validation_summary["failed"] += 1
                validation_summary["failures"].append({"experiment_id": eid, "rejections": val["rejections"]})
            exp_list.append(exp_obj)
            metric_rows.append({"experiment_id": eid, "verification_tier": "HISTORICALLY_RECONSTRUCTED", **exp_obj["metrics"], "integrity_passed": val["passed"]})

    (PKG_DIR / "experiment_manifest.json").write_text(
        json.dumps({"generated_utc": now_iso, "verification_tier_summary": {"HISTORICALLY_RECONSTRUCTED": len(exp_list), "TIMESTAMP_VERIFIED_PROSPECTIVE": 0}, "n_experiments": len(exp_list), "experiments": exp_list}, indent=2),
        encoding="utf-8",
    )
    (PKG_DIR / "integrity_checks.json").write_text(
        json.dumps({"generated_utc": now_iso, "validation_summary": validation_summary, "experiment_metrics": metric_rows}, indent=2),
        encoding="utf-8",
    )
    log_progress(f"Job 3: Manifests written ({validation_summary['passed']}/{validation_summary['total']} experiments passed integrity checks).")
    log_progress("=== JOB 3 COMPLETE ===")


def job_refresh_from_predictions() -> None:
    """Fast deterministic recompute of LOMO stacking (exact matched OOF), modeled execution, and manifests from exported CSVs."""
    log_progress("=== REFRESH FROM PREDICTIONS START ===")
    ensure_pkg_dirs()
    bt_all = json.loads((PKG_DIR / "statistical_tests" / "corrected_backtest_summary.json").read_text())
    for sp in SPORTS:
        sl = sp.lower()
        preds_map: dict[str, pd.DataFrame] = {}
        for mkey in (bt_all.get(sp) or {}).get("models", {}).keys():
            pf = PKG_DIR / "predictions" / f"{sl}_{mkey}.csv"
            if pf.exists():
                preds_map[mkey] = pd.read_csv(pf)
        if not preds_map:
            continue
        # Refresh execution_results with updated modeled scenario terminology
        sport_exec: dict[str, Any] = {}
        for mkey, pdf in preds_map.items():
            exec_entry: dict[str, Any] = {}
            if "open_p_home" in pdf.columns and pdf["open_p_home"].notna().sum() >= 30:
                exec_entry["vs_opening_odds"] = simulate_execution_tiers(pdf, entry_prob_col="open_p_home", close_prob_col="close_p_home", n_boot=500)
            if "close_p_home" in pdf.columns and pdf["close_p_home"].notna().sum() >= 30:
                exec_entry["vs_closing_odds"] = simulate_execution_tiers(pdf, entry_prob_col="close_p_home", close_prob_col="close_p_home", n_boot=500)
            sport_exec[mkey] = exec_entry
        (PKG_DIR / "execution_results" / f"{sl}_execution.json").write_text(json.dumps(sport_exec, indent=2), encoding="utf-8")

        # Refresh LOMO & OOF stacking with exact same-OOF individual comparisons
        cur_keys = [k for k in ("prod_antigravity", "current_claude", "current_openai", "current_gemini") if k in preds_map]
        chal_stat_keys = [k for k in ("prod_antigravity", "challenger_claude_bayes", "challenger_openai_statespace", "challenger_gemini_stat") if k in preds_map]
        ref_df = next(iter(preds_map.values()))
        mkt_ref_col = "open_p_home" if ("open_p_home" in ref_df.columns and ref_df["open_p_home"].notna().sum() >= 100) else ("close_p_home" if ("close_p_home" in ref_df.columns and ref_df["close_p_home"].notna().sum() >= 100) else None)
        lomo_cur = _run_lomo_and_stacking(preds_map, cur_keys, market_col=mkt_ref_col)
        lomo_chal = _run_lomo_and_stacking(preds_map, chal_stat_keys, market_col=mkt_ref_col)
        lomo_close = _run_lomo_and_stacking(preds_map, chal_stat_keys, market_col="close_p_home" if ("close_p_home" in ref_df.columns and ref_df["close_p_home"].notna().sum() >= 100) else None)
        (PKG_DIR / "statistical_tests" / f"{sl}_lomo_ensemble.json").write_text(
            json.dumps({"current_providers": lomo_cur, "differentiated_challengers": lomo_chal, "challengers_vs_close": lomo_close}, indent=2),
            encoding="utf-8",
        )
        log_progress(f"Refreshed {sp}: LOMO (exact matched OOF) + modeled execution scenarios.")

    # Rewrite manifests with verification_tier & Antigravity provenance
    job_bias_ablation_charts()
    log_progress("=== REFRESH FROM PREDICTIONS COMPLETE ===")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--job",
        required=True,
        choices=["claims_and_arena", "backtest_and_independence", "bias_ablation_charts", "refresh_from_predictions", "all"],
    )
    ap.add_argument("--sports", nargs="*", default=None)
    args = ap.parse_args()

    if args.job in ("claims_and_arena", "all"):
        job_claims_and_arena()
    if args.job in ("backtest_and_independence", "all"):
        job_backtest_and_independence(args.sports)
    if args.job in ("bias_ablation_charts", "all"):
        job_bias_ablation_charts()
    if args.job == "refresh_from_predictions":
        job_refresh_from_predictions()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
