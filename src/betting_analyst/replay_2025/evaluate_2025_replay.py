"""Centralized Full Calendar Year 2025 Historical Replay Evaluator (DEC-024).

Ingests:
- Canonical 2025 game universe (`universe_2025.parquet`) & timestamped prices (`prices_2025.parquet`)
- Antigravity strictly-OOS V4.0, V4.1, Baseline GLM, and 2025 Controlled Ablations (`antigravity-research`)
- Claude Code's OWN frozen sequential 2025 exports (`peer_exports/claude_*.parquet`)
- Codex's OWN frozen V3.1 & strictly-OOS U02 2025 exports (`peer_exports/codex_*.parquet`)

Applies ONE frozen pre-evaluation selection & staking rule (1.00u fixed risk, EV >= +3.0% at actual
vig-included quoted American odds, zero double-vig subtraction, zero Close-for-Open substitution),
computes game-clustered 95% bootstrap CIs, max drawdown, monthly splits, season splits, unique
`(game_id, market)` exposures, controlled ablation deltas, and saves:
- Private full ledgers (`forecasts_2025_all.parquet`, `plays_2025_all.parquet`, `exclusions_2025_all.parquet`)
  in `/opt/quant-lab-v2/evaluations/replay_2025/`
- Sanitized summary JSON & CSVs for GitHub publication (`replay_2025_summary.json`, `replay_2025_tables.csv`).
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from betting_analyst.replay_2025.universe_and_prices import american_to_decimal

EVAL_DIR = pathlib.Path("/opt/quant-lab-v2/evaluations/replay_2025")
AG_PRED_DIR = pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/independent-v4/predictions")
PEER_DIR = EVAL_DIR / "peer_exports"

CY_START = "2025-01-01"
CY_END = "2025-12-31"
EV_THRESHOLD = 0.03  # Frozen pre-evaluation selection rule: +3.0% EV at actual vig-included quote
PROB_MIN, PROB_MAX = 0.05, 0.95


def _log_loss_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    ya = np.asarray(y, dtype=float)
    return -(ya * np.log(pc) + (1.0 - ya) * np.log(1.0 - pc))


def _ece_10(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < 9 else p <= bins[i + 1])
        if m.any():
            ece += (m.sum() / len(y)) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece)


def _cal_slope_intercept(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    if len(y) < 30 or len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    from sklearn.linear_model import LogisticRegression
    pc = np.clip(p, 1e-5, 1.0 - 1e-5)
    lg = np.log(pc / (1.0 - pc)).reshape(-1, 1)
    lr = LogisticRegression(C=1e4, solver="lbfgs").fit(lg, y.astype(int))
    return float(lr.intercept_[0]), float(lr.coef_[0][0])


def _game_clustered_roi_ci(
    game_ids: np.ndarray, pnls: np.ndarray, stakes: np.ndarray, *, n_boot: int = 400, seed: int = 42
) -> Tuple[float, float]:
    """Bootstrap 95% CI for ROI clustering all markets on the same game_id together."""
    if len(game_ids) == 0:
        return float("nan"), float("nan")
    df = pd.DataFrame({"g": game_ids, "pnl": pnls, "st": stakes}).groupby("g", sort=False).sum()
    g_pnl = df["pnl"].values
    g_st = df["st"].values
    n_g = len(g_pnl)
    if n_g < 5:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    rois = g_pnl[idx].sum(axis=1) / np.maximum(1e-9, g_st[idx].sum(axis=1))
    return float(np.percentile(rois, 2.5)), float(np.percentile(rois, 97.5))


def _game_clustered_ll_diff_ci(
    game_ids: np.ndarray, ll_a: np.ndarray, ll_b: np.ndarray, *, n_boot: int = 400, seed: int = 42
) -> Tuple[float, float, float]:
    if len(game_ids) < 20:
        return float("nan"), float("nan"), float("nan")
    diff = ll_a - ll_b
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    p_val = float(2.0 * min((means <= 0).mean(), (means >= 0).mean()))
    return lo, hi, p_val


def _spread_probs(pred_margin: float, sigma_m: float, home_spread: float) -> Tuple[float, float, float]:
    """Return (p_home_cover, p_away_cover, p_push) at quoted home_spread (e.g. -3.5 or -3.0)."""
    if not (np.isfinite(pred_margin) and np.isfinite(sigma_m) and sigma_m > 0.2 and np.isfinite(home_spread)):
        return float("nan"), float("nan"), float("nan")
    # Home covers iff actual_margin > -home_spread
    thresh = -home_spread
    if abs(thresh - round(thresh)) < 1e-6:
        # Exact integer spread: continuity correction [thresh - 0.5, thresh + 0.5] for push
        p_home = float(1.0 - norm.cdf((thresh + 0.5 - pred_margin) / sigma_m))
        p_away = float(norm.cdf((thresh - 0.5 - pred_margin) / sigma_m))
        p_push = max(0.0, 1.0 - p_home - p_away)
    else:
        p_home = float(1.0 - norm.cdf((thresh - pred_margin) / sigma_m))
        p_away = 1.0 - p_home
        p_push = 0.0
    return p_home, p_away, p_push


def _total_probs(pred_total: float, sigma_t: float, total_line: float) -> Tuple[float, float, float]:
    """Return (p_over, p_under, p_push) at quoted total_line."""
    if not (np.isfinite(pred_total) and np.isfinite(sigma_t) and sigma_t > 0.2 and np.isfinite(total_line)):
        return float("nan"), float("nan"), float("nan")
    if abs(total_line - round(total_line)) < 1e-6:
        p_over = float(1.0 - norm.cdf((total_line + 0.5 - pred_total) / sigma_t))
        p_under = float(norm.cdf((total_line - 0.5 - pred_total) / sigma_t))
        p_push = max(0.0, 1.0 - p_over - p_under)
    else:
        p_over = float(1.0 - norm.cdf((total_line - pred_total) / sigma_t))
        p_under = 1.0 - p_over
        p_push = 0.0
    return p_over, p_under, p_push


def _mp_to_nhl_gid(gid: str) -> str:
    s = str(gid)
    if "_" in s:
        a, b = s.split("_", 1)
        return f"{a}0{b}" if len(b) == 5 else f"{a}{b}"
    return s


def _load_antigravity_2025_forecasts(univ: pd.DataFrame) -> pd.DataFrame:
    """Load strictly chronological OOS Antigravity V4.0, V4.1, Baseline GLM & 2025 Ablation forecasts."""
    specs = [
        # (filename_pattern, model_version, model_family, note)
        ("{sp}_ag_v4_baseline_glm_oof.csv", "ag_v4_baseline_glm", "BASELINE", "HISTORICAL_DEVELOPMENT_EVIDENCE (Simple GLM raw-warehouse baseline; strictly chronological OOS)"),
        ("{sp}_ag_v4_fundamental_oof.csv", "ag_v4_fundamental_v4.0", "FUNDAMENTAL", "HISTORICAL_DEVELOPMENT_EVIDENCE (Antigravity V4.0 previous fundamental; strictly chronological OOS)"),
        ("{sp}_ag_v4_enhanced_oof.csv", "ag_v4_enhanced_v4.0", "ENHANCED", "HISTORICAL_DEVELOPMENT_EVIDENCE (Antigravity V4.0 previous enhanced; strictly chronological OOS)"),
        ("{sp}_ag_v4_market_residual_oof.csv", "ag_v4_market_residual_v4.0", "MARKET_RESIDUAL", "HISTORICAL_DEVELOPMENT_EVIDENCE (Antigravity V4.0 previous market-residual; strictly chronological OOS)"),
        ("{sp}_ag_v4_1_fundamental_oof.csv", "ag_v4_1_fundamental_v4.1", "FUNDAMENTAL", "HISTORICAL_DEVELOPMENT_EVIDENCE (Antigravity V4.1 rebuilt fundamental; strictly chronological OOS)"),
        ("{sp}_ag_v4_1_enhanced_oof.csv", "ag_v4_1_enhanced_v4.1", "ENHANCED", "HISTORICAL_DEVELOPMENT_EVIDENCE (Antigravity V4.1 rebuilt enhanced — NCAAB KP PIT / NFL pos-inj; OOS)"),
        ("{sp}_ag_v4_1_market_residual_oof.csv", "ag_v4_1_market_residual_v4.1", "MARKET_RESIDUAL", "HISTORICAL_DEVELOPMENT_EVIDENCE (Antigravity V4.1 rebuilt market-residual; strictly chronological OOS)"),
        ("ablations_2025/{sp}_ag_v4_1_no_causal_ridge_cy2025_oof.csv", "ag_v4_1_no_causal_ridge", "ABLATION", "HISTORICAL_DEVELOPMENT_EVIDENCE (Controlled ablation: V4.1 minus causal sparse Ridge)"),
        ("ablations_2025/{sp}_ag_v4_1_no_player_box_cy2025_oof.csv", "ag_v4_1_no_player_box", "ABLATION", "HISTORICAL_DEVELOPMENT_EVIDENCE (Controlled ablation: V4.1 minus 12-season player-box)"),
    ]
    # Valid canonical game_id set per sport so mis-dated NHL 2023_* rows are cleanly dropped & logged!
    valid_by_sp = {sp: set(grp["game_id"].astype(str)) for sp, grp in univ.groupby("sport")}

    parts: List[pd.DataFrame] = []
    for sp in ("NFL", "NBA", "NHL", "NCAAB", "NCAAF"):
        sp_l = sp.lower()
        for pat, mv, fam, note in specs:
            # Skip redundant V4.0 enhanced on sports where V4.0 enhanced == V4.0 fundamental
            if mv == "ag_v4_enhanced_v4.0" and sp not in ("NCAAB", "NFL"):
                continue
            fp = AG_PRED_DIR / pat.format(sp=sp_l)
            if not fp.exists():
                continue
            df = pd.read_csv(fp, low_memory=False)
            gids = df["game_id"].astype(str)
            if sp == "NHL":
                gids = gids.map(_mp_to_nhl_gid)
            elif sp in ("NCAAB", "NCAAF"):
                gids = gids.str.split("_").str[-1]
            df["canon_gid"] = gids
            # Filter strictly to canonical CY 2025 official game IDs!
            df = df[df["canon_gid"].isin(valid_by_sp[sp])].drop_duplicates("canon_gid", keep="last").copy()
            if len(df) == 0:
                continue
            out = pd.DataFrame({
                "agent": "antigravity",
                "sport": sp,
                "model_version": mv,
                "model_family": fam,
                "game_id": df["canon_gid"].values,
                "train_cutoff_date": df["train_cutoff_date"].astype(str).values if "train_cutoff_date" in df.columns else "expanding_chronological_lt_game_date",
                "input_release_id": "raw_v2_20261223T123039Z_814111",
                "model_sha256": f"{mv}_oos",
                "p_home": np.clip(df["p_home"].astype(float).values, 0.005, 0.995),
                "pred_margin": df["pred_margin"].astype(float).values if "pred_margin" in df.columns else np.nan,
                "pred_margin_sigma": df["pred_margin_sigma"].astype(float).values if "pred_margin_sigma" in df.columns else np.nan,
                "pred_total": df["pred_total"].astype(float).values if "pred_total" in df.columns else np.nan,
                "pred_total_sigma": df["pred_total_sigma"].astype(float).values if "pred_total_sigma" in df.columns else np.nan,
                "development_evidence_note": note,
            })
            parts.append(out)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _load_peer_2025_forecasts(univ: pd.DataFrame) -> pd.DataFrame:
    valid_by_sp = {sp: set(grp["game_id"].astype(str)) for sp, grp in univ.groupby("sport")}
    parts: List[pd.DataFrame] = []
    for p in sorted(PEER_DIR.glob("*.parquet")):
        df = pd.read_parquet(p)
        if len(df) == 0:
            continue
        sp = str(df["sport"].iloc[0]).upper()
        gids = df["game_id"].astype(str)
        if sp == "NHL":
            gids = gids.map(_mp_to_nhl_gid)
        elif sp in ("NCAAB", "NCAAF"):
            gids = gids.str.split("_").str[-1]
        df["canon_gid"] = gids
        df = df[df["canon_gid"].isin(valid_by_sp[sp])].drop_duplicates("canon_gid", keep="last").copy()
        if len(df) == 0:
            continue
        out = pd.DataFrame({
            "agent": df["agent"].astype(str).values,
            "sport": sp,
            "model_version": df["model_version"].astype(str).values,
            "model_family": df["model_family"].astype(str).values,
            "game_id": df["canon_gid"].values,
            "train_cutoff_date": df["train_cutoff_date"].astype(str).values,
            "input_release_id": df["input_release_id"].astype(str).values,
            "model_sha256": df["model_sha256"].astype(str).values,
            "p_home": np.clip(df["p_home"].astype(float).values, 0.005, 0.995),
            "pred_margin": df["pred_margin"].astype(float).values if "pred_margin" in df.columns else np.nan,
            "pred_margin_sigma": df["pred_margin_sigma"].astype(float).values if "pred_margin_sigma" in df.columns else np.nan,
            "pred_total": df["pred_total"].astype(float).values if "pred_total" in df.columns else np.nan,
            "pred_total_sigma": df["pred_total_sigma"].astype(float).values if "pred_total_sigma" in df.columns else np.nan,
            "development_evidence_note": df["development_evidence_note"].astype(str).values,
        })
        parts.append(out)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _grade_and_simulate(
    fc: pd.DataFrame, univ: pd.DataFrame, prices: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate complete Play Ledger & Exclusion Ledger across all models, markets, and price regimes."""
    # Join canonical universe details onto forecasts
    fc_full = fc.merge(univ, on=["sport", "game_id"], how="inner")

    # Build Exclusion Ledger: every (agent, sport, model_version) vs canonical universe
    excl_rows: List[Dict[str, Any]] = []
    u_by_sp = {sp: grp[["game_id", "game_date", "season_label"]] for sp, grp in univ.groupby("sport")}
    for (ag, sp, mv), grp in fc_full.groupby(["agent", "sport", "model_version"]):
        have = set(grp["game_id"].astype(str))
        u_sp = u_by_sp[sp]
        miss = u_sp[~u_sp["game_id"].astype(str).isin(have)]
        if len(miss):
            reason = "EXCLUDED_IN_SAMPLE_OR_OUTSIDE_MODEL_WINDOW"
            if "U02" in mv:
                reason = "EXCLUDED_U02_TRAINING_SEASON_ANTI_LEAKAGE"
            elif ag == "codex" and sp == "NCAAB" and "3.1.0" in mv:
                reason = "OUTSIDE_CODEX_V31_NCAAB_EXPORT_WINDOW_PRE_NOV2025"
            elif ag == "codex" and "kenpom" in mv:
                reason = "OUTSIDE_KENPOM_PIT_EXPORT_WINDOW"
            elif sp == "NHL" and ag == "antigravity":
                reason = "EXCLUDED_UNMATCHED_OR_PLAYOFF_NHL_GAME_ID"
            for _, mr in miss.iterrows():
                excl_rows.append({
                    "agent": ag, "sport": sp, "model_version": mv,
                    "game_id": str(mr["game_id"]), "game_date": str(mr["game_date"]),
                    "season_label": str(mr["season_label"]), "reason": reason,
                })

    # Generate Plays across every available price_regime (NO Close-for-Open substitution!)
    merged = fc_full.merge(prices, on=["sport", "game_id", "game_date"], how="inner")
    plays: List[Dict[str, Any]] = []

    for r in merged.itertuples(index=False):
        p_h = float(r.p_home)
        p_a = 1.0 - p_h
        hs = float(r.home_score)
        aws = float(r.away_score)
        am = float(r.actual_margin)
        at = float(r.actual_total)
        is_tie = bool(r.is_tie)

        # ---- 1. MONEYLINE ----
        dh = american_to_decimal(r.ml_home)
        da = american_to_decimal(r.ml_away)
        if dh is not None and da is not None:
            best_ml = None
            for side, p_s, dec_s, am_s, won in (
                ("HOME", p_h, dh, float(r.ml_home), hs > aws),
                ("AWAY", p_a, da, float(r.ml_away), aws > hs),
            ):
                if PROB_MIN <= p_s <= PROB_MAX:
                    ev = p_s * (dec_s - 1.0) - (1.0 - p_s)
                    if ev >= EV_THRESHOLD and (best_ml is None or ev > best_ml["ev"]):
                        if is_tie:
                            res, pnl = "PUSH", 0.0
                        elif won:
                            res, pnl = "WIN", dec_s - 1.0
                        else:
                            res, pnl = "LOSS", -1.0
                        best_ml = {
                            "market": "ML", "side": side, "line": 0.0,
                            "odds_american": am_s, "odds_decimal": round(dec_s, 5),
                            "p_model": round(p_s, 5), "p_push_est": 0.0,
                            "ev": round(ev, 5), "result": res, "pnl_units": round(pnl, 5),
                        }
            if best_ml:
                plays.append({
                    "agent": r.agent, "sport": r.sport, "model_version": r.model_version,
                    "model_family": r.model_family, "price_regime": r.price_regime,
                    "game_id": r.game_id, "game_date": r.game_date,
                    "calendar_month": r.calendar_month, "season_label": r.season_label,
                    "home_team": r.home_team, "away_team": r.away_team,
                    "stake_units": 1.0, **best_ml,
                })

        # ---- 2. SPREAD ----
        sp_h = r.spread_home
        d_sh = american_to_decimal(r.spread_home_odds)
        d_sa = american_to_decimal(r.spread_away_odds)
        if pd.notna(sp_h) and d_sh is not None and d_sa is not None and pd.notna(r.pred_margin) and pd.notna(r.pred_margin_sigma):
            ph_c, pa_c, pp_c = _spread_probs(float(r.pred_margin), float(r.pred_margin_sigma), float(sp_h))
            if np.isfinite(ph_c):
                best_sp = None
                diff_sp = am + float(sp_h)
                for side, p_s, p_l, dec_s, am_s, line_s, won, push in (
                    ("HOME", ph_c, pa_c, d_sh, float(r.spread_home_odds), float(sp_h), diff_sp > 0, abs(diff_sp) < 1e-9),
                    ("AWAY", pa_c, ph_c, d_sa, float(r.spread_away_odds), -float(sp_h), diff_sp < 0, abs(diff_sp) < 1e-9),
                ):
                    if PROB_MIN <= p_s <= PROB_MAX:
                        ev = p_s * (dec_s - 1.0) - p_l
                        if ev >= EV_THRESHOLD and (best_sp is None or ev > best_sp["ev"]):
                            res, pnl = ("PUSH", 0.0) if push else (("WIN", dec_s - 1.0) if won else ("LOSS", -1.0))
                            best_sp = {
                                "market": "SPREAD", "side": side, "line": line_s,
                                "odds_american": am_s, "odds_decimal": round(dec_s, 5),
                                "p_model": round(p_s, 5), "p_push_est": round(pp_c, 5),
                                "ev": round(ev, 5), "result": res, "pnl_units": round(pnl, 5),
                            }
                if best_sp:
                    plays.append({
                        "agent": r.agent, "sport": r.sport, "model_version": r.model_version,
                        "model_family": r.model_family, "price_regime": r.price_regime,
                        "game_id": r.game_id, "game_date": r.game_date,
                        "calendar_month": r.calendar_month, "season_label": r.season_label,
                        "home_team": r.home_team, "away_team": r.away_team,
                        "stake_units": 1.0, **best_sp,
                    })

        # ---- 3. TOTAL ----
        tl = r.total_line
        d_ov = american_to_decimal(r.over_odds)
        d_un = american_to_decimal(r.under_odds)
        if pd.notna(tl) and d_ov is not None and d_un is not None and pd.notna(r.pred_total) and pd.notna(r.pred_total_sigma):
            po, pu, pp_t = _total_probs(float(r.pred_total), float(r.pred_total_sigma), float(tl))
            if np.isfinite(po):
                best_tot = None
                diff_t = at - float(tl)
                for side, p_s, p_l, dec_s, am_s, won, push in (
                    ("OVER", po, pu, d_ov, float(r.over_odds), diff_t > 0, abs(diff_t) < 1e-9),
                    ("UNDER", pu, po, d_un, float(r.under_odds), diff_t < 0, abs(diff_t) < 1e-9),
                ):
                    if PROB_MIN <= p_s <= PROB_MAX:
                        ev = p_s * (dec_s - 1.0) - p_l
                        if ev >= EV_THRESHOLD and (best_tot is None or ev > best_tot["ev"]):
                            res, pnl = ("PUSH", 0.0) if push else (("WIN", dec_s - 1.0) if won else ("LOSS", -1.0))
                            best_tot = {
                                "market": "TOTAL", "side": side, "line": float(tl),
                                "odds_american": am_s, "odds_decimal": round(dec_s, 5),
                                "p_model": round(p_s, 5), "p_push_est": round(pp_t, 5),
                                "ev": round(ev, 5), "result": res, "pnl_units": round(pnl, 5),
                            }
                if best_tot:
                    plays.append({
                        "agent": r.agent, "sport": r.sport, "model_version": r.model_version,
                        "model_family": r.model_family, "price_regime": r.price_regime,
                        "game_id": r.game_id, "game_date": r.game_date,
                        "calendar_month": r.calendar_month, "season_label": r.season_label,
                        "home_team": r.home_team, "away_team": r.away_team,
                        "stake_units": 1.0, **best_tot,
                    })

    return pd.DataFrame(plays), pd.DataFrame(excl_rows)


def _max_drawdown(pnls_chron: np.ndarray) -> float:
    if len(pnls_chron) == 0:
        return 0.0
    eq = np.cumsum(pnls_chron)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    dd = peak - eq
    return float(max(0.0, dd.max()))


def _summarize_play_slice(sub: pd.DataFrame) -> Dict[str, Any]:
    if len(sub) == 0:
        return {
            "n_plays": 0, "unique_game_markets": 0, "wins": 0, "losses": 0, "pushes": 0,
            "units_risked": 0.0, "net_pnl": 0.0, "roi": None, "roi_ci95": [None, None], "max_drawdown": 0.0,
        }
    sub_s = sub.sort_values(["game_date", "game_id", "market"])
    w = int((sub_s["result"] == "WIN").sum())
    l = int((sub_s["result"] == "LOSS").sum())
    p = int((sub_s["result"] == "PUSH").sum())
    risk = float(sub_s["stake_units"].sum())
    pnl = float(sub_s["pnl_units"].sum())
    roi = pnl / risk if risk > 0 else 0.0
    ci_lo, ci_hi = _game_clustered_roi_ci(sub_s["game_id"].values, sub_s["pnl_units"].values, sub_s["stake_units"].values)
    mdd = _max_drawdown(sub_s["pnl_units"].values)
    uniq_gm = int(sub_s[["game_id", "market"]].drop_duplicates().shape[0])
    return {
        "n_plays": int(len(sub_s)),
        "unique_game_markets": uniq_gm,
        "wins": w, "losses": l, "pushes": p, "voids": 0, "unresolved": 0,
        "units_risked": round(risk, 2),
        "net_pnl": round(pnl, 2),
        "roi": round(roi, 4),
        "roi_ci95": [round(ci_lo, 4) if np.isfinite(ci_lo) else None, round(ci_hi, 4) if np.isfinite(ci_hi) else None],
        "max_drawdown": round(mdd, 2),
    }


def main() -> int:
    univ = pd.read_parquet(EVAL_DIR / "universe_2025.parquet")
    prices = pd.read_parquet(EVAL_DIR / "prices_2025.parquet")
    ag_fc = _load_antigravity_2025_forecasts(univ)
    peer_fc = _load_peer_2025_forecasts(univ)
    all_fc = pd.concat([ag_fc, peer_fc], ignore_index=True)

    # Save complete private standardized forecast ledger
    fc_merged = all_fc.merge(univ, on=["sport", "game_id"], how="inner")
    fc_merged.to_parquet(EVAL_DIR / "forecasts_2025_all.parquet", index=False)

    plays_df, excl_df = _grade_and_simulate(all_fc, univ, prices)
    plays_df.to_parquet(EVAL_DIR / "plays_2025_all.parquet", index=False)
    excl_df.to_parquet(EVAL_DIR / "exclusions_2025_all.parquet", index=False)

    # ---- 1. Forecast Accuracy Metrics (CY 2025 + Season Splits + Matched Market Comparison) ----
    elig_counts = univ.groupby("sport")["game_id"].nunique().to_dict()
    open_p = prices[prices["price_regime"] == "SPORTSBOOK_OPEN_SIM"][["sport", "game_id", "p_home_novig"]].rename(columns={"p_home_novig": "open_p"})
    close_p = prices[prices["price_regime"] == "SPORTSBOOK_CLOSE_SIM"][["sport", "game_id", "p_home_novig"]].rename(columns={"p_home_novig": "close_p"})
    t24_p = prices[prices["price_regime"] == "CONSENSUS_DLAB_T24H"][["sport", "game_id", "p_home_novig"]].rename(columns={"p_home_novig": "t24_p"})

    fc_eval = fc_merged.merge(open_p, on=["sport", "game_id"], how="left").merge(close_p, on=["sport", "game_id"], how="left").merge(t24_p, on=["sport", "game_id"], how="left")

    accuracy_rows: List[Dict[str, Any]] = []
    season_accuracy_rows: List[Dict[str, Any]] = []
    for (ag, sp, mv, fam), grp in fc_eval.groupby(["agent", "sport", "model_version", "model_family"]):
        # Exclude ties from binary ML log-loss
        g_nt = grp[~grp["is_tie"]].copy()
        y = g_nt["home_win"].values.astype(float)
        p = g_nt["p_home"].values.astype(float)
        ll_v = _log_loss_vec(y, p)
        br = float(np.mean((p - y) ** 2)) if len(y) else float("nan")
        ece = _ece_10(y, p)
        icpt, slp = _cal_slope_intercept(y, p)
        m_ok = grp["pred_margin"].notna()
        t_ok = grp["pred_total"].notna()
        m_mae = float(np.mean(np.abs(grp.loc[m_ok, "pred_margin"] - grp.loc[m_ok, "actual_margin"]))) if m_ok.any() else float("nan")
        t_mae = float(np.mean(np.abs(grp.loc[t_ok, "pred_total"] - grp.loc[t_ok, "actual_total"]))) if t_ok.any() else float("nan")

        row_acc: Dict[str, Any] = {
            "agent": ag, "sport": sp, "model_version": mv, "model_family": fam,
            "eligible_games_cy25": int(elig_counts[sp]),
            "forecast_games_cy25": int(len(grp)),
            "log_loss": round(float(ll_v.mean()), 5),
            "brier": round(br, 5),
            "ece": round(ece, 4) if np.isfinite(ece) else None,
            "cal_intercept": round(icpt, 4) if np.isfinite(icpt) else None,
            "cal_slope": round(slp, 4) if np.isfinite(slp) else None,
            "margin_mae": round(m_mae, 4) if np.isfinite(m_mae) else None,
            "total_mae": round(t_mae, 4) if np.isfinite(t_mae) else None,
        }
        for col, lbl in (("open_p", "vs_open"), ("close_p", "vs_close"), ("t24_p", "vs_t24h")):
            mm = g_nt[col].notna().values
            if mm.sum() >= 30:
                ll_m = _log_loss_vec(y[mm], p[mm])
                ll_bk = _log_loss_vec(y[mm], g_nt.loc[mm, col].values.astype(float))
                lo, hi, pv = _game_clustered_ll_diff_ci(g_nt.loc[mm, "game_id"].values, ll_m, ll_bk)
                row_acc[lbl] = {
                    "n": int(mm.sum()),
                    "model_ll": round(float(ll_m.mean()), 5),
                    "mkt_ll": round(float(ll_bk.mean()), 5),
                    "delta_ll": round(float((ll_m - ll_bk).mean()), 5),
                    "ci95": [round(lo, 5), round(hi, 5)],
                    "p_value": round(pv, 4),
                }
        accuracy_rows.append(row_acc)

        # Season-specific split!
        for slbl, sgrp in g_nt.groupby("season_label"):
            ys = sgrp["home_win"].values.astype(float)
            ps = sgrp["p_home"].values.astype(float)
            season_accuracy_rows.append({
                "agent": ag, "sport": sp, "model_version": mv, "model_family": fam,
                "season_label": slbl, "n_games": int(len(sgrp)),
                "log_loss": round(float(_log_loss_vec(ys, ps).mean()), 5),
                "brier": round(float(np.mean((ps - ys) ** 2)), 5),
            })

    # ---- 2. Betting Replay Summary by Agent x Sport x Model x PriceRegime x Market (+ ALL markets) ----
    bet_rows: List[Dict[str, Any]] = []
    monthly_rows: List[Dict[str, Any]] = []
    season_bet_rows: List[Dict[str, Any]] = []
    unique_exposure_summary: List[Dict[str, Any]] = []

    if len(plays_df):
        priced_counts = prices.groupby(["sport", "price_regime"])["game_id"].nunique().to_dict()
        fc_counts = fc_merged.groupby(["agent", "sport", "model_version"])["game_id"].nunique().to_dict()

        for (ag, sp, mv, fam, reg), grp in plays_df.groupby(["agent", "sport", "model_version", "model_family", "price_regime"]):
            for mkt in ("ALL", "ML", "SPREAD", "TOTAL"):
                sub = grp if mkt == "ALL" else grp[grp["market"] == mkt]
                if mkt != "ALL" and len(sub) == 0:
                    continue
                s = _summarize_play_slice(sub)
                bet_rows.append({
                    "agent": ag, "sport": sp, "model_version": mv, "model_family": fam,
                    "price_regime": reg, "market": mkt,
                    "eligible_games": int(elig_counts[sp]),
                    "forecast_games": int(fc_counts.get((ag, sp, mv), 0)),
                    "priced_games": int(priced_counts.get((sp, reg), 0)),
                    **s,
                })
            # Monthly breakdown (ALL markets)
            for mo, mgrp in grp.groupby("calendar_month"):
                monthly_rows.append({
                    "agent": ag, "sport": sp, "model_version": mv, "price_regime": reg,
                    "calendar_month": mo, **_summarize_play_slice(mgrp),
                })
            # Season breakdown (ALL markets)
            for slbl, sgrp in grp.groupby("season_label"):
                season_bet_rows.append({
                    "agent": ag, "sport": sp, "model_version": mv, "price_regime": reg,
                    "season_label": slbl, **_summarize_play_slice(sgrp),
                })

        # Unique (game_id, market) exposure summary per (agent, sport, price_regime)
        for (ag, sp, reg), grp in plays_df.groupby(["agent", "sport", "price_regime"]):
            unique_exposure_summary.append({
                "agent": ag, "sport": sp, "price_regime": reg,
                "total_model_plays_across_variants": int(len(grp)),
                "unique_game_market_exposures": int(grp[["game_id", "market"]].drop_duplicates().shape[0]),
                "unique_game_market_side_exposures": int(grp[["game_id", "market", "side"]].drop_duplicates().shape[0]),
                "distinct_models_issuing": int(grp["model_version"].nunique()),
            })

    # ---- 3. Controlled Ablation Delta Table (Antigravity V4.0 vs V4.1 vs -causal_ridge vs -player_box vs -kp vs -inj) ----
    ablation_deltas: List[Dict[str, Any]] = []
    ag_fc_nt = fc_eval[(fc_eval["agent"] == "antigravity") & (~fc_eval["is_tie"])].copy()
    for sp in ("NFL", "NBA", "NHL", "NCAAB", "NCAAF"):
        sp_df = ag_fc_nt[ag_fc_nt["sport"] == sp]
        base_m = sp_df[sp_df["model_version"] == "ag_v4_1_fundamental_v4.1"].set_index("game_id")
        if len(base_m) == 0:
            continue
        compare_list = [
            "ag_v4_baseline_glm",
            "ag_v4_fundamental_v4.0",
            "ag_v4_1_no_causal_ridge",
            "ag_v4_1_no_player_box",
            "ag_v4_1_enhanced_v4.1",
        ]
        for cmp_mv in compare_list:
            oth = sp_df[sp_df["model_version"] == cmp_mv].set_index("game_id")
            common = sorted(set(base_m.index) & set(oth.index))
            if len(common) < 30:
                continue
            b = base_m.loc[common]
            o = oth.loc[common]
            y = b["home_win"].values.astype(float)
            ll_b = _log_loss_vec(y, b["p_home"].values)
            ll_o = _log_loss_vec(y, o["p_home"].values)
            lo, hi, pv = _game_clustered_ll_diff_ci(np.array(common), ll_b, ll_o)
            mm_b = float(np.mean(np.abs(b["pred_margin"] - b["actual_margin"])))
            mm_o = float(np.mean(np.abs(o["pred_margin"] - o["actual_margin"])))
            tm_b = float(np.mean(np.abs(b["pred_total"] - b["actual_total"])))
            tm_o = float(np.mean(np.abs(o["pred_total"] - o["actual_total"])))
            ablation_deltas.append({
                "sport": sp,
                "reference_model": "ag_v4_1_fundamental_v4.1",
                "compared_model": cmp_mv,
                "n_matched_cy25": int(len(common)),
                "ref_ll": round(float(ll_b.mean()), 5),
                "cmp_ll": round(float(ll_o.mean()), 5),
                "delta_ll_ref_minus_cmp": round(float((ll_b - ll_o).mean()), 5),
                "ci95": [round(lo, 5), round(hi, 5)],
                "p_value": round(pv, 4),
                "delta_margin_mae": round(mm_b - mm_o, 4),
                "delta_total_mae": round(tm_b - tm_o, 4),
            })

    summary = {
        "generated_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evidence_classification": "HISTORICAL_DEVELOPMENT_EVIDENCE (parts of 2025 informed prior model research; NOT an untouched blind holdout)",
        "selection_rule_frozen": {
            "ev_threshold_at_vig_included_quote": EV_THRESHOLD,
            "prob_bounds": [PROB_MIN, PROB_MAX],
            "fixed_stake_units": 1.0,
            "max_sides_per_game_market": 1,
            "double_vig_subtraction": False,
            "close_substituted_for_open": False,
        },
        "polymarket_us_2025_status": "UNAVAILABLE (zero historical 2025 Polymarket US CLOB order-book snapshots exist)",
        "universe_counts": {k: int(v) for k, v in elig_counts.items()},
        "total_forecast_rows": int(len(fc_merged)),
        "total_play_rows": int(len(plays_df)),
        "total_exclusion_rows": int(len(excl_df)),
        "accuracy_cy25": accuracy_rows,
        "accuracy_by_season": season_accuracy_rows,
        "betting_cy25": bet_rows,
        "betting_by_season": season_bet_rows,
        "betting_monthly": monthly_rows,
        "unique_exposures": unique_exposure_summary,
        "ablation_deltas_cy25": ablation_deltas,
    }
    (EVAL_DIR / "replay_2025_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    pd.DataFrame(bet_rows).to_csv(EVAL_DIR / "replay_2025_betting_summary.csv", index=False)
    pd.DataFrame(accuracy_rows).to_csv(EVAL_DIR / "replay_2025_accuracy_summary.csv", index=False)
    pd.DataFrame(ablation_deltas).to_csv(EVAL_DIR / "replay_2025_ablation_deltas.csv", index=False)

    print(f"EVAL_DONE | forecasts={len(fc_merged)} | plays={len(plays_df)} | exclusions={len(excl_df)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
