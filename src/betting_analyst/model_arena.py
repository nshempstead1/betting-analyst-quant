"""Read-Only 4-Way Live Model Arena (Claude vs OpenAI vs Gemini vs 3-LLM Ensemble vs Incumbent).

Strictly read-only (ZERO order creation, cancellation, or Polymarket trading credentials).
Evaluates every provider's champion config side-by-side on the exact same upcoming Polymarket US
markets & timestamps, synthesizes a log-odds 3-LLM Meta-Ensemble, captures closing lines (CLV)
via WebSocket L2, grades completed outcomes nightly, and builds the unified OOS + Live Forward
comparison leaderboard for `edge.corpushq.co`.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from betting_analyst.best_value import compute_projection_vs_line, is_upcoming_play
from betting_analyst.model_lab import ConfigurableEnsemble, load_model_config
from betting_analyst.pm_us_paper import (
    DEFAULT_LEDGER_DIR,
    DEFAULT_SPORT_CONFIGS,
    DEFAULT_TAKER_FEE_THETA,
    SPORT_CACHE_FILES,
    _build_latest_sport_state,
    _compute_schedule_fatigue,
    _extract_event_teams,
    _load_ledger,
    _load_score_lookup,
    _lookup_game_result,
    _project_sport_matchup,
    _save_ledger,
    fetch_live_pm_us_events,
    load_live_sharp_consensus,
    parse_pm_us_event_markets,
    polymarket_us_fee_adj_ev_pct,
    resolve_pm_us_team,
)
from betting_analyst.pregame_intel import (
    build_auto_game_override,
    fetch_espn_neutral_site_pairs,
    is_neutral_site_game,
    load_pregame_intel,
)
from betting_analyst.sharp_consensus import lookup_sharp_market_prob
from betting_analyst.ncaab_data import build_team_matcher, fetch_and_cache_ncaab
from betting_analyst.stage3_ingest import (
    DEFAULT_CACHE_DIR,
    fetch_and_cache_nba,
    fetch_and_cache_nfl,
    fetch_and_cache_nhl,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARENA_LEDGER = DEFAULT_LEDGER_DIR / "model_arena_ledger.jsonl"
DEFAULT_ARENA_REPORT = PROJECT_ROOT / "data" / "reports" / "model_arena_latest.json"
DEFAULT_QUANT_LAB_ROOT = Path("/opt/quant-lab-v2")
DEFAULT_QUANT_LAB_EXPERIMENTS = DEFAULT_QUANT_LAB_ROOT / "state" / "shared" / "experiments.jsonl"

ARENA_PROVIDERS: tuple[str, ...] = ("claude", "openai", "gemini", "incumbent")
LLM_PROVIDERS: tuple[str, ...] = ("claude", "openai", "gemini")
ALL_ARENA_BUCKETS: tuple[str, ...] = ("ensemble_3llm", "claude", "openai", "gemini", "incumbent")
ARENA_SPORTS: tuple[str, ...] = ("NBA", "NHL", "NFL", "NCAAB", "NCAAF")
PROVIDER_LABELS: dict[str, str] = {
    "ensemble_3llm": "3-LLM Ensemble",
    "claude": "Claude Quant",
    "openai": "OpenAI Quant",
    "gemini": "Gemini Quant",
    "incumbent": "Incumbent (Arena baseline)",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clip_prob(p: float) -> float:
    return float(min(0.995, max(0.005, float(p))))


def _logit(p: float) -> float:
    pc = _clip_prob(p)
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _parse_utc_dt(ts: Any) -> datetime | None:
    if not ts:
        return None
    try:
        s = str(ts).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _is_record_pregame_valid(
    r: dict[str, Any],
    *,
    min_lead_seconds: float = 0.0,
    require_valid_timestamps: bool = True,
) -> bool:
    """Return False if prediction/start timestamps are missing/invalid or prediction is at/after start."""
    pred_ts = _parse_utc_dt(r.get("prediction_utc") or r.get("snapshot_utc"))
    start_ts = _parse_utc_dt(r.get("scheduled_start_utc") or r.get("start_time"))
    if pred_ts is None or start_ts is None:
        return not require_valid_timestamps
    avail_ts = _parse_utc_dt(r.get("feature_availability_utc") or r.get("data_cutoff_utc"))
    if avail_ts is not None and avail_ts > pred_ts:
        return False
    return (start_ts - pred_ts).total_seconds() > float(min_lead_seconds)


def compute_meta_ensemble_prob(
    provider_probs: dict[str, float],
    *,
    weights: dict[str, float] | None = None,
    ref_price: float = 0.5,
    min_edge_cents: float = 1.5,
    require_all_three: bool = True,
) -> dict[str, Any]:
    """Pool LLM provider probabilities in log-odds space and enforce 3-provider completeness.

    Never silently presents a 1- or 2-provider prediction as a complete 3-model consensus.
    """
    present_map = {k: _clip_prob(v) for k, v in provider_probs.items() if k in LLM_PROVIDERS and v is not None}
    missing = [p for p in LLM_PROVIDERS if p not in present_map]
    llm_items = list(present_map.items())
    total_n = len(llm_items)
    complete = len(missing) == 0

    if not llm_items:
        return {
            "ensemble_prob": None,
            "ensemble_complete": False,
            "missing_providers": list(LLM_PROVIDERS),
            "agree_count": 0,
            "total_llms": 0,
            "disagreement_pct": 0.0,
            "consensus_tag": "INCOMPLETE (0/3)",
            "agreeing_providers": [],
        }

    probs_only = [p for _, p in llm_items]
    disagreement_pct = round((max(probs_only) - min(probs_only)) * 100.0, 1) if len(probs_only) >= 2 else 0.0
    agreeing = [prov for prov, prob in llm_items if (prob - ref_price) * 100.0 >= min_edge_cents]
    agree_n = len(agreeing)

    if require_all_three and not complete:
        return {
            "ensemble_prob": None,
            "ensemble_complete": False,
            "missing_providers": missing,
            "agree_count": agree_n,
            "total_llms": total_n,
            "disagreement_pct": disagreement_pct,
            "consensus_tag": f"INCOMPLETE ({total_n}/3, missing {','.join(missing)})",
            "agreeing_providers": agreeing,
        }

    w_sum = 0.0
    l_sum = 0.0
    for prov, prob in llm_items:
        w = float((weights or {}).get(prov, 1.0))
        if w <= 0:
            w = 1.0
        w_sum += w
        l_sum += w * _logit(prob)
    ens_p = round(_sigmoid(l_sum / max(w_sum, 1e-9)), 5)

    if total_n >= 2 and agree_n == total_n:
        tag = f"{agree_n}/{total_n} CONSENSUS"
    elif agree_n >= 2:
        tag = f"{agree_n}/{total_n} MAJORITY"
    elif agree_n == 1:
        tag = f"1/{total_n} SINGLE"
    else:
        tag = f"0/{total_n} PASS"

    return {
        "ensemble_prob": ens_p,
        "ensemble_complete": complete,
        "missing_providers": missing,
        "agree_count": agree_n,
        "total_llms": total_n,
        "disagreement_pct": disagreement_pct,
        "consensus_tag": tag,
        "agreeing_providers": agreeing,
    }


def load_quant_lab_oos_leaderboard(
    experiments_path: Path = DEFAULT_QUANT_LAB_EXPERIMENTS,
) -> dict[str, Any]:
    """Load and rank historical walk-forward OOS experiments from Quant Lab V2 shared registry."""
    p = Path(experiments_path)
    if not p.exists():
        return {"available": False, "by_sport": {}, "provider_summary": {}, "total_experiments": 0}

    rows: list[dict[str, Any]] = []
    try:
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    except Exception:
        return {"available": False, "by_sport": {}, "provider_summary": {}, "total_experiments": 0}

    # Keep best (lowest log_loss) entry per (sport, provider)
    best_by_sp_prov: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        sp = str(r.get("sport") or "").upper()
        prov = str(r.get("provider") or "").lower()
        dm = r.get("dev_metrics") or {}
        ll = dm.get("log_loss")
        if not sp or not prov or ll is None:
            continue
        key = (sp, prov)
        prev = best_by_sp_prov.get(key)
        if prev is None or float(ll) < float((prev.get("dev_metrics") or {}).get("log_loss", 99.0)):
            best_by_sp_prov[key] = r

    by_sport: dict[str, list[dict[str, Any]]] = {}
    prov_agg: dict[str, dict[str, Any]] = {}
    for (sp, prov), r in best_by_sp_prov.items():
        dm = r.get("dev_metrics") or {}
        pv = r.get("paired_vs_incumbent") or {}
        pm = r.get("paired_vs_market") or {}
        entry = {
            "sport": sp,
            "provider": prov,
            "label": PROVIDER_LABELS.get(prov, prov.title()),
            "version": str(r.get("version") or r.get("experiment_id") or ""),
            "config_path": str(r.get("config_path") or ""),
            "status": str(r.get("status") or ""),
            "scored_count": int(dm.get("scored_count") or 0),
            "log_loss": round(float(dm["log_loss"]), 5),
            "brier": round(float(dm.get("brier") or 0.0), 5),
            "ece": round(float(dm.get("ece") or 0.0), 5),
            "margin_mae": dm.get("margin_mae"),
            "spread_ats_ll": dm.get("spread_ats_ll"),
            "total_ou_ll": dm.get("total_ou_ll"),
            "delta_log_loss": round(float(pv.get("delta_log_loss") or 0.0), 5),
            "delta_brier": round(float(pv.get("delta_brier") or 0.0), 5),
            "delta_ll_vs_market": pm.get("delta_log_loss"),
            "timestamp_utc": r.get("timestamp_utc"),
        }
        by_sport.setdefault(sp, []).append(entry)

        pa = prov_agg.setdefault(
            prov,
            {
                "provider": prov,
                "label": PROVIDER_LABELS.get(prov, prov.title()),
                "sports_covered": 0,
                "sports_beat_incumbent": 0,
                "first_place_sports": 0,
                "delta_lls": [],
                "delta_briers": [],
                "total_oos_games": 0,
            },
        )
        pa["sports_covered"] += 1
        pa["total_oos_games"] += entry["scored_count"]
        if prov != "incumbent":
            pa["delta_lls"].append(entry["delta_log_loss"])
            pa["delta_briers"].append(entry["delta_brier"])
            if entry["delta_log_loss"] < 0 and entry["delta_brier"] < 0:
                pa["sports_beat_incumbent"] += 1

    for sp, items in by_sport.items():
        items.sort(key=lambda x: float(x["log_loss"]))
        for idx, it in enumerate(items, start=1):
            it["rank"] = idx
        if items:
            leader_prov = items[0]["provider"]
            if leader_prov in prov_agg:
                prov_agg[leader_prov]["first_place_sports"] += 1

    provider_summary: dict[str, dict[str, Any]] = {}
    for prov, pa in prov_agg.items():
        dlls = pa.pop("delta_lls")
        dbrs = pa.pop("delta_briers")
        pa["avg_delta_log_loss"] = round(float(sum(dlls) / len(dlls)), 5) if dlls else 0.0
        pa["avg_delta_brier"] = round(float(sum(dbrs) / len(dbrs)), 5) if dbrs else 0.0
        provider_summary[prov] = pa

    return {
        "available": True,
        "experiments_path": str(p),
        "total_experiments": len(rows),
        "by_sport": dict(sorted(by_sport.items())),
        "provider_summary": provider_summary,
    }


def discover_provider_configs(
    *,
    quant_lab_root: Path = DEFAULT_QUANT_LAB_ROOT,
    sports: Sequence[str] = ARENA_SPORTS,
) -> dict[str, dict[str, Path]]:
    """Resolve the best available model config JSON path for each (sport, provider)."""
    ql_root = Path(quant_lab_root)
    exp_path = ql_root / "state" / "shared" / "experiments.jsonl"
    oos = load_quant_lab_oos_leaderboard(exp_path)

    out: dict[str, dict[str, Path]] = {}
    for sp_raw in sports:
        sp = sp_raw.strip().upper()
        sp_map: dict[str, Path] = {}

        # Incumbent production config
        inc_cfg = DEFAULT_SPORT_CONFIGS.get(sp)
        if inc_cfg and Path(inc_cfg).exists():
            sp_map["incumbent"] = Path(inc_cfg)

        # Best registered OOS config per LLM provider
        for entry in (oos.get("by_sport") or {}).get(sp, []):
            prov = str(entry.get("provider") or "").lower()
            if prov not in LLM_PROVIDERS:
                continue
            rel = str(entry.get("config_path") or "").strip()
            if not rel:
                continue
            cand = ql_root / "workspaces" / prov / rel
            if cand.exists() and prov not in sp_map:
                sp_map[prov] = cand

        # Fallback: direct challenger file scan in each provider workspace
        for prov in LLM_PROVIDERS:
            if prov in sp_map:
                continue
            prov_dir = ql_root / "workspaces" / prov / "research" / "providers" / prov / sp.lower()
            if prov_dir.exists():
                for name in ("challenger_v2.json", "challenger_v1.json", "challenger_config_only_v1.json"):
                    cand = prov_dir / name
                    if cand.exists():
                        sp_map[prov] = cand
                        break

        if sp_map:
            out[sp] = sp_map
    return out


def _is_provider_own_pick(r: dict[str, Any], min_own_ev_pct: float = 2.5) -> bool:
    """Return True iff THIS specific provider cleared the +EV threshold on this side."""
    if r.get("own_pick") is not None:
        return bool(r["own_pick"])
    if r.get("maker_ev_pct") is not None:
        try:
            return float(r["maker_ev_pct"]) >= float(min_own_ev_pct)
        except (TypeError, ValueError):
            pass
    # Fallback for legacy / unit-test rows without maker_ev_pct
    try:
        p_mod = float(r.get("model_prob") or 0.5)
        ref = float(r.get("maker_bid_price") or r.get("entry_market_mid") or 0.5)
        return p_mod > ref + 0.015
    except (TypeError, ValueError):
        return False


def _extract_maker_clv_cents(r: dict[str, Any]) -> float | None:
    """Extract settled Maker CLV in cents: (closing_market_prob - maker_bid_price) * 100."""
    # Exclude un-updated entry placeholders where closing_captured_utc == snapshot_utc and taker CLV is 0/None
    c_val = r.get("clv_cents")
    same_ts = bool(
        r.get("closing_captured_utc")
        and r.get("snapshot_utc")
        and str(r.get("closing_captured_utc")) == str(r.get("snapshot_utc"))
    )
    if r.get("maker_clv_cents") is not None:
        try:
            mv = float(r["maker_clv_cents"])
            if same_ts and (c_val is None or float(c_val) == 0.0) and mv == 0.0:
                return None
            return mv
        except (TypeError, ValueError):
            pass

    close_mid = r.get("closing_market_prob")
    mkr_bid = r.get("maker_bid_price")
    if close_mid is None or mkr_bid is None:
        return None
    try:
        cm = float(close_mid)
        mb = float(mkr_bid)
    except (TypeError, ValueError):
        return None
    if not (0.0 < cm < 1.0 and 0.0 < mb < 1.0):
        return None
    entry_mid = r.get("entry_market_mid")
    if same_ts and (c_val is None or float(c_val) == 0.0):
        if entry_mid is None or abs(cm - float(entry_mid)) < 1e-6:
            return None
    return round((cm - mb) * 100.0, 2)


def summarize_arena_bucket(records: Sequence[dict[str, Any]], *, min_own_ev_pct: float = 2.5) -> dict[str, Any]:
    """Compute strictly pregame per-provider W-L/ROI/CLV (own +EV picks) and paired Brier/Log-Loss.

    Quarantines post-start contaminated records without modifying or deleting historical data,
    and explicitly separates executable taker ROI (after fees), hypothetical 100%-fill maker ROI,
    conservative adverse-selection maker ROI, and verified fills (None unless receipt-backed).
    """
    raw_settled = [r for r in records if r.get("status") in {"WON", "LOST"}]
    settled_all = [r for r in raw_settled if _is_record_pregame_valid(r)]
    contaminated_post_start = len(raw_settled) - len(settled_all)
    pending_all = [r for r in records if r.get("status") == "PENDING" and _is_record_pregame_valid(r)]

    # Own-pick subset: ONLY pregame contracts where THIS provider actually saw >= min_own_ev_pct
    own_settled = [r for r in settled_all if _is_provider_own_pick(r, min_own_ev_pct=min_own_ev_pct)]
    own_pending = [r for r in pending_all if _is_provider_own_pick(r, min_own_ev_pct=min_own_ev_pct)]

    wins = sum(1 for r in own_settled if r.get("status") == "WON")
    losses = len(own_settled) - wins

    # Paired probabilistic metrics across ALL common valid pregame settled rows
    probs_paired = [_clip_prob(float(r.get("model_prob") or 0.5)) for r in settled_all]
    outcomes_paired = [1 if r.get("status") == "WON" else 0 for r in settled_all]
    briers = [(p - y) ** 2 for p, y in zip(probs_paired, outcomes_paired)]
    lls = [-(y * math.log(p) + (1 - y) * math.log(1.0 - p)) for p, y in zip(probs_paired, outcomes_paired)]

    # Brier Skill vs Closing/Entry Market (positive = beating the market!)
    mkt_briers: list[float] = []
    mod_briers_paired: list[float] = []
    for r, p, y in zip(settled_all, probs_paired, outcomes_paired):
        mp = r.get("closing_market_prob")
        if mp is None:
            mp = r.get("entry_market_mid")
        if mp is not None:
            mpc = _clip_prob(float(mp))
            mkt_briers.append((mpc - y) ** 2)
            mod_briers_paired.append((p - y) ** 2)
    brier_skill_vs_mkt = None
    if mkt_briers and sum(mkt_briers) > 1e-9:
        brier_skill_vs_mkt = round(1.0 - (sum(mod_briers_paired) / sum(mkt_briers)), 4)

    # Strictly pregame settled-only Taker CLV & Maker CLV (missing CLV stays unavailable, NEVER 0.0!)
    clvs: list[float] = []
    maker_clvs: list[float] = []
    for r in own_settled:
        c_val = r.get("clv_cents")
        if c_val is not None:
            if not (
                float(c_val) == 0.0
                and r.get("closing_captured_utc")
                and r.get("snapshot_utc")
                and str(r.get("closing_captured_utc")) == str(r.get("snapshot_utc"))
            ):
                clvs.append(float(c_val))
        mc_val = _extract_maker_clv_cents(r)
        if mc_val is not None:
            maker_clvs.append(mc_val)
    mean_clv = round(float(sum(clvs) / len(clvs)), 2) if clvs else None
    beat_close_pct = round(100.0 * sum(1 for c in clvs if c > 0.0) / len(clvs), 1) if clvs else None
    mean_maker_clv = round(float(sum(maker_clvs) / len(maker_clvs)), 2) if maker_clvs else None
    maker_beat_close_pct = (
        round(100.0 * sum(1 for c in maker_clvs if c > 0.0) / len(maker_clvs), 1) if maker_clvs else None
    )
    clv_coverage_pct = round(100.0 * len(clvs) / len(own_settled), 1) if own_settled else 0.0

    staked = sum(float(r.get("paper_stake_usd") or 0.0) for r in own_settled)
    taker_pnl = sum(float(r.get("paper_pnl_usd") or 0.0) for r in own_settled)
    maker_pnl = sum(float(r.get("maker_paper_pnl_usd") or 0.0) for r in own_settled)

    # Conservative simulated maker PnL: models adverse selection (only fills when closing price
    # moves against or <= bid + 1c, or assumes +2c adverse slippage when closing price is unavailable)
    cons_mkr_pnl = 0.0
    cons_mkr_staked = 0.0
    for r in own_settled:
        st_u = float(r.get("paper_stake_usd") or 0.0)
        mb = r.get("maker_bid_price")
        if st_u <= 0 or mb is None or not (0.01 <= float(mb) <= 0.98):
            continue
        mb_f = float(mb)
        close_p = r.get("closing_market_prob")
        won = r.get("status") == "WON"
        if close_p is not None and 0.01 <= float(close_p) <= 0.99:
            # Fill probability model: fills if close <= bid + 0.01 (price came back to our bid);
            # otherwise misses the winning runaway move (adverse selection!)
            if float(close_p) <= mb_f + 0.01:
                cons_mkr_staked += st_u
                cons_mkr_pnl += st_u * ((1.0 / mb_f) - 1.0) if won else -st_u
        else:
            # No closing quote: conservative +2c adverse execution penalty
            eff_m = min(0.99, mb_f + 0.02)
            cons_mkr_staked += st_u
            cons_mkr_pnl += st_u * ((1.0 / eff_m) - 1.0) if won else -st_u

    own_probs = [_clip_prob(float(r.get("model_prob") or 0.5)) for r in own_settled]
    win_rate = round(100.0 * wins / len(own_settled), 2) if own_settled else None
    exp_wr = round(100.0 * sum(own_probs) / len(own_probs), 2) if own_probs else None
    cal_gap = round(win_rate - exp_wr, 2) if (win_rate is not None and exp_wr is not None) else None
    hyp_maker_roi = round(100.0 * maker_pnl / staked, 2) if staked > 0 else None
    exec_taker_roi = round(100.0 * taker_pnl / staked, 2) if staked > 0 else None
    cons_maker_roi = round(100.0 * cons_mkr_pnl / cons_mkr_staked, 2) if cons_mkr_staked > 0 else None

    return {
        "total": len(own_settled) + len(own_pending),
        "pending": len(own_pending),
        "settled": len(own_settled),
        "contaminated_post_start_count": contaminated_post_start,
        "paired_settled": len(settled_all),
        "paired_pending": len(pending_all),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": win_rate,
        "exp_win_rate_pct": exp_wr,
        "calibration_gap_pct": cal_gap,
        "brier": round(float(sum(briers) / len(briers)), 5) if briers else None,
        "log_loss": round(float(sum(lls) / len(lls)), 5) if lls else None,
        "brier_skill_vs_market": brier_skill_vs_mkt,
        "clv_count": len(clvs),
        "clv_coverage_pct": clv_coverage_pct,
        "mean_clv_cents": mean_clv,
        "beat_close_pct": beat_close_pct,
        "maker_clv_count": len(maker_clvs),
        "mean_maker_clv_cents": mean_maker_clv,
        "maker_beat_close_pct": maker_beat_close_pct,
        "staked_usd": round(staked, 2),
        "taker_pnl_usd": round(taker_pnl, 2),
        "taker_roi_pct": exec_taker_roi,
        "modeled_taker_roi_pct": exec_taker_roi,
        "executable_taker_roi_pct": exec_taker_roi,
        "taker_roi_status": "PAPER_SIMULATED_QUOTED_ASK_PLUS_FEE_NOT_VERIFIED_FILL",
        "maker_pnl_usd": round(maker_pnl, 2),
        "maker_roi_pct": hyp_maker_roi,
        "hypothetical_maker_roi_pct": hyp_maker_roi,
        "maker_roi_status": "MODELED_SCENARIO_MAKER_100PCT_FILL",
        "conservative_maker_roi_pct": cons_maker_roi,
        "conservative_maker_roi_status": "MODELED_SCENARIO_MAKER_ADVERSE_SELECTION_100_35_0",
        "verified_live_fills_roi_pct": None,
        "verified_live_fills_status": "UNAVAILABLE",
        "conservative_maker_fill_rate_pct": round(100.0 * cons_mkr_staked / staked, 1) if staked > 0 else None,
        "verified_fills_roi_pct": None,
    }


def _summarize_matched_head_to_head(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Apples-to-apples comparison on the exact common valid pregame settled (market_slug, side) intersection."""
    core_order = ("openai", "ensemble_3llm", "claude", "gemini", "incumbent")
    raw_settled = [r for r in records if str(r.get("status") or "") in {"WON", "LOST"}]
    settled = [r for r in raw_settled if _is_record_pregame_valid(r)]
    contaminated_post_start = len(raw_settled) - len(settled)
    by_key: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    present_provs: set[str] = set()
    for r in settled:
        prov = str(r.get("provider") or "")
        if prov not in core_order:
            continue
        slug = str(r.get("market_slug") or "")
        side = str(r.get("side") or "")
        if not slug or not side:
            continue
        present_provs.add(prov)
        by_key.setdefault((slug, side), {})[prov] = r

    active_core = [p for p in core_order if p in present_provs]
    if len(active_core) < 2:
        return {
            "common_markets_count": 0,
            "contaminated_post_start_excluded": contaminated_post_start,
            "providers_matched": active_core,
            "market_brier": None,
            "market_log_loss": None,
            "by_provider": {},
            "by_provider_sport": {},
            "pairwise_mean_diff_pp": {},
        }

    common_keys = [k for k, m in by_key.items() if all(p in m for p in active_core)]
    if not common_keys:
        return {
            "common_markets_count": 0,
            "contaminated_post_start_excluded": contaminated_post_start,
            "providers_matched": active_core,
            "market_brier": None,
            "market_log_loss": None,
            "by_provider": {},
            "by_provider_sport": {},
            "pairwise_mean_diff_pp": {},
        }

    def _entry_mid(r: dict[str, Any]) -> float | None:
        mp = r.get("entry_market_mid")
        if mp is None:
            mp = r.get("market_mid_prob")
        if mp is None:
            ask = r.get("price_paid")
            bid = r.get("maker_bid_price")
            if ask is not None and bid is not None:
                mp = 0.5 * (float(ask) + float(bid))
            elif ask is not None:
                mp = float(ask)
        if mp is None:
            return None
        val = float(mp)
        return _clip_prob(val) if 0.0 < val < 1.0 else None

    def _eval_subset(rlist: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rlist)
        if not n:
            return {"settled": 0}
        wins = sum(1 for r in rlist if str(r.get("status")) == "WON")
        b_mod, b_mkt, ll_mod, ll_mkt, preds, clvs, maker_clvs = [], [], [], [], [], [], []
        t_pnl, m_pnl, tn, mn = 0.0, 0.0, 0, 0
        e5_rows: list[dict[str, Any]] = []
        for r in rlist:
            y = 1.0 if str(r.get("status")) == "WON" else 0.0
            p = _clip_prob(float(r.get("model_prob") or 0.5))
            preds.append(p)
            b_mod.append((p - y) ** 2)
            ll_mod.append(-(y * math.log(p) + (1.0 - y) * math.log(1.0 - p)))
            mid = _entry_mid(r)
            if mid is not None:
                b_mkt.append((mid - y) ** 2)
                ll_mkt.append(-(y * math.log(mid) + (1.0 - y) * math.log(1.0 - mid)))
            c_val = r.get("clv_cents")
            if c_val is not None:
                if not (
                    float(c_val) == 0.0
                    and r.get("closing_captured_utc")
                    and r.get("snapshot_utc")
                    and str(r.get("closing_captured_utc")) == str(r.get("snapshot_utc"))
                ):
                    clvs.append(float(c_val))
            mc_val = _extract_maker_clv_cents(r)
            if mc_val is not None:
                maker_clvs.append(mc_val)
            ask = r.get("price_paid")
            eff_c = r.get("effective_cost")
            bid = r.get("maker_bid_price")
            if ask is not None and 0.01 <= float(ask) <= 0.99:
                a_f = float(ask)
                if eff_c is not None and 0.01 <= float(eff_c) <= 0.999:
                    cost_f = float(eff_c)
                else:
                    _, fee_c = polymarket_us_fee_adj_ev_pct(p, a_f, theta=DEFAULT_TAKER_FEE_THETA)
                    cost_f = min(0.999, a_f + fee_c)
                t_pnl += ((1.0 / cost_f) - 1.0) if y == 1.0 else -1.0
                tn += 1
                if (p - cost_f) >= 0.05:
                    e5_rows.append(r)
            if bid is not None and 0.01 <= float(bid) <= 0.99:
                b_f = float(bid)
                m_pnl += ((1.0 / b_f) - 1.0) if y == 1.0 else -1.0
                mn += 1

        bm_avg = sum(b_mod) / len(b_mod) if b_mod else None
        bmk_avg = sum(b_mkt) / len(b_mkt) if b_mkt else None
        llm_avg = sum(ll_mod) / len(ll_mod) if ll_mod else None
        llmk_avg = sum(ll_mkt) / len(ll_mkt) if ll_mkt else None
        skill = (
            round(1.0 - (bm_avg / bmk_avg), 4)
            if (bm_avg is not None and bmk_avg is not None and bmk_avg > 1e-9)
            else None
        )
        e5_w = sum(1 for r in e5_rows if str(r.get("status")) == "WON")
        e5_b = [(_clip_prob(float(r.get("model_prob") or 0.5)) - (1.0 if str(r.get("status")) == "WON" else 0.0)) ** 2 for r in e5_rows]
        e5_t, e5_m = 0.0, 0.0
        e5_mclvs: list[float] = []
        for r in e5_rows:
            y = 1.0 if str(r.get("status")) == "WON" else 0.0
            a_f = float(r.get("price_paid") or 0.5)
            eff_c = r.get("effective_cost")
            if eff_c is not None and 0.01 <= float(eff_c) <= 0.999:
                cost_f = float(eff_c)
            else:
                _, fee_c = polymarket_us_fee_adj_ev_pct(0.5, a_f, theta=DEFAULT_TAKER_FEE_THETA)
                cost_f = min(0.999, a_f + fee_c)
            b_f = float(r.get("maker_bid_price") or a_f)
            e5_t += ((1.0 / cost_f) - 1.0) if y == 1.0 else -1.0
            e5_m += ((1.0 / b_f) - 1.0) if y == 1.0 else -1.0
            mc_e5 = _extract_maker_clv_cents(r)
            if mc_e5 is not None:
                e5_mclvs.append(mc_e5)

        win_pct = round(100.0 * wins / n, 2)
        exp_pct = round(100.0 * sum(preds) / len(preds), 2)
        return {
            "settled": n,
            "wins": wins,
            "losses": n - wins,
            "win_rate_pct": win_pct,
            "exp_win_rate_pct": exp_pct,
            "calibration_gap_pct": round(win_pct - exp_pct, 2),
            "brier": round(bm_avg, 5) if bm_avg is not None else None,
            "market_brier": round(bmk_avg, 5) if bmk_avg is not None else None,
            "brier_vs_market": round(bm_avg - bmk_avg, 5) if (bm_avg is not None and bmk_avg is not None) else None,
            "brier_skill_vs_market": skill,
            "log_loss": round(llm_avg, 5) if llm_avg is not None else None,
            "market_log_loss": round(llmk_avg, 5) if llmk_avg is not None else None,
            "clv_count": len(clvs),
            "clv_coverage_pct": round(100.0 * len(clvs) / n, 1) if n else 0.0,
            "mean_clv_cents": round(sum(clvs) / len(clvs), 2) if clvs else None,
            "beat_close_pct": round(100.0 * sum(1 for c in clvs if c > 0.0) / len(clvs), 1) if clvs else None,
            "maker_clv_count": len(maker_clvs),
            "mean_maker_clv_cents": round(sum(maker_clvs) / len(maker_clvs), 2) if maker_clvs else None,
            "maker_beat_close_pct": (
                round(100.0 * sum(1 for c in maker_clvs if c > 0.0) / len(maker_clvs), 1) if maker_clvs else None
            ),
            "taker_roi_pct": round(100.0 * t_pnl / tn, 2) if tn else None,
            "maker_roi_pct": round(100.0 * m_pnl / mn, 2) if mn else None,
            "maker_roi_status": "HYPOTHETICAL_100PCT_FILL",
            "edge5c_n": len(e5_rows),
            "edge5c_wins": e5_w,
            "edge5c_losses": len(e5_rows) - e5_w,
            "edge5c_win_rate_pct": round(100.0 * e5_w / len(e5_rows), 1) if e5_rows else None,
            "edge5c_brier": round(sum(e5_b) / len(e5_b), 4) if e5_b else None,
            "edge5c_taker_roi_pct": round(100.0 * e5_t / len(e5_rows), 1) if e5_rows else None,
            "edge5c_maker_roi_pct": round(100.0 * e5_m / len(e5_rows), 1) if e5_rows else None,
            "edge5c_maker_clv_cents": round(sum(e5_mclvs) / len(e5_mclvs), 2) if e5_mclvs else None,
        }

    m_by_prov: dict[str, dict[str, Any]] = {}
    m_by_ps: dict[str, dict[str, dict[str, Any]]] = {}
    mkt_brier_ref: float | None = None
    mkt_ll_ref: float | None = None
    for prov in active_core:
        p_rows = [by_key[k][prov] for k in common_keys]
        st = _eval_subset(p_rows)
        st["provider"] = prov
        st["label"] = PROVIDER_LABELS.get(prov, prov)
        m_by_prov[prov] = st
        if mkt_brier_ref is None and st.get("market_brier") is not None:
            mkt_brier_ref = st["market_brier"]
            mkt_ll_ref = st["market_log_loss"]
        sports_here = sorted({str(r.get("sport") or "").upper() for r in p_rows if r.get("sport")})
        m_by_ps[prov] = {
            sp: _eval_subset([r for r in p_rows if str(r.get("sport") or "").upper() == sp])
            for sp in sports_here
        }

    pairwise: dict[str, float] = {}
    for a, b in (("gemini", "claude"), ("gemini", "openai"), ("claude", "openai")):
        if a in active_core and b in active_core:
            diffs = [
                abs(float(by_key[k][a].get("model_prob") or 0.5) - float(by_key[k][b].get("model_prob") or 0.5)) * 100.0
                for k in common_keys
            ]
            if diffs:
                pairwise[f"{a}_vs_{b}"] = round(sum(diffs) / len(diffs), 2)

    return {
        "common_markets_count": len(common_keys),
        "providers_matched": active_core,
        "market_brier": mkt_brier_ref,
        "market_log_loss": mkt_ll_ref,
        "by_provider": m_by_prov,
        "by_provider_sport": m_by_ps,
        "pairwise_mean_diff_pp": pairwise,
    }


def build_live_arena_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Build per-provider, per-sport, per-market-type, and matched head-to-head live Arena leaderboard."""
    by_provider: dict[str, dict[str, Any]] = {}
    by_provider_sport: dict[str, dict[str, dict[str, Any]]] = {}
    by_provider_market: dict[str, dict[str, dict[str, Any]]] = {}

    for prov in ALL_ARENA_BUCKETS:
        p_recs = [r for r in records if str(r.get("provider") or "") == prov]
        if not p_recs and prov not in {"ensemble_3llm", "claude", "openai", "gemini", "incumbent"}:
            continue
        s = summarize_arena_bucket(p_recs)
        s["provider"] = prov
        s["label"] = PROVIDER_LABELS.get(prov, prov)
        by_provider[prov] = s

        sports_here = sorted({str(r.get("sport") or "").upper() for r in p_recs if r.get("sport")})
        by_provider_sport[prov] = {
            sp: summarize_arena_bucket([r for r in p_recs if str(r.get("sport") or "").upper() == sp])
            for sp in sports_here
        }
        mkts_here = sorted({str(r.get("market_type") or "").upper() for r in p_recs if r.get("market_type")})
        by_provider_market[prov] = {
            mt: summarize_arena_bucket([r for r in p_recs if str(r.get("market_type") or "").upper() == mt])
            for mt in mkts_here
        }

    return {
        "by_provider": by_provider,
        "by_provider_sport": by_provider_sport,
        "by_provider_market": by_provider_market,
        "matched_head_to_head": _summarize_matched_head_to_head(records),
        "total_records": len(records),
    }


def _arena_price(ref, records, side, ws):
    """Align maker and taker prices to one side and the timestamp of the same book."""
    def epoch(stamp):
        try:
            return datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
        except (ValueError, OverflowError, OSError):
            return 0

    ask = float(ref.get("price_paid") or 0)
    maker = float(ref.get("maker_bid_price") or 0)
    tick = float(ref.get("tick") or 0.01)
    stamp = str(ref.get("snapshot_utc") or "")
    source = "Entry"
    candidates = [(r.get("closing_captured_utc"), r.get("closing_yes_bid"),
                   r.get("closing_yes_ask"), "Scan") for r in records]
    if isinstance(ws, dict):
        candidates.append((ws.get("received_utc") or ws.get("ts_utc"),
                           ws.get("yes_bid"), ws.get("yes_ask"), "Live book"))
    for at, bid, offer, label in candidates:
        if not epoch(at) or epoch(at) < epoch(stamp):
            continue
        try:
            bid, offer = float(bid), float(offer)
        except (TypeError, ValueError):
            continue
        if not 0.01 <= bid < offer <= 0.99:
            continue
        if side == "NO":
            bid, offer = round(1 - offer, 4), round(1 - bid, 4)
        ask = offer
        maker = round(bid + tick, 4) if bid + tick < ask - 1e-6 else round(bid, 4)
        stamp, source = str(at), label
    return maker, ask, stamp, source


def build_consensus_board_from_records(
    records: Sequence[dict[str, Any]],
    *,
    ws_live_books: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Group upcoming PENDING Arena predictions into a side-by-side 4-way consensus board."""
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for r in records:
        if r.get("status") != "PENDING" or not is_upcoming_play(r):
            continue
        slug = str(r.get("market_slug") or "")
        side = str(r.get("side") or "YES").upper()
        prov = str(r.get("provider") or "")
        if not slug or not prov or side not in ("YES", "NO"):
            continue
        grouped.setdefault((slug, side), {})[prov] = r

    board: list[dict[str, Any]] = []
    by_slug: dict[str, dict[str, Any]] = {}

    for (slug, side), pmap in grouped.items():
        ref = pmap.get("ensemble_3llm") or pmap.get("claude") or pmap.get("openai") or pmap.get("gemini") or next(iter(pmap.values()))
        mkr, ask, q_ts, source = _arena_price(ref, pmap.values(), side, (ws_live_books or {}).get(slug))
        if not 0 < mkr < ask < 1:
            continue

        prov_probs: dict[str, float] = {}
        for p_key in ARENA_PROVIDERS:
            rec = pmap.get(p_key)
            if rec is not None and rec.get("model_prob") is not None:
                prob = float(rec["model_prob"])
                if 0 <= prob <= 1:
                    prov_probs[p_key] = round(prob, 4)
        if not prov_probs:
            continue

        meta = compute_meta_ensemble_prob(prov_probs, ref_price=mkr, min_edge_cents=1.5, require_all_three=True)
        ens_p = meta["ensemble_prob"]

        ens_maker_edge = round((float(ens_p) - mkr) * 100.0, 1) if ens_p is not None else None
        t_ev, fee_c = polymarket_us_fee_adj_ev_pct(float(ens_p if ens_p is not None else 0.5), ask, theta=DEFAULT_TAKER_FEE_THETA)
        ens_taker_edge = round((float(ens_p) - (ask + fee_c)) * 100.0, 1) if ens_p is not None else None

        item = {
            "sport": ref.get("sport"),
            "event_slug": ref.get("event_slug"),
            "event_date": ref.get("event_date"),
            "start_time": ref.get("start_time"),
            "market_slug": slug,
            "market_type": ref.get("market_type"),
            "line": ref.get("line"),
            "matchup": ref.get("matchup"),
            "side": side,
            "selection": ref.get("selection"),
            "price_paid": round(ask, 4),
            "maker_bid_price": round(mkr, 4),
            "live_quote_utc": q_ts,
            "quote_source": source,
            "models": {
                key: {
                    "prob": prob,
                    "maker_edge": round((prob - mkr) * 100, 2),
                    "taker_edge": round((prob - ask - fee_c) * 100, 2),
                    "projection": pmap[key].get("proj_vs_line"),
                    "forecast_utc": pmap[key].get("snapshot_utc"),
                    "version": pmap[key].get("model_version"),
                }
                for key, prob in prov_probs.items()
            },
            "pinnacle_prob": ref.get("sharp_prob"),
            "proj_vs_line": ref.get("proj_vs_line"),
            "proj_gap": ref.get("proj_gap"),
            "claude_prob": prov_probs.get("claude"),
            "openai_prob": prov_probs.get("openai"),
            "gemini_prob": prov_probs.get("gemini"),
            "incumbent_prob": prov_probs.get("incumbent"),
            "ensemble_prob": round(float(ens_p), 4) if ens_p is not None else None,
            "ensemble_complete": bool(meta.get("ensemble_complete", False)),
            "missing_providers": list(meta.get("missing_providers") or []),
            "ensemble_maker_edge_pct": ens_maker_edge,
            "ensemble_taker_edge_pct": ens_taker_edge,
            "ensemble_taker_ev_pct": round(float(t_ev), 2) if ens_p is not None else None,
            "agree_count": meta["agree_count"],
            "total_llms": meta["total_llms"],
            "consensus_tag": meta["consensus_tag"],
            "agreeing_providers": meta["agreeing_providers"],
            "disagreement_pct": meta["disagreement_pct"],
        }
        board.append(item)

        # Keep the higher-edge side per market_slug for fast Plays-tab consensus badges
        prev_s = by_slug.get(slug)
        if prev_s is None or float(item.get("ensemble_maker_edge_pct") or -999) > float(prev_s.get("ensemble_maker_edge_pct") or -999):
            by_slug[slug] = item

    board.sort(
        key=lambda x: (
            -int(bool(x.get("ensemble_complete"))),
            -int(x.get("agree_count") or 0),
            -float(x.get("ensemble_maker_edge_pct") if x.get("ensemble_maker_edge_pct") is not None else -999.0),
        )
    )
    return board, by_slug


def run_arena_snapshot(
    sports: Sequence[str] = ARENA_SPORTS,
    *,
    quant_lab_root: Path = DEFAULT_QUANT_LAB_ROOT,
    ledger_path: Path = DEFAULT_ARENA_LEDGER,
    report_path: Path = DEFAULT_ARENA_REPORT,
    max_events_per_sport: int = 40,
    min_ev_pct: float = 1.0,
    flat_stake_usd: float = 25.0,
    mc_sims: int = 2500,
) -> dict[str, Any]:
    """Run all available providers (Claude, OpenAI, Gemini, Incumbent) + strict 3-LLM Ensemble on live pregame markets."""
    cfg_map = discover_provider_configs(quant_lab_root=quant_lab_root, sports=sports)
    oos = load_quant_lab_oos_leaderboard(Path(quant_lab_root) / "state" / "shared" / "experiments.jsonl")
    now_utc = _utc_now()
    now_dt = _parse_utc_dt(now_utc) or datetime.now(timezone.utc)

    existing = _load_ledger(ledger_path)
    idx_by_id = {str(r.get("arena_id")): i for i, r in enumerate(existing) if r.get("arena_id")}
    added_by_provider: dict[str, int] = {p: 0 for p in ALL_ARENA_BUCKETS}
    providers_active_report: dict[str, dict[str, str]] = {
        sp: {p: str(cp) for p, cp in pm.items()} for sp, pm in cfg_map.items()
    }
    errors: list[str] = []
    rejected_post_start = 0

    for sp_raw in sports:
        sp = sp_raw.strip().upper()
        prov_cfgs = cfg_map.get(sp) or {}
        if not prov_cfgs and sp != "NCAAB":
            continue

        try:
            cache_file = DEFAULT_CACHE_DIR / SPORT_CACHE_FILES[sp]
            if not cache_file.exists():
                if sp == "NFL":
                    fetch_and_cache_nfl(force_refresh=False)
                elif sp == "NBA":
                    fetch_and_cache_nba(force_refresh=False)
                elif sp == "NHL":
                    fetch_and_cache_nhl(force_refresh=False)
                elif sp == "NCAAB":
                    fetch_and_cache_ncaab(force_refresh=False)
                elif sp == "NCAAF":
                    from betting_analyst.ncaaf_data import fetch_and_cache_ncaaf

                    fetch_and_cache_ncaaf(force_refresh=False)
            if not cache_file.exists():
                errors.append(f"{sp}: historical cache missing")
                continue

            df_hist = pd.read_csv(cache_file)
            events = fetch_live_pm_us_events(sp, max_events=max_events_per_sport)
            if not events:
                continue
            pregame_intel = load_pregame_intel(sp)

            # Live NCAAB Round-2 custom challenger architectures (Kalman filter for OpenAI,
            # 6-target Bayesian opponent-adjusted Ridge + heteroscedastic stack for Claude).
            # Only enabled when historical dataset has >=120 completed games so tiny fixtures fall back cleanly.
            custom_models: dict[str, Any] = {}
            known_teams: set[str] = set()
            if sp == "NCAAB" and len(df_hist) >= 120:
                from betting_analyst.ncaab_challengers import ClaudeBayesRidgeNCAAB, OpenAIKalmanNCAAB

                for prov_k, cls_k in (("openai", OpenAIKalmanNCAAB), ("claude", ClaudeBayesRidgeNCAAB)):
                    try:
                        c_mod = cls_k().fit(df_hist)
                        custom_models[prov_k] = c_mod
                        known_teams.update(c_mod.known_teams)
                        providers_active_report.setdefault(sp, {})[prov_k] = (
                            f"ncaab_challengers:{cls_k.__name__} ({c_mod.model_version})"
                        )
                    except Exception as exc:
                        errors.append(f"{sp}/{prov_k} challenger fit: {exc}")

            # Precompute SportKalman & 3-Signal Kalman features once per sport so all providers share one O(N) pass
            df_fit = df_hist
            shared_k_state: Any = None
            shared_k3_state: Any = None
            loaded_cfgs: dict[str, dict[str, Any]] = {}
            any_needs_kalman = False
            any_needs_k3 = False
            for prov, cpath in prov_cfgs.items():
                if prov in custom_models:
                    continue
                try:
                    cfg_i = json.loads(json.dumps(load_model_config(cpath)))
                    loaded_cfgs[prov] = cfg_i
                    req_cols = list(cfg_i.get("features") or []) + list(cfg_i.get("total_features") or [])
                    if not cfg_i.get("kalman") and any(str(c).startswith("kalman_") for c in req_cols):
                        any_needs_kalman = True
                    if not cfg_i.get("k3_kalman") and any(str(c).startswith("k3_") for c in req_cols):
                        any_needs_k3 = True
                except Exception as exc:
                    errors.append(f"{sp}/{prov} load: {exc}")

            if (
                any_needs_kalman
                and len(df_hist) >= 2
                and {"home_team", "away_team", "home_score", "away_score"}.issubset(df_hist.columns)
            ):
                try:
                    from betting_analyst.ncaab_challengers import compute_sport_kalman_features

                    df_fit, shared_k_state = compute_sport_kalman_features(df_fit, sp)
                except Exception as exc:
                    errors.append(f"{sp} shared kalman: {exc}")

            if (
                any_needs_k3
                and len(df_hist) >= 2
                and {"home_team", "away_team", "home_score", "away_score"}.issubset(df_hist.columns)
            ):
                try:
                    from betting_analyst.ncaab_challengers import compute_3sig_kalman_features

                    df_fit, shared_k3_state = compute_3sig_kalman_features(df_fit, sp)
                except Exception as exc:
                    errors.append(f"{sp} shared k3 kalman: {exc}")

            # Fit each provider's champion config once on the shared sport dataset
            fitted: dict[str, tuple[dict[str, Any], ConfigurableEnsemble, dict[str, Any]]] = {}
            for prov, cfg in loaded_cfgs.items():
                try:
                    target_sims = max(100, int(mc_sims))
                    cfg.setdefault("simulation", {})["n_sims"] = min(
                        int((cfg.get("simulation") or {}).get("n_sims", target_sims)), target_sims
                    )
                    cfg.setdefault("monte_carlo", {})["n_sims"] = min(
                        int((cfg.get("monte_carlo") or {}).get("n_sims", target_sims)), target_sims
                    )
                    use_shared_k = shared_k_state is not None and not cfg.get("kalman")
                    use_shared_k3 = shared_k3_state is not None and not cfg.get("k3_kalman")
                    fit_frame = df_fit if (use_shared_k or use_shared_k3) else df_hist
                    ens = ConfigurableEnsemble(cfg).fit(fit_frame)
                    state = _build_latest_sport_state(
                        fit_frame,
                        sp,
                        cfg,
                        precomputed_kalman_state=(shared_k_state if use_shared_k else None),
                        precomputed_k3_state=(shared_k3_state if use_shared_k3 else None),
                    )
                    known_teams.update(state["snaps"].keys())
                    fitted[prov] = (cfg, ens, state)
                except Exception as exc:
                    errors.append(f"{sp}/{prov} fit: {exc}")

            if not fitted and not custom_models:
                continue

            ncaab_matcher = build_team_matcher(sorted(known_teams)) if sp == "NCAAB" else None
            sharp_map, _ = load_live_sharp_consensus(
                sp, known_ncaab_teams=sorted(known_teams) if sp in {"NCAAB", "NCAAF"} else None
            )

            # Inverse OOS log-loss weights for 3-LLM ensemble (falls back to equal weights)
            llm_weights: dict[str, float] = {}
            for entry in (oos.get("by_sport") or {}).get(sp, []):
                pr = str(entry.get("provider") or "").lower()
                ll = entry.get("log_loss")
                if pr in LLM_PROVIDERS and ll and float(ll) > 0:
                    llm_weights[pr] = 1.0 / float(ll)

            ref_state = next(iter(fitted.values()))[2] if fitted else {"recent_dates": {}, "snaps": {}}
            espn_neutral_pairs = fetch_espn_neutral_site_pairs(
                sp,
                {str(ev.get("startTime") or "")[:10] for ev in events if ev.get("startTime")},
                known_teams=known_teams,
            )
            for ev_idx, ev in enumerate(events):
                teams = _extract_event_teams(ev)
                if not teams:
                    continue
                away_c = resolve_pm_us_team(sp, teams[0], known_teams, ncaab_matcher=ncaab_matcher)
                home_c = resolve_pm_us_team(sp, teams[1], known_teams, ncaab_matcher=ncaab_matcher)
                if not away_c or not home_c or away_c == home_c:
                    continue
                mkts = parse_pm_us_event_markets(ev, sp, away_c, home_c)
                if not mkts:
                    continue

                # Strict pregame prediction-time gate (Item 2): reject missing/invalid start_time OR already started
                sched_start_str = mkts[0].get("start_time") or ev.get("startTime")
                sched_start_dt = _parse_utc_dt(sched_start_str)
                if sched_start_dt is None or now_dt >= sched_start_dt:
                    rejected_post_start += 1
                    continue

                ev_txt = " ".join(
                    str(ev.get(k) or "") for k in ("title", "description", "slug", "subtitle")
                ).lower()
                is_neutral = bool(
                    ev.get("neutralSite")
                    or ev.get("isNeutralSite")
                    or is_neutral_site_game(sp, mkts[0].get("event_date"), away_c, home_c, espn_neutral_pairs)
                    or any(
                        kw in ev_txt
                        for kw in (
                            "neutral site", "neutral court", "invitational", "classic",
                            "tournament", "championship", "london", "munich", "madrid",
                            "mexico city", "super bowl",
                        )
                    )
                )
                sp_home_lines = sorted({-float(m["line"]) for m in mkts if m["market_type"] == "SPREAD" and m.get("line") is not None})
                tot_lines = sorted({float(m["line"]) for m in mkts if m["market_type"] == "TOTAL" and m.get("line") is not None})
                ev_dt_ts = pd.Timestamp(mkts[0]["event_date"])
                h_rest_est, _, _, _ = _compute_schedule_fatigue(ref_state["recent_dates"].get(home_c, []), ev_dt_ts)
                a_rest_est, _, _, _ = _compute_schedule_fatigue(ref_state["recent_dates"].get(away_c, []), ev_dt_ts)
                game_ov = build_auto_game_override(
                    sport=sp,
                    away_team=away_c,
                    home_team=home_c,
                    game_start_utc=mkts[0].get("start_time"),
                    home_rest=float(h_rest_est),
                    away_rest=float(a_rest_est),
                    intel=pregame_intel,
                    manual_override=None,
                ) or None

                # Project this game with every active provider (custom Round-2 challengers + JSON ensemble configs)
                projs: dict[str, dict[str, Any]] = {}
                all_active_provs = list(dict.fromkeys([*custom_models.keys(), *fitted.keys()]))
                for prov in all_active_provs:
                    c_mod = custom_models.get(prov)
                    if c_mod is not None and away_c in c_mod.known_teams and home_c in c_mod.known_teams:
                        try:
                            projs[prov] = c_mod.predict_game(
                                away=away_c,
                                home=home_c,
                                neutral_site=is_neutral,
                                spread_lines_home=sp_home_lines,
                                total_lines=tot_lines,
                                event_date=mkts[0]["event_date"],
                            )
                            continue
                        except Exception:
                            pass
                    if prov in fitted:
                        cfg, ens, state = fitted[prov]
                        if away_c not in state["snaps"] or home_c not in state["snaps"]:
                            continue
                        try:
                            projs[prov] = _project_sport_matchup(
                                sport=sp,
                                away=away_c,
                                home=home_c,
                                event_date=mkts[0]["event_date"],
                                neutral_site=is_neutral,
                                df_hist=df_hist,
                                ens=ens,
                                state=state,
                                config=cfg,
                                spread_lines_home=sp_home_lines,
                                total_lines=tot_lines,
                                seed=5000 + ev_idx,
                                game_override=game_ov,
                            )
                        except Exception:
                            continue

                if not projs:
                    continue

                # Score main-line ML, SPREAD, TOTAL markets across all providers identically
                best_main_by_mtype: dict[str, dict[str, Any]] = {}
                for m in mkts:
                    mt = str(m.get("market_type") or "").upper()
                    if mt not in {"ML", "SPREAD", "TOTAL"}:
                        continue
                    yb, ya = float(m.get("yes_bid") or 0.0), float(m.get("yes_ask") or 0.0)
                    if not (0.02 <= yb < ya <= 0.98) or (ya - yb) * 100.0 > 8.0:
                        continue
                    mid = 0.5 * (yb + ya)
                    prev_m = best_main_by_mtype.get(mt)
                    if prev_m is None or abs(mid - 0.5) < abs(0.5 * (float(prev_m["yes_bid"]) + float(prev_m["yes_ask"])) - 0.5):
                        best_main_by_mtype[mt] = m

                for mt, m in best_main_by_mtype.items():
                    yb, ya = float(m["yes_bid"]), float(m["yes_ask"])
                    tk = float(m.get("tick") or 0.01)
                    line = m.get("line")
                    mid_yes = 0.5 * (yb + ya)

                    # Extract raw YES prob per provider
                    prov_yes_probs: dict[str, float] = {}
                    prov_scores: dict[str, tuple[float, float]] = {}
                    for prov, proj in projs.items():
                        sim = proj["simulation"]
                        if mt == "ML":
                            p_yes = float(proj["hybrid_away_prob"])
                        elif mt == "SPREAD" and line is not None:
                            sp_info = sim["spreads"].get(f"{-float(line):+.1f}")
                            if not sp_info:
                                continue
                            p_yes = float(sp_info["away_cover_no_push"])
                        elif mt == "TOTAL" and line is not None:
                            t_info = sim["totals"].get(f"{float(line):.1f}")
                            if not t_info:
                                continue
                            p_yes = float(t_info["over_no_push"])
                        else:
                            continue
                        prov_yes_probs[prov] = round(_clip_prob(p_yes), 5)
                        prov_scores[prov] = (float(proj["exp_away"]), float(proj["exp_home"]))

                    if not prov_yes_probs:
                        continue

                    if mt == "ML":
                        yes_lbl, no_lbl = f"{away_c} ML (YES)", f"{home_c} ML (NO)"
                    elif mt == "SPREAD":
                        yes_lbl = f"{away_c} {float(line):+.1f} (YES)"
                        no_lbl = f"{home_c} {-float(line):+.1f} (NO)"
                    else:
                        yes_lbl = f"Over {float(line):.1f} (YES)"
                        no_lbl = f"Under {float(line):.1f} (NO)"

                    for side, sel_lbl, side_bid, ask_px, mid_side in (
                        ("YES", yes_lbl, yb, ya, mid_yes),
                        ("NO", no_lbl, round(1.0 - ya, 4), round(1.0 - yb, 4), round(1.0 - mid_yes, 4)),
                    ):
                        if not (0.12 <= ask_px <= 0.88):
                            continue
                        mkr_px = round(side_bid + tk, 4) if (side_bid + tk) < (ask_px - 1e-6) else round(side_bid, 4)
                        side_probs = {
                            prov: (py if side == "YES" else round(1.0 - py, 5))
                            for prov, py in prov_yes_probs.items()
                        }
                        # Strict 3-provider gate (Audit 2.7): only emit ensemble_3llm when all 3 LLMs succeeded
                        meta = compute_meta_ensemble_prob(
                            side_probs,
                            weights=llm_weights,
                            ref_price=mkr_px,
                            min_edge_cents=1.5,
                            require_all_three=True,
                        )
                        all_side_probs = dict(side_probs)
                        if meta["ensemble_complete"] and meta["ensemble_prob"] is not None:
                            all_side_probs["ensemble_3llm"] = float(meta["ensemble_prob"])

                        sharp_line = (-float(line) if (mt == "SPREAD" and line is not None) else line)
                        s_info = (
                            lookup_sharp_market_prob(
                                sharp_map, away_c, home_c, market_type=mt, side=side, line=sharp_line,
                                yes_is_home=False, event_date=mkts[0]["event_date"],
                            )
                            if sharp_map else None
                        )
                        sharp_p = round(float(s_info["pinnacle_prob"] or s_info["sharp_prob"]), 4) if s_info else None

                        # Log EVERY provider on any side where at least 1 provider sees +EV (keeps comparison 100% paired!)
                        best_mkr_ev = max(
                            polymarket_us_fee_adj_ev_pct(pp, mkr_px, theta=0.0)[0] for pp in all_side_probs.values()
                        )
                        if best_mkr_ev < min_ev_pct:
                            continue

                        for prov, p_mod in all_side_probs.items():
                            t_ev, fee_c = polymarket_us_fee_adj_ev_pct(p_mod, ask_px, theta=DEFAULT_TAKER_FEE_THETA)
                            m_ev, _ = polymarket_us_fee_adj_ev_pct(p_mod, mkr_px, theta=0.0)
                            eff_c = round(ask_px + fee_c, 4)
                            sa, sh = prov_scores.get(prov) or (
                                (
                                    round(sum(x[0] for x in prov_scores.values()) / len(prov_scores), 2),
                                    round(sum(x[1] for x in prov_scores.values()) / len(prov_scores), 2),
                                )
                                if prov_scores else (None, None)
                            )
                            proj_cmp = compute_projection_vs_line({
                                "market_type": mt,
                                "line": line,
                                "side": side,
                                "selection": sel_lbl,
                                "away_team": away_c,
                                "home_team": home_c,
                                "sim_away_score": sa,
                                "sim_home_score": sh,
                            })
                            arena_id = f"{prov}__{m['market_slug']}__{side}"
                            if arena_id in idx_by_id:
                                prev_r = existing[idx_by_id[arena_id]]
                                # Update closing quote ONLY if strictly pregame and strictly later than initial snapshot
                                prev_snap_dt = _parse_utc_dt(prev_r.get("snapshot_utc"))
                                prev_start_dt = _parse_utc_dt(prev_r.get("start_time")) or sched_start_dt
                                is_later_quote = (prev_snap_dt is None) or (now_dt > prev_snap_dt)
                                is_still_pregame = (prev_start_dt is None) or (now_dt < prev_start_dt)
                                if prev_r.get("status") == "PENDING" and is_later_quote and is_still_pregame:
                                    prev_r["closing_yes_bid"] = yb
                                    prev_r["closing_yes_ask"] = ya
                                    prev_r["closing_captured_utc"] = now_utc
                                    prev_r["closing_source"] = "arena_snapshot_poll"
                                    prev_r["closing_quote_age_s"] = 0.0
                                    if prev_start_dt is not None:
                                        prev_r["clv_seconds_before_start"] = round(
                                            (prev_start_dt - now_dt).total_seconds(), 1
                                        )
                                    c_side = ya if side == "YES" else round(1.0 - yb, 4)
                                    prev_r["clv_cents"] = round((c_side - float(prev_r.get("price_paid") or ask_px)) * 100.0, 2)
                                    prev_r["closing_market_prob"] = round(mid_side, 4)
                                    prev_mb = prev_r.get("maker_bid_price")
                                    if prev_mb is not None and 0.0 < float(prev_mb) < 1.0:
                                        prev_r["maker_clv_cents"] = round((mid_side - float(prev_mb)) * 100.0, 2)
                                    prev_r["sharp_prob"] = sharp_p
                                continue

                            mod_ver = (
                                str(projs[prov].get("model_version"))
                                if (prov in projs and projs[prov].get("model_version"))
                                else (
                                    str(fitted[prov][0].get("model_version"))
                                    if prov in fitted
                                    else "ensemble_3llm_v1"
                                )
                            )
                            rec = {
                                "arena_id": arena_id,
                                "provider": prov,
                                "model_version": mod_ver,
                                "sport": sp,
                                "event_slug": mkts[0]["event_slug"],
                                "event_date": mkts[0]["event_date"],
                                "start_time": sched_start_str,
                                "scheduled_start_utc": sched_start_str,
                                "prediction_utc": now_utc,
                                "data_cutoff_utc": now_utc,
                                "feature_availability_utc": now_utc,
                                "quote_utc": now_utc,
                                "verification_tier": "TIMESTAMP_VERIFIED_PROSPECTIVE",
                                "is_pregame_valid": True,
                                "mc_sims_per_game": int(mc_sims),
                                "market_slug": m["market_slug"],
                                "market_type": mt,
                                "line": float(line) if line is not None else None,
                                "away_team": away_c,
                                "home_team": home_c,
                                "matchup": f"{away_c} @ {home_c}",
                                "side": side,
                                "selection": sel_lbl,
                                "tick": tk,
                                "model_prob": round(float(p_mod), 5),
                                "price_paid": round(ask_px, 4),
                                "maker_bid_price": round(mkr_px, 4),
                                "effective_cost": eff_c,
                                "entry_market_mid": round(mid_side, 4),
                                "sharp_prob": sharp_p,
                                "taker_ev_pct": round(float(t_ev), 2),
                                "maker_ev_pct": round(float(m_ev), 2),
                                "own_pick": bool(m_ev >= min_ev_pct),
                                "paper_stake_usd": flat_stake_usd,
                                "paper_contracts": round(flat_stake_usd / eff_c, 2) if eff_c > 0 else 0.0,
                                "maker_contracts": round(flat_stake_usd / mkr_px, 2) if mkr_px > 0 else 0.0,
                                "proj_vs_line": proj_cmp.get("proj_vs_line"),
                                "proj_gap": proj_cmp.get("proj_gap"),
                                "snapshot_utc": now_utc,
                                # Audit 2.3: never initialize closing prices to entry snapshot prices!
                                "closing_yes_bid": None,
                                "closing_yes_ask": None,
                                "closing_captured_utc": None,
                                "closing_source": None,
                                "closing_quote_age_s": None,
                                "clv_seconds_before_start": None,
                                "closing_market_prob": None,
                                "clv_cents": None,
                                "maker_clv_cents": None,
                                "status": "PENDING",
                            }
                            existing.append(rec)
                            idx_by_id[arena_id] = len(existing) - 1
                            added_by_provider[prov] = added_by_provider.get(prov, 0) + 1
        except Exception as exc:
            errors.append(f"{sp}: {exc}")

    _save_ledger(ledger_path, existing)
    payload = build_arena_dashboard_payload(
        ledger_path=ledger_path,
        quant_lab_experiments_path=Path(quant_lab_root) / "state" / "shared" / "experiments.jsonl",
        report_path=report_path,
        providers_active=providers_active_report,
        save_report=True,
    )
    payload["added_by_provider"] = added_by_provider
    payload["rejected_post_start"] = rejected_post_start
    payload["errors"] = errors
    return payload


def capture_arena_clv(
    ledger_path: Path = DEFAULT_ARENA_LEDGER,
    *,
    ws_live_books: dict[str, dict[str, Any]] | None = None,
    max_quote_age_seconds: float = 600.0,
) -> int:
    """Capture last valid pregame closing BBO & CLV on pending Model Arena rows (Audit 2.3)."""
    records = _load_ledger(ledger_path)
    pending = [r for r in records if r.get("status") == "PENDING"]
    if not pending:
        return 0
    if ws_live_books is None:
        try:
            from betting_analyst.pm_us_ws_recorder import load_fresh_ws_books

            ws_live_books, _ = load_fresh_ws_books(max_age_seconds=max_quote_age_seconds)
        except Exception:
            ws_live_books = {}

    now_utc = _utc_now()
    now_dt = _parse_utc_dt(now_utc) or datetime.now(timezone.utc)
    updated = 0
    for r in pending:
        slug = str(r.get("market_slug") or "")
        ws = (ws_live_books or {}).get(slug)
        if not isinstance(ws, dict):
            continue
        yb, ya = ws.get("yes_bid"), ws.get("yes_ask")
        if yb is None or ya is None or not (0.01 <= float(yb) < float(ya) <= 0.99):
            continue

        quote_ts_str = str(ws.get("received_utc") or ws.get("ts_utc") or now_utc)
        quote_dt = _parse_utc_dt(quote_ts_str) or now_dt
        quote_age_s = max(0.0, (now_dt - quote_dt).total_seconds())
        if quote_age_s > max_quote_age_seconds:
            continue

        # Strict pregame closing-line check: NEVER record an in-game/post-start quote as pregame close
        start_dt = _parse_utc_dt(r.get("scheduled_start_utc") or r.get("start_time"))
        if start_dt is not None and quote_dt >= start_dt:
            continue

        # Never treat the exact entry snapshot timestamp as an independent closing observation
        snap_dt = _parse_utc_dt(r.get("prediction_utc") or r.get("snapshot_utc"))
        if snap_dt is not None and quote_dt <= snap_dt:
            continue

        yb_f, ya_f = round(float(yb), 4), round(float(ya), 4)
        side = str(r.get("side") or "YES").upper()
        c_side = ya_f if side == "YES" else round(1.0 - yb_f, 4)
        mid_side = round(0.5 * (yb_f + ya_f), 4) if side == "YES" else round(1.0 - 0.5 * (yb_f + ya_f), 4)
        r["closing_yes_bid"] = yb_f
        r["closing_yes_ask"] = ya_f
        r["closing_captured_utc"] = quote_ts_str
        r["closing_source"] = str(ws.get("source") or "polymarket_ws_l2")
        r["closing_quote_age_s"] = round(quote_age_s, 1)
        if start_dt is not None:
            r["clv_seconds_before_start"] = round((start_dt - quote_dt).total_seconds(), 1)
        r["closing_market_prob"] = mid_side
        r["clv_cents"] = round((c_side - float(r.get("price_paid") or c_side)) * 100.0, 2)
        mb = r.get("maker_bid_price")
        if mb is not None and 0.0 < float(mb) < 1.0:
            r["maker_clv_cents"] = round((mid_side - float(mb)) * 100.0, 2)
        updated += 1

    if updated > 0:
        _save_ledger(ledger_path, records)
    return updated


def grade_arena_ledger(
    ledger_path: Path = DEFAULT_ARENA_LEDGER,
    *,
    refresh_scores: bool = False,
) -> int:
    """Grade completed Model Arena paper predictions across all sports."""
    records = _load_ledger(ledger_path)
    pending = [r for r in records if r.get("status") == "PENDING"]
    if not pending:
        return 0

    sports = sorted({str(r.get("sport") or "").upper() for r in pending if r.get("sport")})
    lookups: dict[str, dict[tuple[str, str, str], tuple[float, float, int]]] = {}
    for sp in sports:
        try:
            lookups[sp] = _load_score_lookup(sp, refresh_scores=refresh_scores)
        except Exception:
            lookups[sp] = {}

    graded = 0
    for r in records:
        if r.get("status") != "PENDING":
            continue
        sp = str(r.get("sport") or "").upper()
        lk = lookups.get(sp) or {}
        if not lk:
            continue
        res = _lookup_game_result(lk, str(r.get("event_date") or ""), str(r.get("away_team") or ""), str(r.get("home_team") or ""))
        if res is None:
            continue
        a_s, h_s, hw = res
        mt = str(r.get("market_type") or "").upper()
        side = str(r.get("side") or "YES").upper()
        line = r.get("line")

        outcome: int | None = None
        if mt == "ML":
            # Use official home_win flag (correctly resolves NHL OT/SO ties where regulation goals match)
            yes_won = (int(hw) == 0) if hw in (0, 1) else (a_s > h_s)
            outcome = int(yes_won if side == "YES" else (not yes_won))
        elif mt == "SPREAD" and line is not None:
            diff = (a_s - h_s) + float(line)
            if abs(diff) <= 1e-9:
                r["status"] = "PUSH"
                r["paper_pnl_usd"] = 0.0
                r["maker_paper_pnl_usd"] = 0.0
                graded += 1
                continue
            outcome = int((diff > 0) if side == "YES" else (diff < 0))
        elif mt == "TOTAL" and line is not None:
            diff = (a_s + h_s) - float(line)
            if abs(diff) <= 1e-9:
                r["status"] = "PUSH"
                r["paper_pnl_usd"] = 0.0
                r["maker_paper_pnl_usd"] = 0.0
                graded += 1
                continue
            outcome = int((diff > 0) if side == "YES" else (diff < 0))

        if outcome is None:
            continue

        stake = float(r.get("paper_stake_usd") or 25.0)
        contracts = float(r.get("paper_contracts") or 0.0)
        maker_c = float(r.get("maker_contracts") or 0.0)
        pnl = (contracts * 1.0 - stake) if outcome == 1 else -stake
        maker_pnl = (maker_c * 1.0 - stake) if outcome == 1 else -stake
        p_mod = _clip_prob(float(r.get("model_prob") or 0.5))

        r["actual_away_score"] = a_s
        r["actual_home_score"] = h_s
        r["actual_outcome"] = outcome
        r["status"] = "WON" if outcome == 1 else "LOST"
        r["paper_pnl_usd"] = round(pnl, 2)
        r["maker_paper_pnl_usd"] = round(maker_pnl, 2)
        r["brier"] = round((p_mod - outcome) ** 2, 5)
        r["log_loss"] = round(-(outcome * math.log(p_mod) + (1 - outcome) * math.log(1.0 - p_mod)), 5)
        graded += 1

    if graded > 0:
        _save_ledger(ledger_path, records)
    return graded


def build_arena_dashboard_payload(
    *,
    ledger_path: Path = DEFAULT_ARENA_LEDGER,
    quant_lab_experiments_path: Path = DEFAULT_QUANT_LAB_EXPERIMENTS,
    report_path: Path | None = DEFAULT_ARENA_REPORT,
    ws_live_books: dict[str, dict[str, Any]] | None = None,
    providers_active: dict[str, dict[str, str]] | None = None,
    save_report: bool = False,
) -> dict[str, Any]:
    """Assemble the complete Model Arena payload (OOS + Live Forward + 4-Way Consensus Board)."""
    records = _load_ledger(ledger_path) if Path(ledger_path).exists() else []
    oos = load_quant_lab_oos_leaderboard(quant_lab_experiments_path)
    live_lb = build_live_arena_summary(records)
    consensus_board, consensus_by_slug = build_consensus_board_from_records(records, ws_live_books=ws_live_books)

    payload = {
        "generated_utc": _utc_now(),
        "oos_leaderboard": oos,
        "live_leaderboard": live_lb,
        "consensus_board": consensus_board,
        "consensus_by_slug": consensus_by_slug,
        "providers_active": providers_active or {},
    }
    if save_report and report_path is not None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Read-Only 4-Way Live Model Arena (Claude vs OpenAI vs Gemini vs Ensemble)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_snap = sub.add_parser("snapshot", help="Run all provider models + 3-LLM ensemble on live Polymarket US markets")
    p_snap.add_argument("--sports", nargs="+", default=list(ARENA_SPORTS))
    p_snap.add_argument("--max-events", type=int, default=40)
    sub.add_parser("clv", help="Capture closing BBO & CLV for pending Arena predictions")
    p_grd = sub.add_parser("grade", help="Grade completed Model Arena predictions")
    p_grd.add_argument("--refresh-scores", action="store_true")
    args = parser.parse_args(argv)

    if args.cmd == "snapshot":
        res = run_arena_snapshot(sports=args.sports, max_events_per_sport=args.max_events)
        print(
            f"[Model Arena] Snapshot @ {res['generated_utc']} | added={res.get('added_by_provider')} "
            f"| consensus_board={len(res.get('consensus_board') or [])} | errors={res.get('errors')}"
        )
    elif args.cmd == "clv":
        n = capture_arena_clv()
        print(f"[Model Arena] Captured CLV for {n} pending Arena rows.")
    elif args.cmd == "grade":
        n = grade_arena_ledger(refresh_scores=args.refresh_scores)
        print(f"[Model Arena] Graded {n} completed Arena rows.")


if __name__ == "__main__":
    main()
