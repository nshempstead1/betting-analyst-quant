"""Phase 8 Four-Agent View Builder & Six-Category Records Separator.

Enforces:
  1. Four views: `antigravity`, `claude`, `codex`, `combined`.
  2. `combined` is strictly `(p_antigravity + p_claude + p_codex) / 3.0`.
     If ANY of the 3 agents is missing or invalid for that exact market/line,
     `combined` is explicitly marked unavailable — NEVER redistributing weights.
  3. Six strictly separated record categories:
     - `qualified_paper_plays`
     - `prospective_predictions`
     - `experimental_models`
     - `historical_backtests`
     - `actual_bets`
     - `quarantined_predictions`
  4. Never places orders, never reads secrets, never mutates production ledgers.
"""

from __future__ import annotations

import json
import pathlib
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from betting_analyst.forecast_integrity import (
    _num_or_none,
    load_jsonl_safe,
    make_strict_combined_prob,
    parse_utc,
)
from betting_analyst.verified_model_registry import (
    classify_play_record,
    get_frozen_prospective_models,
)
from betting_analyst.winning_games_board import build_winning_games_board

VALID_AGENT_VIEWS = ("antigravity", "claude", "codex", "combined")


def _load_json_dict(path: pathlib.Path) -> Dict[str, Any]:
    try:
        if path.exists():
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                return obj
    except (OSError, ValueError):
        pass
    return {}


def _extract_peer_prob_from_market(m: Dict[str, Any], key: str) -> Optional[float]:
    probs = m.get("probabilities") or {}
    if not isinstance(probs, dict):
        return None
    aliases = {
        "antigravity": ("antigravity", "original", "winning"),
        "claude": ("claude",),
        "codex": ("codex",),
    }
    for ak in aliases.get(key, (key,)):
        v = _num_or_none(probs.get(ak))
        if v is not None and 0.0 < v < 1.0:
            return v
    return None


def build_four_agent_games_board(
    *,
    agent: str = "antigravity",
    comparison_path: pathlib.Path = pathlib.Path("/var/lib/edge-comparison/latest.json"),
    cache_dir: pathlib.Path = pathlib.Path("data/cache"),
) -> Dict[str, Any]:
    """Build `/api/comparison` payload for any of the 4 agent views with strict 1/3 Combined rule."""
    view = str(agent or "antigravity").strip().lower()
    if view not in VALID_AGENT_VIEWS:
        view = "antigravity"

    ag_board = build_winning_games_board(comparison_path=comparison_path, cache_dir=cache_dir)
    raw_comp = _load_json_dict(comparison_path)
    raw_games = raw_comp.get("games") or []
    raw_by_slug = {str(g.get("slug") or ""): g for g in raw_games if isinstance(g, dict)}
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    out_games: List[Dict[str, Any]] = []
    combined_available_markets = 0
    combined_unavailable_markets = 0

    for g in ag_board.get("games") or []:
        slug = str(g.get("slug") or "")
        rg = raw_by_slug.get(slug) or {}
        rg_versions = rg.get("versions") or {}
        rg_mkts = {(str(m.get("market_type") or ""), str(m.get("slug") or ""), str(m.get("line"))): m for m in (rg.get("markets") or [])}

        # Determine agent-specific model_version & timestamps
        if view == "antigravity":
            mv = str(g.get("model_version") or "")
        elif view == "claude":
            mv = str(rg_versions.get("claude") or "unavailable")
        elif view == "codex":
            mv = str(rg_versions.get("codex") or "unavailable")
        else:
            mv = "combined_equal_1_3_strict"

        pred_ts = str(g.get("model_updated") or g.get("checked") or "") or None
        quote_ts = str(g.get("checked") or rg.get("checked") or "") or None

        new_mkts: List[Dict[str, Any]] = []
        for m in g.get("markets") or []:
            mt = str(m.get("market_type") or "")
            mslug = str(m.get("slug") or "")
            line_s = str(m.get("line"))
            rm = rg_mkts.get((mt, mslug, line_s)) or {}

            p_ag = _extract_peer_prob_from_market(m, "antigravity")
            if p_ag is None:
                p_ag = _extract_peer_prob_from_market(rm, "antigravity")
            p_cl = _extract_peer_prob_from_market(rm, "claude")
            p_cx = _extract_peer_prob_from_market(rm, "codex")

            comb = make_strict_combined_prob(p_ag, p_cl, p_cx)
            if comb["available"]:
                combined_available_markets += 1
            else:
                combined_unavailable_markets += 1

            probs_out = dict(m.get("probabilities") or {})
            if p_cl is not None:
                probs_out["claude"] = round(p_cl, 6)
            if p_cx is not None:
                probs_out["codex"] = round(p_cx, 6)
            if p_ag is not None:
                probs_out["antigravity"] = round(p_ag, 6)

            if view == "antigravity":
                selected_p = p_ag
                q_status = "QUALIFIED_PREGAME" if selected_p is not None else "PENDING_MODEL"
            elif view == "claude":
                selected_p = p_cl
                q_status = "COMPARISON_PEER" if selected_p is not None else "UNAVAILABLE"
            elif view == "codex":
                selected_p = p_cx
                q_status = "COMPARISON_PEER" if selected_p is not None else "UNAVAILABLE"
            else:
                selected_p = comb["combined_prob"]
                q_status = comb["status"]
                if selected_p is not None:
                    probs_out["winning"] = selected_p
                    probs_out["combined"] = selected_p
                else:
                    probs_out.pop("winning", None)
                    probs_out["combined"] = None

            if view in ("claude", "codex"):
                if selected_p is not None:
                    probs_out["winning"] = round(selected_p, 6)
                else:
                    probs_out.pop("winning", None)

            m_copy = dict(m)
            m_copy["probabilities"] = probs_out
            m_copy["agent_view"] = view
            m_copy["model_version"] = mv
            m_copy["prediction_utc"] = pred_ts
            m_copy["quote_utc"] = quote_ts
            m_copy["qualification_status"] = q_status
            m_copy["combined_available"] = bool(comb["available"])
            m_copy["combined_status"] = comb["status"]
            m_copy["combined_missing_agents"] = comb["missing_agents"]
            new_mkts.append(m_copy)

        g_copy = dict(g)
        g_copy["agent_view"] = view
        g_copy["model_version"] = mv
        g_copy["prediction_utc"] = pred_ts
        g_copy["quote_utc"] = quote_ts
        g_copy["qualification_status"] = (
            "COMBINED_3_OF_3"
            if (view == "combined" and any(x["combined_available"] for x in new_mkts))
            else ("UNAVAILABLE" if view == "combined" else ("ACTIVE" if mv != "unavailable" else "UNAVAILABLE"))
        )
        g_copy["versions"] = {
            "winning": mv,
            "antigravity": g.get("model_version"),
            "claude": rg_versions.get("claude"),
            "codex": rg_versions.get("codex"),
            "combined": "1/3+1/3+1/3" if view == "combined" else None,
        }
        g_copy["markets"] = new_mkts
        out_games.append(g_copy)

    return {
        **ag_board,
        "games": out_games,
        "agent_view": view,
        "available_views": list(VALID_AGENT_VIEWS),
        "generated": ag_board.get("generated") or now_iso,
        "combined_rule": "STRICT_EQUAL_1_3_NO_REDISTRIBUTION",
        "combined_summary": {
            "markets_3_of_3_available": combined_available_markets,
            "markets_unavailable_missing_agent": combined_unavailable_markets,
        },
        "note": (
            "Combined requires all 3 agents (Antigravity, Claude, Codex) on the exact same line; "
            "if any agent is unavailable, Combined is marked unavailable without redistributing weights."
        ),
    }


def _summarize_play_slice(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    w = l = p = v = op = 0
    units = 0.0
    clvs: List[float] = []
    for r in rows:
        st = str(r.get("current_status") or r.get("settlement_result") or "").upper()
        if st == "WON":
            w += 1
            units += float(r.get("units_pnl") or 0.0)
        elif st == "LOST":
            l += 1
            units += float(r.get("units_pnl") or 0.0)
        elif st == "PUSH":
            p += 1
        elif st == "VOID":
            v += 1
        else:
            op += 1
        c = _num_or_none(r.get("clv_cents"))
        if c is not None:
            clvs.append(c)
    dec = w + l
    return {
        "total": len(rows),
        "open": op,
        "settled": w + l + p + v,
        "wins": w,
        "losses": l,
        "pushes": p,
        "voids": v,
        "win_pct": round(w / dec * 100.0, 2) if dec else None,
        "units_pnl": round(units, 2),
        "roi_pct": round(units / dec * 100.0, 2) if dec else None,
        "avg_clv_cents": round(sum(clvs) / len(clvs), 3) if clvs else None,
        "clv_n": len(clvs),
    }


def build_six_category_records(
    *,
    paper_payload: Dict[str, Any],
    data_root: pathlib.Path,
    agent_filter: str = "all",
) -> Dict[str, Any]:
    """Attach strictly separated 6-category record buckets to `/api/paper-tracking`."""
    af = str(agent_filter or "all").strip().lower()
    all_plays = list(paper_payload.get("plays") or [])
    if af in ("antigravity", "claude", "codex"):
        all_plays = [r for r in all_plays if str(r.get("provider") or r.get("agent") or "").lower() == af]
    elif af == "combined":
        all_plays = []  # Combined plays are only defined on strict 3-of-3 matched markets

    qualified_plays: List[Dict[str, Any]] = []
    frozen_6yr_plays: List[Dict[str, Any]] = []
    experimental_plays: List[Dict[str, Any]] = []
    quarantined_plays: List[Dict[str, Any]] = []
    quarantine_reason_counts: Counter[str] = Counter()
    lifecycle_counts: Counter[str] = Counter()

    for r in all_plays:
        row_copy = dict(r)
        row_copy.setdefault("prediction_utc", r.get("prediction_created_utc") or r.get("issue_utc"))
        row_copy.setdefault("quote_utc", r.get("market_quote_utc"))

        bucket, q_status, excl_reasons, reg_meta = classify_play_record(row_copy)
        row_copy["qualification_status"] = q_status
        row_copy["exclusion_reasons"] = excl_reasons
        row_copy["registry_lifecycle_status"] = reg_meta["lifecycle_status"]
        row_copy["registry_validation_status"] = reg_meta["validation_status"]
        row_copy["registry_qualified"] = reg_meta["qualified_for_production"]
        row_copy["frozen_for_prospective"] = reg_meta["frozen_for_prospective"]
        lifecycle_counts[reg_meta["lifecycle_status"]] += 1

        if bucket == "quarantined_predictions":
            for fl in excl_reasons:
                quarantine_reason_counts[str(fl)] += 1
            quarantined_plays.append(row_copy)
        elif bucket == "qualified_paper_plays":
            qualified_plays.append(row_copy)
            if reg_meta["frozen_for_prospective"] and reg_meta["lifecycle_status"] == "CURRENT_PRODUCTION_FROZEN":
                frozen_6yr_plays.append(row_copy)
        else:
            experimental_plays.append(row_copy)

    def _sort_newest(rows_in: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return sorted(
            rows_in,
            key=lambda x: str(x.get("scheduled_start_utc") or x.get("issue_utc") or ""),
            reverse=True,
        )

    qualified_plays = _sort_newest(qualified_plays)
    frozen_6yr_plays = _sort_newest(frozen_6yr_plays)
    experimental_plays = _sort_newest(experimental_plays)
    quarantined_plays = _sort_newest(quarantined_plays)

    # Actual user bets — strictly read-only counts from local audit JSONL (never mixed with model PnL)
    oa_path = data_root / "paper_trades" / "pm_us_order_audit.jsonl"
    oa_counts: Counter[str] = Counter()
    for rec in load_jsonl_safe(oa_path):
        oa_counts[str(rec.get("action") or rec.get("event") or rec.get("status") or "unknown")] += 1

    # Quarantined live-scan events from pm_us_paper pregame guard
    qp_path = data_root / "paper_trades" / "quarantined_predictions.jsonl"
    qp_rows = load_jsonl_safe(qp_path)

    # Frozen challengers metadata
    frozen_cfg_path = pathlib.Path(__file__).resolve().parents[2] / "configs" / "frozen_challengers" / "claude_nhl_players_v3_2_totals_24h.json"
    frozen_specs = []
    if frozen_cfg_path.exists():
        f_obj = _load_json_dict(frozen_cfg_path)
        if f_obj:
            frozen_specs.append(f_obj)

    frozen_prod_models = [
        {
            "model_id": m.get("model_id"),
            "sport": m.get("sport"),
            "model_version": m.get("model_version"),
            "markets": m.get("markets"),
            "frozen_since_utc": m.get("frozen_since_utc"),
            "validation_status": m.get("validation_status"),
        }
        for m in get_frozen_prospective_models(agent="antigravity")
    ]

    return {
        "agent_filter": af,
        "registry_policy": {
            "require_explicit_pregame_valid_true": True,
            "require_complete_pregame_timestamps": True,
            "no_name_based_auto_promotion": True,
            "frozen_prospective_models": frozen_prod_models,
            "lifecycle_counts": dict(lifecycle_counts),
        },
        "qualified_paper_plays": {
            "summary": _summarize_play_slice(qualified_plays),
            "frozen_6yr_prospective_summary": _summarize_play_slice(frozen_6yr_plays),
            "frozen_6yr_prospective_sample": frozen_6yr_plays[:500],
            "sample": qualified_plays[:500],
            "note": (
                "Strictly verified pregame-valid (pregame_valid===True + complete pre-start timestamps) plays "
                "from explicitly qualified models in configs/model_registry_v2.json only. Unvalidated models "
                "(including nhl_6yr and ncaaf_6yr) are excluded."
            ),
        },
        "prospective_predictions": {
            "total_forecasts_recorded": int((paper_payload.get("counts") or {}).get("total_forecasts_recorded") or 0),
            "note": "Raw pregame forecasts across Antigravity, Claude, and Codex (append-only, immutable).",
        },
        "experimental_models": {
            "summary": _summarize_play_slice(experimental_plays),
            "frozen_challengers": frozen_specs,
            "prospective_challengers": list(paper_payload.get("prospective_challengers") or []),
            "sample": experimental_plays[:500],
            "note": (
                "Non-production, experimental, previous-production, retired, unregistered, and failed-validation "
                "models (including nhl_6yr, ncaaf_6yr, and frozen claude_nhl_players_v3.2 NHL Totals 24h) "
                "tracked separately from qualified plays."
            ),
        },
        "historical_backtests": {
            "evidence_status": "DEVELOPMENT_EVIDENCE (2021-2026 strategy/filter rules selected across all 6 years; true prospective OOS begins 2026-12-31)",
            "endpoint": "/api/historical-backtest",
            "note": "Strictly separated from live prospective records.",
        },
        "actual_bets": {
            "audit_log_actions": dict(oa_counts),
            "note": "Personal manual orders isolated from hypothetical model paper performance. Account balances require live read.",
        },
        "quarantined_predictions": {
            "summary": _summarize_play_slice(quarantined_plays),
            "exclusion_reason_counts": dict(quarantine_reason_counts),
            "live_scan_quarantined_count": len(qp_rows),
            "sample": quarantined_plays[:500],
            "note": "Original records preserved immutably with explicit exclusion reasons (missing/unverified pregame_valid, missing/late timestamps, stale quotes, invalid fee).",
        },
    }
