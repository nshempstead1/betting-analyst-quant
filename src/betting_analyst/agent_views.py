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
from typing import Any, Dict, List, Optional, Tuple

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


def _game_key(r: Dict[str, Any]) -> Tuple[str, str, str]:
    return (
        str(r.get("sport") or "").upper(),
        str(r.get("game_id") or r.get("event_id") or r.get("event_slug") or r.get("matchup") or ""),
        str(r.get("scheduled_start_utc") or r.get("game_date") or "")[:10],
    )


def _chrono_sort_key(r: Dict[str, Any]) -> Tuple[str, str, str]:
    return (
        str(r.get("prediction_created_utc") or r.get("issue_utc") or r.get("prediction_utc") or "9999"),
        str(r.get("first_persisted_utc") or r.get("durable_write_utc") or "9999"),
        str(r.get("issuance_id") or r.get("forecast_id") or ""),
    )


def dedup_chronological_first(
    rows: List[Dict[str, Any]],
    *,
    mode: str,
) -> List[Dict[str, Any]]:
    """Select strictly 1 earliest chronological play per key (`model_event_market`, `event_market`, or `game`)."""
    groups: Dict[Any, List[Dict[str, Any]]] = {}
    for r in rows:
        gk = _game_key(r)
        mkt = str(r.get("market") or "").upper()
        mv = str(r.get("model_version") or "").lower()
        if mode == "model_event_market":
            key: Any = (mv, gk[0], gk[1], gk[2], mkt)
        elif mode == "event_market":
            key = (gk[0], gk[1], gk[2], mkt)
        else:
            key = gk
        groups.setdefault(key, []).append(r)
    return [min(v, key=_chrono_sort_key) for v in groups.values()]


import threading as _threading

_LEDGER_CACHE_LOCK = _threading.Lock()
_LEDGER_CACHE: Dict[str, Tuple[Tuple[int, int, int, int], List[Dict[str, Any]], Dict[str, Any]]] = {}


def _read_jsonl_strict(path: pathlib.Path) -> Tuple[List[Dict[str, Any]], int, Optional[str]]:
    """Stream a JSONL file line-by-line strictly, counting corrupt lines and surfacing I/O errors."""
    rows: List[Dict[str, Any]] = []
    corrupt = 0
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        rows.append(obj)
                    else:
                        corrupt += 1
                except ValueError:
                    corrupt += 1
    except OSError as exc:
        return [], 0, f"IO_ERROR:{exc}"
    return rows, corrupt, None


def _stream_play_events_strict(
    path: pathlib.Path,
) -> Tuple[Dict[str, List[Dict[str, Any]]], int, int, Optional[str]]:
    """Stream `play_events.jsonl` strictly without loading hundreds of MB of REVISED events into RAM.

    Validates every non-empty line as a JSON object (preserving strict `corrupt_jsonl_lines`
    detection) while retaining only settlement/CLV/withdrawal events needed for enrichment.
    """
    ev_by_id: Dict[str, List[Dict[str, Any]]] = {}
    total_valid = 0
    corrupt = 0
    keep_types = ("SETTLED", "CLV_CAPTURED", "WITHDRAWN")
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if not isinstance(obj, dict):
                        corrupt += 1
                        continue
                except ValueError:
                    corrupt += 1
                    continue
                total_valid += 1
                et = str(obj.get("event_type") or "").upper()
                if et in keep_types:
                    iid = str(obj.get("issuance_id") or "")
                    if iid:
                        ev_by_id.setdefault(iid, []).append(obj)
    except OSError as exc:
        return {}, 0, 0, f"IO_ERROR:{exc}"
    return ev_by_id, total_valid, corrupt, None


def load_full_enriched_plays_with_status(
    *,
    data_root: pathlib.Path,
    paper_payload: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load 100% of the immutable append-only ledger (`issued_plays.jsonl` + `play_events.jsonl`)
    with explicit fail-closed completeness metadata and O(1) memory streaming.

    Guarantees:
      - Never truncates at 5,000 records.
      - Sets `ledger_complete = True` and `truncated = False` ONLY when BOTH
        `issued_plays.jsonl` AND `play_events.jsonl` exist on disk, are readable,
        and contain zero corrupt JSONL lines.
      - If either file is missing, unreadable, or corrupt, explicitly sets
        `ledger_complete = False`, `truncated = None`, `missing_ledger_files`, and
        `completeness_status = "INCOMPLETE_..."` so incomplete statistics can NEVER
        silently be labeled complete.
    """
    pt_dir = data_root / "paper_tracking"
    issues_path = pt_dir / "issued_plays.jsonl"
    events_path = pt_dir / "play_events.jsonl"
    missing: List[str] = []
    io_errors: List[str] = []
    corrupt_total = 0

    if not issues_path.exists():
        missing.append("issued_plays.jsonl")
    if not events_path.exists():
        missing.append("play_events.jsonl")

    if "issued_plays.jsonl" in missing:
        rows = list((paper_payload or {}).get("plays") or [])
        status = {
            "source": "in_memory_payload_unverified" if rows else "missing_issued_plays_jsonl",
            "ledger_complete": False,
            "completeness_status": "INCOMPLETE_MISSING_LEDGER_FILES",
            "missing_ledger_files": missing,
            "io_errors": io_errors,
            "corrupt_jsonl_lines": 0,
            "total_issued_rows_on_disk": 0,
            "total_event_rows_on_disk": 0,
            "truncated": None,
        }
        return rows, status

    # Fast-path cache check when both files exist as regular readable files and are unchanged
    cache_key: Optional[str] = None
    stat_sig: Optional[Tuple[int, int, int, int]] = None
    if not missing and issues_path.is_file() and events_path.is_file():
        try:
            st_i = issues_path.stat()
            st_e = events_path.stat()
            cache_key = str(pt_dir.resolve())
            stat_sig = (st_i.st_mtime_ns, st_i.st_size, st_e.st_mtime_ns, st_e.st_size)
            with _LEDGER_CACHE_LOCK:
                hit = _LEDGER_CACHE.get(cache_key)
                if hit is not None and hit[0] == stat_sig:
                    return [dict(x) for x in hit[1]], dict(hit[2])
        except OSError:
            stat_sig = None

    raw_plays, c_iss, err_iss = _read_jsonl_strict(issues_path)
    corrupt_total += c_iss
    if err_iss:
        io_errors.append(f"issued_plays.jsonl:{err_iss}")

    ev_by_id: Dict[str, List[Dict[str, Any]]] = {}
    total_events_valid = 0
    if "play_events.jsonl" not in missing:
        ev_by_id, total_events_valid, c_ev, err_ev = _stream_play_events_strict(events_path)
        corrupt_total += c_ev
        if err_ev:
            io_errors.append(f"play_events.jsonl:{err_ev}")

    enriched: List[Dict[str, Any]] = []
    for p in raw_plays:
        r = dict(p)
        iid = str(r.get("issuance_id") or "")
        status_s = str(r.get("current_status") or r.get("settlement_result") or "OPEN").upper()
        units_pnl = _num_or_none(r.get("units_pnl"))
        clv_cents = _num_or_none(r.get("clv_cents"))
        settled_utc = r.get("settled_utc")
        was_withdrawn = bool(r.get("was_withdrawn", False))
        for ev in ev_by_id.get(iid, []):
            et = str(ev.get("event_type") or "").upper()
            if et == "SETTLED":
                status_s = str(ev.get("result") or ev.get("status") or status_s).upper()
                u_ev = _num_or_none(ev.get("units_pnl"))
                if u_ev is not None:
                    units_pnl = u_ev
                settled_utc = ev.get("event_utc") or ev.get("settled_utc") or settled_utc
            elif et == "CLV_CAPTURED":
                c_ev = _num_or_none(ev.get("clv_cents"))
                if c_ev is not None:
                    clv_cents = c_ev
            elif et == "WITHDRAWN":
                was_withdrawn = True
        r["current_status"] = status_s
        r["units_pnl"] = units_pnl
        r["clv_cents"] = clv_cents
        r["settled_utc"] = settled_utc
        r["was_withdrawn"] = was_withdrawn
        enriched.append(r)

    complete = (not missing) and (not io_errors) and (corrupt_total == 0)
    if complete:
        c_status = "COMPLETE_FULL_IMMUTABLE_LEDGER"
        src = "full_immutable_jsonl"
    elif missing:
        c_status = "INCOMPLETE_MISSING_LEDGER_FILES"
        src = "incomplete_missing_events_jsonl"
    elif io_errors:
        c_status = "INCOMPLETE_LEDGER_IO_ERROR"
        src = "incomplete_ledger_io_error"
    else:
        c_status = "INCOMPLETE_CORRUPT_LEDGER_LINES"
        src = "incomplete_corrupt_jsonl"

    status = {
        "source": src,
        "ledger_complete": complete,
        "completeness_status": c_status,
        "missing_ledger_files": missing,
        "io_errors": io_errors,
        "corrupt_jsonl_lines": corrupt_total,
        "total_issued_rows_on_disk": len(raw_plays),
        "total_event_rows_on_disk": total_events_valid,
        "truncated": (False if complete else None),
    }
    if complete and cache_key is not None and stat_sig is not None:
        with _LEDGER_CACHE_LOCK:
            _LEDGER_CACHE[cache_key] = (stat_sig, [dict(x) for x in enriched], dict(status))
    return enriched, status


def load_full_enriched_plays(
    *,
    data_root: pathlib.Path,
    paper_payload: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """Backwards-compatible wrapper returning `(enriched_rows, ledger_source)`."""
    rows, status = load_full_enriched_plays_with_status(
        data_root=data_root,
        paper_payload=paper_payload,
    )
    return rows, str(status["source"])


def _game_clustered_roi_ci95(
    settled_rows: List[Dict[str, Any]],
    *,
    n_boot: int = 400,
    seed: int = 42,
) -> Optional[List[float]]:
    """Deterministic game-clustered bootstrap 95% CI for flat-unit ROI (%)."""
    import random

    if not settled_rows:
        return None
    by_game: Dict[Tuple[str, str, str], List[float]] = {}
    for r in settled_rows:
        st = str(r.get("current_status") or r.get("settlement_result") or "").upper()
        if st not in ("WON", "LOST"):
            continue
        by_game.setdefault(_game_key(r), []).append(float(r.get("units_pnl") or 0.0))
    clusters = list(by_game.values())
    m = len(clusters)
    if m < 2:
        return None
    rng = random.Random(seed)
    c_sums = [sum(v) for v in clusters]
    c_cnts = [len(v) for v in clusters]
    rois: List[float] = []
    for _ in range(n_boot):
        s_u = 0.0
        s_n = 0
        for _ in range(m):
            j = rng.randrange(m)
            s_u += c_sums[j]
            s_n += c_cnts[j]
        if s_n > 0:
            rois.append(s_u / s_n * 100.0)
    if len(rois) < 10:
        return None
    rois.sort()
    lo = rois[int(0.025 * (len(rois) - 1))]
    hi = rois[int(0.975 * (len(rois) - 1))]
    return [round(lo, 2), round(hi, 2)]


def _summarize_play_slice(
    rows: List[Dict[str, Any]],
    *,
    compute_ci: bool = True,
) -> Dict[str, Any]:
    import math

    w = l = p = v = op = 0
    units = 0.0
    clvs: List[float] = []
    ugames: set[Tuple[str, str, str]] = set()
    umkts: set[Tuple[str, str, str, str]] = set()
    briers: List[float] = []
    log_losses: List[float] = []
    cal_bins: Dict[int, List[Tuple[float, float]]] = {}
    decided_chrono: List[Dict[str, Any]] = []

    for r in rows:
        gk = _game_key(r)
        ugames.add(gk)
        umkts.add((gk[0], gk[1], gk[2], str(r.get("market") or "").upper()))
        st = str(r.get("current_status") or r.get("settlement_result") or "").upper()
        if st == "WON":
            w += 1
            units += float(r.get("units_pnl") or 0.0)
            decided_chrono.append(r)
        elif st == "LOST":
            l += 1
            units += float(r.get("units_pnl") or 0.0)
            decided_chrono.append(r)
        elif st == "PUSH":
            p += 1
        elif st == "VOID":
            v += 1
        else:
            op += 1
        c = _num_or_none(r.get("clv_cents"))
        if c is not None:
            clvs.append(c)

        if st in ("WON", "LOST"):
            pr = _num_or_none(r.get("model_prob") if r.get("model_prob") is not None else r.get("probability"))
            if pr is not None and 0.0 < pr < 1.0:
                y = 1.0 if st == "WON" else 0.0
                pr_c = max(1e-6, min(1.0 - 1e-6, pr))
                briers.append((pr_c - y) ** 2)
                log_losses.append(-(y * math.log(pr_c) + (1.0 - y) * math.log(1.0 - pr_c)))
                bidx = min(9, max(0, int(pr_c * 10.0)))
                cal_bins.setdefault(bidx, []).append((pr_c, y))

    # Chronological peak-to-trough max drawdown in units
    decided_chrono.sort(key=lambda r: (str(r.get("scheduled_start_utc") or r.get("issue_utc") or ""), str(r.get("issuance_id") or "")))
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for r in decided_chrono:
        cum += float(r.get("units_pnl") or 0.0)
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd

    # Expected Calibration Error (10 equal-width probability bins)
    ece: Optional[float] = None
    mean_pred: Optional[float] = None
    mean_act: Optional[float] = None
    if briers:
        n_cal = len(briers)
        ece_val = 0.0
        tot_p = 0.0
        tot_y = 0.0
        for pairs in cal_bins.values():
            mp = sum(x[0] for x in pairs) / len(pairs)
            my = sum(x[1] for x in pairs) / len(pairs)
            ece_val += (len(pairs) / n_cal) * abs(mp - my)
            tot_p += sum(x[0] for x in pairs)
            tot_y += sum(x[1] for x in pairs)
        ece = round(ece_val, 4)
        mean_pred = round(tot_p / n_cal, 4)
        mean_act = round(tot_y / n_cal, 4)

    dec = w + l
    ci95 = _game_clustered_roi_ci95(decided_chrono) if (compute_ci and dec >= 2) else None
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
        "roi_ci95_game_clustered": ci95,
        "avg_clv_cents": round(sum(clvs) / len(clvs), 3) if clvs else None,
        "clv_n": len(clvs),
        "brier": round(sum(briers) / len(briers), 5) if briers else None,
        "log_loss": round(sum(log_losses) / len(log_losses), 5) if log_losses else None,
        "calibration_ece": ece,
        "mean_pred_prob": mean_pred,
        "mean_actual_win": mean_act,
        "max_drawdown_units": round(max_dd, 2),
        "unique_games": len(ugames),
        "unique_markets": len(umkts),
    }


def build_six_category_records(
    *,
    paper_payload: Dict[str, Any],
    data_root: pathlib.Path,
    agent_filter: str = "all",
    offset: int = 0,
    limit: int = 500,
) -> Dict[str, Any]:
    """Attach strictly separated full-ledger record buckets & 7-slice evaluations to `/api/paper-tracking`.

    All-time KPIs are ALWAYS computed over 100% of the immutable ledger (zero 5,000-record truncation).
    `offset` and `limit` paginate display samples ONLY.
    """
    from betting_analyst.exchange_fees import (
        pm_us_fee_schedule_metadata,
        revalidate_fee_quarantined_record,
    )
    from betting_analyst.verified_model_registry import get_strict_movement_challengers

    af = str(agent_filter or "all").strip().lower()
    off = max(0, int(offset or 0))
    lim = max(1, min(2000, int(limit or 500)))

    full_plays, ledger_status = load_full_enriched_plays_with_status(
        data_root=data_root,
        paper_payload=paper_payload,
    )
    ledger_source = str(ledger_status.get("source") or "unknown")
    combined_only_plays = [
        r for r in full_plays
        if str(r.get("provider") or r.get("agent") or "").lower() == "combined"
    ]
    individual_agent_plays = [
        r for r in full_plays
        if str(r.get("provider") or r.get("agent") or "").lower() != "combined"
    ]
    if af in ("antigravity", "claude", "codex"):
        all_plays = [r for r in individual_agent_plays if str(r.get("provider") or r.get("agent") or "").lower() == af]
    elif af == "combined":
        # Strictly Combined's own independent equal-third prospective records (NEVER aggregated individual agents!)
        all_plays = combined_only_plays
    else:
        # "all" aggregates individual agents ONLY so Combined equal-third is never double-counted with individual agents.
        all_plays = individual_agent_plays

    def _classify_rows(rows_in: List[Dict[str, Any]]) -> Tuple[
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        Counter[str],
        Counter[str],
    ]:
        q_out: List[Dict[str, Any]] = []
        f6_out: List[Dict[str, Any]] = []
        sm_out: List[Dict[str, Any]] = []
        e_out: List[Dict[str, Any]] = []
        x_out: List[Dict[str, Any]] = []
        q_reasons: Counter[str] = Counter()
        lc_counts: Counter[str] = Counter()
        for r in rows_in:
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
            lc_counts[reg_meta["lifecycle_status"]] += 1

            if bucket == "quarantined_predictions":
                for fl in excl_reasons:
                    q_reasons[str(fl)] += 1
                x_out.append(row_copy)
            elif bucket == "qualified_paper_plays":
                q_out.append(row_copy)
                if reg_meta["frozen_for_prospective"] and reg_meta["lifecycle_status"] == "CURRENT_PRODUCTION_FROZEN":
                    f6_out.append(row_copy)
            else:
                e_out.append(row_copy)
                if str(row_copy.get("model_version") or "").lower().endswith("_strict_move"):
                    sm_out.append(row_copy)
        return q_out, f6_out, sm_out, e_out, x_out, q_reasons, lc_counts

    (
        qualified_plays,
        frozen_6yr_plays,
        strict_move_challenger_plays,
        experimental_plays,
        quarantined_plays,
        quarantine_reason_counts,
        lifecycle_counts,
    ) = _classify_rows(all_plays)

    # Always compute independent Combined (1/3+1/3+1/3) prospective metrics separately from individual-agent aggregates
    comb_q, _, _, comb_e, comb_x, _, _ = _classify_rows(combined_only_plays)

    def _sort_newest(rows_in: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return sorted(
            rows_in,
            key=lambda x: str(x.get("scheduled_start_utc") or x.get("issue_utc") or ""),
            reverse=True,
        )

    qualified_plays = _sort_newest(qualified_plays)
    frozen_6yr_plays = _sort_newest(frozen_6yr_plays)
    strict_move_challenger_plays = _sort_newest(strict_move_challenger_plays)
    experimental_plays = _sort_newest(experimental_plays)
    quarantined_plays = _sort_newest(quarantined_plays)

    # Non-mutating reconstruction & strict revalidation of INVALID_FEE quarantined plays (e.g., Codex flat 2c)
    inv_fee_rows = [r for r in quarantined_plays if "INVALID_FEE" in (r.get("exclusion_reasons") or [])]
    inv_fee_reval = [revalidate_fee_quarantined_record(r) for r in inv_fee_rows]
    inv_fee_passed = [x for x in inv_fee_reval if x["revalidation_passed"]]
    inv_fee_failed_reasons: Counter[str] = Counter()
    for x in inv_fee_reval:
        if not x["revalidation_passed"]:
            for reason in x["revalidation_failures"]:
                inv_fee_failed_reasons[reason] += 1

    # Deduplicated chronological evaluations across qualified plays (NEVER truncated)
    q_1_per_model_event_mkt = dedup_chronological_first(qualified_plays, mode="model_event_market")
    q_1_per_event_mkt = dedup_chronological_first(qualified_plays, mode="event_market")
    q_1_per_game = dedup_chronological_first(qualified_plays, mode="game")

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
    strict_move_specs = [
        {
            "model_id": m.get("model_id"),
            "sport": m.get("sport"),
            "model_version": m.get("model_version"),
            "control_model_version": m.get("control_model_version"),
            "markets": m.get("markets"),
        }
        for m in get_strict_movement_challengers(agent="antigravity")
    ]

    qual_summary = _summarize_play_slice(qualified_plays)
    combined_independent_report = {
        "model_version": "combined_equal_1_3_strict",
        "weighting_rule": "STRICT_EQUAL_1_3_NO_REDISTRIBUTION",
        "isolated_from_individual_agents": True,
        "total_records": len(combined_only_plays),
        "qualified_summary": _summarize_play_slice(comb_q),
        "one_per_model_event_market_chrono": _summarize_play_slice(
            dedup_chronological_first(comb_q, mode="model_event_market")
        ),
        "one_per_game_chrono": _summarize_play_slice(dedup_chronological_first(comb_q, mode="game")),
        "experimental_summary": _summarize_play_slice(comb_e),
        "quarantined_summary": _summarize_play_slice(comb_x),
        "note": (
            "Independently tracked strict 1/3+1/3+1/3 Combined prospective performance; "
            "strictly separated from aggregated individual-agent (Antigravity/Claude/Codex) totals."
        ),
    }

    return {
        "agent_filter": af,
        "ledger_accounting": {
            "source": ledger_source,
            "ledger_complete": bool(ledger_status.get("ledger_complete", False)),
            "completeness_status": str(ledger_status.get("completeness_status") or "UNKNOWN"),
            "missing_ledger_files": list(ledger_status.get("missing_ledger_files") or []),
            "io_errors": list(ledger_status.get("io_errors") or []),
            "corrupt_jsonl_lines": int(ledger_status.get("corrupt_jsonl_lines") or 0),
            "total_issued_rows_on_disk": int(ledger_status.get("total_issued_rows_on_disk") or 0),
            "total_event_rows_on_disk": int(ledger_status.get("total_event_rows_on_disk") or 0),
            "total_records_evaluated": len(all_plays),
            "combined_records_tracked_separately": len(combined_only_plays),
            "truncated": ledger_status.get("truncated"),
            "display_pagination": {"offset": off, "limit": lim},
        },
        "fee_schedule": pm_us_fee_schedule_metadata(),
        "combined_equal_third_prospective": combined_independent_report,
        "registry_policy": {
            "require_explicit_pregame_valid_true": True,
            "require_complete_pregame_timestamps": True,
            "no_name_based_auto_promotion": True,
            "frozen_prospective_models": frozen_prod_models,
            "strict_movement_challengers": strict_move_specs,
            "lifecycle_counts": dict(lifecycle_counts),
        },
        "seven_slice_evaluation": {
            "1_every_qualifying_prediction": qual_summary,
            "2_one_per_model_event_market_chrono": _summarize_play_slice(q_1_per_model_event_mkt),
            "3_one_per_event_market_across_variants_chrono": _summarize_play_slice(q_1_per_event_mkt),
            "4_one_per_game_chrono": _summarize_play_slice(q_1_per_game),
            "5_actual_personal_bets": {"audit_log_actions": dict(oa_counts)},
            "6_experimental_challengers": _summarize_play_slice(experimental_plays),
            "7_quarantined_predictions": _summarize_play_slice(quarantined_plays),
        },
        "qualified_paper_plays": {
            "summary": qual_summary,
            "frozen_6yr_prospective_summary": _summarize_play_slice(frozen_6yr_plays),
            "frozen_6yr_prospective_sample": frozen_6yr_plays[off : off + lim],
            "total_available": len(qualified_plays),
            "sample": qualified_plays[off : off + lim],
            "note": (
                "Full immutable ledger (zero 5,000-record truncation). Strictly verified pregame-valid "
                "(pregame_valid===True + complete pre-start timestamps) plays from explicitly qualified "
                "models in configs/model_registry_v2.json only."
            ),
        },
        "prospective_predictions": {
            "total_forecasts_recorded": int((paper_payload.get("counts") or {}).get("total_forecasts_recorded") or 0),
            "note": "Raw pregame forecasts across Antigravity, Claude, and Codex (append-only, immutable).",
        },
        "experimental_models": {
            "summary": _summarize_play_slice(experimental_plays),
            "strict_movement_challengers_summary": _summarize_play_slice(strict_move_challenger_plays),
            "strict_movement_challengers_specs": strict_move_specs,
            "frozen_challengers": frozen_specs,
            "prospective_challengers": list(paper_payload.get("prospective_challengers") or []),
            "total_available": len(experimental_plays),
            "sample": experimental_plays[off : off + lim],
            "note": (
                "Non-production, experimental, strict-movement challengers (*_6yr_strict_move), "
                "previous-production, retired, unregistered, and failed-validation models "
                "(including nhl_6yr, ncaaf_6yr, and frozen claude_nhl_players_v3.2) tracked separately."
            ),
        },
        "historical_backtests": {
            "evidence_status": "DEVELOPMENT_EVIDENCE (2021-2026 strategy/filter rules selected across all 6 years; true prospective OOS begins 2026-12-31)",
            "endpoint": "/api/historical-backtest",
            "note": "Strictly separated from live prospective records. Synthetic PM simulations are clearly distinguished from real historical Polymarket quotes.",
        },
        "actual_bets": {
            "audit_log_actions": dict(oa_counts),
            "note": "Personal manual orders isolated from hypothetical model paper performance. Account balances require live read.",
        },
        "quarantined_predictions": {
            "summary": _summarize_play_slice(quarantined_plays),
            "exclusion_reason_counts": dict(quarantine_reason_counts),
            "invalid_fee_revalidation_audit": {
                "total_invalid_fee_records": len(inv_fee_rows),
                "would_pass_all_conditions_under_authoritative_0695_fee": len(inv_fee_passed),
                "still_rejected_under_revalidation": len(inv_fee_rows) - len(inv_fee_passed),
                "rejection_reasons_after_fee_fix": dict(inv_fee_failed_reasons),
                "original_records_preserved_immutable": True,
                "auto_qualified": False,
            },
            "live_scan_quarantined_count": len(qp_rows),
            "total_available": len(quarantined_plays),
            "sample": quarantined_plays[off : off + lim],
            "note": "Original records preserved immutably with explicit exclusion reasons. Reconstructed fee revalidation never auto-qualifies records.",
        },
    }


def export_paper_tracking_csv(
    *,
    data_root: pathlib.Path,
    agent_filter: str = "all",
    paper_payload: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Optional[bytes], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Fail-closed CSV exporter for `/api/paper-tracking.csv`.

    Returns `(http_status, csv_bytes_or_None, error_json_or_None, ledger_status)`:
      - Returns HTTP `503` (and `csv_bytes = None`) for ANY incomplete ledger:
        missing `issued_plays.jsonl`, missing `play_events.jsonl`, unreadable file / I/O error,
        or ANY corrupt JSONL line. Never exports a partial or unsettled CSV with HTTP 200.
      - Keeps `agent=combined` strictly isolated to Combined's own equal-third records, and
        `agent=all` strictly scoped to the 3 individual agents (`antigravity`, `claude`, `codex`).
    """
    import csv as _csv
    import io as _io

    af = str(agent_filter or "all").strip().lower()
    plays_rows, ledger_status = load_full_enriched_plays_with_status(
        data_root=data_root,
        paper_payload=paper_payload,
    )
    if not ledger_status.get("ledger_complete"):
        return (
            503,
            None,
            {
                "ok": False,
                "error": (
                    "Immutable paper ledger is incomplete (missing file, unreadable file, or corrupt JSONL); "
                    "refusing to export incomplete CSV."
                ),
                "ledger_accounting": ledger_status,
            },
            ledger_status,
        )

    if af in ("antigravity", "claude", "codex", "combined"):
        scoped = [
            r for r in plays_rows
            if str(r.get("provider") or r.get("agent") or "").lower() == af
        ]
    else:
        scoped = [
            r for r in plays_rows
            if str(r.get("provider") or r.get("agent") or "").lower() != "combined"
        ]

    scoped.sort(
        key=lambda r: str(r.get("scheduled_start_utc") or r.get("issue_utc") or ""),
        reverse=True,
    )
    buf = _io.StringIO()
    cols = [
        "scheduled_start_utc", "issue_utc", "durable_write_utc", "quote_utc", "provider", "sport",
        "model_version", "matchup", "market", "selection", "line",
        "probability", "displayed_price", "fee", "edge", "clv_cents",
        "current_status", "units_pnl", "pregame_valid", "qualification_status", "flags",
    ]
    w = _csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in scoped:
        w.writerow({
            "scheduled_start_utc": r.get("scheduled_start_utc") or "",
            "issue_utc": r.get("issue_utc") or "",
            "durable_write_utc": r.get("durable_write_utc") or r.get("first_persisted_utc") or "",
            "quote_utc": r.get("quote_utc") or "",
            "provider": r.get("provider") or r.get("agent") or "",
            "sport": r.get("sport") or "",
            "model_version": r.get("model_version") or "",
            "matchup": r.get("matchup") or "",
            "market": r.get("market") or "",
            "selection": r.get("selection") or "",
            "line": r.get("line") if r.get("line") is not None else "",
            "probability": r.get("probability") if r.get("probability") is not None else "",
            "displayed_price": r.get("displayed_price") if r.get("displayed_price") is not None else "",
            "fee": r.get("fee") if r.get("fee") is not None else "",
            "edge": r.get("edge") if r.get("edge") is not None else "",
            "clv_cents": r.get("clv_cents") if r.get("clv_cents") is not None else "",
            "current_status": r.get("current_status") or "OPEN",
            "units_pnl": r.get("units_pnl") if r.get("units_pnl") is not None else "",
            "pregame_valid": r.get("pregame_valid"),
            "qualification_status": r.get("qualification_status") or "",
            "flags": ";".join(r.get("flags") or []),
        })
    out_status = dict(ledger_status)
    out_status["exported_row_count"] = len(scoped)
    return (200, buf.getvalue().encode("utf-8"), None, out_status)
