"""Unified Best Value Bet Engine: Combining Quant Prediction Models + Pinnacle Sharp Consensus.

Strictly read-only (zero API keys for trading, zero order code). Reads pending plays across
all sports (`NFL`, `NBA`, `NHL`, `NCAAB`, `NFL_PROPS`), combines our independent prediction
model probability with devigged Pinnacle/Betfair sharp fair probability in log-odds space,
classifies agreement (`GOLD: MODEL+SHARP`, `SHARP VALUE`, `MODEL EDGE`, `CHECK INJURY`),
ranks every play by a unified 0-100 Value Score, and computes Kelly/balance-based unit sizing.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from betting_analyst.pm_us_allocator import allocate_budget_across_plays
from betting_analyst.pm_us_paper import (
    DEFAULT_LEDGER_DIR,
    DEFAULT_TAKER_FEE_THETA,
    SUPPORTED_SPORTS,
    default_ledger_path,
    estimate_maker_fill_prob,
    polymarket_us_fee_adj_ev_pct,
    polymarket_us_kelly,
    run_paper_snapshot,
)
from betting_analyst.pm_us_props import DEFAULT_PROPS_LEDGER, run_nfl_props_snapshot
from betting_analyst.stage6_calibrate import blend_with_market

# Default weight placed on our independent prediction model when Pinnacle/Sharp is present
# (remainder goes to Pinnacle/Sharp; automatically tuned over time via Brier/Log-Loss feedback)
DEFAULT_MODEL_WEIGHT_WITH_SHARP: dict[str, float] = {
    "NCAAB": 0.40,      # ncaab_v9 + KenPom 365
    "NCAAF": 0.30,      # ncaaf_v2 (CFBD talent + prior SP+ + PPA Ridge)
    "NFL": 0.35,        # nfl_v6
    "NBA": 0.35,        # nba_v6
    "NHL": 0.35,        # nhl_v6
    "NFL_PROPS": 0.28,  # nfl_props_v4
}


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _hours_to_start(rec: dict[str, Any], now_utc: datetime | None = None) -> float | None:
    st_raw = str(rec.get("start_time") or "").strip()
    if not st_raw:
        return None
    try:
        now = now_utc or datetime.now(timezone.utc)
        st_dt = datetime.fromisoformat(st_raw.replace("Z", "+00:00"))
        if st_dt.tzinfo is None:
            st_dt = st_dt.replace(tzinfo=timezone.utc)
        return max(0.0, (st_dt - now).total_seconds() / 3600.0)
    except Exception:
        return None


def _selection_is_home_team(selection: str, away: str, home: str) -> bool | None:
    """Return True if selection names the home team, False if away team, None if ambiguous."""
    import re as _re

    sel_clean = _re.sub(r"\((?:YES|NO)\)", "", str(selection or ""), flags=_re.IGNORECASE)
    sel_clean = _re.sub(r"\bML\b", "", sel_clean, flags=_re.IGNORECASE)
    sel_clean = _re.sub(r"[+-]\d+(?:\.\d+)?", "", sel_clean).strip().lower()
    if not sel_clean:
        return None
    a_low = str(away or "").strip().lower()
    h_low = str(home or "").strip().lower()
    if h_low and (sel_clean == h_low or h_low in sel_clean or sel_clean in h_low):
        if not (a_low and (sel_clean == a_low or a_low in sel_clean or sel_clean in a_low)):
            return True
    if a_low and (sel_clean == a_low or a_low in sel_clean or sel_clean in a_low):
        return False
    # Token overlap tiebreaker
    sel_toks = set(_re.findall(r"[a-z0-9]+", sel_clean))
    h_toks = set(_re.findall(r"[a-z0-9]+", h_low))
    a_toks = set(_re.findall(r"[a-z0-9]+", a_low))
    h_ov = len(sel_toks & h_toks)
    a_ov = len(sel_toks & a_toks)
    if h_ov != a_ov:
        return h_ov > a_ov
    return None


def compute_projection_vs_line(rec: dict[str, Any]) -> dict[str, Any]:
    """Compute the model's projected number against the market line and the signed gap favoring the pick.

    Examples:
      - TOTAL Over 137.5 (Sim 68.3-76.9 -> 145.2): `Proj 145.2 vs 137.5`, `proj_gap = +7.7`
      - TOTAL Under 163.5 (Sim 79.5-80.2 -> 159.7): `Proj 159.7 vs 163.5`, `proj_gap = +3.8`
      - SPREAD SAC +13.5 (Sim 105.3-117.2 -> SAC fair +11.9): `Proj +11.9 vs +13.5`, `proj_gap = +1.6`
      - ML CHI ML (Sim 114.0-117.8 -> CHI +3.8): `Proj +3.8 vs PK`, `proj_gap = +3.8`
      - PROP REC <5 (Proj 3.5): `Proj 3.5 vs 5`, `proj_gap = +1.5`
    """
    import re as _re

    mt = str(rec.get("market_type") or rec.get("prop_type") or "").upper()
    sel = str(rec.get("selection") or "")
    sel_low = sel.lower()
    away = str(rec.get("away_team") or "")
    home = str(rec.get("home_team") or "")
    sim_a = _safe_float(rec.get("sim_away_score"))
    sim_h = _safe_float(rec.get("sim_home_score"))
    proj_mean = _safe_float(rec.get("proj_mean"))
    line_raw = _safe_float(rec.get("line"))

    # Actual score diagnostics for settled games
    act_a = _safe_float(rec.get("actual_away_score"))
    act_h = _safe_float(rec.get("actual_home_score"))
    total_err = None
    margin_err = None
    if sim_a is not None and sim_h is not None and act_a is not None and act_h is not None:
        total_err = round((sim_a + sim_h) - (act_a + act_h), 2)
        margin_err = round((sim_h - sim_a) - (act_h - act_a), 2)

    out: dict[str, Any] = {
        "proj_value": None,
        "proj_line": None,
        "proj_gap": None,
        "proj_vs_line": None,
        "proj_display": None,
        "total_proj_error": total_err,
        "margin_proj_error": margin_err,
    }

    if mt == "TOTAL" and sim_a is not None and sim_h is not None:
        sim_tot = round(sim_a + sim_h, 1)
        m_line = _re.search(r"(?:over|under)\s+([0-9]+(?:\.[0-9]+)?)", sel_low)
        line_val = float(m_line.group(1)) if m_line else line_raw
        if line_val is not None:
            is_under = "under" in sel_low
            gap = round((line_val - sim_tot) if is_under else (sim_tot - line_val), 1)
            line_s = f"{line_val:g}"
            out.update(
                {
                    "proj_value": sim_tot,
                    "proj_line": line_val,
                    "proj_gap": gap,
                    "proj_vs_line": f"Proj {sim_tot:.1f} vs {line_s}",
                    "proj_display": f"Proj {sim_tot:.1f} vs {line_s} · {gap:+.1f}",
                }
            )
            return out

    if mt == "SPREAD" and sim_a is not None and sim_h is not None:
        m_sp = _re.search(r"([+-]\d+(?:\.\d+)?)", sel)
        s_line = float(m_sp.group(1)) if m_sp else line_raw
        is_home = _selection_is_home_team(sel, away, home)
        if is_home is None:
            is_home = str(rec.get("side") or "YES").upper() == "NO"
        if s_line is not None:
            sel_margin = (sim_h - sim_a) if is_home else (sim_a - sim_h)
            fair_spread = round(-sel_margin, 1)
            gap = round(sel_margin + s_line, 1)
            out.update(
                {
                    "proj_value": fair_spread,
                    "proj_line": s_line,
                    "proj_gap": gap,
                    "proj_vs_line": f"Proj {fair_spread:+.1f} vs {s_line:+.1f}",
                    "proj_display": f"Proj {fair_spread:+.1f} vs {s_line:+.1f} · {gap:+.1f}",
                }
            )
            return out

    if mt == "ML" and sim_a is not None and sim_h is not None:
        is_home = _selection_is_home_team(sel, away, home)
        if is_home is None:
            is_home = str(rec.get("side") or "YES").upper() == "NO"
        sel_margin = round((sim_h - sim_a) if is_home else (sim_a - sim_h), 1)
        out.update(
            {
                "proj_value": sel_margin,
                "proj_line": 0.0,
                "proj_gap": sel_margin,
                "proj_vs_line": f"Proj {sel_margin:+.1f} vs PK",
                "proj_display": f"Proj {sel_margin:+.1f} vs PK · {sel_margin:+.1f}",
            }
        )
        return out

    if proj_mean is not None:
        m_pr = _re.search(r"(?:>=|<=|>|<|over|under)\s*([0-9]+(?:\.[0-9]+)?)", sel_low)
        p_line = float(m_pr.group(1)) if m_pr else line_raw
        if p_line is not None:
            is_under = ("<" in sel_low) or ("under" in sel_low)
            gap = round((p_line - proj_mean) if is_under else (proj_mean - p_line), 1)
            line_s = f"{p_line:g}"
            out.update(
                {
                    "proj_value": round(proj_mean, 1),
                    "proj_line": p_line,
                    "proj_gap": gap,
                    "proj_vs_line": f"Proj {proj_mean:.1f} vs {line_s}",
                    "proj_display": f"Proj {proj_mean:.1f} vs {line_s} · {gap:+.1f}",
                }
            )
            return out

    return out


def _today_et_str(now_utc: datetime | None = None) -> str:
    dt = now_utc or datetime.now(timezone.utc)
    try:
        from zoneinfo import ZoneInfo

        return dt.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    except Exception:
        return dt.astimezone(timezone(timedelta(hours=-5))).strftime("%Y-%m-%d")


def is_upcoming_play(rec: dict[str, Any], now_utc: datetime | None = None) -> bool:
    """Return True if a pending play has NOT yet started (and is not from a previous ET day)."""
    now = now_utc or datetime.now(timezone.utc)
    st_raw = str(rec.get("start_time") or "").strip()
    if st_raw:
        try:
            st_dt = datetime.fromisoformat(st_raw.replace("Z", "+00:00"))
            if st_dt.tzinfo is None:
                st_dt = st_dt.replace(tzinfo=timezone.utc)
            if st_dt <= now:
                return False
        except Exception:
            pass
    ev_date = str(rec.get("event_date") or "").strip()[:10]
    if len(ev_date) == 10 and ev_date[4] == "-" and ev_date[7] == "-":
        if ev_date < _today_et_str(now):
            return False
    return True


def _active_model_versions() -> dict[str, str]:
    """Return active production model_version per sport (e.g. {'NFL': 'nfl_v4', ...})."""
    from betting_analyst.pm_us_paper import DEFAULT_SPORT_CONFIGS

    active = {sp.upper(): Path(p).stem for sp, p in DEFAULT_SPORT_CONFIGS.items()}
    try:
        from betting_analyst.pm_us_props import DEFAULT_PROPS_CONFIG

        active["NFL_PROPS"] = Path(DEFAULT_PROPS_CONFIG).stem
    except Exception:
        active["NFL_PROPS"] = "nfl_props_v3"
    return active


def _load_all_pending_records(
    ledger_dir: Path = DEFAULT_LEDGER_DIR,
    sports: Sequence[str] | None = None,
    only_active_versions: bool = True,
) -> list[dict[str, Any]]:
    """Load all PENDING paper-ledger records across sports and deduplicate by (market_slug, side)."""
    allowed = {s.strip().upper() for s in sports} if sports else None
    if allowed and "NFL" in allowed:
        allowed.add("NFL_PROPS")
    active_vers = _active_model_versions() if only_active_versions else {}
    files = sorted(ledger_dir.glob("*_paper_ledger.jsonl")) if ledger_dir.exists() else []
    by_key: dict[tuple[str, str], dict[str, Any]] = {}

    for fp in files:
        try:
            lines = fp.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue
        for ln in lines:
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            if str(rec.get("status") or "").upper() != "PENDING":
                continue
            sp = str(rec.get("sport") or "").upper()
            if allowed and sp not in allowed:
                continue
            mv = str(rec.get("model_version") or "").strip()
            exp_mv = active_vers.get(sp)
            # Exclude retired historical model versions (e.g. nfl_v1 after nfl_v4 promotion)
            if only_active_versions and exp_mv and mv and mv != exp_mv:
                continue
            slug = str(rec.get("market_slug") or "")
            side = str(rec.get("side") or "")
            if not slug or not side:
                continue
            # Keep the most recent snapshot per (market_slug, side)
            prev = by_key.get((slug, side))
            if prev is None or str(rec.get("snapshot_utc") or "") >= str(prev.get("snapshot_utc") or ""):
                by_key[(slug, side)] = rec
    return list(by_key.values())


_ACTIVE_QUARANTINES_CACHE: dict[str, dict[str, Any]] | None = None


def _get_active_market_quarantines() -> dict[str, dict[str, Any]]:
    """Load config-driven quarantines keyed by `(sport, model_version)` from active production configs."""
    global _ACTIVE_QUARANTINES_CACHE
    if _ACTIVE_QUARANTINES_CACHE is not None:
        return _ACTIVE_QUARANTINES_CACHE
    out: dict[str, dict[str, Any]] = {}
    try:
        from betting_analyst.model_lab import DEFAULT_CONFIGS_DIR, load_model_config
        from betting_analyst.pm_us_paper import DEFAULT_SPORT_CONFIGS

        cfg_paths: list[tuple[str, Path]] = [(sp.upper(), Path(p)) for sp, p in DEFAULT_SPORT_CONFIGS.items()]
        props_p = DEFAULT_CONFIGS_DIR / "nfl_props_v4.json"
        if props_p.exists():
            cfg_paths.append(("NFL_PROPS", props_p))
        for sp, cp in cfg_paths:
            if not cp.exists():
                continue
            cfg = load_model_config(cp)
            ver = str(cfg.get("model_version") or cp.stem)
            pt = cfg.get("paper_trading") or {}
            out[f"{sp}|{ver}"] = {
                "quarantined_market_types": {str(x).strip().upper() for x in (pt.get("quarantined_market_types") or []) if str(x).strip()},
                "quarantined_prop_types": {str(x).strip().upper() for x in (pt.get("quarantined_prop_types") or []) if str(x).strip()},
                "quarantine_taker": bool(pt.get("quarantine_taker", False)),
                "max_abs_spread": float(pt["max_abs_spread"]) if pt.get("max_abs_spread") not in (None, "") else None,
            }
    except Exception:
        pass
    _ACTIVE_QUARANTINES_CACHE = out
    return out


def score_best_value_play(
    rec: dict[str, Any],
    *,
    model_weight_with_sharp: float | None = None,
    sharp_injury_gap_pct: float | None = None,
    pm_injury_gap_pct: float | None = None,
    theta: float = DEFAULT_TAKER_FEE_THETA,
) -> dict[str, Any]:
    """Combine Prediction Model + Pinnacle Sharp into one unified fair prob, signal tag & Value Score."""
    sport = str(rec.get("sport") or "").upper()
    eff_sharp_gap = float(sharp_injury_gap_pct) if sharp_injury_gap_pct is not None else (15.0 if sport == "NCAAB" else 18.0)
    eff_pm_gap = float(pm_injury_gap_pct) if pm_injury_gap_pct is not None else (18.0 if sport == "NCAAB" else 20.0)
    side = str(rec.get("side") or "YES").upper()
    tick = _safe_float(rec.get("tick"), 0.01) or 0.01
    ask = _safe_float(rec.get("price_paid"), 0.5) or 0.5
    maker_bid = _safe_float(rec.get("maker_bid_price"), ask) or ask
    pm_mid = _safe_float(rec.get("market_mid_prob"), ask) or ask
    spread_c = _safe_float(rec.get("spread_cents"), 2.0) or 2.0
    price_ts = str(rec.get("snapshot_utc") or "")
    side_bid_live = _safe_float(rec.get("side_bid"))

    # Prefer fresher live Polymarket BBO whenever available (live API overlay or CLV capture)
    c_bid = _safe_float(rec.get("closing_yes_bid"))
    c_ask = _safe_float(rec.get("closing_yes_ask"))
    c_ts = str(rec.get("closing_captured_utc") or "")
    if c_bid is not None and c_ask is not None and 0.01 <= c_bid < c_ask <= 0.99 and c_ts >= price_ts:
        if side == "YES":
            side_bid_live, ask = c_bid, c_ask
            pm_mid = 0.5 * (c_bid + c_ask)
        else:
            side_bid_live, ask = round(1.0 - c_ask, 4), round(1.0 - c_bid, 4)
            pm_mid = round(1.0 - 0.5 * (c_bid + c_ask), 4)
        maker_bid = round(side_bid_live + tick, 4) if (side_bid_live + tick) < (ask - 1e-6) else round(side_bid_live, 4)
        spread_c = round((c_ask - c_bid) * 100.0, 2)
        price_ts = c_ts

    raw_model = _safe_float(rec.get("raw_model_prob"), _safe_float(rec.get("blended_prob"), pm_mid)) or pm_mid
    sharp_prob = _safe_float(rec.get("sharp_prob"))
    has_sharp = sharp_prob is not None
    has_tier1 = bool(rec.get("sharp_has_tier1", False))
    kenpom_used = bool(rec.get("kenpom_used", False))
    depth_usd = _safe_float(rec.get("top3_book_depth_usd"), 0.0) or 0.0

    # 1. Combined True Fair Probability (Log-Odds Bayes blend)
    if has_sharp:
        w_m = (
            float(model_weight_with_sharp)
            if model_weight_with_sharp is not None
            else DEFAULT_MODEL_WEIGHT_WITH_SHARP.get(sport, 0.35)
        )
        # Boost model weight slightly when KenPom is blended into NCAAB
        if sport == "NCAAB" and kenpom_used and model_weight_with_sharp is None:
            w_m = 0.45
        sharp_anchor = float(sharp_prob) if has_tier1 else (0.70 * float(sharp_prob) + 0.30 * pm_mid)
        combined_prob = blend_with_market(raw_model, sharp_anchor, model_weight=w_m)
    else:
        combined_prob = _safe_float(rec.get("blended_prob"))
        if combined_prob is None:
            combined_prob = blend_with_market(raw_model, pm_mid, model_weight=0.25)

    # 2. Exact Fee-Adjusted Taker EV & 0%-Fee Maker EV on Combined Fair
    taker_ev_pct, fee_c = polymarket_us_fee_adj_ev_pct(combined_prob, ask, theta=theta)
    maker_ev_pct, _ = polymarket_us_fee_adj_ev_pct(combined_prob, maker_bid, theta=0.0)
    eff_cost = ask + fee_c
    combined_edge_c = (combined_prob - eff_cost) * 100.0
    model_edge_c = (raw_model - eff_cost) * 100.0
    sharp_edge_c = ((float(sharp_prob) - eff_cost) * 100.0) if has_sharp else None

    # 3. Disagreement & Signal Classification
    raw_vs_pm_gap = abs(raw_model - pm_mid) * 100.0
    raw_vs_sharp_gap = (abs(raw_model - float(sharp_prob)) * 100.0) if has_sharp else 0.0
    orig_tier = str(rec.get("confidence_tier") or "")
    mt_upper = str(rec.get("market_type") or "").strip().upper()
    model_ver = str(rec.get("model_version") or "").strip()
    q_rule = _get_active_market_quarantines().get(f"{sport}|{model_ver}") or {}
    explicit_q_reason = str(rec.get("quarantine_reason") or "").strip()
    cfg_q_reason = ""
    if q_rule:
        if q_rule.get("quarantine_taker"):
            cfg_q_reason = f"{sport} Taker quarantined (monitor-only; $0 stake)"
        elif mt_upper and mt_upper in (q_rule.get("quarantined_market_types") or set()):
            cfg_q_reason = f"{sport} {mt_upper} quarantined (monitor-only; $0 stake)"
        elif mt_upper and mt_upper in (q_rule.get("quarantined_prop_types") or set()):
            cfg_q_reason = f"NFL Prop {mt_upper} quarantined (monitor-only; $0 stake)"
        elif (
            mt_upper == "SPREAD"
            and rec.get("line") is not None
            and q_rule.get("max_abs_spread") is not None
            and abs(float(rec["line"])) > float(q_rule["max_abs_spread"]) + 1e-9
        ):
            cfg_q_reason = f"{sport} blowout spread ({rec['line']}) exceeds cap"

    # Quarantine on extreme unmodeled injury/goalie/data outliers OR config-quarantined bleeding markets
    is_quarantined = (
        orig_tier == "CHECK INJURY"
        or bool(explicit_q_reason)
        or bool(cfg_q_reason)
        or raw_vs_pm_gap > eff_pm_gap
        or (has_sharp and raw_vs_sharp_gap > eff_sharp_gap)
    )

    if is_quarantined:
        signal = "CHECK INJURY"
        signal_rank = 0
        reason = (
            explicit_q_reason
            or cfg_q_reason
            or (
                f"Model ({raw_model*100:.1f}%) vs Sharp ({float(sharp_prob)*100:.1f}%) gap {raw_vs_sharp_gap:.1f}%"
                if (has_sharp and raw_vs_sharp_gap > eff_sharp_gap)
                else f"Model ({raw_model*100:.1f}%) vs PM Mid ({pm_mid*100:.1f}%) gap {raw_vs_pm_gap:.1f}%"
            )
        )
    elif has_sharp and (sharp_edge_c is not None and sharp_edge_c > 0.0) and model_edge_c > 0.0:
        signal = "GOLD: MODEL+SHARP"
        signal_rank = 3
        reason = f"Both Model ({raw_model*100:.1f}%) & Pinnacle ({float(sharp_prob)*100:.1f}%) beat {ask*100:.1f}c Ask"
    elif has_sharp and (sharp_edge_c is not None and sharp_edge_c >= 0.5) and raw_vs_sharp_gap <= 6.0:
        signal = "SHARP VALUE"
        signal_rank = 2
        reason = f"Pinnacle ({float(sharp_prob)*100:.1f}%) beats {ask*100:.1f}c Ask; Model agrees within {raw_vs_sharp_gap:.1f}%"
    elif has_sharp and model_edge_c > 1.5 and (float(sharp_prob) >= ask - 0.015):
        signal = "MODEL+SHARP LEAN"
        signal_rank = 2
        reason = f"Model ({raw_model*100:.1f}%) sees edge & Pinnacle ({float(sharp_prob)*100:.1f}%) is supportive"
    else:
        signal = "MODEL ONLY" if not has_sharp else "MODEL EDGE"
        signal_rank = 1
        reason = (
            f"Model ({raw_model*100:.1f}%) vs PM ({ask*100:.1f}c); awaiting sharp consensus"
            if not has_sharp
            else f"Model ({raw_model*100:.1f}%) leads Pinnacle ({float(sharp_prob)*100:.1f}%)"
        )

    # 4. Order-Book Fill Probability & Unified 0-100 Value Score
    maker_only_spread = bool(rec.get("maker_only_spread", False))
    mkt_vol_usd = _safe_float(rec.get("market_volume_usd"))
    oi_usd = _safe_float(rec.get("open_interest_usd"))
    top_ask_usd = _safe_float(rec.get("top_ask_usd"))
    top_bid_usd = _safe_float(rec.get("top_bid_usd"))
    queue_ahead_usd = _safe_float(rec.get("queue_ahead_usd"))
    book_obi = _safe_float(rec.get("book_obi"))
    side_u = str(rec.get("side") or "YES").upper()
    side_obi = (float(book_obi) if side_u == "YES" else -float(book_obi)) if book_obi is not None else 0.0
    fill_info = estimate_maker_fill_prob(
        side_bid=_safe_float(rec.get("side_bid")),
        side_ask=ask,
        maker_price=maker_bid,
        spread_cents=spread_c,
        market_volume_usd=mkt_vol_usd,
        open_interest_usd=oi_usd,
        top3_book_depth_usd=depth_usd,
        top_ask_usd=top_ask_usd,
        queue_ahead_usd=queue_ahead_usd,
        side_obi=side_obi,
        hours_to_start=_hours_to_start(rec),
    )
    maker_fill_prob = float(fill_info["maker_fill_prob"])
    fill_adj_maker_ev = round(maker_fill_prob * maker_ev_pct, 2)
    fill_adj_maker_edge_c = round(maker_fill_prob * (combined_prob - maker_bid) * 100.0, 2)
    low_vol_pen = 0.0
    if mkt_vol_usd is not None and mkt_vol_usd < 500.0:
        low_vol_pen = 12.0 if mkt_vol_usd < 150.0 else 6.0
    if top_ask_usd is not None and top_ask_usd < 50.0:
        low_vol_pen += 5.0

    if is_quarantined or (
        taker_ev_pct <= 0.0 and not (maker_only_spread and maker_ev_pct >= 5.0 and maker_fill_prob >= 0.25 and fill_adj_maker_ev >= 2.0)
    ):
        value_score = 0.0
    else:
        ev_pts = min(40.0, max(0.0, taker_ev_pct) * 5.0) if not maker_only_spread else min(28.0, max(0.0, fill_adj_maker_ev) * 3.0)
        maker_pts = min(15.0, max(0.0, fill_adj_maker_ev) * 1.4)
        agree_pts = 25.0 if signal == "GOLD: MODEL+SHARP" else (16.0 if signal_rank == 2 else 6.0)
        sharp_bonus = min(12.0, max(0.0, (sharp_edge_c or 0.0) * 3.0)) if has_sharp else 0.0
        kp_bonus = 4.0 if kenpom_used else 0.0
        liq_pts = 5.0 if depth_usd >= 5000 else (3.0 if depth_usd >= 1000 else (1.0 if depth_usd >= 400 else 0.0))
        spread_pen = 0.0 if maker_only_spread else max(0.0, (spread_c - 2.0) * 3.0)
        gap_pen = max(0.0, (raw_vs_sharp_gap - 6.0) * 2.0) if has_sharp else max(0.0, (raw_vs_pm_gap - 9.0) * 1.5)
        value_score = round(min(100.0, max(1.0, ev_pts + maker_pts + agree_pts + sharp_bonus + kp_bonus + liq_pts - spread_pen - gap_pen - low_vol_pen)), 1)

    # Standard 0.25x Kelly unit recommendation (1.0u = 1% bankroll baseline; capped at 3.0u)
    k_price = maker_bid if maker_only_spread else ask
    k_theta = 0.0 if maker_only_spread else theta
    k_frac = 0.0 if is_quarantined else polymarket_us_kelly(combined_prob, k_price, theta=k_theta, fraction=0.25)
    k_capped = min(0.03, k_frac)
    if is_quarantined:
        rec_units = 0.0
    elif signal == "GOLD: MODEL+SHARP" and taker_ev_pct >= 5.0:
        rec_units = 2.0
    elif signal == "GOLD: MODEL+SHARP" or taker_ev_pct >= 5.0:
        rec_units = 1.5
    elif taker_ev_pct >= 3.0 or (maker_only_spread and fill_adj_maker_ev >= 4.0):
        rec_units = 1.0
    else:
        rec_units = 0.5

    away = str(rec.get("away_team") or "")
    home = str(rec.get("home_team") or "")
    matchup = f"{away} @ {home}" if away and home else str(rec.get("event_slug") or "")
    sim_a = _safe_float(rec.get("sim_away_score"))
    sim_h = _safe_float(rec.get("sim_home_score"))
    proj_mean = _safe_float(rec.get("proj_mean"))
    opp_mult = _safe_float(rec.get("opp_mult"))
    opp_team = str(rec.get("opp_team") or "")
    if sim_a is not None and sim_h is not None:
        proj_str = f"{sim_a:.1f}-{sim_h:.1f}"
    elif proj_mean is not None:
        opp_part = f" vs {opp_team} {opp_mult:.2f}x" if (opp_team and opp_mult is not None) else ""
        proj_str = f"Proj {proj_mean:.1f}{opp_part}"
    else:
        proj_str = str(rec.get("proj_str") or "")

    proj_cmp = compute_projection_vs_line(rec)
    return {
        "trade_id": rec.get("trade_id"),
        "sport": sport,
        "model_version": rec.get("model_version"),
        "event_slug": rec.get("event_slug"),
        "event_date": str(rec.get("event_date") or ""),
        "start_time": str(rec.get("start_time") or ""),
        "market_slug": rec.get("market_slug"),
        "market_type": rec.get("market_type") or rec.get("prop_type") or "",
        "line": _safe_float(rec.get("line")),
        "matchup": matchup,
        "away_team": away,
        "home_team": home,
        "side": rec.get("side"),
        "selection": rec.get("selection"),
        "price_paid": round(ask, 4),
        "side_bid": round(side_bid_live, 4) if side_bid_live is not None else _safe_float(rec.get("side_bid")),
        "maker_bid_price": round(maker_bid, 4),
        "effective_cost": round(eff_cost, 4),
        "spread_cents": round(spread_c, 2),
        "maker_only_spread": maker_only_spread,
        "top3_book_depth_usd": round(depth_usd, 2),
        "top_ask_usd": round(top_ask_usd, 2) if top_ask_usd is not None else None,
        "top_bid_usd": round(top_bid_usd, 2) if top_bid_usd is not None else None,
        "queue_ahead_usd": round(queue_ahead_usd, 2) if queue_ahead_usd is not None else None,
        "book_obi": round(book_obi, 4) if book_obi is not None else None,
        "shares_traded": _safe_float(rec.get("shares_traded")),
        "market_volume_usd": round(mkt_vol_usd, 2) if mkt_vol_usd is not None else None,
        "open_interest_usd": round(oi_usd, 2) if oi_usd is not None else None,
        "last_trade_utc": rec.get("last_trade_utc"),
        "maker_fill_prob": maker_fill_prob,
        "fill_prob_label": fill_info["fill_prob_label"],
        "fill_adj_maker_ev_pct": fill_adj_maker_ev,
        "fill_adj_maker_edge_cents": fill_adj_maker_edge_c,
        "is_front_of_queue": fill_info["is_front_of_queue"],
        "effective_queue_ahead_usd": fill_info["effective_queue_ahead_usd"],
        "thin_ask_warning": fill_info["thin_ask_warning"],
        "book_quality": fill_info["book_quality"],
        "raw_model_prob": round(raw_model, 4),
        "sharp_prob": round(float(sharp_prob), 4) if has_sharp else None,
        "sharp_books": rec.get("sharp_books") or [],
        "sharp_has_tier1": has_tier1,
        "kenpom_used": kenpom_used,
        "anchor_source": str(rec.get("anchor_source") or ("KenPom" if kenpom_used else "")),
        "pregame_notes": str(rec.get("pregame_notes") or rec.get("override_notes") or ""),
        "combined_prob": round(combined_prob, 4),
        "combined_edge_cents": round(combined_edge_c, 2),
        "model_edge_cents": round(model_edge_c, 2),
        "sharp_edge_cents": round(sharp_edge_c, 2) if sharp_edge_c is not None else None,
        "fee_adj_ev_pct": round(taker_ev_pct, 2),
        "maker_ev_pct": round(maker_ev_pct, 2),
        "signal": signal,
        "signal_rank": signal_rank,
        "value_score": value_score,
        "kelly_pct": round(k_capped * 100.0, 2),
        "rec_units": rec_units,
        "sim_away_score": sim_a,
        "sim_home_score": sim_h,
        "proj_score": proj_str,
        "proj_value": proj_cmp["proj_value"],
        "proj_line": proj_cmp["proj_line"],
        "proj_gap": proj_cmp["proj_gap"],
        "proj_vs_line": proj_cmp["proj_vs_line"],
        "proj_display": proj_cmp["proj_display"],
        "reason": reason,
        "confidence_tier": "CHECK INJURY" if is_quarantined else ("A+ (Strong)" if value_score >= 65 else ("A (Solid)" if value_score >= 45 else "B (Lean)")),
        "tick": _safe_float(rec.get("tick"), 0.01) or 0.01,
        "min_qty": _safe_float(rec.get("min_qty"), 0.01) or 0.01,
        "snapshot_utc": price_ts or rec.get("snapshot_utc"),
        "live_quote_utc": price_ts or rec.get("snapshot_utc"),
        "entry_snapshot_utc": rec.get("snapshot_utc"),
    }


def rank_best_value_bets(
    records: Sequence[dict[str, Any]],
    *,
    balance_usd: float = 500.0,
    sizing_mode: str = "units",
    unit_pct: float = 2.0,
    min_ev_pct: float = 2.0,
    include_quarantined: bool = False,
    only_sharp_confirmed: bool = False,
    date_filter: str | None = None,
    exclude_started: bool = False,
    now_utc: datetime | None = None,
    top_n: int = 20,
) -> list[dict[str, Any]]:
    """Score, filter, size, and rank the best combined Model + Pinnacle value bets across all sports."""
    scored: list[dict[str, Any]] = []
    for r in records:
        if exclude_started and not is_upcoming_play(r, now_utc=now_utc):
            continue
        if date_filter and str(r.get("event_date") or "")[:10] != date_filter[:10]:
            continue
        item = score_best_value_play(r)
        if not include_quarantined and item["signal"] == "CHECK INJURY":
            continue
        if only_sharp_confirmed and item["signal_rank"] < 2:
            continue
        if (
            item["signal"] != "CHECK INJURY"
            and item["fee_adj_ev_pct"] < min_ev_pct
            and not (item.get("maker_only_spread") and item["maker_ev_pct"] >= 5.0 and item.get("maker_fill_prob", 0.0) >= 0.25 and item.get("fill_adj_maker_ev_pct", 0.0) >= 2.0)
        ):
            continue
        scored.append(item)

    scored.sort(key=lambda x: (-x["signal_rank"], -x["value_score"], -x["fee_adj_ev_pct"]))
    ranked = scored[:top_n]

    # Attach exact dollar & contract sizing for the user's chosen balance & sizing mode
    if sizing_mode in {"slate", "game"} and balance_usd > 0:
        clean = [x for x in ranked if x["signal"] != "CHECK INJURY"]
        alloc_input = [
            {
                "market_slug": x["market_slug"],
                "event_slug": x["event_slug"],
                "sport": x["sport"],
                "selection": x["selection"],
                "side": x["side"],
                "price_paid": x["price_paid"],
                "blended_prob": x["combined_prob"],
                "fee_adj_ev_pct": x["fee_adj_ev_pct"],
                "confidence_tier": x["confidence_tier"],
                "tick": x["tick"],
                "min_qty": x["min_qty"],
            }
            for x in clean
        ]
        alloc = allocate_budget_across_plays(alloc_input, total_budget_usd=balance_usd, mode=sizing_mode) if alloc_input else []
        alloc_by_slug = {(a["slug"], a["side"]): a for a in alloc}
        unit_usd = max(0.01, balance_usd * (unit_pct / 100.0))
        for i, x in enumerate(ranked, start=1):
            x["rank"] = i
            a = alloc_by_slug.get((x["market_slug"], x["side"]))
            stake = float(a.get("max_usd_per_order", 0.0)) if a else 0.0
            qty = int(a.get("max_contracts", 0)) if a else 0
            x["stake_usd"] = round(stake, 2)
            x["est_contracts"] = qty
            x["units_sized"] = round(stake / unit_usd, 2) if stake > 0 else 0.0
    else:
        unit_usd = max(0.0, balance_usd * (unit_pct / 100.0))
        for i, x in enumerate(ranked, start=1):
            x["rank"] = i
            stake = round(unit_usd * x["rec_units"], 2)
            x["stake_usd"] = stake
            x["est_contracts"] = int(stake / x["effective_cost"]) if (stake > 0 and x["effective_cost"] > 0) else 0
            x["units_sized"] = x["rec_units"]

    return ranked


def score_pure_model_play(
    rec: dict[str, Any],
    *,
    theta: float = DEFAULT_TAKER_FEE_THETA,
    lineup_warn_gap_pct: float = 12.0,
) -> dict[str, Any]:
    """Score a play using ONLY our independent prediction model probability vs. Polymarket US + taker fee.

    Zero Pinnacle / sportsbook probability is blended into fair value.
    """
    sport = str(rec.get("sport") or "").upper()
    side = str(rec.get("side") or "YES").upper()
    tick = _safe_float(rec.get("tick"), 0.01) or 0.01
    ask = _safe_float(rec.get("price_paid"), 0.5) or 0.5
    maker_bid = _safe_float(rec.get("maker_bid_price"), ask) or ask
    pm_mid = _safe_float(rec.get("market_mid_prob"), ask) or ask
    spread_c = _safe_float(rec.get("spread_cents"), 2.0) or 2.0
    price_ts = str(rec.get("snapshot_utc") or "")

    # Prefer fresher live Polymarket BBO if CLV loop captured newer quotes
    c_bid = _safe_float(rec.get("closing_yes_bid"))
    c_ask = _safe_float(rec.get("closing_yes_ask"))
    c_ts = str(rec.get("closing_captured_utc") or "")
    if c_bid is not None and c_ask is not None and 0.02 <= c_bid < c_ask <= 0.98 and c_ts >= price_ts:
        if side == "YES":
            side_bid, ask = c_bid, c_ask
            pm_mid = 0.5 * (c_bid + c_ask)
        else:
            side_bid, ask = round(1.0 - c_ask, 4), round(1.0 - c_bid, 4)
            pm_mid = round(1.0 - 0.5 * (c_bid + c_ask), 4)
        maker_bid = round(side_bid + tick, 4) if (side_bid + tick) < (ask - 1e-6) else round(side_bid, 4)
        spread_c = round((c_ask - c_bid) * 100.0, 2)
        price_ts = c_ts

    model_prob = _safe_float(rec.get("raw_model_prob"), _safe_float(rec.get("blended_prob"), pm_mid)) or pm_mid
    model_unc = _safe_float(rec.get("model_uncertainty"), 0.025) or 0.025
    model_unc = max(0.005, min(0.15, float(model_unc)))
    kenpom_used = bool(rec.get("kenpom_used", False))
    depth_usd = _safe_float(rec.get("top3_book_depth_usd"), 0.0) or 0.0
    maker_only_spread = bool(rec.get("maker_only_spread", False))

    taker_ev_pct, fee_c = polymarket_us_fee_adj_ev_pct(model_prob, ask, theta=theta)
    maker_ev_pct, _ = polymarket_us_fee_adj_ev_pct(model_prob, maker_bid, theta=0.0)
    eff_cost = round(ask + fee_c, 4)
    taker_edge_c = (model_prob - eff_cost) * 100.0
    maker_edge_c = (model_prob - maker_bid) * 100.0
    pm_gap_pct = abs(model_prob - pm_mid) * 100.0
    lineup_check = pm_gap_pct > lineup_warn_gap_pct

    # Uncertainty-adjusted probability of positive edge: P(p > eff_cost | model_prob, model_unc)
    import math as _math

    eval_cost = maker_bid if maker_only_spread else eff_cost
    z_edge = (model_prob - eval_cost) / max(0.005, model_unc)
    prob_edge_pos = round(0.5 * (1.0 + _math.erf(z_edge / _math.sqrt(2.0))), 4)
    # Uncertainty hurdle (deep-research-report_(1).md: edge > edge_floor + uncertainty_k * sigma)
    unc_hurdle_c = round(0.50 * model_unc * 100.0, 2)
    edge_net_unc_c = round((maker_edge_c if maker_only_spread else taker_edge_c) - unc_hurdle_c, 2)

    # Order-book fill probability & volume-adjusted Maker EV
    mkt_vol_usd = _safe_float(rec.get("market_volume_usd"))
    oi_usd = _safe_float(rec.get("open_interest_usd"))
    top_ask_usd = _safe_float(rec.get("top_ask_usd"))
    top_bid_usd = _safe_float(rec.get("top_bid_usd"))
    queue_ahead_usd = _safe_float(rec.get("queue_ahead_usd"))
    book_obi = _safe_float(rec.get("book_obi"))
    side_obi = (float(book_obi) if side == "YES" else -float(book_obi)) if book_obi is not None else 0.0
    side_bid_val = _safe_float(rec.get("side_bid"))
    fill_info = estimate_maker_fill_prob(
        side_bid=side_bid_val,
        side_ask=ask,
        maker_price=maker_bid,
        spread_cents=spread_c,
        market_volume_usd=mkt_vol_usd,
        open_interest_usd=oi_usd,
        top3_book_depth_usd=depth_usd,
        top_ask_usd=top_ask_usd,
        queue_ahead_usd=queue_ahead_usd,
        side_obi=side_obi,
        hours_to_start=_hours_to_start(rec),
    )
    maker_fill_prob = float(fill_info["maker_fill_prob"])
    fill_adj_maker_ev = round(maker_fill_prob * maker_ev_pct, 2)
    fill_adj_maker_edge_c = round(maker_fill_prob * maker_edge_c, 2)
    low_vol_pen = 0.0
    if mkt_vol_usd is not None and mkt_vol_usd < 500.0:
        low_vol_pen = 14.0 if mkt_vol_usd < 150.0 else 7.0
    if top_ask_usd is not None and top_ask_usd < 50.0:
        low_vol_pen += 6.0

    if taker_ev_pct >= 6.0 and prob_edge_pos >= 0.72 and not maker_only_spread:
        signal = "STRONG MODEL"
        signal_rank = 3
    elif taker_ev_pct >= 2.0 and prob_edge_pos >= 0.60 and not maker_only_spread:
        signal = "MODEL +EV"
        signal_rank = 2
    else:
        signal = "MAKER +EV"
        signal_rank = 1

    ev_pts = min(55.0, max(0.0, taker_ev_pct) * 4.5) if not maker_only_spread else min(40.0, max(0.0, fill_adj_maker_ev) * 3.0)
    maker_pts = min(20.0, max(0.0, fill_adj_maker_ev) * 1.6)
    liq_pts = 10.0 if depth_usd >= 5000 else (6.0 if depth_usd >= 1000 else (3.0 if depth_usd >= 400 else 0.0))
    kp_pts = 5.0 if kenpom_used else 0.0
    spread_pen = 0.0 if maker_only_spread else max(0.0, (spread_c - 2.0) * 2.5)
    gap_pen = max(0.0, (pm_gap_pct - lineup_warn_gap_pct) * 2.0)
    unc_pen = max(0.0, (model_unc - 0.025) * 250.0)
    value_score = round(min(100.0, max(1.0, ev_pts + maker_pts + liq_pts + kp_pts - spread_pen - gap_pen - unc_pen - low_vol_pen)), 1)

    # Uncertainty-shrunk fractional Kelly (shrinks stake smoothly as pillar dispersion rises)
    k_price = maker_bid if maker_only_spread else ask
    k_theta = 0.0 if maker_only_spread else theta
    k_unc_mult = 1.0 / (1.0 + (model_unc / 0.035) ** 2)
    k_frac = polymarket_us_kelly(model_prob, k_price, theta=k_theta, fraction=0.25 * k_unc_mult)
    k_capped = min(0.03, k_frac)
    rec_units = 2.0 if (taker_ev_pct >= 8.0 and prob_edge_pos >= 0.78) else (1.5 if (taker_ev_pct >= 5.0 and prob_edge_pos >= 0.68) else (1.0 if taker_ev_pct >= 2.5 else 0.5))

    away = str(rec.get("away_team") or "")
    home = str(rec.get("home_team") or "")
    matchup = f"{away} @ {home}" if away and home else str(rec.get("event_slug") or "")
    sim_a = _safe_float(rec.get("sim_away_score"))
    sim_h = _safe_float(rec.get("sim_home_score"))
    proj_mean = _safe_float(rec.get("proj_mean"))
    opp_mult = _safe_float(rec.get("opp_mult"))
    opp_team = str(rec.get("opp_team") or "")
    if sim_a is not None and sim_h is not None:
        proj_str = f"{sim_a:.1f}-{sim_h:.1f}"
    elif proj_mean is not None:
        opp_part = f" vs {opp_team} {opp_mult:.2f}x" if (opp_team and opp_mult is not None) else ""
        proj_str = f"Proj {proj_mean:.1f}{opp_part}"
    else:
        proj_str = str(rec.get("proj_str") or "")

    vol_note = f" | Vol ${mkt_vol_usd:,.0f}" if mkt_vol_usd is not None else ""
    reason = (
        f"Pure model {model_prob*100:.1f}% (±{model_unc*100:.1f}% | P(+edge)={prob_edge_pos*100:.0f}%) "
        f"vs PM Ask {ask*100:.1f}c (+{fee_c*100:.2f}c fee = {eff_cost*100:.2f}c) | "
        f"Maker {maker_bid*100:.1f}c (~{maker_fill_prob*100:.0f}% fill → {fill_adj_maker_ev:+.1f}% E[EV]){vol_note}"
    )

    # Separate unblended Pinnacle / Tier-1 sharp reference (NEVER mixed into model_prob or Model EV)
    pin_prob = _safe_float(rec.get("pinnacle_prob"))
    pin_source: str | None = "Pinnacle" if pin_prob is not None else None
    if pin_prob is None:
        shp_p = _safe_float(rec.get("sharp_prob"))
        bks = [str(b).lower() for b in (rec.get("sharp_books") or [])]
        if shp_p is not None and ("pinnacle" in bks or bool(rec.get("sharp_has_tier1", False))):
            pin_prob = shp_p
            pin_source = "Pinnacle" if "pinnacle" in bks else "Sharp"
    pin_taker_ev = None
    pin_maker_ev = None
    if pin_prob is not None:
        pt_ev, _ = polymarket_us_fee_adj_ev_pct(pin_prob, ask, theta=theta)
        pm_ev, _ = polymarket_us_fee_adj_ev_pct(pin_prob, maker_bid, theta=0.0)
        pin_taker_ev = round(pt_ev, 2)
        pin_maker_ev = round(pm_ev, 2)

    proj_cmp = compute_projection_vs_line(rec)
    return {
        "source": "pure_model",
        "trade_id": rec.get("trade_id"),
        "sport": sport,
        "model_version": rec.get("model_version"),
        "event_slug": rec.get("event_slug"),
        "event_date": str(rec.get("event_date") or ""),
        "start_time": str(rec.get("start_time") or ""),
        "market_slug": rec.get("market_slug"),
        "market_type": rec.get("market_type") or rec.get("prop_type") or "",
        "line": _safe_float(rec.get("line")),
        "matchup": matchup,
        "away_team": away,
        "home_team": home,
        "side": rec.get("side"),
        "selection": rec.get("selection"),
        "price_paid": round(ask, 4),
        "side_bid": round(side_bid_val, 4) if side_bid_val is not None else None,
        "fee_per_contract": round(fee_c, 5),
        "maker_bid_price": round(maker_bid, 4),
        "effective_cost": eff_cost,
        "market_mid_prob": round(pm_mid, 4),
        "spread_cents": round(spread_c, 2),
        "maker_only_spread": maker_only_spread,
        "top3_book_depth_usd": round(depth_usd, 2),
        "top_ask_usd": round(top_ask_usd, 2) if top_ask_usd is not None else None,
        "top_bid_usd": round(top_bid_usd, 2) if top_bid_usd is not None else None,
        "queue_ahead_usd": round(queue_ahead_usd, 2) if queue_ahead_usd is not None else None,
        "book_obi": round(book_obi, 4) if book_obi is not None else None,
        "shares_traded": _safe_float(rec.get("shares_traded")),
        "market_volume_usd": round(mkt_vol_usd, 2) if mkt_vol_usd is not None else None,
        "open_interest_usd": round(oi_usd, 2) if oi_usd is not None else None,
        "last_trade_utc": rec.get("last_trade_utc"),
        "maker_fill_prob": maker_fill_prob,
        "fill_prob_label": fill_info["fill_prob_label"],
        "fill_adj_maker_ev_pct": fill_adj_maker_ev,
        "fill_adj_maker_edge_cents": fill_adj_maker_edge_c,
        "is_front_of_queue": fill_info["is_front_of_queue"],
        "effective_queue_ahead_usd": fill_info["effective_queue_ahead_usd"],
        "thin_ask_warning": fill_info["thin_ask_warning"],
        "book_quality": fill_info["book_quality"],
        "model_prob": round(model_prob, 4),
        "raw_model_prob": round(model_prob, 4),
        "model_uncertainty": round(model_unc, 4),
        "prob_edge_pos": prob_edge_pos,
        "edge_net_unc_cents": edge_net_unc_c,
        "pillar_probs": rec.get("pillar_probs"),
        "combined_prob": round(model_prob, 4),
        "model_edge_cents": round(taker_edge_c, 2),
        "maker_edge_cents": round(maker_edge_c, 2),
        "fee_adj_ev_pct": round(taker_ev_pct, 2),
        "maker_ev_pct": round(maker_ev_pct, 2),
        "pinnacle_prob": round(pin_prob, 4) if pin_prob is not None else None,
        "pinnacle_taker_ev_pct": pin_taker_ev,
        "pinnacle_maker_ev_pct": pin_maker_ev,
        "pinnacle_source": pin_source,
        "pm_gap_pct": round(pm_gap_pct, 2),
        "lineup_check": lineup_check,
        "kenpom_used": kenpom_used,
        "anchor_source": str(rec.get("anchor_source") or ("KenPom" if kenpom_used else "")),
        "pregame_notes": str(rec.get("pregame_notes") or rec.get("override_notes") or ""),
        "signal": signal,
        "signal_rank": signal_rank,
        "value_score": value_score,
        "kelly_pct": round(k_capped * 100.0, 2),
        "rec_units": rec_units,
        "sim_away_score": sim_a,
        "sim_home_score": sim_h,
        "proj_score": proj_str,
        "proj_value": proj_cmp["proj_value"],
        "proj_line": proj_cmp["proj_line"],
        "proj_gap": proj_cmp["proj_gap"],
        "proj_vs_line": proj_cmp["proj_vs_line"],
        "proj_display": proj_cmp["proj_display"],
        "reason": reason,
        "tick": tick,
        "min_qty": _safe_float(rec.get("min_qty"), 0.01) or 0.01,
        "snapshot_utc": price_ts or rec.get("snapshot_utc"),
    }


def rank_pure_model_plays(
    records: Sequence[dict[str, Any]],
    *,
    min_taker_ev_pct: float = 1.0,
    max_pm_gap_pct: float = 12.0,
    min_edge_net_unc_cents: float = 0.0,
    exclude_injury_flagged: bool = True,
    date_filter: str | None = None,
    exclude_started: bool = True,
    dedupe_per_game_market: bool = True,
    now_utc: datetime | None = None,
    top_n: int = 80,
) -> list[dict[str, Any]]:
    """Rank upcoming plays using ONLY our prediction model vs. Polymarket US + taker fee.

    Filters out >12% market-divergence, CHECK INJURY outliers, and plays whose edge does not
    clear the pillar-dispersion uncertainty hurdle (`edge > edge_floor + 0.5 * sigma`).
    When active production model records exist for a sport, retired older model versions
    for that sport are automatically suppressed.
    """
    active_vers = _active_model_versions()
    sports_with_active: set[str] = set()
    for r in records:
        sp = str(r.get("sport") or "").upper()
        mv = str(r.get("model_version") or "").strip()
        if sp and mv and mv == active_vers.get(sp):
            sports_with_active.add(sp)

    scored: list[dict[str, Any]] = []
    for r in records:
        if exclude_started and not is_upcoming_play(r, now_utc=now_utc):
            continue
        if date_filter and str(r.get("event_date") or "")[:10] != date_filter[:10]:
            continue
        sp_r = str(r.get("sport") or "").upper()
        mv_r = str(r.get("model_version") or "").strip()
        if sp_r in sports_with_active and mv_r and mv_r != active_vers.get(sp_r):
            continue
        if exclude_injury_flagged and str(r.get("confidence_tier") or "") == "CHECK INJURY":
            continue
        item = score_pure_model_play(r)
        if item["pm_gap_pct"] > max_pm_gap_pct:
            continue
        if item["edge_net_unc_cents"] < min_edge_net_unc_cents:
            continue
        if (
            item["fee_adj_ev_pct"] < min_taker_ev_pct
            and not (item.get("maker_only_spread") and item["maker_ev_pct"] >= 5.0 and item.get("maker_fill_prob", 0.0) >= 0.25 and item.get("fill_adj_maker_ev_pct", 0.0) >= 2.0)
        ):
            continue
        scored.append(item)

    scored.sort(key=lambda x: (-x["signal_rank"], -x["fee_adj_ev_pct"], -x["value_score"]))

    if dedupe_per_game_market:
        deduped: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for b in scored:
            sp = str(b.get("sport") or "").upper()
            if sp != "NFL_PROPS":
                gk = (str(b.get("event_slug") or b.get("matchup") or ""), str(b.get("market_type") or ""))
                if gk[0] and gk[1] and gk in seen:
                    continue
                seen.add(gk)
            deduped.append(b)
        scored = deduped

    ranked = scored[:top_n]
    for i, x in enumerate(ranked, start=1):
        x["rank"] = i
    return ranked


def format_best_value_board(
    plays: Sequence[dict[str, Any]],
    *,
    balance_usd: float = 500.0,
    sizing_mode: str = "units",
    unit_pct: float = 2.0,
) -> str:
    """Format a clean, scannable Best Value Bets table combining Prediction Model + Pinnacle Sharp."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    mode_lbl = (
        f"Full-Balance {sizing_mode.upper()} (${balance_usd:,.2f})"
        if sizing_mode in {"slate", "game"}
        else f"Unit Ladder (${balance_usd:,.2f}, 1.0u={unit_pct:.1f}% = ${balance_usd*unit_pct/100.0:.2f})"
    )
    if not plays:
        return f"BEST VALUE BETS (Model + Pinnacle Combined) @ {now_utc} | {mode_lbl}\nNo clean plays met the current filter."

    header = [
        f"\nBEST VALUE BETS (Prediction Model + Pinnacle Sharp Combined) @ {now_utc}",
        f"Sizing: {mode_lbl} | Strictly Read-Only (Zero Orders)",
        "=" * 134,
        f"{'#':>2} {'SCORE':>5} {'SIGNAL':<17} {'SPT':<6} {'DATE':<5} {'MATCHUP':<16} {'BET':<24} {'ASK':>6} {'MOD%':>6} {'SHP%':>6} {'CMB%':>6} {'EV%':>7} {'MKR%':>7} {'STAKE':>8}",
        "-" * 134,
    ]
    rows: list[str] = []
    tot_stake = 0.0
    for p in plays:
        tot_stake += float(p.get("stake_usd", 0.0))
        shp_str = f"{p['sharp_prob']*100:>5.1f}%" if p.get("sharp_prob") is not None else "   n/a"
        dt_short = str(p.get("event_date") or "")[5:10]
        rows.append(
            f"{p.get('rank', 0):>2} {p['value_score']:>5.1f} {p['signal']:<17} {p['sport']:<6} {dt_short:<5} "
            f"{p['matchup'][:16]:<16} {p['selection'][:24]:<24} "
            f"{p['price_paid']*100:>5.1f}c {p['raw_model_prob']*100:>5.1f}% {shp_str:>6} {p['combined_prob']*100:>5.1f}% "
            f"{p['fee_adj_ev_pct']:>+6.2f}% {p['maker_ev_pct']:>+6.1f}% ${p.get('stake_usd', 0.0):>7.2f}"
        )
        proj_txt = f"Sim {p['proj_score']} | " if p.get("proj_score") else ""
        kp_txt = "[KenPom] " if p.get("kenpom_used") else ""
        rows.append(
            f"   -> {kp_txt}{proj_txt}{p['reason']} | Maker Bid {p['maker_bid_price']*100:.1f}c | Depth ${p['top3_book_depth_usd']:,.0f} | slug={p['market_slug']}"
        )

    footer = [
        "-" * 134,
        f"Showing {len(plays)} ranked plays | Total Suggested Stake: ${tot_stake:,.2f} | Always verify final lineup/weather before placing any order.",
    ]
    return "\n".join(header + rows + footer)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Unified Best Value Bets (Prediction Model + Pinnacle Sharp Combined)")
    parser.add_argument("--sports", nargs="*", default=None, help="Filter sports (e.g. NBA NHL NCAAB NFL NFL_PROPS)")
    parser.add_argument("--scan", action="store_true", help="Refresh live read-only Polymarket US + Pinnacle snapshots first")
    parser.add_argument("--balance", type=float, default=500.0, help="Account balance in USD for sizing (default 500)")
    parser.add_argument("--mode", choices=["units", "slate", "game"], default="units", help="Sizing mode: units, slate, or game")
    parser.add_argument("--unit-pct", type=float, default=2.0, help="Percent of balance per 1.0u in units mode (default 2.0)")
    parser.add_argument("--min-ev", type=float, default=2.0, help="Minimum combined fee-adjusted Taker EV%% (default 2.0)")
    parser.add_argument("--date", type=str, default=None, help="Optional YYYY-MM-DD filter (e.g. 2026-12-14)")
    parser.add_argument("--sharp-only", action="store_true", help="Only show plays confirmed by Pinnacle/Sharp consensus")
    parser.add_argument("--include-quarantined", action="store_true", help="Include CHECK INJURY plays at $0")
    parser.add_argument("--top", type=int, default=15, help="Max plays to display")
    args = parser.parse_args(argv)

    if args.scan:
        scan_sports = [s.upper() for s in args.sports if s.upper() in SUPPORTED_SPORTS] if args.sports else list(SUPPORTED_SPORTS)
        for sp in scan_sports:
            run_paper_snapshot(sp, ledger_path=default_ledger_path(sp), top_n=10)
        want_props = (not args.sports) or any(s.upper() in {"NFL", "NFL_PROPS"} for s in args.sports)
        if want_props:
            run_nfl_props_snapshot(ledger_path=DEFAULT_PROPS_LEDGER, top_n=12)

    records = _load_all_pending_records(sports=args.sports)
    plays = rank_best_value_bets(
        records,
        balance_usd=args.balance,
        sizing_mode=args.mode,
        unit_pct=args.unit_pct,
        min_ev_pct=args.min_ev,
        include_quarantined=args.include_quarantined,
        only_sharp_confirmed=args.sharp_only,
        date_filter=args.date,
        exclude_started=(args.date is None),
        top_n=args.top,
    )
    print(format_best_value_board(plays, balance_usd=args.balance, sizing_mode=args.mode, unit_pct=args.unit_pct))


if __name__ == "__main__":
    main()
