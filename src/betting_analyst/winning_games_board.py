"""Build the single-winning-model-per-sport Games board from live caches.

Replaces the legacy 3-model Codex / old Antigravity / Claude comparison payload
served by `/api/comparison` so the Games tab displays strictly the 5 active
6-year (2021-2026) validated models (`ncaab_6yr`, `nba_6yr`, `nhl_6yr`,
`nfl_6yr`, `ncaaf_6yr`) with exact shrunk probabilities matching `paper_tracking.py`.

Read-only: never places orders or mutates production ledgers.
"""
from __future__ import annotations

import json
import pathlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from betting_analyst.paper_tracking import (
    _V8_NBA_TEAM_TO_CODE,
    _V8_NFL_TEAM_TO_CODE,
    _V8_NHL_TEAM_TO_CODE,
    _V10_NCAAB_MAX_ABS_SPREAD,
    _V10_NCAAB_MIN_PRIOR_GAMES,
    _V10_NCAAB_PIN_BLEND_WEIGHT,
    _V12_NBA_MAX_TOTAL_TAIL,
    _V12_NBA_MIN_PRIOR_GAMES_TOTAL,
    _V12_NBA_PIN_BLEND_WEIGHT,
    _float_or_none,
    _load_fresh_nba_pinnacle_totals_by_codes,
    _load_fresh_ncaab_pinnacle_consensus,
    _lookup_nba_pinnacle_over_prob,
    _lookup_ncaab_pinnacle_home_prob,
    _nfl_empirical_home_cover_prob,
    _norm_cdf,
    _v4_side_matches,
    _v7_team_side_matches,
    _v8_logit,
    _v8_norm_pro_code,
    _v8_sigmoid,
    parse_utc,
)

from betting_analyst.verified_model_registry import (
    get_active_production_by_sport,
)

# Populated dynamically from configs/model_registry_v2.json (zero hardcoded active lists).
# Qualified production sports: NBA, NCAAB, NFL; experimental/unvalidated slots marked separately.
ACTIVE_WINNING_MODEL_BY_SPORT: Dict[str, str] = get_active_production_by_sport(
    agent="antigravity",
    include_experimental_slots=True,
)
QUALIFIED_PRODUCTION_MODEL_BY_SPORT: Dict[str, str] = get_active_production_by_sport(
    agent="antigravity",
    include_experimental_slots=False,
)


def _load_json(path: pathlib.Path) -> Optional[Dict[str, Any]]:
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except (OSError, ValueError):
        pass
    return None


def _market_no_midpoint(m: Dict[str, Any]) -> Optional[float]:
    bid = _float_or_none(m.get("bid"))
    ask = _float_or_none(m.get("ask"))
    if bid is not None and ask is not None and 0.01 <= bid <= ask <= 0.99 and (ask - bid) <= 0.10:
        p_yes_mid = 0.5 * (bid + ask)
        return max(0.02, min(0.98, 1.0 - p_yes_mid))
    return None


def _format_nba_context(g: Dict[str, Any]) -> str:
    parts: List[str] = []
    exp_tot = _float_or_none(g.get("v12_exp_total"))
    if exp_tot is not None:
        parts.append(f"Proj total {exp_tot:.1f}")
    delta = _float_or_none(g.get("injury_adj_margin_delta"))
    out_names: List[str] = []
    for side_key, tag in (("away_injuries_applied", "A"), ("home_injuries_applied", "H")):
        for item in (g.get(side_key) or []):
            if not isinstance(item, dict):
                continue
            st = str(item.get("status") or "").lower()
            imp = _float_or_none(item.get("impact_pts")) or 0.0
            if ("out" in st or imp >= 1.5) and item.get("player"):
                out_names.append(f"{item['player']} ({item.get('status', 'Out')})")
    if out_names:
        shown = ", ".join(out_names[:3])
        if len(out_names) > 3:
            shown += f" +{len(out_names) - 3}"
        parts.append(f"Inj: {shown}")
    if delta is not None and abs(delta) >= 0.3:
        parts.append(f"Inj adj {delta:+.1f} pts")
    return " · ".join(parts)


def _format_nhl_context(g: Dict[str, Any], is_late: bool) -> str:
    parts: List[str] = []
    ag = str(g.get("away_goalie_name") or "").strip()
    hg = str(g.get("home_goalie_name") or "").strip()
    if ag.lower().startswith("expected_starter"):
        ag = ""
    if hg.lower().startswith("expected_starter"):
        hg = ""
    ast = str(g.get("away_goalie_status") or "")
    hst = str(g.get("home_goalie_status") or "")
    if ag or hg:
        a_tag = "Conf" if "confirm" in ast.lower() else ("Exp" if ast else "")
        h_tag = "Conf" if "confirm" in hst.lower() else ("Exp" if hst else "")
        a_lbl = f"{ag.split()[-1]}{' (' + a_tag + ')' if a_tag else ''}" if ag else "TBD"
        h_lbl = f"{hg.split()[-1]}{' (' + h_tag + ')' if h_tag else ''}" if hg else "TBD"
        parts.append(f"Goalies: {a_lbl} @ {h_lbl}")
    else:
        parts.append("Goalies pending")
    parts.append("ML only")
    return " · ".join(parts)


def _format_nfl_context(g: Dict[str, Any]) -> str:
    parts: List[str] = []
    pm = _float_or_none(g.get("p_margin") if g.get("p_margin") is not None else g.get("v8_margin"))
    hc = str(g.get("home_code") or "").strip()
    if pm is not None:
        parts.append(f"Proj {hc or 'home'} {pm:+.1f}")
    aq = str(g.get("away_qb_name") or "").strip()
    hq = str(g.get("home_qb_name") or "").strip()
    if aq or hq:
        a_short = aq.split()[-1] if aq else "TBD"
        h_short = hq.split()[-1] if hq else "TBD"
        parts.append(f"QBs: {a_short} @ {h_short}")
    if g.get("is_dome"):
        parts.append("Dome")
    else:
        tf = _float_or_none(g.get("temp_f"))
        wm = _float_or_none(g.get("wind_mph"))
        if tf is not None and wm is not None:
            parts.append(f"{tf:.0f}°F {wm:.0f}mph")
    alerts = g.get("qb_injury_alerts") or []
    if isinstance(alerts, list) and alerts:
        parts.append("QB alert: " + ", ".join(str(x) for x in alerts[:2]))
    parts.append("Spread only")
    return " · ".join(parts)


def _format_ncaab_context(g: Dict[str, Any]) -> str:
    m = _float_or_none(g.get("v8_margin"))
    sig = _float_or_none(g.get("v8_sigma_m"))
    kp = bool(g.get("has_kenpom"))
    parts: List[str] = []
    if m is not None:
        parts.append(f"Proj home {m:+.1f}")
    if sig is not None:
        parts.append(f"σ={sig:.1f}")
    if kp:
        parts.append("KenPom D0")
    return " · ".join(parts)


def _match_ncaab_game(g: Dict[str, Any], ncaab_games: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    g_start = parse_utc(g.get("start"))
    away_a = str(g.get("away") or "")
    home_a = str(g.get("home") or "")
    for cand in ncaab_games:
        c_start = parse_utc(cand.get("scheduled_start_utc"))
        if g_start is not None and c_start is not None:
            if abs((c_start - g_start).total_seconds()) > 18 * 3600:
                continue
        c_home = str(cand.get("home_team") or "")
        c_away = str(cand.get("away_team") or "")
        c_hloc = str(cand.get("home_location") or "")
        c_aloc = str(cand.get("away_location") or "")
        home_ok = (
            _v4_side_matches(home_a, c_hloc, c_hloc, c_home)
            or _v7_team_side_matches("NCAAB", home_a, c_home)
            or _v7_team_side_matches("NCAAB", home_a, c_hloc)
        )
        away_ok = (
            _v4_side_matches(away_a, c_aloc, c_aloc, c_away)
            or _v7_team_side_matches("NCAAB", away_a, c_away)
            or _v7_team_side_matches("NCAAB", away_a, c_aloc)
        )
        if home_ok and away_ok:
            return cand
    return None


def _match_pro_game(
    g: Dict[str, Any],
    pro_games: List[Dict[str, Any]],
    code_table: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    g_start = parse_utc(g.get("start"))
    teams = g.get("teams") if isinstance(g.get("teams"), list) and len(g.get("teams")) == 2 else []
    away_cands = [str(teams[0])] if teams else []
    home_cands = [str(teams[1])] if teams else []
    away_cands.append(str(g.get("away") or ""))
    home_cands.append(str(g.get("home") or ""))
    away_code = next((_v8_norm_pro_code(x, code_table) for x in away_cands if _v8_norm_pro_code(x, code_table)), "")
    home_code = next((_v8_norm_pro_code(x, code_table) for x in home_cands if _v8_norm_pro_code(x, code_table)), "")
    if not away_code or not home_code:
        return None
    for cand in pro_games:
        c_start = parse_utc(cand.get("scheduled_start_utc"))
        if g_start is not None and c_start is not None:
            if abs((c_start - g_start).total_seconds()) > 18 * 3600:
                continue
        ch = _v8_norm_pro_code(str(cand.get("home_code") or cand.get("home_team") or ""), code_table)
        ca = _v8_norm_pro_code(str(cand.get("away_code") or cand.get("away_team") or ""), code_table)
        if ch == home_code and ca == away_code:
            return cand
    return None


def _match_pinnacle_game(
    sport: str,
    g: Dict[str, Any],
    cmap: Dict[Tuple[str, str], Dict[str, Any]],
    known_cfb: Optional[set[str]] = None,
) -> Optional[Dict[str, Any]]:
    g_start = parse_utc(g.get("start"))
    teams = g.get("teams") if isinstance(g.get("teams"), list) and len(g.get("teams")) == 2 else []
    away_names = [x for x in (str(g.get("away") or ""), str(teams[0]) if teams else "") if x]
    home_names = [x for x in (str(g.get("home") or ""), str(teams[1]) if teams else "") if x]
    for (p_away, p_home), info in cmap.items():
        p_start = parse_utc(info.get("commence_time"))
        if g_start is not None and p_start is not None:
            if abs((p_start - g_start).total_seconds()) > 18 * 3600:
                continue
        away_ok = any(_v7_team_side_matches(sport, a, p_away, known_cfb) for a in away_names)
        home_ok = any(_v7_team_side_matches(sport, h, p_home, known_cfb) for h in home_names)
        if away_ok and home_ok:
            return info
    return None


def build_winning_games_board(
    *,
    comparison_path: pathlib.Path,
    cache_dir: pathlib.Path,
    now_dt: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Overlay strictly the 5 active winning models onto the live Games slate."""
    now = now_dt or datetime.now(timezone.utc)
    snap = _load_json(comparison_path)
    if not snap:
        return {
            "games": [],
            "errors": [],
            "generated": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "active_models": dict(ACTIVE_WINNING_MODEL_BY_SPORT),
            "mode": "single_winning_model",
        }

    ncaab_blob = _load_json(cache_dir / "ag_v8_ncaab_predictions.json") or {}
    nba_blob = _load_json(cache_dir / "nba_v8_predictions.json") or {}
    nhl_blob = _load_json(cache_dir / "nhl_v8_predictions.json") or {}
    nfl_blob = _load_json(cache_dir / "nfl_6yr_predictions.json") or {}

    ncaab_games = ncaab_blob.get("games") or []
    nba_games = nba_blob.get("games") or []
    nhl_games = nhl_blob.get("games") or []
    nfl_games = nfl_blob.get("games") or []
    nfl_cfg = nfl_blob.get("config") or {}
    nfl_margin_hist = nfl_cfg.get("margin_hist") if isinstance(nfl_cfg.get("margin_hist"), dict) else None
    nfl_margin_mean = _float_or_none(nfl_cfg.get("margin_mean"))
    nba_cfg_lg_anchor = _float_or_none((nba_blob.get("config") or {}).get("totals_lg_anchor"))
    pin_nba_totals = _load_fresh_nba_pinnacle_totals_by_codes(cache_dir, now)
    pin_ncaab_cmap = _load_fresh_ncaab_pinnacle_consensus(cache_dir, now)

    from betting_analyst.venue_shopping import (
        SPORT_TO_ODDS_API_KEY,
        evaluate_5_venues_for_side,
        fetch_live_venue_odds_cached,
        load_cached_venue_odds_meta,
        match_venue_odds_event,
    )

    venue_events_by_sport: Dict[str, List[Dict[str, Any]]] = {}
    venue_fetched_times: List[str] = []
    for sp in SPORT_TO_ODDS_API_KEY:
        evs_v, f_utc = load_cached_venue_odds_meta(sp, cache_dir, max_age_seconds=900, now_dt=now)
        if not evs_v and f_utc is None:
            try:
                evs_v, _ = fetch_live_venue_odds_cached(sp, cache_dir, ttl_seconds=180)
                _, f_utc = load_cached_venue_odds_meta(sp, cache_dir, max_age_seconds=900, now_dt=now)
            except Exception:
                evs_v = []
        venue_events_by_sport[sp] = evs_v
        if f_utc:
            venue_fetched_times.append(f_utc)
    venue_odds_utc = max(venue_fetched_times) if venue_fetched_times else None

    pin_cmaps: Dict[str, Tuple[Dict[Tuple[str, str], Dict[str, Any]], Optional[str]]] = {}
    try:
        from betting_analyst.sharp_consensus import parse_pinnacle_direct_to_consensus
    except Exception:
        parse_pinnacle_direct_to_consensus = None  # type: ignore[assignment]

    if parse_pinnacle_direct_to_consensus is not None:
        for sp in ("NCAAF",):
            raw_pin = _load_json(cache_dir / f"pinnacle_direct_{sp.lower()}.json")
            if raw_pin:
                fetched_utc = str(raw_pin.get("fetched_utc") or "")
                cmap = parse_pinnacle_direct_to_consensus(
                    raw_pin.get("matchups") or [],
                    raw_pin.get("markets") or [],
                    sp,
                    fetched_utc=fetched_utc,
                )
                pin_cmaps[sp] = (cmap or {}, fetched_utc or None)

    known_cfb: Optional[set[str]] = None
    try:
        from betting_analyst.ncaaf_data import _STATIC_NCAAF_ALIASES
        known_cfb = set(_STATIC_NCAAF_ALIASES.values())
    except Exception:
        known_cfb = None

    out_games: List[Dict[str, Any]] = []
    for raw_g in (snap.get("games") or []):
        sport = str(raw_g.get("sport") or "").upper()
        mv = ACTIVE_WINNING_MODEL_BY_SPORT.get(sport)
        if not mv:
            continue

        g_start = parse_utc(raw_g.get("start"))
        hrs_to_start = ((g_start - now).total_seconds() / 3600.0) if g_start is not None else None
        is_late_6h = bool(hrs_to_start is not None and 0.0 < hrs_to_start <= 6.0)

        matched: Optional[Dict[str, Any]] = None
        model_updated: Optional[str] = None
        context = ""

        if sport == "NCAAB":
            matched = _match_ncaab_game(raw_g, ncaab_games)
            model_updated = ncaab_blob.get("generated_utc")
            if matched:
                context = _format_ncaab_context(matched)
        elif sport == "NBA":
            matched = _match_pro_game(raw_g, nba_games, _V8_NBA_TEAM_TO_CODE)
            model_updated = nba_blob.get("generated_utc")
            if matched:
                context = _format_nba_context(matched)
        elif sport == "NHL":
            matched = _match_pro_game(raw_g, nhl_games, _V8_NHL_TEAM_TO_CODE)
            model_updated = nhl_blob.get("generated_utc")
            if matched:
                context = _format_nhl_context(matched, is_late_6h)
        elif sport == "NFL":
            matched = _match_pro_game(raw_g, nfl_games, _V8_NFL_TEAM_TO_CODE)
            model_updated = nfl_blob.get("generated_utc")
            if matched:
                context = _format_nfl_context(matched)
        elif sport == "NCAAF":
            cmap, fetched_utc = pin_cmaps.get(sport, ({}, None))
            matched = _match_pinnacle_game(sport, raw_g, cmap, known_cfb)
            model_updated = fetched_utc
            if matched:
                context = "Sharp Power"

        teams_arr = raw_g.get("teams") if isinstance(raw_g.get("teams"), list) and len(raw_g.get("teams")) == 2 else []
        away_cands = [str(raw_g.get("away") or ""), str(teams_arr[0]) if teams_arr else ""]
        home_cands = [str(raw_g.get("home") or ""), str(teams_arr[1]) if teams_arr else ""]
        if isinstance(matched, dict):
            away_cands.extend([str(matched.get("away_team") or ""), str(matched.get("away_location") or "")])
            home_cands.extend([str(matched.get("home_team") or ""), str(matched.get("home_location") or "")])
        matched_venue_ev = match_venue_odds_event(
            sport=sport,
            away_candidates=away_cands,
            home_candidates=home_cands,
            start_dt=g_start,
            events=venue_events_by_sport.get(sport) or [],
            known_cfb=known_cfb,
        )

        new_markets: List[Dict[str, Any]] = []
        for raw_m in (raw_g.get("markets") or []):
            mtype = str(raw_m.get("market_type") or "").upper()
            line = _float_or_none(raw_m.get("line"))
            p_yes: Optional[float] = None
            p_yes_raw: Optional[float] = None
            p_mkt_no = _market_no_midpoint(raw_m)

            if matched is not None:
                if sport in ("NCAAB", "NBA"):
                    v8_margin = _float_or_none(matched.get("v8_margin"))
                    v8_ml = _float_or_none(matched.get("v8_ml_prob"))
                    v8_sigma = _float_or_none(matched.get("v8_sigma_m")) or (11.5 if sport == "NCAAB" else 12.8)
                    g_min_prior = _float_or_none(matched.get("min_prior_g"))
                    min_sig = 8.0 if sport == "NCAAB" else 9.0
                    ncaab_warmup_skip = bool(
                        sport == "NCAAB" and g_min_prior is not None and g_min_prior < _V10_NCAAB_MIN_PRIOR_GAMES
                    )
                    pin_ncaab_home_p: Optional[float] = None
                    if sport == "NCAAB" and not ncaab_warmup_skip and mtype in ("ML", "SPREAD"):
                        pin_ncaab_home_p = _lookup_ncaab_pinnacle_home_prob(
                            pin_ncaab_cmap,
                            away_candidates=(
                                str(raw_g.get("away") or ""),
                                str(matched.get("away_team") or ""),
                                str(matched.get("away_location") or ""),
                            ),
                            home_candidates=(
                                str(raw_g.get("home") or ""),
                                str(matched.get("home_team") or ""),
                                str(matched.get("home_location") or ""),
                            ),
                            start_dt=g_start,
                            market_type=mtype,
                            away_line=line,
                        )
                    if mtype == "ML" and not ncaab_warmup_skip and v8_ml is not None and 0.0 < v8_ml < 1.0:
                        p_yes_raw = 1.0 - v8_ml
                        if sport == "NCAAB" and pin_ncaab_home_p is not None:
                            eff_ml = max(
                                0.02,
                                min(
                                    0.98,
                                    _v8_sigmoid(
                                        (1.0 - _V10_NCAAB_PIN_BLEND_WEIGHT) * _v8_logit(v8_ml)
                                        + _V10_NCAAB_PIN_BLEND_WEIGHT * _v8_logit(pin_ncaab_home_p)
                                    ),
                                ),
                            )
                        else:
                            eff_ml = v8_ml
                        if p_mkt_no is not None:
                            p_no = _v8_sigmoid(0.50 * _v8_logit(eff_ml) + 0.50 * _v8_logit(p_mkt_no))
                            p_yes = 1.0 - max(0.02, min(0.98, p_no))
                        else:
                            p_yes = 1.0 - eff_ml
                    elif mtype == "SPREAD" and not ncaab_warmup_skip and line is not None and v8_margin is not None:
                        if sport == "NCAAB" and abs(float(line)) > _V10_NCAAB_MAX_ABS_SPREAD:
                            pass
                        else:
                            home_spread = -float(line)
                            raw_no = max(0.02, min(0.98, _norm_cdf((v8_margin + home_spread) / max(v8_sigma, min_sig))))
                            p_yes_raw = 1.0 - raw_no
                            if sport == "NCAAB" and pin_ncaab_home_p is not None:
                                eff_no = max(
                                    0.02,
                                    min(
                                        0.98,
                                        _v8_sigmoid(
                                            (1.0 - _V10_NCAAB_PIN_BLEND_WEIGHT) * _v8_logit(raw_no)
                                            + _V10_NCAAB_PIN_BLEND_WEIGHT * _v8_logit(pin_ncaab_home_p)
                                        ),
                                    ),
                                )
                            else:
                                eff_no = raw_no
                            if p_mkt_no is not None:
                                p_no = max(0.02, min(0.98, _v8_sigmoid(0.50 * _v8_logit(eff_no) + 0.50 * _v8_logit(p_mkt_no))))
                            else:
                                p_no = eff_no
                            p_yes = 1.0 - p_no
                    elif sport == "NBA" and mtype == "TOTAL" and line is not None:
                        reg_tot = _float_or_none(matched.get("v12_reg_total"))
                        lg_anc = _float_or_none(matched.get("v12_lg_anchor"))
                        if lg_anc is None:
                            lg_anc = nba_cfg_lg_anchor
                        nba_tot_warmup_ok = not (g_min_prior is not None and g_min_prior < _V12_NBA_MIN_PRIOR_GAMES_TOTAL)
                        if nba_tot_warmup_ok and reg_tot is not None and not (lg_anc is not None and abs(float(line) - (lg_anc + 1.0)) > _V12_NBA_MAX_TOTAL_TAIL):
                            p_ot = _float_or_none(matched.get("v12_p_ot")) or 0.054
                            ot_add = _float_or_none(matched.get("v12_ot_add")) or 25.3
                            sig_r = _float_or_none(matched.get("v12_sig_reg")) or 17.55
                            sig_o = _float_or_none(matched.get("v12_sig_ot")) or 21.26
                            raw_ov = max(
                                0.02,
                                min(
                                    0.98,
                                    (1.0 - p_ot) * _norm_cdf((reg_tot - float(line)) / max(sig_r, 12.0))
                                    + p_ot * _norm_cdf((reg_tot + ot_add - float(line)) / max(sig_o, 15.0)),
                                ),
                            )
                            p_yes_raw = raw_ov
                            ac_m = _v8_norm_pro_code(str(matched.get("away_code") or matched.get("away_team") or ""), _V8_NBA_TEAM_TO_CODE)
                            hc_m = _v8_norm_pro_code(str(matched.get("home_code") or matched.get("home_team") or ""), _V8_NBA_TEAM_TO_CODE)
                            pin_ov = _lookup_nba_pinnacle_over_prob(pin_nba_totals, ac_m, hc_m, g_start, float(line))
                            if pin_ov is not None:
                                eff_ov = _v8_sigmoid(
                                    (1.0 - _V12_NBA_PIN_BLEND_WEIGHT) * _v8_logit(raw_ov)
                                    + _V12_NBA_PIN_BLEND_WEIGHT * _v8_logit(pin_ov)
                                )
                            else:
                                eff_ov = raw_ov
                            if p_mkt_no is not None:
                                p_mkt_ov = max(0.02, min(0.98, 1.0 - p_mkt_no))
                                p_yes = _v8_sigmoid(0.50 * _v8_logit(eff_ov) + 0.50 * _v8_logit(p_mkt_ov))
                            else:
                                p_yes = eff_ov
                elif sport == "NHL":
                    v8_ml = _float_or_none(matched.get("v8_ml_prob"))
                    if mtype == "ML" and v8_ml is not None and 0.0 < v8_ml < 1.0:
                        p_yes_raw = 1.0 - v8_ml
                        if p_mkt_no is not None:
                            p_no = _v8_sigmoid(0.50 * _v8_logit(v8_ml) + 0.50 * _v8_logit(p_mkt_no))
                            p_yes = 1.0 - max(0.02, min(0.98, p_no))
                        else:
                            p_yes = p_yes_raw
                elif sport == "NFL":
                    p_margin = _float_or_none(matched.get("p_margin") if matched.get("p_margin") is not None else matched.get("v8_margin"))
                    sig_m = _float_or_none(matched.get("sig_m") if matched.get("sig_m") is not None else matched.get("v8_sigma_m")) or 12.88
                    if mtype == "SPREAD" and line is not None and p_margin is not None:
                        home_spread = -float(line)
                        raw_no = _nfl_empirical_home_cover_prob(
                            p_margin=p_margin,
                            home_spread=home_spread,
                            sig_m=sig_m,
                            margin_hist=nfl_margin_hist,
                            margin_mean=nfl_margin_mean,
                        )
                        p_yes_raw = 1.0 - raw_no
                        if p_mkt_no is not None:
                            p_no = max(0.02, min(0.98, _v8_sigmoid(0.50 * _v8_logit(raw_no) + 0.50 * _v8_logit(p_mkt_no))))
                        else:
                            p_no = raw_no
                        p_yes = 1.0 - p_no
                elif sport == "NCAAF":
                    ml_home = _float_or_none(matched.get("ml_pinnacle_home_prob"))
                    spreads_map = matched.get("spreads") or {}
                    totals_map = matched.get("totals") or {}
                    if mtype == "ML" and ml_home is not None and 0.0 < ml_home < 1.0:
                        p_yes = 1.0 - ml_home
                    elif mtype == "SPREAD" and line is not None:
                        sp_entry = spreads_map.get(round(-float(line), 2))
                        if isinstance(sp_entry, dict):
                            p_h_cov = _float_or_none(sp_entry.get("home_cover_prob"))
                            if p_h_cov is not None and 0.0 < p_h_cov < 1.0:
                                p_yes = 1.0 - p_h_cov
                    elif mtype == "TOTAL" and line is not None:
                        tot_entry = totals_map.get(round(float(line), 2))
                        if isinstance(tot_entry, dict):
                            p_ov = _float_or_none(tot_entry.get("over_prob"))
                            if p_ov is not None and 0.0 < p_ov < 1.0:
                                p_yes = p_ov

            probs: Dict[str, float] = {}
            if p_yes is not None and 0.0 < p_yes < 1.0:
                probs["winning"] = round(float(p_yes), 6)
            if p_yes_raw is not None and 0.0 < p_yes_raw < 1.0:
                probs["raw"] = round(float(p_yes_raw), 6)

            venue_shop: Optional[Dict[str, Any]] = None
            if p_yes is not None and 0.0 < p_yes < 1.0:
                m_bid = _float_or_none(raw_m.get("bid"))
                m_ask = _float_or_none(raw_m.get("ask"))
                yes_ask = m_ask if (m_ask is not None and 0.01 <= m_ask <= 0.99) else None
                no_ask = (round(1.0 - m_bid, 4) if (m_bid is not None and 0.01 <= m_bid <= 0.99) else None)
                c_yes = evaluate_5_venues_for_side(
                    sport=sport,
                    market_type=mtype,
                    side="YES",
                    line=line,
                    model_prob=float(p_yes),
                    pm_ask=yes_ask,
                    matched_event=matched_venue_ev,
                    pm_updated_utc=str(raw_g.get("checked") or "") or None,
                    now_dt=now,
                    max_book_age_seconds=1200,
                )
                c_no = evaluate_5_venues_for_side(
                    sport=sport,
                    market_type=mtype,
                    side="NO",
                    line=line,
                    model_prob=round(1.0 - float(p_yes), 6),
                    pm_ask=no_ask,
                    matched_event=matched_venue_ev,
                    pm_updated_utc=str(raw_g.get("checked") or "") or None,
                    now_dt=now,
                    max_book_age_seconds=1200,
                )
                if c_yes or c_no:
                    venue_shop = {"YES": c_yes, "NO": c_no}

            mkt_row: Dict[str, Any] = {
                "market_type": mtype,
                "slug": raw_m.get("slug"),
                "line": line,
                "bid": raw_m.get("bid"),
                "ask": raw_m.get("ask"),
                "main": raw_m.get("main"),
                "probabilities": probs,
            }
            if venue_shop is not None:
                mkt_row["venue_shopping"] = venue_shop
            new_markets.append(mkt_row)

        out_games.append(
            {
                "sport": sport,
                "slug": raw_g.get("slug"),
                "start": raw_g.get("start"),
                "date": raw_g.get("date"),
                "away": raw_g.get("away"),
                "home": raw_g.get("home"),
                "neutral": bool(raw_g.get("neutral")),
                "checked": raw_g.get("checked"),
                "teams": raw_g.get("teams") or [raw_g.get("away"), raw_g.get("home")],
                "model_version": mv,
                "model_updated": model_updated,
                "context": context,
                "versions": {"winning": mv},
                "markets": new_markets,
            }
        )

    return {
        "games": out_games,
        "errors": [],
        "generated": snap.get("generated") or now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "venue_odds_utc": venue_odds_utc,
        "active_models": dict(ACTIVE_WINNING_MODEL_BY_SPORT),
        "mode": "single_winning_model",
    }
