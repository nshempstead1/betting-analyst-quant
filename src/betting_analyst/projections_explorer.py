"""Read-Only Full Slate & Any-Line Model Projections Explorer.

Strictly read-only (ZERO order placement, ZERO trading credentials, ZERO extra Polymarket REST calls).
Exposes EVERY upcoming game projection across NFL, NBA, NHL, and NCAAB from the full-slate snapshot
archive + 3-LLM Model Arena + cached Pinnacle sharp consensus + live WebSocket L2 quotes, plus an
interactive Any-Line calculator for custom Spreads, Totals, and NFL Player Props.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from scipy.stats import norm as scipy_norm
from scipy.stats import t as scipy_t

from betting_analyst.best_value import is_upcoming_play
from betting_analyst.model_lab import DEFAULT_CONFIGS_DIR, load_model_config
from betting_analyst.pm_us_paper import DEFAULT_LEDGER_DIR, load_live_sharp_consensus
from betting_analyst.pm_us_props import (
    DEFAULT_PLAYER_CACHE,
    PROP_MARKET_MAP,
    compute_live_prop_injury_modifiers,
    compute_position_defense_multipliers,
    fetch_and_cache_nfl_player_weeks,
    load_nfl_prop_regimes,
    normalize_player_name,
    project_player_prop_prob,
)
from betting_analyst.sharp_consensus import lookup_sharp_market_prob

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SNAPSHOTS_DIR = PROJECT_ROOT / "data" / "snapshots"

# Calibrated empirical residual std defaults when older snapshot rows omit margin_std / total_std
DEFAULT_SPORT_STDS: dict[str, tuple[float, float]] = {
    "NFL": (13.6, 13.8),
    "NBA": (12.2, 18.6),
    "NHL": (2.35, 2.25),
    "NCAAB": (11.4, 15.2),
    "NCAAF": (15.5, 17.0),
}

# Student-t degrees of freedom by sport (NFL/NCAAF have heavier key-number tails)
SPORT_T_DF: dict[str, float | None] = {
    "NFL": 8.0,
    "NBA": 14.0,
    "NCAAB": 12.0,
    "NCAAF": 6.0,
    "NHL": None,
}

# Prop types -> (stat_col, dist_family) lookup
PROP_TYPE_SPEC: dict[str, tuple[str, str]] = {
    pt: (col, fam) for _smt, (pt, col, fam) in PROP_MARKET_MAP.items()
}


def prob_to_american_odds(prob: float) -> str:
    p = min(0.995, max(0.005, float(prob)))
    if p >= 0.5:
        return f"{-round(100.0 * p / (1.0 - p))}"
    return f"+{round(100.0 * (1.0 - p) / p)}"


def price_custom_game_line(
    *,
    sport: str,
    exp_away: float,
    exp_home: float,
    market_type: str,
    line: float,
    margin_std: float | None = None,
    total_std: float | None = None,
) -> dict[str, Any]:
    """Compute exact cover/over/under/push probabilities for ANY custom Spread or Total line.

    Spread convention matches Polymarket US (`ordering='away'`):
      - `line` is the AWAY team spread (e.g. `-10.5` = Away -10.5 / Home +10.5; `+6.5` = Away +6.5 / Home -6.5).
    """
    sp = str(sport or "NBA").strip().upper()
    mt = str(market_type or "SPREAD").strip().upper()
    def_m_std, def_t_std = DEFAULT_SPORT_STDS.get(sp, (12.0, 15.0))
    m_std = float(margin_std) if (margin_std is not None and float(margin_std) > 0.5) else def_m_std
    t_std = float(total_std) if (total_std is not None and float(total_std) > 0.5) else def_t_std
    df_t = SPORT_T_DF.get(sp)

    def _cdf(z: float) -> float:
        if df_t is not None:
            # Rescale Student-t to match unit variance: var(t_df) = df / (df - 2)
            scale = math.sqrt((df_t - 2.0) / df_t)
            return float(scipy_t.cdf(z / scale, df=df_t))
        return float(scipy_norm.cdf(z))

    is_whole = abs(float(line) - round(float(line))) < 1e-6

    if mt == "SPREAD":
        # Away covers when (away_score - home_score) + line > 0  <=>  (away - home) > -line
        exp_away_margin = float(exp_away) - float(exp_home)
        thresh = -float(line)
        if is_whole:
            p_away_raw = 1.0 - _cdf((thresh + 0.5 - exp_away_margin) / m_std)
            p_home_raw = _cdf((thresh - 0.5 - exp_away_margin) / m_std)
            p_push = max(0.0, 1.0 - p_away_raw - p_home_raw)
        else:
            p_away_raw = 1.0 - _cdf((thresh - exp_away_margin) / m_std)
            p_home_raw = max(0.0, 1.0 - p_away_raw)
            p_push = 0.0
        denom = max(1e-6, p_away_raw + p_home_raw)
        p_away_np = min(0.99, max(0.01, p_away_raw / denom))
        p_home_np = min(0.99, max(0.01, 1.0 - p_away_np))
        return {
            "market_type": "SPREAD",
            "away_line": round(float(line), 2),
            "home_line": round(-float(line), 2),
            "proj_away_margin": round(exp_away_margin, 2),
            "away_cover_prob": round(p_away_np, 4),
            "home_cover_prob": round(p_home_np, 4),
            "push_prob": round(p_push, 4),
            "away_fair_cents": round(p_away_np * 100.0, 1),
            "home_fair_cents": round(p_home_np * 100.0, 1),
            "away_fair_odds": prob_to_american_odds(p_away_np),
            "home_fair_odds": prob_to_american_odds(p_home_np),
            "std_used": round(m_std, 2),
        }

    # TOTAL
    exp_tot = float(exp_away) + float(exp_home)
    if is_whole:
        p_over_raw = 1.0 - _cdf((float(line) + 0.5 - exp_tot) / t_std)
        p_under_raw = _cdf((float(line) - 0.5 - exp_tot) / t_std)
        p_push = max(0.0, 1.0 - p_over_raw - p_under_raw)
    else:
        p_over_raw = 1.0 - _cdf((float(line) - exp_tot) / t_std)
        p_under_raw = max(0.0, 1.0 - p_over_raw)
        p_push = 0.0
    denom = max(1e-6, p_over_raw + p_under_raw)
    p_over_np = min(0.99, max(0.01, p_over_raw / denom))
    p_under_np = min(0.99, max(0.01, 1.0 - p_over_np))
    return {
        "market_type": "TOTAL",
        "total_line": round(float(line), 2),
        "proj_total": round(exp_tot, 2),
        "over_prob": round(p_over_np, 4),
        "under_prob": round(p_under_np, 4),
        "push_prob": round(p_push, 4),
        "over_fair_cents": round(p_over_np * 100.0, 1),
        "under_fair_cents": round(p_under_np * 100.0, 1),
        "over_fair_odds": prob_to_american_odds(p_over_np),
        "under_fair_odds": prob_to_american_odds(p_under_np),
        "std_used": round(t_std, 2),
    }


def _load_arena_event_map(arena_ledger_path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Index latest PENDING 3-LLM Model Arena probabilities by (event_slug -> market_type -> provider_map)."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    if not arena_ledger_path.exists():
        return out
    try:
        for raw in arena_ledger_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            r = json.loads(raw)
            if r.get("status") != "PENDING":
                continue
            es = str(r.get("event_slug") or "")
            mt = str(r.get("market_type") or "").upper()
            prov = str(r.get("provider") or "")
            side = str(r.get("side") or "YES").upper()
            p_mod = r.get("model_prob")
            if not es or not mt or not prov or p_mod is None:
                continue
            # Normalize to YES probability (Away ML, Away Spread, Over Total)
            p_yes = float(p_mod) if side == "YES" else (1.0 - float(p_mod))
            slot = out.setdefault(es, {}).setdefault(mt, {})
            slot[prov] = round(p_yes, 4)
            if r.get("line") is not None:
                slot["line"] = float(r["line"])
            if r.get("market_slug"):
                slot["market_slug"] = str(r["market_slug"])
    except Exception:
        pass
    return out


DEFAULT_COMPARISON_JSON = Path("/var/lib/edge-comparison/latest.json")


def _load_comparison_event_map(comparison_path: Path | None) -> dict[str, dict[str, Any]]:
    """Load canonical live 3-model probabilities and main lines from comparison latest.json."""
    if comparison_path is None or not Path(comparison_path).exists():
        return {}
    try:
        raw = json.loads(Path(comparison_path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for g in raw.get("games") or []:
        slug = str(g.get("slug") or "")
        if not slug:
            continue
        mkts = g.get("markets") or []
        main_ml = next((m for m in mkts if str(m.get("market_type") or "").upper() == "ML" and m.get("main")), None)
        if main_ml is None:
            main_ml = next((m for m in mkts if str(m.get("market_type") or "").upper() == "ML"), None)
        main_sp = next((m for m in mkts if str(m.get("market_type") or "").upper() == "SPREAD" and m.get("main")), None)
        main_tot = next((m for m in mkts if str(m.get("market_type") or "").upper() == "TOTAL" and m.get("main")), None)
        out[slug] = {
            "game": g,
            "main_ml": main_ml,
            "main_sp": main_sp,
            "main_tot": main_tot,
        }
    return out


def build_full_game_projections(
    *,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    arena_ledger_path: Path = DEFAULT_LEDGER_DIR / "model_arena_ledger.jsonl",
    ws_live_books: dict[str, dict[str, Any]] | None = None,
    include_sharp_cache: bool = True,
    comparison_path: Path | None = DEFAULT_COMPARISON_JSON,
) -> dict[str, Any]:
    """Build the complete upcoming slate projections payload across NFL, NBA, NHL, and NCAAB."""
    sdir = Path(snapshots_dir)
    latest_by_event: dict[tuple[str, str], dict[str, Any]] = {}
    if sdir.exists():
        files = sorted(sdir.glob("slate_snapshots_*.jsonl"))[-4:]
        for sf in files:
            try:
                for raw in sf.read_text(encoding="utf-8").splitlines():
                    if not raw.strip():
                        continue
                    r = json.loads(raw)
                    sp = str(r.get("sport") or "").upper()
                    es = str(r.get("event_slug") or "")
                    if not sp or not es:
                        continue
                    prev = latest_by_event.get((sp, es))
                    if prev is None or str(r.get("as_of_utc") or "") >= str(prev.get("as_of_utc") or ""):
                        latest_by_event[(sp, es)] = r
            except Exception:
                continue

    arena_map = _load_arena_event_map(Path(arena_ledger_path))
    # Only load live comparison overlay when using real production snapshots_dir (keeps offline temp-dir tests isolated)
    eff_cmp_path = comparison_path if (comparison_path != DEFAULT_COMPARISON_JSON or sdir == DEFAULT_SNAPSHOTS_DIR) else None
    cmp_map = _load_comparison_event_map(eff_cmp_path)

    # P0-12: Include upcoming games present in comparison.json (e.g. full NCAAB slate) even if missing from slate_snapshots
    existing_slugs = {es for (_sp, es) in latest_by_event}
    for es, cslot in cmp_map.items():
        if es in existing_slugs:
            continue
        cg = cslot["game"]
        sp = str(cg.get("sport") or "").upper()
        if sp not in {"NFL", "NBA", "NHL", "NCAAB", "NCAAF"}:
            continue
        if not is_upcoming_play({"start_time": cg.get("start"), "event_date": cg.get("date")}):
            continue
        main_ml = cslot.get("main_ml") or {}
        main_sp = cslot.get("main_sp") or {}
        main_tot = cslot.get("main_tot") or {}
        probs = main_ml.get("probabilities") or {}
        p_away = probs.get("original")
        if p_away is None:
            vals = [float(v) for v in probs.values() if v is not None]
            p_away = (sum(vals) / len(vals)) if vals else 0.5
        sp_line = main_sp.get("line")
        tot_line = main_tot.get("line")
        def_tot = {"NFL": 44.5, "NBA": 226.0, "NHL": 6.0, "NCAAB": 144.0, "NCAAF": 52.5}.get(sp, 140.0)
        tot_est = float(tot_line) if tot_line is not None else def_tot
        # Away spread line convention: -5.5 => away favored by 5.5 => away_margin = -sp_line
        away_mgn = (-float(sp_line)) if sp_line is not None else 0.0
        exp_a = max(0.5, 0.5 * (tot_est + away_mgn))
        exp_h = max(0.5, 0.5 * (tot_est - away_mgn))
        latest_by_event[(sp, es)] = {
            "sport": sp,
            "event_slug": es,
            "event_date": str(cg.get("date") or ""),
            "start_time": cg.get("start"),
            "as_of_utc": cg.get("checked"),
            "model_version": (cg.get("versions") or {}).get("original"),
            "away_team": str(cg.get("away") or ""),
            "home_team": str(cg.get("home") or ""),
            "neutral_site": bool(cg.get("neutral", False)),
            "exp_away": round(exp_a, 2),
            "exp_home": round(exp_h, 2),
            "model_home_prob": round(1.0 - float(p_away), 5),
            "ml_market_slug": main_ml.get("slug"),
            "pm_ml_yes_bid": main_ml.get("bid"),
            "pm_ml_yes_ask": main_ml.get("ask"),
            "spread_market_slug": main_sp.get("slug"),
            "main_spread_away_line": sp_line,
            "main_spread_yes_bid": main_sp.get("bid"),
            "main_spread_yes_ask": main_sp.get("ask"),
            "total_market_slug": main_tot.get("slug"),
            "main_total_line": tot_line,
            "main_total_yes_bid": main_tot.get("bid"),
            "main_total_yes_ask": main_tot.get("ask"),
        }

    # Load cached sharp consensus per sport (zero external HTTP if cache present)
    sharp_by_sport: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    if include_sharp_cache:
        for sp in sorted({k[0] for k in latest_by_event}):
            try:
                sm, _ = load_live_sharp_consensus(sp)
                sharp_by_sport[sp] = sm or {}
            except Exception:
                sharp_by_sport[sp] = {}

    games: list[dict[str, Any]] = []
    for (sp, es), r in latest_by_event.items():
        if not is_upcoming_play({"start_time": r.get("start_time"), "event_date": r.get("event_date")}):
            continue
        exp_a = float(r.get("exp_away") or 0.0)
        exp_h = float(r.get("exp_home") or 0.0)
        if exp_a <= 0.0 and exp_h <= 0.0:
            continue
        def_m_std, def_t_std = DEFAULT_SPORT_STDS.get(sp, (12.0, 15.0))
        m_std = float(r["margin_std"]) if r.get("margin_std") else def_m_std
        t_std = float(r["total_std"]) if r.get("total_std") else def_t_std

        mod_h = float(r.get("model_home_prob") or 0.5)
        mod_a = round(1.0 - mod_h, 5)
        away = str(r.get("away_team") or "")
        home = str(r.get("home_team") or "")
        ev_date = str(r.get("event_date") or "")

        # Overlay canonical comparison.json live probabilities & main lines (fixes P0-5 & P0-6!)
        cslot = cmp_map.get(es)
        ml_slug = r.get("ml_market_slug") or f"aec-{es}"
        sp_slug = r.get("spread_market_slug")
        tot_slug = r.get("total_market_slug")
        ml_bid = r.get("pm_ml_yes_bid")
        ml_ask = r.get("pm_ml_yes_ask")
        sp_bid = r.get("main_spread_yes_bid")
        sp_ask = r.get("main_spread_yes_ask")
        tot_bid = r.get("main_total_yes_bid")
        tot_ask = r.get("main_total_yes_ask")
        sp_away_line = r.get("main_spread_away_line")
        tot_line = r.get("main_total_line")
        sp_away_prob = r.get("main_spread_away_prob")
        tot_over_prob = r.get("main_total_over_prob")
        canonical_arena_ml: dict[str, float] = {}

        if cslot:
            c_ml = cslot.get("main_ml")
            if isinstance(c_ml, dict):
                if c_ml.get("slug"):
                    ml_slug = str(c_ml["slug"])
                if c_ml.get("bid") is not None:
                    ml_bid = c_ml["bid"]
                if c_ml.get("ask") is not None:
                    ml_ask = c_ml["ask"]
                cprobs = c_ml.get("probabilities") or {}
                if cprobs.get("original") is not None:
                    mod_a = round(float(cprobs["original"]), 5)
                    mod_h = round(1.0 - mod_a, 5)
                    canonical_arena_ml["gemini"] = round(mod_a, 4)
                if cprobs.get("codex") is not None:
                    canonical_arena_ml["openai"] = round(float(cprobs["codex"]), 4)
                if cprobs.get("claude") is not None:
                    canonical_arena_ml["claude"] = round(float(cprobs["claude"]), 4)
                mesh_vals = [canonical_arena_ml[k] for k in ("gemini", "openai", "claude") if k in canonical_arena_ml]
                if mesh_vals:
                    canonical_arena_ml["ensemble_3llm"] = round(sum(mesh_vals) / len(mesh_vals), 4)
            c_sp = cslot.get("main_sp")
            if isinstance(c_sp, dict) and c_sp.get("line") is not None:
                # Shared main spread line with Games tab (P0-6!)
                sp_away_line = float(c_sp["line"])
                if c_sp.get("slug"):
                    sp_slug = str(c_sp["slug"])
                if c_sp.get("bid") is not None:
                    sp_bid = c_sp["bid"]
                if c_sp.get("ask") is not None:
                    sp_ask = c_sp["ask"]
                sp_probs = c_sp.get("probabilities") or {}
                if sp_probs.get("original") is not None:
                    sp_away_prob = round(float(sp_probs["original"]), 4)
                else:
                    sp_away_prob = None
            c_tot = cslot.get("main_tot")
            if isinstance(c_tot, dict) and c_tot.get("line") is not None:
                tot_line = float(c_tot["line"])
                if c_tot.get("slug"):
                    tot_slug = str(c_tot["slug"])
                if c_tot.get("bid") is not None:
                    tot_bid = c_tot["bid"]
                if c_tot.get("ask") is not None:
                    tot_ask = c_tot["ask"]
                t_probs = c_tot.get("probabilities") or {}
                if t_probs.get("original") is not None:
                    tot_over_prob = round(float(t_probs["original"]), 4)
                else:
                    tot_over_prob = None

        quote_live = False
        if ws_live_books:
            w_ml = ws_live_books.get(str(ml_slug))
            if isinstance(w_ml, dict) and w_ml.get("yes_bid") is not None and w_ml.get("yes_ask") is not None:
                ml_bid, ml_ask = float(w_ml["yes_bid"]), float(w_ml["yes_ask"])
                quote_live = True
            if sp_slug:
                w_sp = ws_live_books.get(str(sp_slug))
                if isinstance(w_sp, dict) and w_sp.get("yes_bid") is not None and w_sp.get("yes_ask") is not None:
                    sp_bid, sp_ask = float(w_sp["yes_bid"]), float(w_sp["yes_ask"])
            if tot_slug:
                w_tot = ws_live_books.get(str(tot_slug))
                if isinstance(w_tot, dict) and w_tot.get("yes_bid") is not None and w_tot.get("yes_ask") is not None:
                    tot_bid, tot_ask = float(w_tot["yes_bid"]), float(w_tot["yes_ask"])

        # Enrich with cached Pinnacle ML / Spread / Total
        pin_home_ml = r.get("sharp_home_prob")
        pin_spread_home = None
        pin_total_line = None
        sm = sharp_by_sport.get(sp) or {}
        if sm:
            s_ml = lookup_sharp_market_prob(sm, away, home, market_type="ML", side="NO", yes_is_home=False, event_date=ev_date)
            if s_ml and (s_ml.get("pinnacle_prob") or s_ml.get("sharp_prob")):
                pin_home_ml = round(float(s_ml.get("pinnacle_prob") or s_ml.get("sharp_prob")), 4)
            rec_s = sm.get((away, home)) or sm.get((home, away))
            if isinstance(rec_s, dict):
                swapped = (home, away) in sm and (away, home) not in sm
                sp_dict = rec_s.get("spreads") or {}
                if sp_dict:
                    best_ln = min(sp_dict.keys(), key=lambda ln: abs(float(sp_dict[ln].get("home_cover_prob", 0.5)) - 0.5))
                    pin_spread_home = round(-float(best_ln) if swapped else float(best_ln), 2)
                tot_dict = rec_s.get("totals") or {}
                if tot_dict:
                    best_t = min(tot_dict.keys(), key=lambda ln: abs(float(tot_dict[ln].get("over_prob", 0.5)) - 0.5))
                    pin_total_line = round(float(best_t), 2)

        if sp_away_line is None and pin_spread_home is not None:
            sp_away_line = round(-pin_spread_home, 2)
        if tot_line is None and pin_total_line is not None:
            tot_line = pin_total_line

        if sp_away_prob is None and sp_away_line is not None:
            sp_away_prob = price_custom_game_line(
                sport=sp, exp_away=exp_a, exp_home=exp_h, market_type="SPREAD", line=float(sp_away_line), margin_std=m_std
            )["away_cover_prob"]

        if tot_over_prob is None and tot_line is not None:
            tot_over_prob = price_custom_game_line(
                sport=sp, exp_away=exp_a, exp_home=exp_h, market_type="TOTAL", line=float(tot_line), total_std=t_std
            )["over_prob"]

        arena_ev = arena_map.get(es) or {}
        arena_ml = arena_ev.get("ML") or {}
        merged_arena_ml = {
            k: canonical_arena_ml.get(k, arena_ml.get(k))
            for k in ("claude", "openai", "gemini", "ensemble_3llm")
            if canonical_arena_ml.get(k, arena_ml.get(k)) is not None
        }

        games.append(
            {
                "sport": sp,
                "event_slug": es,
                "event_date": ev_date,
                "start_time": r.get("start_time"),
                "as_of_utc": (cslot["game"].get("checked") if cslot else None) or r.get("as_of_utc"),
                "model_version": r.get("model_version"),
                "away_team": away,
                "home_team": home,
                "matchup": f"{away} @ {home}",
                "neutral_site": bool(r.get("neutral_site", False)),
                "exp_away": round(exp_a, 2),
                "exp_home": round(exp_h, 2),
                "proj_margin_home": round(exp_h - exp_a, 2),
                "proj_margin_away": round(exp_a - exp_h, 2),
                "proj_total": round(exp_a + exp_h, 2),
                "margin_std": round(m_std, 2),
                "total_std": round(t_std, 2),
                "model_home_prob": round(mod_h, 4),
                "model_away_prob": round(mod_a, 4),
                "model_uncertainty": r.get("model_uncertainty"),
                "pillar_probs": r.get("pillar_probs") or {},
                "ml_market_slug": ml_slug,
                "pm_ml_yes_bid": round(float(ml_bid), 4) if ml_bid is not None else None,
                "pm_ml_yes_ask": round(float(ml_ask), 4) if ml_ask is not None else None,
                "quote_live": quote_live,
                "sharp_home_prob": round(float(pin_home_ml), 4) if pin_home_ml is not None else None,
                "sharp_away_prob": round(1.0 - float(pin_home_ml), 4) if pin_home_ml is not None else None,
                "spread_market_slug": sp_slug,
                "main_spread_away_line": sp_away_line,
                "main_spread_yes_bid": round(float(sp_bid), 4) if sp_bid is not None else None,
                "main_spread_yes_ask": round(float(sp_ask), 4) if sp_ask is not None else None,
                "main_spread_away_prob": sp_away_prob,
                "total_market_slug": tot_slug,
                "main_total_line": tot_line,
                "main_total_yes_bid": round(float(tot_bid), 4) if tot_bid is not None else None,
                "main_total_yes_ask": round(float(tot_ask), 4) if tot_ask is not None else None,
                "main_total_over_prob": tot_over_prob,
                "arena_ml_away": merged_arena_ml,
                "drivers_summary": r.get("drivers_summary") or "",
                "pregame_notes": r.get("pregame_notes") or "",
            }
        )

    games.sort(key=lambda g: (str(g.get("start_time") or g.get("event_date") or "9999"), str(g.get("sport") or ""), str(g.get("matchup") or "")))
    by_sport: dict[str, int] = {}
    for g in games:
        by_sport[g["sport"]] = by_sport.get(g["sport"], 0) + 1

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_games": len(games),
        "by_sport": by_sport,
        "games": games,
    }


def _default_props_for_pos(pos: str) -> list[tuple[str, float]]:
    if pos == "QB":
        return [("PASS_YDS", 225.0), ("RUSH_YDS", 20.0), ("PASS_TD", 2.0), ("INT", 1.0)]
    if pos == "RB":
        return [("RUSH_YDS", 50.0), ("RUSH_ATT", 12.0), ("REC_YDS", 20.0), ("ANYTIME_TD", 1.0)]
    if pos == "WR":
        return [("REC_YDS", 50.0), ("REC", 4.0), ("ANYTIME_TD", 1.0)]
    if pos == "TE":
        return [("REC_YDS", 40.0), ("REC", 4.0), ("ANYTIME_TD", 1.0)]
    return []


_NFL_PROPS_CACHE: dict[tuple[str, float, str], tuple[float, dict[str, Any]]] = {}
_NFL_PROPS_CACHE_TTL_SEC = 300.0


def build_nfl_player_prop_projections(
    *,
    games: Sequence[dict[str, Any]] | None = None,
    player_cache_path: Path = DEFAULT_PLAYER_CACHE,
    config_path: Path = DEFAULT_CONFIGS_DIR / "nfl_props_v4.json",
    event_slug: str | None = None,
    player_query: str | None = None,
    custom_prop_type: str | None = None,
    custom_line: float | None = None,
) -> dict[str, Any]:
    """Project ALL active NFL players on upcoming games (or price ANY custom player + prop + line)."""
    p_cache = Path(player_cache_path)
    if not p_cache.exists():
        return {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "players": [], "games": []}

    nfl_games = [g for g in (games or []) if str(g.get("sport") or "").upper() == "NFL"]
    nfl_games.sort(key=lambda g: (str(g.get("start_time") or g.get("event_date") or "9999"), str(g.get("event_slug") or "")))
    if event_slug:
        nfl_games = [g for g in nfl_games if str(g.get("event_slug") or "") == event_slug]

    now_ts = datetime.now(timezone.utc).timestamp()
    cache_key: tuple[str, float, str] | None = None
    if not player_query and not custom_prop_type and custom_line is None:
        games_sig = ",".join(str(g.get("event_slug") or "") for g in nfl_games[:8])
        cache_key = (str(event_slug or ""), float(p_cache.stat().st_mtime), games_sig)
        hit = _NFL_PROPS_CACHE.get(cache_key)
        if hit and (now_ts - hit[0]) <= _NFL_PROPS_CACHE_TTL_SEC:
            return hit[1]

    df = fetch_and_cache_nfl_player_weeks(cache_path=p_cache, force_refresh=False)
    cfg_p = Path(config_path) if Path(config_path).exists() else (DEFAULT_CONFIGS_DIR / "nfl_props_v3.json")
    proj_cfg = load_model_config(cfg_p).get("projection", {})
    pos_m, team_m = compute_position_defense_multipliers(
        df,
        shrinkage=float(proj_cfg.get("opp_defense_shrinkage", 0.45)),
        clip_min=float(proj_cfg.get("opp_defense_clip_min", 0.80)),
        clip_max=float(proj_cfg.get("opp_defense_clip_max", 1.25)),
    )
    regimes = load_nfl_prop_regimes()
    raw_inj: dict[str, list[dict[str, Any]]] = {}
    inj_by_player: dict[str, dict[str, Any]] = {}
    try:
        from betting_analyst.pregame_intel import _fetch_espn_injuries_cached

        raw_inj = _fetch_espn_injuries_cached("NFL") or {}
        for plist in raw_inj.values():
            for item in plist:
                pn = normalize_player_name(item.get("name", ""))
                if pn:
                    inj_by_player[pn] = item
    except Exception:
        pass

    cur_s = int(df["season"].max())
    df_cur = df[df["season"] == cur_s]
    max_wk = int(df_cur["week"].max()) if not df_cur.empty else 1
    env_scale = float(proj_cfg.get("game_total_scale_strength", 0.45))
    script_scale = float(proj_cfg.get("spread_script_strength", 0.18))

    # Build team -> SOONEST upcoming game context map (never overwrite tonight's game with next week)
    game_by_team: dict[str, dict[str, Any]] = {}
    for g in nfl_games:
        game_by_team.setdefault(str(g["away_team"]).upper(), g)
        game_by_team.setdefault(str(g["home_team"]).upper(), g)

    q_norm = normalize_player_name(player_query) if player_query else ""
    out_rows: list[dict[str, Any]] = []

    target_teams = sorted(game_by_team.keys()) if game_by_team else sorted(df_cur["team"].dropna().astype(str).unique())
    recent_pool = df_cur[(df_cur["team"].isin(target_teams)) & (df_cur["week"] >= max(1, max_wk - 5))]

    # Depth-chart Step 1 (P0-9): Pick ONE active starting QB per team (most recent starter / highest recent pass attempts)
    # so backup QBs (e.g. Drew Lock) are never projected as a second full-workload starter alongside QB1.
    primary_qb_by_team: dict[str, str] = {}
    recent3_pool = df_cur[(df_cur["team"].isin(target_teams)) & (df_cur["week"] >= max(1, max_wk - 3))]
    for tm_k, tgrp in recent3_pool.groupby("team"):
        tm_u = str(tm_k).upper()
        qb_rows = tgrp[tgrp["position"].astype(str).str.upper() == "QB"]
        if qb_rows.empty:
            continue
        best_qb = None
        best_score = (-1, -1.0)
        for q_norm_i, qg in qb_rows.groupby("player_norm"):
            inj_q = inj_by_player.get(str(q_norm_i))
            if inj_q and float(inj_q.get("miss_prob", 0.0)) >= 0.70:
                continue
            max_w_started = int(qg[qg["attempts"] >= 10]["week"].max()) if (qg["attempts"] >= 10).any() else -1
            tot_att = float(qg["attempts"].sum())
            sc = (max_w_started, tot_att)
            if sc > best_score and tot_att >= 10.0:
                best_score = sc
                best_qb = str(q_norm_i)
        if best_qb:
            primary_qb_by_team[tm_u] = best_qb

    # Depth-chart Step 2 (P0-9): Compute realistic team RB carry cap so two active RBs never sum to 35+ carries
    rb_scale_by_team: dict[str, float] = {}
    for tm_k, tgrp in recent_pool.groupby("team"):
        tm_u = str(tm_k).upper()
        rb_rows = tgrp[tgrp["position"].astype(str).str.upper() == "RB"]
        if rb_rows.empty:
            continue
        team_wk_carries = rb_rows.groupby("week")["carries"].sum()
        team_rb_cap = float(max(18.0, min(27.5, team_wk_carries.mean()))) if not team_wk_carries.empty else 23.0
        # Sum individual active RB recent per-game carry averages
        active_rb_sum = 0.0
        for r_norm_i, rg in rb_rows.groupby("player_norm"):
            inj_r = inj_by_player.get(str(r_norm_i))
            if inj_r and float(inj_r.get("miss_prob", 0.0)) >= 0.70:
                continue
            u_r = float((rg["attempts"] + rg["carries"] + rg["targets"]).mean())
            if u_r >= 3.0:
                active_rb_sum += float(rg["carries"].mean())
        if active_rb_sum > team_rb_cap and active_rb_sum > 1e-6:
            rb_scale_by_team[tm_u] = round(max(0.55, team_rb_cap / active_rb_sum), 4)
        else:
            rb_scale_by_team[tm_u] = 1.0

    seen_players: set[tuple[str, str]] = set()
    for (tm, pnorm), grp in recent_pool.groupby(["team", "player_norm"]):
        tm_s = str(tm).upper()
        if q_norm and q_norm not in pnorm:
            continue
        last_r = grp.sort_values("week").iloc[-1]
        pos = str(last_r.get("position") or "").upper()
        if pos not in {"QB", "RB", "WR", "TE"}:
            continue
        # Require meaningful recent activity unless user explicitly searched a player
        avg_use = float((grp["attempts"] + grp["carries"] + grp["targets"]).mean())
        if not q_norm and ((pos == "QB" and avg_use < 15.0) or (pos != "QB" and avg_use < 3.0)):
            continue
        # Skip backup QBs when team already has a clear active QB1 (unless explicitly searched)
        if not q_norm and pos == "QB" and tm_s in primary_qb_by_team and pnorm != primary_qb_by_team[tm_s]:
            continue

        inj_rec = inj_by_player.get(pnorm)
        if inj_rec and float(inj_rec.get("miss_prob", 0.0)) >= 0.70 and not q_norm:
            continue

        if (tm_s, pnorm) in seen_players:
            continue
        seen_players.add((tm_s, pnorm))

        g = game_by_team.get(tm_s)
        opp_s = ""
        ev_total = 44.5
        wp_delta = 0.0
        ev_slug_val = ""
        matchup_lbl = tm_s
        ev_date = ""
        if g:
            away_t = str(g["away_team"]).upper()
            home_t = str(g["home_team"]).upper()
            opp_s = home_t if tm_s == away_t else away_t
            ev_total = float(g.get("main_total_line") or g.get("proj_total") or 44.5)
            h_wp = float(g.get("sharp_home_prob") or g.get("model_home_prob") or 0.5)
            tm_wp = h_wp if tm_s == home_t else (1.0 - h_wp)
            wp_delta = tm_wp - 0.50
            ev_slug_val = str(g.get("event_slug") or "")
            matchup_lbl = str(g.get("matchup") or f"{away_t} @ {home_t}")
            ev_date = str(g.get("event_date") or "")

        p_full = df[(df["player_norm"] == pnorm) & (df["team"] == tm_s)]
        if len(p_full) < 2:
            p_full = df[df["player_norm"] == pnorm]

        reg_info = regimes.get(tm_s) or {}
        reg_decay = float(reg_info["recent_decay"]) if reg_info.get("recent_decay") is not None else None

        # Choose prop list: custom single prop if requested, else standard position card
        if custom_prop_type and custom_prop_type.upper() in PROP_TYPE_SPEC:
            pt_u = custom_prop_type.upper()
            line_v = float(custom_line) if custom_line is not None else 1.0
            prop_specs = [(pt_u, line_v)]
        else:
            prop_specs = _default_props_for_pos(pos)

        rb_cap_mult = rb_scale_by_team.get(tm_s, 1.0) if pos == "RB" else 1.0

        props_out: list[dict[str, Any]] = []
        for ptype, default_ln in prop_specs:
            if ptype not in PROP_TYPE_SPEC:
                continue
            stat_col, dist_fam = PROP_TYPE_SPEC[ptype]
            opp_m = pos_m.get((opp_s, pos, stat_col), team_m.get((opp_s, stat_col), 1.0)) if opp_s else 1.0
            base_env = 1.0 if ptype == "INT" else float(max(0.88, min(1.12, 1.0 + env_scale * ((ev_total - 44.5) / 44.5))))
            if ptype != "INT":
                if ptype in {"RUSH_YDS", "RUSH_ATT"}:
                    base_env *= max(0.93, min(1.09, 1.0 - 0.65 * script_scale * wp_delta)) if pos == "QB" else max(0.92, min(1.08, 1.0 + script_scale * wp_delta))
                    if pos == "RB" and rb_cap_mult < 0.999:
                        base_env *= rb_cap_mult
                elif ptype in {"PASS_YDS", "PASS_ATT", "PASS_COMP", "REC", "REC_YDS"}:
                    base_env *= max(0.94, min(1.06, 1.0 - 0.5 * script_scale * wp_delta))
                elif ptype in {"ANYTIME_TD", "PASS_TD", "PPR_FPTS"}:
                    base_env *= max(0.94, min(1.06, 1.0 + 0.6 * script_scale * wp_delta))

            inj_m, notes = compute_live_prop_injury_modifiers(
                raw_inj, df, player_team=tm_s, opp_team=opp_s, player_pos=pos, player_norm=pnorm, prop_type=ptype
            ) if opp_s else (1.0, [])
            if reg_info.get("note"):
                notes.append(f"Regime: {reg_info['note']}")
            if pos == "RB" and rb_cap_mult < 0.98 and ptype in {"RUSH_YDS", "RUSH_ATT"}:
                notes.append(f"RB committee share ({rb_cap_mult:.2f}x)")

            # Keep display probabilities coherent with parametric median (disable strong pull-to-0.5 tail shrinkage on explorer)
            exp_proj_cfg = dict(proj_cfg)
            exp_proj_cfg["tail_shrinkage_toward_half"] = min(0.08, float(proj_cfg.get("tail_shrinkage_toward_half", 0.0)))

            res = project_player_prop_prob(
                p_full,
                stat_col=stat_col,
                dist_family=dist_fam,
                line=default_ln,
                opp_multiplier=opp_m,
                proj_cfg=exp_proj_cfg,
                game_env_multiplier=base_env,
                injury_context_multiplier=inj_m,
                regime_override_decay=reg_decay,
            )
            if not res:
                continue
            # Pick a clean player-appropriate reference line near projected mean when not custom (yards AND discrete counts!)
            ref_ln = default_ln
            if custom_line is None:
                if ptype in {"PASS_YDS", "RUSH_YDS", "REC_YDS", "SCRIM_YDS"}:
                    step = 25.0 if ptype == "PASS_YDS" else 10.0
                    ref_ln = max(step, round(res["proj_mean"] / step) * step)
                elif ptype == "RUSH_ATT":
                    ref_ln = float(max(4, round(res["proj_mean"])))
                elif ptype == "REC":
                    ref_ln = float(max(2, round(res["proj_mean"])))
                elif ptype == "PASS_TD":
                    ref_ln = float(max(1, round(res["proj_mean"])))
                if abs(ref_ln - default_ln) > 1e-6:
                    res2 = project_player_prop_prob(
                        p_full, stat_col=stat_col, dist_family=dist_fam, line=ref_ln,
                        opp_multiplier=opp_m, proj_cfg=exp_proj_cfg, game_env_multiplier=base_env,
                        injury_context_multiplier=inj_m, regime_override_decay=reg_decay,
                    )
                    if res2:
                        res = res2

            p_yes = float(res["prob_yes"])
            props_out.append(
                {
                    "prop_type": ptype,
                    "line": round(ref_ln, 1),
                    "prob_over": round(p_yes, 4),
                    "prob_under": round(1.0 - p_yes, 4),
                    "over_fair_cents": round(p_yes * 100.0, 1),
                    "under_fair_cents": round((1.0 - p_yes) * 100.0, 1),
                    "over_fair_odds": prob_to_american_odds(p_yes),
                    "proj_mean": res["proj_mean"],
                    "proj_median": res["proj_median"],
                    "skew_ratio": res["skew_ratio"],
                    "right_skew_trap": res["right_skew_trap"],
                    "opp_mult": res["opp_mult"],
                    "env_mult": res["game_env_mult"],
                    "inj_mult": res["inj_ctx_mult"],
                    "recent_last4": res["recent_last4"],
                    "notes": notes,
                }
            )

        if props_out:
            inj_tag = ""
            if inj_rec and float(inj_rec.get("miss_prob", 0.0)) >= 0.15:
                inj_tag = str(inj_rec.get("status") or "Q")
            out_rows.append(
                {
                    "player_name": str(last_r.get("player_name") or pnorm.title()),
                    "player_norm": pnorm,
                    "position": pos,
                    "team": tm_s,
                    "opp_team": opp_s,
                    "event_slug": ev_slug_val,
                    "event_date": ev_date,
                    "matchup": matchup_lbl,
                    "injury_status": inj_tag,
                    "avg_usage": round(avg_use, 1),
                    "props": props_out,
                }
            )

    out_rows.sort(key=lambda r: (str(r.get("event_date") or "9999"), str(r.get("matchup") or ""), -float(r.get("avg_usage") or 0.0)))
    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_version": str(cfg_p.stem),
        "total_players": len(out_rows),
        "games": [{"event_slug": g["event_slug"], "matchup": g["matchup"], "event_date": g["event_date"]} for g in nfl_games],
        "players": out_rows,
    }
    if cache_key is not None:
        _NFL_PROPS_CACHE[cache_key] = (now_ts, payload)
    return payload
