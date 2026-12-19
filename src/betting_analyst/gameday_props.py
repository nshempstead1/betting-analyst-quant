"""Read-Only Live NFL Gameday Props, Ladders & Same-Game Script Hub.

Strictly keyless public market data from `gateway.polymarket.us` (zero API keys, zero order code),
enriched with `nfl_props_v4` parametric player projections (Zero-Inflated Gamma / NegBin / Poisson)
and exact Polymarket US API taker rebate math (`70%` daily rebate through Dec 31, 2026).

Powers the interactive `Props & SGP` dashboard tab (`GET /api/gameday-props`). All order previews
and user-confirmed submissions route through the existing preview-first gateways in `dashboard.py`
(`/api/order/preview-custom`, `/api/order/submit`, `/api/combo/quote`, `/api/combo/accept`).
"""

from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from polymarket_us import PolymarketUS

from betting_analyst.pm_us_paper import (
    DEFAULT_TAKER_FEE_THETA,
    polymarket_us_gross_fee,
    polymarket_us_net_api_taker_theta,
)
from betting_analyst.pm_us_props import (
    DEFAULT_PLAYER_CACHE,
    compute_live_prop_injury_modifiers,
    compute_position_defense_multipliers,
    fetch_and_cache_nfl_player_weeks,
    load_nfl_prop_regimes,
    normalize_player_name,
    project_player_prop_prob,
)
from betting_analyst.projections_explorer import (
    DEFAULT_CONFIGS_DIR,
    PROP_TYPE_SPEC,
)

# Map Polymarket US `sportsMarketType` -> (canonical_stat_key, human_label, sort_rank, nfl_props_v4_key)
PLAYER_MARKET_TYPE_MAP: dict[str, tuple[str, str, int, str | None]] = {
    "football_player_receiving_yards": ("REC_YDS", "Receiving Yards", 1, "REC_YDS"),
    "football_player_receptions": ("REC", "Receptions", 2, "REC"),
    "football_player_rushing_yards": ("RUSH_YDS", "Rushing Yards", 3, "RUSH_YDS"),
    "football_player_passing_yards": ("PASS_YDS", "Passing Yards", 4, "PASS_YDS"),
    "football_player_touchdowns": ("ANYTIME_TD", "Touchdowns (1+ / 2+)", 5, "ANYTIME_TD"),
    "football_player_passing_touchdowns": ("PASS_TD", "Passing TDs", 6, "PASS_TD"),
    "football_player_scrimmage_yards": ("SCRIM_YDS", "Scrimmage Yards", 7, "SCRIM_YDS"),
    "football_player_rushing_attempts": ("RUSH_ATT", "Rushing Attempts", 8, "RUSH_ATT"),
    "football_player_fantasy_points_ppr": ("PPR_FPTS", "Fantasy Points (PPR)", 9, "PPR_FPTS"),
    "football_player_longest_reception": ("LONG_REC", "Longest Reception", 10, None),
    "football_player_passing_attempts": ("PASS_ATT", "Passing Attempts", 11, "PASS_ATT"),
    "football_player_passing_completions": ("PASS_COMP", "Completions", 12, "PASS_COMP"),
    "football_player_interceptions_thrown": ("INT", "Interceptions Thrown", 13, "INT"),
    "football_player_first_touchdown": ("FIRST_TD", "First Game TD", 14, None),
    "football_player_team_first_touchdown": ("TEAM_FIRST_TD", "Team First TD", 15, None),
    "football_player_most_passing_yards": ("MOST_PASS_YDS", "Most Passing Yards", 16, None),
}

GAME_MARKET_BUCKET_MAP: dict[str, tuple[str, str, int]] = {
    "football_team_full_game_winner": ("main", "Moneyline", 1),
    "football_team_full_game_spread": ("main", "Spread", 2),
    "football_team_full_game_total": ("main", "Game Total", 3),
    "football_team_points_full_game_total": ("team_totals", "Team Totals", 4),
    "football_team_total_touchdowns": ("team_totals", "Team TDs", 5),
    "football_team_total_field_goals_made": ("team_totals", "Team FGs", 6),
    "football_team_total_offensive_yards": ("team_totals", "Team Yards", 7),
    "football_team_first_half_winner": ("halves", "1st Half ML", 10),
    "football_team_first_half_spread": ("halves", "1st Half Spread", 11),
    "football_team_first_half_total": ("halves", "1st Half Total", 12),
    "football_game_first_half_total": ("halves", "1st Half Game Total", 13),
    "football_team_second_half_winner": ("halves", "2nd Half ML", 14),
    "football_team_second_half_spread": ("halves", "2nd Half Spread", 15),
    "football_team_second_half_total": ("halves", "2nd Half Total", 16),
    "football_game_second_half_total": ("halves", "2nd Half Game Total", 17),
    "football_team_first_quarter_winner": ("quarters", "1Q ML", 20),
    "football_team_first_quarter_spread": ("quarters", "1Q Spread", 21),
    "football_game_first_quarter_total": ("quarters", "1Q Total", 22),
    "football_team_second_quarter_winner": ("quarters", "2Q ML", 23),
    "football_team_second_quarter_spread": ("quarters", "2Q Spread", 24),
    "football_game_second_quarter_total": ("quarters", "2Q Total", 25),
    "football_team_third_quarter_winner": ("quarters", "3Q ML", 26),
    "football_team_third_quarter_spread": ("quarters", "3Q Spread", 27),
    "football_game_third_quarter_total": ("quarters", "3Q Total", 28),
    "football_team_fourth_quarter_winner": ("quarters", "4Q ML", 29),
    "football_team_fourth_quarter_spread": ("quarters", "4Q Spread", 30),
    "football_game_fourth_quarter_total": ("quarters", "4Q Total", 31),
    "football_game_first_touchdown": ("specials", "First Team TD", 40),
    "football_game_first_score": ("specials", "First Score", 41),
    "football_game_race_to_points": ("specials", "Race to Points", 42),
    "football_game_exact_margin": ("specials", "Winning Margin", 43),
    "football_game_double_result": ("specials", "HT / FT Double Result", 44),
    "football_game_overtime": ("specials", "Overtime", 45),
    "football_game_safety": ("specials", "Safety", 46),
    "football_game_total_defensive_special_teams_touchdowns": ("specials", "Def / ST TD", 47),
    "football_game_total_two_point_conversions": ("specials", "2-Pt Conversion", 48),
}

_HUB_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_NFL_EVENTS_CACHE: tuple[float, list[dict[str, Any]]] | None = None
_PLAYER_STATS_CACHE: tuple[float, pd.DataFrame, dict[tuple[str, str], float], dict[tuple[str, str, str], float], dict[str, Any]] | None = None


def _qval(q: Any) -> float | None:
    if isinstance(q, dict):
        q = q.get("value")
    if q is None or q == "":
        return None
    try:
        v = float(q)
        return round(v, 4) if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _parse_event_teams_from_slug(slug: str) -> tuple[str, str]:
    m = re.match(r"^nfl-([a-z]{2,4})-([a-z]{2,4})-\d{4}-\d{2}-\d{2}$", str(slug or "").strip().lower())
    if m:
        return m.group(1).upper(), m.group(2).upper()
    return "", ""


def _extract_player_name_from_question(question: str) -> str:
    q = str(question or "").strip()
    if not q:
        return ""
    m = re.match(r"^Will\s+(.+?)\s+(?:record|score|throw|have|catch|rush|pass|complete|attempt|be)\b", q, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    if ":" in q:
        return q.split(":", 1)[-1].strip()
    return q


def _compute_side_fee_profile(
    price_paid: float | None,
    theta: float = DEFAULT_TAKER_FEE_THETA,
    rebate_rate: float = 0.70,
) -> dict[str, float | None]:
    if price_paid is None or not (0.0 < price_paid < 1.0):
        return {
            "gross_fee_cents": None,
            "rebate_cents": None,
            "net_fee_cents": None,
            "net_cost": None,
        }
    gross = float(polymarket_us_gross_fee(1.0, price_paid, theta=theta, round_up_cent=False))
    rebate = gross * float(rebate_rate)
    net_fee = max(0.0, gross - rebate)
    return {
        "gross_fee_cents": round(gross * 100.0, 3),
        "rebate_cents": round(rebate * 100.0, 3),
        "net_fee_cents": round(net_fee * 100.0, 3),
        "net_cost": round(min(0.999, price_paid + net_fee), 5),
    }


def _load_nfl_player_model_context(
    player_cache_path: Path = DEFAULT_PLAYER_CACHE,
    config_path: Path = DEFAULT_CONFIGS_DIR / "nfl_props_v4.json",
) -> tuple[pd.DataFrame, dict[tuple[str, str], float], dict[tuple[str, str, str], float], dict[str, Any]] | None:
    global _PLAYER_STATS_CACHE
    now_t = time.time()
    if _PLAYER_STATS_CACHE is not None and (now_t - _PLAYER_STATS_CACHE[0]) < 600.0:
        return _PLAYER_STATS_CACHE[1], _PLAYER_STATS_CACHE[2], _PLAYER_STATS_CACHE[3], _PLAYER_STATS_CACHE[4]

    if not player_cache_path.exists():
        return None
    try:
        df = fetch_and_cache_nfl_player_weeks(cache_path=player_cache_path, force_refresh=False)
        if df.empty:
            return None
        df = df.copy()
        df["team"] = df["team"].astype(str).str.upper()
        name_col = "player_display_name" if "player_display_name" in df.columns else "player_name"
        df["player_norm"] = df[name_col].map(normalize_player_name)
        cfg: dict[str, Any] = {}
        if config_path.exists():
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
        proj_c = cfg.get("projection") or {}
        pos_m, team_m = compute_position_defense_multipliers(
            df,
            shrinkage=float(proj_c.get("opp_defense_shrinkage", 0.45)),
            clip_min=float(proj_c.get("opp_defense_clip_min", 0.80)),
            clip_max=float(proj_c.get("opp_defense_clip_max", 1.25)),
        )
        _PLAYER_STATS_CACHE = (now_t, df, team_m, pos_m, cfg)
        return df, team_m, pos_m, cfg
    except Exception:
        return None


def discover_upcoming_nfl_game_events(
    client: Any | None = None,
    *,
    max_days_ahead: int = 8,
    cache_ttl_s: float = 60.0,
) -> list[dict[str, Any]]:
    """List live upcoming NFL full-game events from keyless public `gateway.polymarket.us`."""
    global _NFL_EVENTS_CACHE
    now_t = time.time()
    if client is None and _NFL_EVENTS_CACHE is not None and (now_t - _NFL_EVENTS_CACHE[0]) < cache_ttl_s:
        return list(_NFL_EVENTS_CACHE[1])

    cli = client or PolymarketUS()
    now_utc = datetime.now(timezone.utc)
    cutoff_utc = now_utc + timedelta(days=max_days_ahead)
    found: dict[str, dict[str, Any]] = {}

    def _consider(ev: dict[str, Any]) -> None:
        slug = str(ev.get("slug") or "").strip().lower()
        if not re.match(r"^nfl-[a-z]{2,4}-[a-z]{2,4}-\d{4}-\d{2}-\d{2}$", slug):
            return
        if not ev.get("active") or ev.get("closed"):
            return
        st_raw = str(ev.get("startTime") or "").strip()
        try:
            st_dt = datetime.fromisoformat(st_raw.replace("Z", "+00:00"))
            if st_dt.tzinfo is None:
                st_dt = st_dt.replace(tzinfo=timezone.utc)
        except Exception:
            return
        # Allow live in-progress games up to 4 hours after kickoff and upcoming games within max_days_ahead
        if st_dt < (now_utc - timedelta(hours=4)) or st_dt > cutoff_utc:
            return
        away_c, home_c = _parse_event_teams_from_slug(slug)
        found[slug] = {
            "event_slug": slug,
            "title": str(ev.get("title") or f"{away_c} vs. {home_c}"),
            "away_team": away_c,
            "home_team": home_c,
            "start_time": st_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "is_today": st_dt.date() == now_utc.date() or (st_dt - now_utc).total_seconds() <= 14 * 3600,
            "is_bears": "CHI" in (away_c, home_c),
            "is_eagles": "PHI" in (away_c, home_c),
        }

    # Public seriesId=2 list + fallback targeted search for today's featured games
    try:
        offset = 0
        for _ in range(4):
            resp = cli.events.list({"seriesId": "2", "active": True, "closed": False, "limit": 100, "offset": offset})
            evs = resp.get("events") or []
            for e in evs:
                _consider(e)
            if len(evs) < 100:
                break
            offset += 100
    except Exception:
        pass

    for q in ("nfl-chi", "nfl-sea-phi", "Bears", "Eagles"):
        if len(found) >= 2 and any(v["is_bears"] for v in found.values()) and any(v["is_eagles"] for v in found.values()):
            break
        try:
            res = cli.search.query({"query": q, "limit": 15})
            for e in res.get("events") or []:
                _consider(e)
        except Exception:
            pass

    games = sorted(
        found.values(),
        key=lambda g: (
            0 if g["is_today"] else 1,
            0 if g["is_bears"] else (1 if g["is_eagles"] else 2),
            g["start_time"],
            g["event_slug"],
        ),
    )
    if client is None:
        _NFL_EVENTS_CACHE = (now_t, games)
    return games


def _build_quick_ladders(
    event_slug: str,
    away_team: str,
    home_team: str,
    players: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build curated one-tap ladder presets strictly from live open Polymarket US markets."""
    by_norm = {p["player_norm"]: p for p in players}
    presets: list[dict[str, Any]] = []

    def _add_preset(
        preset_id: str,
        label: str,
        subtitle: str,
        player_key: str,
        stat_key: str,
        min_line: float | None = None,
        max_line: float | None = None,
        featured: bool = False,
    ) -> None:
        p = by_norm.get(normalize_player_name(player_key))
        if not p:
            return
        grp = (p.get("ladders") or {}).get(stat_key)
        if not grp:
            return
        rungs = [
            r for r in grp["rungs"]
            if r.get("yes_ask") is not None
            and (min_line is None or (r.get("line") is not None and float(r["line"]) >= min_line))
            and (max_line is None or (r.get("line") is not None and float(r["line"]) <= max_line))
        ]
        if len(rungs) < 2:
            return
        presets.append(
            {
                "id": preset_id,
                "label": label,
                "subtitle": subtitle,
                "event_slug": event_slug,
                "player_name": p["player_name"],
                "player_norm": p["player_norm"],
                "team": p["team"],
                "stat_key": stat_key,
                "stat_label": grp["stat_label"],
                "featured": featured,
                "rung_slugs": [r["market_slug"] for r in rungs],
                "min_line": rungs[0]["line"],
                "max_line": rungs[-1]["line"],
                "rung_count": len(rungs),
            }
        )

    # Featured DeVonta Smith 60 -> 100 Receiving Yards Ladder (exact user starter request!)
    _add_preset(
        "devonta-60-100",
        "DeVonta Smith 60→100 Rec Yds",
        "5 rungs (60+, 70+, 80+, 90+, 100+)",
        "DeVonta Smith",
        "REC_YDS",
        min_line=60.0,
        max_line=100.0,
        featured=True,
    )
    _add_preset("devonta-rec", "DeVonta Smith 4→8 Rec", "Receptions ceiling ladder", "DeVonta Smith", "REC", 4.0, 8.0)
    _add_preset("jsn-recyd", "JSN 80→130 Rec Yds", "Jaxon Smith-Njigba ceiling", "Jaxon Smith-Njigba", "REC_YDS", 80.0, 130.0)
    _add_preset("saquon-rush", "Saquon Barkley Rush Yds", "Rushing yardage ladder", "Saquon Barkley", "RUSH_YDS", 50.0, 110.0)
    _add_preset("darnold-pass", "Sam Darnold Pass Yds", "Passing yardage ladder", "Sam Darnold", "PASS_YDS", 225.0, 325.0)

    # Bears vs Bills Hero Ladders
    _add_preset("caleb-pass", "Caleb Williams Pass Yds", "Bears QB air-raid ladder", "Caleb Williams", "PASS_YDS", 225.0, 350.0, featured=True)
    _add_preset("odunze-recyd", "Rome Odunze Rec Yds", "Bears WR1 ceiling ladder", "Rome Odunze", "REC_YDS", 50.0, 110.0, featured=True)
    _add_preset("burden-recyd", "Luther Burden III Rec Yds", "Bears playmaker ladder", "Luther Burden III", "REC_YDS", 50.0, 100.0, featured=True)
    _add_preset("swift-rush", "D'Andre Swift Rush Yds", "Bears RB1 ground ladder", "D'Andre Swift", "RUSH_YDS", 50.0, 100.0, featured=True)
    _add_preset("monangai-rush", "Kyle Monangai Rush Yds", "Bears RB2 breakout ladder", "Kyle Monangai", "RUSH_YDS", 40.0, 90.0)
    _add_preset("allen-rush", "Josh Allen Rush Yds", "Bills QB scramble ladder", "Josh Allen", "RUSH_YDS", 30.0, 70.0)
    _add_preset("cook-rush", "James Cook III Rush Yds", "Bills RB1 ceiling ladder", "James Cook III", "RUSH_YDS", 70.0, 130.0)
    _add_preset("djmoore-recyd", "DJ Moore Rec Yds", "Revenge-game receiving ladder", "DJ Moore", "REC_YDS", 50.0, 100.0)
    _add_preset("shakir-recyd", "Khalil Shakir Rec Yds", "Bills slot volume ladder", "Khalil Shakir", "REC_YDS", 50.0, 100.0)
    _add_preset("kincaid-recyd", "Dalton Kincaid Rec Yds", "Bills TE receiving ladder", "Dalton Kincaid", "REC_YDS", 40.0, 80.0)

    # Fallback: auto-add top 4 multi-rung ladders if a generic NFL game is opened
    if len(presets) < 4:
        existing_pairs = {(x["player_norm"], x["stat_key"]) for x in presets}
        for p in players:
            for sk, grp in (p.get("ladders") or {}).items():
                if sk not in {"REC_YDS", "RUSH_YDS", "PASS_YDS", "REC"}:
                    continue
                if (p["player_norm"], sk) in existing_pairs:
                    continue
                rungs = [r for r in grp["rungs"] if r.get("yes_ask") is not None and 0.12 <= float(r["yes_ask"]) <= 0.72]
                if len(rungs) >= 3:
                    presets.append(
                        {
                            "id": f"auto-{p['player_norm'].replace(' ', '-')}-{sk.lower()}",
                            "label": f"{p['player_name']} {grp['stat_label']}",
                            "subtitle": f"{len(rungs)} rungs ({rungs[0]['line']}→{rungs[-1]['line']})",
                            "event_slug": event_slug,
                            "player_name": p["player_name"],
                            "player_norm": p["player_norm"],
                            "team": p["team"],
                            "stat_key": sk,
                            "stat_label": grp["stat_label"],
                            "featured": False,
                            "rung_slugs": [r["market_slug"] for r in rungs[:5]],
                            "min_line": rungs[0]["line"],
                            "max_line": rungs[min(4, len(rungs) - 1)]["line"],
                            "rung_count": min(5, len(rungs)),
                        }
                    )
                    existing_pairs.add((p["player_norm"], sk))
                if len(presets) >= 8:
                    break
            if len(presets) >= 8:
                break

    return presets


def _build_sgp_scripts(
    event_slug: str,
    away_team: str,
    home_team: str,
    players: list[dict[str, Any]],
    game_markets: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Build correlated Same-Game scripts strictly from LIVE open Polymarket US slugs."""
    by_norm = {p["player_norm"]: p for p in players}
    main_mkts = game_markets.get("main") or []

    def _find_prop(player_name: str, stat_key: str, target_ask: float = 0.45, min_line: float | None = None) -> dict[str, Any] | None:
        p = by_norm.get(normalize_player_name(player_name))
        if not p:
            return None
        grp = (p.get("ladders") or {}).get(stat_key)
        if not grp:
            return None
        cands = [
            r for r in grp["rungs"]
            if r.get("yes_ask") is not None
            and (min_line is None or (r.get("line") is not None and float(r["line"]) >= min_line))
        ]
        if not cands:
            return None
        return min(cands, key=lambda r: abs(float(r["yes_ask"]) - target_ask))

    def _find_main(mtype_sub: str, target_ask: float = 0.50) -> dict[str, Any] | None:
        cands = [m for m in main_mkts if m.get("sports_market_type") == mtype_sub and m.get("yes_ask") is not None]
        if not cands:
            return None
        return min(cands, key=lambda m: abs(float(m["yes_ask"]) - target_ask))

    scripts: list[dict[str, Any]] = []

    def _make_script(sid: str, title: str, angle: str, raw_legs: list[tuple[dict[str, Any] | None, str]]) -> None:
        legs: list[dict[str, Any]] = []
        seen: set[str] = set()
        for m, side in raw_legs:
            if not m:
                continue
            slug = m["market_slug"]
            if slug in seen:
                continue
            px = m["yes_ask"] if side == "YES" else m["no_ask"]
            if px is None:
                continue
            seen.add(slug)
            legs.append(
                {
                    "market_slug": slug,
                    "side": side,
                    "selection": m["label"],
                    "price_paid": px,
                    "best_bid": m["yes_bid"] if side == "YES" else m["no_bid"],
                    "model_prob": m.get("model_prob") if side == "YES" else (round(1.0 - m["model_prob"], 4) if m.get("model_prob") is not None else None),
                    "category": m.get("stat_label") or m.get("bucket_label") or "Prop",
                }
            )
        if len(legs) >= 2:
            ind_prob = 1.0
            for l in legs:
                ind_prob *= max(0.02, min(0.98, float(l["price_paid"])))
            scripts.append(
                {
                    "id": sid,
                    "title": title,
                    "angle": angle,
                    "legs": legs,
                    "leg_count": len(legs),
                    "implied_parlay_mult": round(1.0 / max(0.005, ind_prob), 2),
                }
            )

    if away_team == "CHI" or home_team == "CHI":
        ml = _find_main("football_team_full_game_winner")
        sp = _find_main("football_team_full_game_spread", 0.50)
        tot = _find_main("football_team_full_game_total", 0.50)
        chi_side = "YES" if away_team == "CHI" else "NO"
        buf_side = "NO" if away_team == "CHI" else "YES"

        _make_script(
            "bears-air-raid",
            "Bears Air Raid (Caleb + Odunze + Burden)",
            "Positive correlation: Bears keep pace or win through Caleb Williams targeting Rome Odunze & Luther Burden III.",
            [
                (ml, chi_side),
                (_find_prop("Caleb Williams", "PASS_YDS", 0.48), "YES"),
                (_find_prop("Rome Odunze", "REC_YDS", 0.45), "YES"),
                (_find_prop("Luther Burden III", "REC_YDS", 0.45), "YES"),
            ],
        )
        _make_script(
            "bears-ground-pound",
            "Bears Ground & Pound (Soldier Field Script)",
            "Bears cover & control clock behind D'Andre Swift and Kyle Monangai rushing volume.",
            [
                (sp, chi_side),
                (_find_prop("D'Andre Swift", "RUSH_YDS", 0.50), "YES"),
                (_find_prop("Kyle Monangai", "RUSH_YDS", 0.48), "YES"),
                (_find_prop("D'Andre Swift", "ANYTIME_TD", 0.50, min_line=1.0), "YES"),
            ],
        )
        _make_script(
            "bears-bills-shootout",
            "Bears–Bills Primetime Shootout",
            "High-total back-and-forth: Over + both QBs clearing passing yardage + top WRs.",
            [
                (tot, "YES"),
                (_find_prop("Caleb Williams", "PASS_YDS", 0.50), "YES"),
                (_find_prop("Josh Allen", "PASS_YDS", 0.50), "YES"),
                (_find_prop("Rome Odunze", "REC_YDS", 0.50), "YES"),
                (_find_prop("Khalil Shakir", "REC_YDS", 0.50), "YES"),
            ],
        )
        _make_script(
            "bills-control",
            "Bills Control & James Cook",
            "Bills lead script: Buffalo ML + James Cook rushing + Josh Allen scramble + Dalton Kincaid.",
            [
                (ml, buf_side),
                (_find_prop("James Cook III", "RUSH_YDS", 0.50), "YES"),
                (_find_prop("Josh Allen", "RUSH_YDS", 0.48), "YES"),
                (_find_prop("Dalton Kincaid", "REC_YDS", 0.48), "YES"),
            ],
        )

    if away_team == "PHI" or home_team == "PHI":
        ml = _find_main("football_team_full_game_winner")
        phi_side = "NO" if home_team == "PHI" else "YES"
        sea_side = "YES" if away_team == "SEA" else "NO"
        _make_script(
            "devonta-ceiling",
            "DeVonta Smith Ceiling Script (Yds + Rec + TD)",
            "Correlated single-player stack: DeVonta Smith 70+ rec yds + 5+ receptions + Anytime TD.",
            [
                (_find_prop("DeVonta Smith", "REC_YDS", 0.40, min_line=70.0), "YES"),
                (_find_prop("DeVonta Smith", "REC", 0.55, min_line=5.0), "YES"),
                (_find_prop("DeVonta Smith", "ANYTIME_TD", 0.30, min_line=1.0), "YES"),
            ],
        )
        _make_script(
            "eagles-win-script",
            "Eagles Win + Saquon + DeVonta",
            "Philadelphia wins at home behind Saquon Barkley rushing + DeVonta Smith 60+ receiving yards.",
            [
                (ml, phi_side),
                (_find_prop("Saquon Barkley", "RUSH_YDS", 0.50), "YES"),
                (_find_prop("DeVonta Smith", "REC_YDS", 0.50, min_line=60.0), "YES"),
            ],
        )
        _make_script(
            "seahawks-air-show",
            "Seahawks Air Show (Darnold + JSN)",
            "Seattle moves the ball through Sam Darnold feeding Jaxon Smith-Njigba.",
            [
                (ml, sea_side),
                (_find_prop("Sam Darnold", "PASS_YDS", 0.50), "YES"),
                (_find_prop("Jaxon Smith-Njigba", "REC_YDS", 0.48), "YES"),
                (_find_prop("Jaxon Smith-Njigba", "ANYTIME_TD", 0.45, min_line=1.0), "YES"),
            ],
        )

    return scripts


def build_gameday_nfl_hub(
    event_slug: str | None = None,
    *,
    client: Any | None = None,
    cache_ttl_s: float = 15.0,
    player_cache_path: Path = DEFAULT_PLAYER_CACHE,
    config_path: Path = DEFAULT_CONFIGS_DIR / "nfl_props_v4.json",
) -> dict[str, Any]:
    """Fetch and enrich ALL live Polymarket US player props, ladders & game markets for an NFL event.

    Strictly keyless public market data (`gateway.polymarket.us` only — zero auth keys, zero orders).
    """
    now_t = time.time()
    now_utc = datetime.now(timezone.utc)
    checked_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    cli = client or PolymarketUS()

    games = discover_upcoming_nfl_game_events(client=cli if client is not None else None)
    selected_slug = str(event_slug or "").strip().lower()
    if not selected_slug and games:
        selected_slug = games[0]["event_slug"]

    cache_key = selected_slug or "__default__"
    if client is None and cache_key in _HUB_CACHE and (now_t - _HUB_CACHE[cache_key][0]) < cache_ttl_s:
        return _HUB_CACHE[cache_key][1]

    net_theta, rebate_rate = polymarket_us_net_api_taker_theta(DEFAULT_TAKER_FEE_THETA, now_utc=now_utc)
    if not selected_slug:
        return {
            "checked_utc": checked_utc,
            "games": games,
            "selected_event": None,
            "api_rebate_pct": round(rebate_rate * 100.0, 1),
            "gross_theta": DEFAULT_TAKER_FEE_THETA,
            "net_theta": net_theta,
            "players": [],
            "game_markets": {},
            "quick_ladders": [],
            "sgp_scripts": [],
        }

    ev_resp = cli.events.retrieve_by_slug(selected_slug)
    ev = ev_resp.get("event") or ev_resp or {}
    away_team, home_team = _parse_event_teams_from_slug(selected_slug)
    ev_title = str(ev.get("title") or f"{away_team} vs. {home_team}")
    ev_start = str(ev.get("startTime") or "")
    open_mkts = [
        m for m in (ev.get("markets") or [])
        if m.get("status") == "MARKET_STATUS_OPEN" and not m.get("closed") and m.get("active") is not False
    ]

    # Load nfl_props_v4 player context for live per-rung model fair probabilities
    model_ctx = _load_nfl_player_model_context(player_cache_path=player_cache_path, config_path=config_path)
    df_p = model_ctx[0] if model_ctx else None
    team_m = model_ctx[1] if model_ctx else {}
    pos_m = model_ctx[2] if model_ctx else {}
    prop_cfg = model_ctx[3] if model_ctx else {}
    proj_cfg = dict((prop_cfg.get("projection") or {}))
    proj_cfg["tail_shrinkage_toward_half"] = min(0.08, float(proj_cfg.get("tail_shrinkage_toward_half", 0.0)))
    raw_inj: dict[str, list[dict[str, Any]]] = {}
    inj_by_norm: dict[str, dict[str, Any]] = {}
    if df_p is not None:
        try:
            from betting_analyst.pregame_intel import _fetch_espn_injuries_cached

            raw_inj = _fetch_espn_injuries_cached("NFL") or {}
            for plist in raw_inj.values():
                for item in plist:
                    pn = normalize_player_name(item.get("name", ""))
                    if pn:
                        inj_by_norm[pn] = item
        except Exception:
            pass
    regimes = load_nfl_prop_regimes() if df_p is not None else {}

    # Pre-index player history frames + team/position lookup from parquet
    player_meta: dict[str, dict[str, Any]] = {}
    player_dfs: dict[str, pd.DataFrame] = {}
    if df_p is not None and not df_p.empty:
        ev_teams = {t for t in (away_team, home_team) if t}
        sub = df_p[df_p["team"].isin(ev_teams)] if ev_teams else df_p
        for pnorm, grp in sub.groupby("player_norm"):
            last_r = grp.sort_values(["season", "week"]).iloc[-1]
            pnorm_s = str(pnorm)
            player_dfs[pnorm_s] = grp
            player_meta[pnorm_s] = {
                "team": str(last_r.get("team") or "").upper(),
                "position": str(last_r.get("position") or "").upper(),
                "display_name": str(last_r.get("player_display_name") or ""),
            }
        # Also allow fuzzy match without suffix (e.g. "James Cook III" -> "james cook")
        for pnorm, meta in list(player_meta.items()):
            base_k = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", pnorm).strip()
            base_k = re.sub(r"\s+", " ", base_k)
            if base_k and base_k not in player_meta:
                player_meta[base_k] = meta
                player_dfs[base_k] = player_dfs[pnorm]

    players_map: dict[str, dict[str, Any]] = {}
    game_markets: dict[str, list[dict[str, Any]]] = {
        "main": [],
        "team_totals": [],
        "halves": [],
        "quarters": [],
        "specials": [],
    }
    team_by_player_from_tftd: dict[str, str] = {}

    # First pass: infer player team from team_first_touchdown slugs (e.g. `-tftd-chi-romodu`)
    for m in open_mkts:
        if m.get("sportsMarketType") == "football_player_team_first_touchdown":
            slug_s = str(m.get("slug") or "").lower()
            mt_t = re.search(r"-tftd-([a-z]{2,4})-", slug_s)
            pname = _extract_player_name_from_question(str(m.get("question") or m.get("title") or ""))
            if mt_t and pname:
                team_by_player_from_tftd[normalize_player_name(pname)] = mt_t.group(1).upper()

    for m in open_mkts:
        smt = str(m.get("sportsMarketType") or "").strip()
        slug = str(m.get("slug") or "").strip()
        if not slug:
            continue
        question = str(m.get("question") or m.get("title") or slug).strip()
        yes_bid = _qval(m.get("bestBidQuote"))
        yes_ask = _qval(m.get("bestAskQuote"))
        no_bid = round(1.0 - yes_ask, 4) if yes_ask is not None else None
        no_ask = round(1.0 - yes_bid, 4) if yes_bid is not None else None
        tick = float(m.get("orderPriceMinTickSize") or 0.01)
        min_qty = float(m.get("minimumTradeQty") or 1.0)
        raw_line = m.get("line")
        try:
            line_val = float(raw_line) if raw_line is not None and str(raw_line) != "" else None
        except (TypeError, ValueError):
            line_val = None

        yes_fee = _compute_side_fee_profile(yes_ask, DEFAULT_TAKER_FEE_THETA, rebate_rate)
        no_fee = _compute_side_fee_profile(no_ask, DEFAULT_TAKER_FEE_THETA, rebate_rate)

        if smt in PLAYER_MARKET_TYPE_MAP:
            stat_key, stat_label, stat_rank, v4_key = PLAYER_MARKET_TYPE_MAP[smt]
            pname = _extract_player_name_from_question(question)
            if not pname or pname.lower() in {"no touchdown", "none", "neither"}:
                continue
            pnorm = normalize_player_name(pname)
            base_norm = re.sub(r"\s+", " ", re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", pnorm)).strip()
            meta = player_meta.get(pnorm) or player_meta.get(base_norm) or {}
            tm = meta.get("team") or team_by_player_from_tftd.get(pnorm) or ""
            pos = meta.get("position") or ""
            opp_tm = home_team if tm == away_team else (away_team if tm == home_team else "")

            # Compute exact nfl_props_v4 probability for this specific rung when available
            model_prob: float | None = None
            proj_mean: float | None = None
            if v4_key and v4_key in PROP_TYPE_SPEC and line_val is not None and df_p is not None:
                p_hist = player_dfs.get(pnorm)
                if p_hist is None:
                    p_hist = player_dfs.get(base_norm)
                if p_hist is not None and not p_hist.empty:
                    stat_col, dist_fam = PROP_TYPE_SPEC[v4_key]
                    opp_mult = pos_m.get((opp_tm, pos, stat_col), team_m.get((opp_tm, stat_col), 1.0)) if opp_tm else 1.0
                    inj_mult, _ = (
                        compute_live_prop_injury_modifiers(
                            raw_inj, df_p, player_team=tm, opp_team=opp_tm, player_pos=pos, player_norm=pnorm, prop_type=v4_key
                        )
                        if (tm and opp_tm)
                        else (1.0, [])
                    )
                    reg_d = regimes.get(tm, {}).get("recent_decay") if tm else None
                    # Polymarket US integer rungs "60+ receiving yards" mean stat >= 60 (line=60 -> over 59.5 for discrete, >=60 for continuous)
                    eff_line = float(line_val)
                    try:
                        res = project_player_prop_prob(
                            p_hist,
                            stat_col=stat_col,
                            dist_family=dist_fam,
                            line=eff_line,
                            opp_multiplier=opp_mult,
                            proj_cfg=proj_cfg,
                            game_env_multiplier=1.0,
                            injury_context_multiplier=inj_mult,
                            regime_override_decay=float(reg_d) if reg_d is not None else None,
                        )
                        p_yes = res.get("prob_yes") if res else None
                        if p_yes is not None:
                            model_prob = round(float(p_yes), 4)
                            proj_mean = round(float(res["proj_mean"]), 2)
                    except Exception:
                        pass

            edge_yes_ioc = (
                round((model_prob - yes_fee["net_cost"]) * 100.0, 1)
                if (model_prob is not None and yes_fee["net_cost"] is not None)
                else None
            )
            edge_yes_mkr = (
                round((model_prob - yes_bid) * 100.0, 1)
                if (model_prob is not None and yes_bid is not None)
                else None
            )
            edge_no_ioc = (
                round(((1.0 - model_prob) - no_fee["net_cost"]) * 100.0, 1)
                if (model_prob is not None and no_fee["net_cost"] is not None)
                else None
            )
            edge_no_mkr = (
                round(((1.0 - model_prob) - no_bid) * 100.0, 1)
                if (model_prob is not None and no_bid is not None)
                else None
            )

            short_line = (
                f"{int(line_val)}+" if (line_val is not None and abs(line_val - round(line_val)) < 1e-6)
                else (f"{line_val}" if line_val is not None else "")
            )
            label = f"{pname} {short_line} {stat_label}".strip() if short_line else f"{pname} — {stat_label}"

            rung_obj = {
                "market_slug": slug,
                "question": question,
                "label": label,
                "player_name": pname,
                "player_norm": pnorm,
                "team": tm,
                "position": pos,
                "stat_key": stat_key,
                "stat_label": stat_label,
                "line": line_val,
                "line_display": short_line or stat_label,
                "tick": tick,
                "min_qty": min_qty,
                "yes_bid": yes_bid,
                "yes_ask": yes_ask,
                "no_bid": no_bid,
                "no_ask": no_ask,
                "yes_net_cost": yes_fee["net_cost"],
                "yes_gross_fee_c": yes_fee["gross_fee_cents"],
                "yes_rebate_c": yes_fee["rebate_cents"],
                "yes_net_fee_c": yes_fee["net_fee_cents"],
                "no_net_cost": no_fee["net_cost"],
                "no_gross_fee_c": no_fee["gross_fee_cents"],
                "no_rebate_c": no_fee["rebate_cents"],
                "no_net_fee_c": no_fee["net_fee_cents"],
                "model_prob": model_prob,
                "proj_mean": proj_mean,
                "edge_yes_ioc": edge_yes_ioc,
                "edge_yes_mkr": edge_yes_mkr,
                "edge_no_ioc": edge_no_ioc,
                "edge_no_mkr": edge_no_mkr,
            }

            p_entry = players_map.setdefault(
                pnorm,
                {
                    "player_name": pname,
                    "player_norm": pnorm,
                    "team": tm,
                    "position": pos,
                    "injury_status": str((inj_by_norm.get(pnorm) or {}).get("status") or ""),
                    "total_markets": 0,
                    "ladders": {},
                },
            )
            if not p_entry["team"] and tm:
                p_entry["team"] = tm
            if not p_entry["position"] and pos:
                p_entry["position"] = pos
            p_entry["total_markets"] += 1
            lad = p_entry["ladders"].setdefault(
                stat_key,
                {
                    "stat_key": stat_key,
                    "stat_label": stat_label,
                    "rank": stat_rank,
                    "proj_mean": proj_mean,
                    "rungs": [],
                },
            )
            if lad["proj_mean"] is None and proj_mean is not None:
                lad["proj_mean"] = proj_mean
            lad["rungs"].append(rung_obj)
        else:
            bucket, b_label, b_rank = GAME_MARKET_BUCKET_MAP.get(smt, ("specials", smt.replace("football_", "").replace("_", " ").title(), 99))
            is_main = bool(m.get("isMainLine") is True or m.get("isAlternate") is False)
            game_markets[bucket].append(
                {
                    "market_slug": slug,
                    "sports_market_type": smt,
                    "bucket": bucket,
                    "bucket_label": b_label,
                    "rank": b_rank,
                    "is_main": is_main,
                    "label": str(m.get("title") or question),
                    "question": question,
                    "line": line_val,
                    "tick": tick,
                    "min_qty": min_qty,
                    "yes_bid": yes_bid,
                    "yes_ask": yes_ask,
                    "no_bid": no_bid,
                    "no_ask": no_ask,
                    "yes_net_cost": yes_fee["net_cost"],
                    "yes_net_fee_c": yes_fee["net_fee_cents"],
                    "no_net_cost": no_fee["net_cost"],
                    "no_net_fee_c": no_fee["net_fee_cents"],
                }
            )

    # Sort each player's rungs ascending by line and ladders by stat rank
    players_out: list[dict[str, Any]] = []
    for p in players_map.values():
        sorted_ladders: dict[str, dict[str, Any]] = {}
        for sk, grp in sorted(p["ladders"].items(), key=lambda kv: kv[1]["rank"]):
            grp["rungs"].sort(key=lambda r: (float(r["line"]) if r["line"] is not None else 9999.0, r["market_slug"]))
            sorted_ladders[sk] = grp
        p["ladders"] = sorted_ladders
        players_out.append(p)
    players_out.sort(
        key=lambda p: (
            0 if p["team"] == "CHI" else (1 if p["team"] == "PHI" else 2),
            -p["total_markets"],
            p["player_name"],
        )
    )

    for bk in game_markets:
        game_markets[bk].sort(
            key=lambda m: (
                0 if m["is_main"] else 1,
                m["rank"],
                abs((float(m["yes_ask"]) - 0.50)) if m["yes_ask"] is not None else 1.0,
                float(m["line"]) if m["line"] is not None else 0.0,
            )
        )

    quick_ladders = _build_quick_ladders(selected_slug, away_team, home_team, players_out)
    sgp_scripts = _build_sgp_scripts(selected_slug, away_team, home_team, players_out, game_markets)

    payload = {
        "checked_utc": checked_utc,
        "games": games,
        "selected_event": {
            "event_slug": selected_slug,
            "title": ev_title,
            "away_team": away_team,
            "home_team": home_team,
            "start_time": ev_start,
            "open_markets_count": len(open_mkts),
            "player_count": len(players_out),
        },
        "api_rebate_pct": round(rebate_rate * 100.0, 1),
        "gross_theta": DEFAULT_TAKER_FEE_THETA,
        "net_theta": net_theta,
        "players": players_out,
        "game_markets": game_markets,
        "quick_ladders": quick_ladders,
        "sgp_scripts": sgp_scripts,
    }
    if client is None:
        _HUB_CACHE[cache_key] = (now_t, payload)
    return payload
