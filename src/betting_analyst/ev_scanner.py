"""Production +EV Play Finder: Live Multi-Book Line Shopping, Stage 4/5 Monte Carlo & Stage 6 Ensemble."""

from __future__ import annotations

import argparse
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from betting_analyst.models import MultiSportEnsemble
from betting_analyst.stage1_odds import (
    american_to_implied_prob,
    edge_metrics,
    portfolio_kelly,
    prob_to_american,
    remove_vig_multiway,
)
from betting_analyst.stage3_ingest import (
    DEFAULT_CACHE_DIR,
    fetch_the_odds_api,
    parse_odds_api_events,
    summarize_market_consensus,
)
from betting_analyst.stage4_sports.ratings import DynamicEloEngine, GameScoreObs, fit_ridge_efficiency
from betting_analyst.stage5_sim import simulate_nba_game, simulate_nfl_game, simulate_nhl_game
from betting_analyst.stage6_calibrate import blend_with_market

ODDS_API_SPORT_KEYS: dict[str, str] = {
    "NFL": "americanfootball_nfl",
    "NBA": "basketball_nba",
    "NHL": "icehockey_nhl",
}

TEAM_NAME_TO_ABBR: dict[str, dict[str, str]] = {
    "NFL": {
        "arizona cardinals": "ARI",
        "atlanta falcons": "ATL",
        "baltimore ravens": "BAL",
        "buffalo bills": "BUF",
        "carolina panthers": "CAR",
        "chicago bears": "CHI",
        "cincinnati bengals": "CIN",
        "cleveland browns": "CLE",
        "dallas cowboys": "DAL",
        "denver broncos": "DEN",
        "detroit lions": "DET",
        "green bay packers": "GB",
        "houston texans": "HOU",
        "indianapolis colts": "IND",
        "jacksonville jaguars": "JAX",
        "kansas city chiefs": "KC",
        "las vegas raiders": "LV",
        "los angeles chargers": "LAC",
        "los angeles rams": "LA",
        "la rams": "LA",
        "lar": "LA",
        "miami dolphins": "MIA",
        "minnesota vikings": "MIN",
        "new england patriots": "NE",
        "new orleans saints": "NO",
        "new york giants": "NYG",
        "new york jets": "NYJ",
        "philadelphia eagles": "PHI",
        "pittsburgh steelers": "PIT",
        "san francisco 49ers": "SF",
        "seattle seahawks": "SEA",
        "tampa bay buccaneers": "TB",
        "tennessee titans": "TEN",
        "washington commanders": "WAS",
    },
    "NBA": {
        "atlanta hawks": "ATL",
        "boston celtics": "BOS",
        "brooklyn nets": "BKN",
        "charlotte hornets": "CHA",
        "chicago bulls": "CHI",
        "cleveland cavaliers": "CLE",
        "dallas mavericks": "DAL",
        "denver nuggets": "DEN",
        "detroit pistons": "DET",
        "golden state warriors": "GSW",
        "houston rockets": "HOU",
        "indiana pacers": "IND",
        "la clippers": "LAC",
        "los angeles clippers": "LAC",
        "los angeles lakers": "LAL",
        "la lakers": "LAL",
        "memphis grizzlies": "MEM",
        "miami heat": "MIA",
        "milwaukee bucks": "MIL",
        "minnesota timberwolves": "MIN",
        "new orleans pelicans": "NOP",
        "new york knicks": "NYK",
        "oklahoma city thunder": "OKC",
        "orlando magic": "ORL",
        "philadelphia 76ers": "PHI",
        "phoenix suns": "PHX",
        "portland trail blazers": "POR",
        "sacramento kings": "SAC",
        "san antonio spurs": "SAS",
        "toronto raptors": "TOR",
        "utah jazz": "UTA",
        "washington wizards": "WAS",
    },
    "NHL": {
        "anaheim ducks": "ANA",
        "arizona coyotes": "ARI",
        "boston bruins": "BOS",
        "buffalo sabres": "BUF",
        "calgary flames": "CGY",
        "carolina hurricanes": "CAR",
        "chicago blackhawks": "CHI",
        "colorado avalanche": "COL",
        "columbus blue jackets": "CBJ",
        "dallas stars": "DAL",
        "detroit red wings": "DET",
        "edmonton oilers": "EDM",
        "florida panthers": "FLA",
        "los angeles kings": "LAK",
        "la kings": "LAK",
        "minnesota wild": "MIN",
        "montreal canadiens": "MTL",
        "nashville predators": "NSH",
        "new jersey devils": "NJD",
        "new york islanders": "NYI",
        "new york rangers": "NYR",
        "ottawa senators": "OTT",
        "philadelphia flyers": "PHI",
        "pittsburgh penguins": "PIT",
        "san jose sharks": "SJS",
        "seattle kraken": "SEA",
        "st louis blues": "STL",
        "st. louis blues": "STL",
        "tampa bay lightning": "TBL",
        "toronto maple leafs": "TOR",
        "utah hockey club": "UTA",
        "utah mammoth": "UTA",
        "vancouver canucks": "VAN",
        "vegas golden knights": "VGK",
        "washington capitals": "WSH",
        "winnipeg jets": "WPG",
    },
}


def normalize_team_code(sport: str, raw_name: str) -> str:
    """Convert full sportsbook team names (e.g. 'Buffalo Bills', 'Montréal Canadiens') to dataset codes."""
    s = sport.strip().upper()
    clean = unicodedata.normalize("NFKD", raw_name).encode("ascii", "ignore").decode("ascii").strip()
    upper = clean.upper()
    mapping = TEAM_NAME_TO_ABBR.get(s, {})
    if upper in mapping.values():
        return upper
    low = clean.lower()
    if low in mapping:
        return mapping[low]
    # Partial suffix match (e.g., "Bills" -> "BUF")
    for full_name, code in mapping.items():
        if full_name.endswith(low) or low in full_name:
            return code
    return upper


def odds_events_to_slate(
    events: Sequence[dict[str, Any]],
    sport: str,
    devig_method: str = "power",
) -> list[dict[str, Any]]:
    """Convert raw The Odds API v4 events into multi-book line-shopped slate entries.

    For every game and market (ML, main spread, main total), extracts:
      - The BEST executable odds across all available sportsbooks (true line shopping)
      - The weighted sharp-book consensus fair probability (Pinnacle/Circa weighted highest)
    """
    s = sport.strip().upper()
    quotes = parse_odds_api_events(events, s)
    consensus = summarize_market_consensus(quotes, devig_method=devig_method)

    # Group consensus summaries by event_id
    by_event: dict[str, list[dict[str, Any]]] = {}
    for info in consensus.values():
        by_event.setdefault(info["event_id"], []).append(info)

    slate: list[dict[str, Any]] = []
    for ev in events:
        ev_id = str(ev.get("id", ""))
        items = by_event.get(ev_id, [])
        if not items:
            continue
        home_raw = str(ev.get("home_team", ""))
        away_raw = str(ev.get("away_team", ""))
        home = normalize_team_code(s, home_raw)
        away = normalize_team_code(s, away_raw)

        entry: dict[str, Any] = {
            "event_id": ev_id,
            "commence_time": str(ev.get("commence_time", "")),
            "home_team": home,
            "away_team": away,
            "bookmaker": "multi-book",
        }

        # 1. Best Moneyline & Sharp Consensus
        ml_home = next((x for x in items if x["market"] == "h2h" and normalize_team_code(s, x["selection"]) == home), None)
        ml_away = next((x for x in items if x["market"] == "h2h" and normalize_team_code(s, x["selection"]) == away), None)
        if ml_home and ml_away:
            entry["home_ml"] = int(ml_home["best_price"])
            entry["away_ml"] = int(ml_away["best_price"])
            entry["home_ml_book"] = ml_home["best_book"]
            entry["away_ml_book"] = ml_away["best_book"]
            entry["home_ml_consensus_fair"] = float(ml_home["consensus_fair_prob"])
            entry["away_ml_consensus_fair"] = float(ml_away["consensus_fair_prob"])

        # 2. Primary Spread (most widely offered point across books)
        sp_home_items = [x for x in items if x["market"] == "spreads" and normalize_team_code(s, x["selection"]) == home and x["point"] is not None]
        if sp_home_items:
            best_sp_h = max(sp_home_items, key=lambda x: (x["n_books"], -abs(x["best_price"] + 110)))
            pt = float(best_sp_h["point"])
            best_sp_a = next(
                (
                    x
                    for x in items
                    if x["market"] == "spreads"
                    and normalize_team_code(s, x["selection"]) == away
                    and x["point"] is not None
                    and abs(float(x["point"]) + pt) < 1e-6
                ),
                None,
            )
            if best_sp_a:
                entry["spread_home"] = pt
                entry["home_spread_odds"] = int(best_sp_h["best_price"])
                entry["away_spread_odds"] = int(best_sp_a["best_price"])
                entry["home_spread_book"] = best_sp_h["best_book"]
                entry["away_spread_book"] = best_sp_a["best_book"]
                entry["home_spread_consensus_fair"] = float(best_sp_h["consensus_fair_prob"])
                entry["away_spread_consensus_fair"] = float(best_sp_a["consensus_fair_prob"])

        # 3. Primary Total (most widely offered total line across books)
        over_items = [x for x in items if x["market"] == "totals" and x["selection"].lower() == "over" and x["point"] is not None]
        if over_items:
            best_over = max(over_items, key=lambda x: (x["n_books"], -abs(x["best_price"] + 110)))
            t_pt = float(best_over["point"])
            best_under = next(
                (
                    x
                    for x in items
                    if x["market"] == "totals"
                    and x["selection"].lower() == "under"
                    and x["point"] is not None
                    and abs(float(x["point"]) - t_pt) < 1e-6
                ),
                None,
            )
            if best_under:
                entry["total_line"] = t_pt
                entry["over_odds"] = int(best_over["best_price"])
                entry["under_odds"] = int(best_under["best_price"])
                entry["over_book"] = best_over["best_book"]
                entry["under_book"] = best_under["best_book"]
                entry["over_consensus_fair"] = float(best_over["consensus_fair_prob"])
                entry["under_consensus_fair"] = float(best_under["consensus_fair_prob"])

        slate.append(entry)
    return slate


@dataclass(frozen=True)
class EVPlay:
    sport: str
    matchup: str
    market: str  # "ML", "SPREAD", "TOTAL"
    selection: str
    line: float | None
    bookmaker: str
    book_odds: int
    opp_odds: int | None
    model_prob: float
    blended_prob: float
    market_fair_prob: float
    fair_american_odds: int
    edge_pct: float
    ev_pct: float
    kelly_pct: float
    recommended_stake: float
    sim_mean_score_home: float
    sim_mean_score_away: float
    confidence_tier: str
    notes: str = ""


def _build_latest_team_state(
    df: pd.DataFrame,
    sport: str,
) -> tuple[dict[str, pd.Series], DynamicEloEngine, Any]:
    """Extract each team's most recent post-game EWMA state + up-to-date Elo & Ridge ratings."""
    work = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    elo = DynamicEloEngine(sport)
    obs: list[GameScoreObs] = []

    for _, r in work.iterrows():
        elo.update(
            str(r["home_team"]),
            str(r["away_team"]),
            float(r["home_score"]),
            float(r["away_score"]),
            season=int(r["season"]),
            neutral_site=bool(r.get("neutral_site", False)),
            rest_diff_home=float(r.get("rest_diff_home", 0.0)),
        )
        obs.append(
            GameScoreObs(
                home_team=str(r["home_team"]),
                away_team=str(r["away_team"]),
                home_score=float(r["home_score"]),
                away_score=float(r["away_score"]),
                neutral_site=bool(r.get("neutral_site", False)),
            )
        )

    alpha = 12.0 if sport == "NFL" else (18.0 if sport == "NBA" else 26.0)
    half_life = 55.0 if sport == "NFL" else (160.0 if sport == "NBA" else 200.0)
    window = 260 if sport == "NFL" else (650 if sport == "NBA" else 700)
    ridge = fit_ridge_efficiency(obs[-window:], alpha=alpha, decay_half_life=half_life)

    latest_rows: dict[str, dict[str, Any]] = {}
    for _, r in work.iterrows():
        for side in ("home", "away"):
            team = str(r[f"{side}_team"])
            prefix = f"{side}_"
            snap = {k[len(prefix) :]: r[k] for k in work.columns if k.startswith(prefix)}
            for eff_p in ("epa", "ortg", "shots"):
                col = f"{eff_p}_ridge_{side}"
                if col in work.columns:
                    snap[f"{eff_p}_ridge_rating"] = r[col]
            snap["last_game_date"] = r["game_date"]
            latest_rows[team] = snap

    return {t: pd.Series(v) for t, v in latest_rows.items()}, elo, ridge


def project_upcoming_matchup(
    sport: str,
    home_team: str,
    away_team: str,
    df_history: pd.DataFrame,
    ensemble: MultiSportEnsemble,
    spread_lines_home: Sequence[float] = (),
    total_lines: Sequence[float] = (),
    rest_home: int = 2,
    rest_away: int = 2,
    wind_mph: float = 0.0,
    temp_f: float = 65.0,
    is_dome: bool = False,
    is_divisional: bool = False,
    neutral_site: bool = False,
    n_sims: int = 25_000,
    seed: int = 42,
    _cached_state: tuple[dict[str, pd.Series], DynamicEloEngine, Any] | None = None,
) -> dict[str, Any]:
    """Generate a full ML + 25k Monte Carlo projection for a single upcoming matchup."""
    s = sport.strip().upper()
    team_snaps, elo, ridge = _cached_state if _cached_state is not None else _build_latest_team_state(df_history, s)

    home_code = normalize_team_code(s, home_team)
    away_code = normalize_team_code(s, away_team)
    if home_code not in team_snaps or away_code not in team_snaps:
        known = sorted(team_snaps.keys())
        raise ValueError(f"Unknown team code for {s}: {away_code} @ {home_code}. Known: {known[:10]}...")

    h_snap = team_snaps[home_code]
    a_snap = team_snaps[away_code]

    rest_diff = float(rest_home - rest_away)
    pre_elo = elo.predict(home_code, away_code, neutral_site=neutral_site, rest_diff_home=rest_diff)
    rh, ra = ridge.project_scores(home_code, away_code, neutral_site=neutral_site)
    r_net = ridge.net_rating(home_code) - ridge.net_rating(away_code)

    row: dict[str, Any] = {
        "game_id": f"UPCOMING_{away_code}_{home_code}",
        "season": int(df_history["season"].max()),
        "game_date": "2099-01-01",
        "home_team": home_code,
        "away_team": away_code,
        "home_score": 0.0,
        "away_score": 0.0,
        "home_win": 0,
        "margin_home": 0.0,
        "total_points": 0.0,
        "elo_home_pre": pre_elo["home_elo"],
        "elo_away_pre": pre_elo["away_elo"],
        "elo_diff_home": pre_elo["home_elo"] - pre_elo["away_elo"],
        "elo_prob_home": pre_elo["home_win_prob"],
        "elo_margin_home": pre_elo["expected_margin_home"],
        "ridge_home_exp": rh,
        "ridge_away_exp": ra,
        "ridge_margin_home": rh - ra,
        "ridge_total_exp": rh + ra,
        "ridge_net_diff": r_net,
        "rest_diff_home": rest_diff,
        "neutral_site": int(neutral_site),
        "is_dome": int(is_dome),
        "is_divisional": int(is_divisional),
        "wind_mph": float(wind_mph),
        "temp_f": float(temp_f),
        "altitude_home": int(home_code in {"DEN", "UTA"}),
    }
    for col, val in h_snap.items():
        if col != "last_game_date":
            row[f"home_{col}"] = val
    for col, val in a_snap.items():
        if col != "last_game_date":
            row[f"away_{col}"] = val
    row["home_rest_days"] = rest_home
    row["away_rest_days"] = rest_away
    row["home_is_b2b"] = int(rest_home <= 1)
    row["away_is_b2b"] = int(rest_away <= 1)
    for eff_p in ("epa", "ortg", "shots"):
        rk = f"{eff_p}_ridge_rating"
        if rk in h_snap and rk in a_snap:
            row[f"{eff_p}_ridge_home"] = float(h_snap[rk])
            row[f"{eff_p}_ridge_away"] = float(a_snap[rk])
            row[f"{eff_p}_ridge_net_diff"] = float(h_snap[rk]) - float(a_snap[rk])
    if "qb_value_pre" in h_snap and "qb_value_pre" in a_snap:
        row["home_qb_value_pre"] = float(h_snap["qb_value_pre"])
        row["away_qb_value_pre"] = float(a_snap["qb_value_pre"])
        row["qb_value_diff_home"] = float(h_snap["qb_value_pre"]) - float(a_snap["qb_value_pre"])
        row["home_qb_injury_delta"] = 0.0
        row["away_qb_injury_delta"] = 0.0
        row["qb_elo_adj_home"] = round(float(row["qb_value_diff_home"]) * 260.0, 2)

    eval_df = pd.DataFrame([row])
    pred = ensemble.predict_frame(eval_df).iloc[0]

    exp_home = max(1.0, float(pred["exp_home_score"]))
    exp_away = max(1.0, float(pred["exp_away_score"]))

    if s == "NFL":
        sim = simulate_nfl_game(
            exp_home,
            exp_away,
            spread_lines_home=spread_lines_home or (-7.0, -3.5, -3.0, -2.5, 2.5, 3.0, 3.5, 7.0),
            total_lines=total_lines or (41.5, 44.5, 47.5),
            n_sims=n_sims,
            seed=seed,
        )
    elif s == "NBA":
        pace = 0.5 * (float(row.get("home_pace_ewma", 99.0)) + float(row.get("away_pace_ewma", 99.0)))
        sim = simulate_nba_game(
            exp_home,
            exp_away,
            projected_pace=pace,
            spread_lines_home=spread_lines_home or (-7.5, -4.5, -2.5, 2.5, 4.5, 7.5),
            total_lines=total_lines or (218.5, 224.5, 230.5),
            n_sims=n_sims,
            seed=seed,
        )
    else:
        sim = simulate_nhl_game(
            max(1.3, exp_home - 0.13),
            max(1.3, exp_away - 0.13),
            total_lines=total_lines or (5.5, 6.0, 6.5),
            puck_lines_home=spread_lines_home or (-1.5, 1.5),
            n_sims=n_sims,
            seed=seed,
        )

    hybrid_home_prob = round(0.65 * float(pred["prob_ensemble"]) + 0.35 * float(sim["home_win_prob"]), 5)
    return {
        "sport": s,
        "matchup": f"{away_code} @ {home_code}",
        "home_team": home_code,
        "away_team": away_code,
        "ml_prob_home": float(pred["prob_ensemble"]),
        "sim_prob_home": float(sim["home_win_prob"]),
        "hybrid_prob_home": hybrid_home_prob,
        "hybrid_prob_away": round(1.0 - hybrid_home_prob, 5),
        "fair_american_home": prob_to_american(hybrid_home_prob),
        "fair_american_away": prob_to_american(1.0 - hybrid_home_prob),
        "projected_home_score": round(exp_home, 2),
        "projected_away_score": round(exp_away, 2),
        "projected_margin_home": round(exp_home - exp_away, 2),
        "projected_total": round(exp_home + exp_away, 2),
        "elo_home": pre_elo["home_elo"],
        "elo_away": pre_elo["away_elo"],
        "simulation": sim,
    }


def scan_slate_for_ev(
    sport: str,
    slate_markets: Sequence[dict[str, Any]],
    df_history: pd.DataFrame,
    ensemble: MultiSportEnsemble,
    bankroll: float = 1000.0,
    min_ev_pct: float = 2.0,
    min_edge_pct: float = 1.5,
    max_raw_disagreement_pct: float = 15.0,
    market_blend_weight: float = 0.55,
    devig_method: str = "power",
    kelly_mult: float = 0.25,
    max_bet_pct: float = 0.03,
    max_slate_exposure: float = 0.15,
    n_sims: int = 25_000,
) -> list[EVPlay]:
    """Evaluate a slate of games & bookmaker lines to surface ranked, Kelly-sized +EV plays."""
    s = sport.strip().upper()
    cached_state = _build_latest_team_state(df_history, s)
    candidates: list[dict[str, Any]] = []

    for idx, item in enumerate(slate_markets):
        home = normalize_team_code(s, str(item["home_team"]))
        away = normalize_team_code(s, str(item["away_team"]))
        default_book = str(item.get("bookmaker", "market"))
        sp_line = item.get("spread_home")
        tot_line = item.get("total_line")

        try:
            proj = project_upcoming_matchup(
                sport=s,
                home_team=home,
                away_team=away,
                df_history=df_history,
                ensemble=ensemble,
                spread_lines_home=[float(sp_line)] if sp_line is not None else (),
                total_lines=[float(tot_line)] if tot_line is not None else (),
                rest_home=int(item.get("rest_home", 7 if s == "NFL" else 2)),
                rest_away=int(item.get("rest_away", 7 if s == "NFL" else 2)),
                wind_mph=float(item.get("wind_mph", 0.0)),
                temp_f=float(item.get("temp_f", 65.0)),
                is_dome=bool(item.get("is_dome", False)),
                is_divisional=bool(item.get("is_divisional", False)),
                neutral_site=bool(item.get("neutral_site", False)),
                n_sims=n_sims,
                seed=100 + idx,
                _cached_state=cached_state,
            )
        except ValueError:
            continue

        sim = proj["simulation"]
        matchup = f"{away} @ {home}"

        def _consider(
            market: str,
            selection: str,
            line: float | None,
            odds: int,
            opp_odds: int | None,
            raw_model_p: float,
            book_name: str,
            consensus_fair_override: float | None = None,
            notes: str = "",
        ) -> None:
            if consensus_fair_override is not None:
                mkt_fair = float(consensus_fair_override)
            elif opp_odds is not None:
                mkt_fair = remove_vig_multiway([odds, opp_odds], method=devig_method)[0][0]
            else:
                mkt_fair = american_to_implied_prob(odds)

            blended_p = blend_with_market(raw_model_p, mkt_fair, model_weight=market_blend_weight)
            metrics = edge_metrics(
                blended_p,
                odds,
                opp_odds=opp_odds,
                stake=100.0,
                devig_method=devig_method,
                kelly_mult=kelly_mult,
            )
            edge_pct = (blended_p - mkt_fair) * 100.0
            raw_gap_pct = abs(raw_model_p - mkt_fair) * 100.0
            ev_pct = metrics["ev_pct"]
            if ev_pct >= min_ev_pct and edge_pct >= min_edge_pct:
                tier = "A+ (Strong)" if ev_pct >= 5.0 else ("A (Solid)" if ev_pct >= 3.2 else "B (Lean)")
                note_text = notes
                if raw_gap_pct > max_raw_disagreement_pct:
                    tier = "CHECK INJURY"
                    note_text = f"{notes} | [!] Raw gap {raw_gap_pct:.1f}% > {max_raw_disagreement_pct:.0f}%: verify starting lineup/injuries"
                candidates.append(
                    {
                        "sport": s,
                        "matchup": matchup,
                        "market": market,
                        "selection": selection,
                        "line": line,
                        "bookmaker": book_name,
                        "book_odds": odds,
                        "opp_odds": opp_odds,
                        "model_prob": round(raw_model_p, 5),
                        "blended_prob": round(blended_p, 5),
                        "market_fair_prob": round(mkt_fair, 5),
                        "fair_american_odds": prob_to_american(blended_p),
                        "edge_pct": round(edge_pct, 2),
                        "ev_pct": round(ev_pct, 2),
                        "sim_mean_score_home": float(sim["mean_home_score"]),
                        "sim_mean_score_away": float(sim["mean_away_score"]),
                        "confidence_tier": tier,
                        "notes": note_text,
                        "american_odds": odds,
                        "corr_group_size": 1.0,
                    }
                )

        # 1. Moneyline
        if item.get("home_ml") is not None and item.get("away_ml") is not None:
            h_ml, a_ml = int(item["home_ml"]), int(item["away_ml"])
            _consider(
                "ML",
                home,
                None,
                h_ml,
                a_ml,
                proj["hybrid_prob_home"],
                str(item.get("home_ml_book", default_book)),
                item.get("home_ml_consensus_fair"),
                f"Elo {proj['elo_home']:.0f} vs {proj['elo_away']:.0f}",
            )
            _consider(
                "ML",
                away,
                None,
                a_ml,
                h_ml,
                proj["hybrid_prob_away"],
                str(item.get("away_ml_book", default_book)),
                item.get("away_ml_consensus_fair"),
                f"Elo {proj['elo_away']:.0f} vs {proj['elo_home']:.0f}",
            )

        # 2. Spread / Puck Line
        if sp_line is not None and item.get("home_spread_odds") is not None and item.get("away_spread_odds") is not None:
            sp_key = f"{float(sp_line):+.1f}"
            sp_info = sim["spreads"].get(sp_key)
            if sp_info:
                h_so, a_so = int(item["home_spread_odds"]), int(item["away_spread_odds"])
                _consider(
                    "SPREAD",
                    f"{home} {float(sp_line):+.1f}",
                    float(sp_line),
                    h_so,
                    a_so,
                    float(sp_info["home_cover_no_push"]),
                    str(item.get("home_spread_book", default_book)),
                    item.get("home_spread_consensus_fair"),
                    f"Proj margin {proj['projected_margin_home']:+.1f} (push {sp_info['push_prob']*100:.1f}%)",
                )
                _consider(
                    "SPREAD",
                    f"{away} {-float(sp_line):+.1f}",
                    -float(sp_line),
                    a_so,
                    h_so,
                    float(sp_info["away_cover_no_push"]),
                    str(item.get("away_spread_book", default_book)),
                    item.get("away_spread_consensus_fair"),
                    f"Proj margin {proj['projected_margin_home']:+.1f} (push {sp_info['push_prob']*100:.1f}%)",
                )

        # 3. Game Total
        if tot_line is not None and item.get("over_odds") is not None and item.get("under_odds") is not None:
            t_key = f"{float(tot_line):.1f}"
            t_info = sim["totals"].get(t_key)
            if t_info:
                o_o, u_o = int(item["over_odds"]), int(item["under_odds"])
                _consider(
                    "TOTAL",
                    f"Over {float(tot_line):.1f}",
                    float(tot_line),
                    o_o,
                    u_o,
                    float(t_info["over_no_push"]),
                    str(item.get("over_book", default_book)),
                    item.get("over_consensus_fair"),
                    f"Proj total {proj['projected_total']:.1f} (push {t_info['push_prob']*100:.1f}%)",
                )
                _consider(
                    "TOTAL",
                    f"Under {float(tot_line):.1f}",
                    float(tot_line),
                    u_o,
                    o_o,
                    float(t_info["under_no_push"]),
                    str(item.get("under_book", default_book)),
                    item.get("under_consensus_fair"),
                    f"Proj total {proj['projected_total']:.1f} (push {t_info['push_prob']*100:.1f}%)",
                )

    if not candidates:
        return []

    game_counts: dict[str, int] = {}
    for c in candidates:
        game_counts[c["matchup"]] = game_counts.get(c["matchup"], 0) + 1
    for c in candidates:
        c["corr_group_size"] = float(game_counts[c["matchup"]])

    kelly_inputs = [
        {"model_prob": c["blended_prob"], "american_odds": c["book_odds"], "corr_group_size": c["corr_group_size"]}
        for c in candidates
    ]
    stakes_frac = portfolio_kelly(
        kelly_inputs,
        kelly_mult=kelly_mult,
        max_bet_pct=max_bet_pct,
        max_total_exposure=max_slate_exposure,
        correlation_discount=0.35,
    )

    plays: list[EVPlay] = []
    for c, k_frac in zip(candidates, stakes_frac):
        plays.append(
            EVPlay(
                sport=c["sport"],
                matchup=c["matchup"],
                market=c["market"],
                selection=c["selection"],
                line=c["line"],
                bookmaker=c["bookmaker"],
                book_odds=c["book_odds"],
                opp_odds=c["opp_odds"],
                model_prob=c["model_prob"],
                blended_prob=c["blended_prob"],
                market_fair_prob=c["market_fair_prob"],
                fair_american_odds=c["fair_american_odds"],
                edge_pct=c["edge_pct"],
                ev_pct=c["ev_pct"],
                kelly_pct=round(k_frac * 100.0, 2),
                recommended_stake=round(bankroll * k_frac, 2),
                sim_mean_score_home=c["sim_mean_score_home"],
                sim_mean_score_away=c["sim_mean_score_away"],
                confidence_tier=c["confidence_tier"],
                notes=c["notes"],
            )
        )

    plays.sort(key=lambda p: p.ev_pct, reverse=True)
    return plays


def format_play_card(plays: Sequence[EVPlay]) -> str:
    """Format ranked +EV plays into a crisp CLI table."""
    if not plays:
        return "No +EV plays cleared the configured edge/EV thresholds."
    lines = [
        f"{'TIER':<12} {'SPORT':<5} {'MATCHUP':<13} {'MARKET':<7} {'SELECTION':<16} {'ODDS':>6} {'FAIR':>6} {'MODEL%':>7} {'MKT%':>7} {'EV%':>7} {'KELLY':>7} {'STAKE':>8}",
        "-" * 116,
    ]
    for p in plays:
        lines.append(
            f"{p.confidence_tier:<12} {p.sport:<5} {p.matchup:<13} {p.market:<7} {p.selection:<16} "
            f"{p.book_odds:>+6d} {p.fair_american_odds:>+6d} {p.blended_prob*100:>6.2f}% "
            f"{p.market_fair_prob*100:>6.2f}% {p.ev_pct:>+6.2f}% {p.kelly_pct:>6.2f}% ${p.recommended_stake:>7.2f}"
        )
        if p.notes:
            lines.append(f"   -> {p.notes} | Sim score: {p.sim_mean_score_away:.1f} - {p.sim_mean_score_home:.1f} ({p.bookmaker})")
    return "\n".join(lines)


def _load_cached_sport(sport: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> pd.DataFrame:
    path = cache_dir / f"{sport.lower()}_games.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Cached dataset not found at {path}. Run `python -m betting_analyst.stage3_ingest` first."
        )
    return pd.read_csv(path)


if __name__ == "__main__":
    from dotenv import load_dotenv

    project_env = Path(__file__).resolve().parents[2] / ".env"
    if project_env.exists():
        load_dotenv(dotenv_path=project_env)

    parser = argparse.ArgumentParser(description="Multi-Sport +EV Play Scanner (NFL, NBA, NHL)")
    parser.add_argument("--sport", choices=["NFL", "NBA", "NHL", "ALL"], required=True)
    parser.add_argument("--polymarket", action="store_true", help="Scan FREE live Polymarket sports markets (no API key needed).")
    parser.add_argument("--live", action="store_true", help="Fetch live multi-book odds from The Odds API v4 (uses THE_ODDS_API_KEY in .env).")
    parser.add_argument("--regions", type=str, default="us,eu", help="Odds API regions (include 'eu' for Pinnacle sharp consensus).")
    parser.add_argument("--slate-json", type=str, default=None, help="Path to JSON array of matchup/odds objects.")
    parser.add_argument("--bankroll", type=float, default=1000.0)
    parser.add_argument("--min-ev", type=float, default=2.0)
    parser.add_argument("--min-edge", type=float, default=1.5)
    parser.add_argument("--blend-weight", type=float, default=0.50)
    parser.add_argument("--sims", type=int, default=25_000)
    args = parser.parse_args()

    if args.polymarket:
        from betting_analyst.polymarket import format_polymarket_card, run_live_polymarket_scan

        target_sports = ["NFL", "NBA", "NHL"] if args.sport == "ALL" else [args.sport]
        pm_plays = run_live_polymarket_scan(
            sports=target_sports,
            bankroll=args.bankroll,
            min_ev_pct=args.min_ev,
            min_edge_pts=args.min_edge,
            blend_weight=args.blend_weight,
            n_sims=args.sims,
        )
        print()
        print(format_polymarket_card(pm_plays))
        raise SystemExit(0)

    if args.sport == "ALL":
        raise SystemExit("--sport ALL is supported with --polymarket. Specify NFL, NBA, or NHL for other modes.")

    df_hist = _load_cached_sport(args.sport)
    ens = MultiSportEnsemble(args.sport).fit(df_hist)

    if args.live:
        sport_key = ODDS_API_SPORT_KEYS[args.sport]
        events = fetch_the_odds_api(sport_key=sport_key, markets="h2h,spreads,totals", regions=args.regions)
        slate = odds_events_to_slate(events, args.sport)
        print(f"Fetched {len(events)} live {args.sport} events across regions={args.regions}; scanning {len(slate)} priced matchups...\n")
        plays = scan_slate_for_ev(
            args.sport,
            slate,
            df_hist,
            ens,
            bankroll=args.bankroll,
            min_ev_pct=args.min_ev,
            min_edge_pct=args.min_edge,
            market_blend_weight=args.blend_weight,
            n_sims=args.sims,
        )
        print(format_play_card(plays))
    elif args.slate_json:
        slate = json.loads(Path(args.slate_json).read_text(encoding="utf-8"))
        plays = scan_slate_for_ev(
            args.sport,
            slate,
            df_hist,
            ens,
            bankroll=args.bankroll,
            min_ev_pct=args.min_ev,
            min_edge_pct=args.min_edge,
            market_blend_weight=args.blend_weight,
            n_sims=args.sims,
        )
        print(format_play_card(plays))
    else:
        last = df_hist.sort_values(["game_date", "game_id"]).iloc[-1]
        proj = project_upcoming_matchup(
            args.sport,
            str(last["home_team"]),
            str(last["away_team"]),
            df_hist.iloc[:-1],
            ens,
            n_sims=args.sims,
        )
        print(json.dumps({k: v for k, v in proj.items() if k != "simulation"}, indent=2))
