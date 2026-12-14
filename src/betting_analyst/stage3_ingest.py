"""Stage 3: Live Odds API, Multi-Sport Real Data Fetchers, Caching & Leak-Free Feature Engineering."""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from betting_analyst.stage1_odds import consensus_fair_prob, remove_vig_multiway
from betting_analyst.stage4_sports.ratings import DynamicEloEngine, GameScoreObs, fit_ridge_efficiency

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"

SHARP_BOOK_WEIGHTS: dict[str, float] = {
    "pinnacle": 4.0,
    "circa": 3.5,
    "bookmaker": 2.5,
    "lowvig": 2.5,
    "betonlineag": 1.8,
    "fanduel": 1.3,
    "draftkings": 1.2,
    "betmgm": 1.0,
    "williamhill_us": 1.0,
    "espnbet": 0.9,
}


@dataclass(frozen=True)
class MarketQuote:
    event_id: str
    sport: str
    commence_time: str
    home_team: str
    away_team: str
    bookmaker: str
    market: str  # "h2h", "spreads", "totals"
    selection: str  # team name or "Over"/"Under"
    point: float | None
    price: int
    opp_price: int | None = None


def fetch_the_odds_api(
    sport_key: str,
    markets: str = "h2h,spreads,totals",
    regions: str = "us",
    odds_format: str = "american",
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch upcoming odds from The Odds API v4 (requires `requests` and API key)."""
    import requests

    key = api_key or os.getenv("THE_ODDS_API_KEY")
    if not key:
        raise RuntimeError("Set THE_ODDS_API_KEY in .env or pass api_key explicitly.")

    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds"
    resp = requests.get(
        url,
        params={
            "apiKey": key,
            "regions": regions,
            "markets": markets,
            "oddsFormat": odds_format,
        },
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()


def parse_odds_api_events(
    events: Sequence[dict[str, Any]],
    sport_label: str,
) -> list[MarketQuote]:
    """Normalize raw The Odds API v4 event JSON into paired two-way MarketQuote records."""
    quotes: list[MarketQuote] = []
    sport_clean = sport_label.strip().upper()
    for ev in events:
        event_id = str(ev.get("id", ""))
        commence = str(ev.get("commence_time", ""))
        home = str(ev.get("home_team", ""))
        away = str(ev.get("away_team", ""))
        for book in ev.get("bookmakers", []):
            book_key = str(book.get("key", book.get("title", "unknown"))).lower()
            for mkt in book.get("markets", []):
                mkey = str(mkt.get("key", ""))
                outcomes = mkt.get("outcomes", [])
                if len(outcomes) != 2:
                    continue
                o0, o1 = outcomes[0], outcomes[1]
                p0, p1 = int(o0["price"]), int(o1["price"])
                pt0 = float(o0["point"]) if o0.get("point") is not None else None
                pt1 = float(o1["point"]) if o1.get("point") is not None else None
                quotes.append(
                    MarketQuote(
                        event_id=event_id,
                        sport=sport_clean,
                        commence_time=commence,
                        home_team=home,
                        away_team=away,
                        bookmaker=book_key,
                        market=mkey,
                        selection=str(o0["name"]),
                        point=pt0,
                        price=p0,
                        opp_price=p1,
                    )
                )
                quotes.append(
                    MarketQuote(
                        event_id=event_id,
                        sport=sport_clean,
                        commence_time=commence,
                        home_team=home,
                        away_team=away,
                        bookmaker=book_key,
                        market=mkey,
                        selection=str(o1["name"]),
                        point=pt1,
                        price=p1,
                        opp_price=p0,
                    )
                )
    return quotes


def summarize_market_consensus(
    quotes: Sequence[MarketQuote],
    devig_method: str = "power",
) -> dict[tuple[str, str, str, float | None], dict[str, Any]]:
    """Aggregate multi-book quotes into sharp consensus fair prob and best executable price."""
    grouped: dict[tuple[str, str, str, float | None], list[MarketQuote]] = {}
    for q in quotes:
        if q.opp_price is None:
            continue
        key = (q.event_id, q.market, q.selection, q.point)
        grouped.setdefault(key, []).append(q)

    out: dict[tuple[str, str, str, float | None], dict[str, Any]] = {}
    for key, items in grouped.items():
        pairs = [(q.price, int(q.opp_price)) for q in items if q.opp_price is not None]
        weights = [SHARP_BOOK_WEIGHTS.get(q.bookmaker, 1.0) for q in items]
        fair_p, _, avg_hold = consensus_fair_prob(pairs, weights=weights, method=devig_method)
        best_q = max(items, key=lambda q: q.price)
        out[key] = {
            "event_id": best_q.event_id,
            "sport": best_q.sport,
            "home_team": best_q.home_team,
            "away_team": best_q.away_team,
            "market": best_q.market,
            "selection": best_q.selection,
            "point": best_q.point,
            "consensus_fair_prob": round(fair_p, 6),
            "avg_hold_pct": round(avg_hold, 3),
            "best_price": best_q.price,
            "best_opp_price": best_q.opp_price,
            "best_book": best_q.bookmaker,
            "n_books": len(items),
        }
    return out


def load_nfl_pbp(seasons: list[int] | None = None) -> Any:
    """Load NFL play-by-play data via nflreadpy (replaces deprecated nfl_data_py)."""
    import nflreadpy as nfl

    return nfl.load_pbp(seasons=seasons) if seasons else nfl.load_pbp()


def load_nba_scoreboard(game_date: str) -> Any:
    """Load NBA scoreboard for YYYY-MM-DD via nba_api."""
    from nba_api.stats.endpoints import scoreboardv2

    return scoreboardv2.ScoreboardV2(game_date=game_date).get_data_frames()


def load_nhl_schedule(date_str: str) -> Any:
    """Load NHL schedule for YYYY-MM-DD via nhl-api-py."""
    from nhlpy import NHLClient

    client = NHLClient()
    return client.schedule.daily_schedule(date=date_str)


# ---------------------------------------------------------------------------
# Leak-free rolling / EWMA & Opponent-Adjusted Rating feature helpers
# ---------------------------------------------------------------------------


def _attach_elo_and_ridge_features(
    df: pd.DataFrame,
    sport: str,
    ridge_alpha: float = 12.0,
    ridge_half_life: float = 40.0,
    ridge_refit_step: int = 16,
    ridge_window: int = 240,
    extra_home_elo_col: str | None = None,
    metric_ridge_cols: tuple[str, str, str] | None = None,
) -> pd.DataFrame:
    """Attach strictly pre-game chronological Elo & Time-Decayed Opponent-Adjusted Ridge ratings.

    Optional `extra_home_elo_col`: pre-game Elo adjustment (e.g., NFL starting QB delta!).
    Optional `metric_ridge_cols`: (home_metric_col, away_metric_col, prefix) to fit a SECOND
    opponent-adjusted Ridge on low-noise efficiency metrics (e.g., NFL EPA, NBA ORtg, NHL Shots).
    """
    work = df.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()
    elo = DynamicEloEngine(sport)

    elo_home_pre: list[float] = []
    elo_away_pre: list[float] = []
    elo_prob_home: list[float] = []
    elo_margin_home: list[float] = []
    ridge_home_exp: list[float] = []
    ridge_away_exp: list[float] = []
    ridge_margin_home: list[float] = []
    ridge_total_exp: list[float] = []
    ridge_net_diff: list[float] = []

    eff_home_exp: list[float] = []
    eff_away_exp: list[float] = []
    eff_net_diff: list[float] = []

    obs_history: list[GameScoreObs] = []
    eff_history: list[GameScoreObs] = []
    current_ridge = None
    current_eff_ridge = None
    last_fit_count = -999
    default_score = 22.5 if sport == "NFL" else (113.0 if sport == "NBA" else 3.0)
    default_eff = 0.0 if sport == "NFL" else (113.0 if sport == "NBA" else 30.0)

    has_eff = bool(
        metric_ridge_cols
        and metric_ridge_cols[0] in work.columns
        and metric_ridge_cols[1] in work.columns
    )

    for _, row in work.iterrows():
        season = int(row["season"])
        h_team = str(row["home_team"])
        a_team = str(row["away_team"])
        h_score = float(row["home_score"])
        a_score = float(row["away_score"])
        neutral = bool(row.get("neutral_site", False))
        rest_diff = float(row.get("rest_diff_home", 0.0))
        extra_elo = float(row.get(extra_home_elo_col, 0.0)) if extra_home_elo_col else 0.0
        if not np.isfinite(extra_elo):
            extra_elo = 0.0

        elo.start_new_season(season)
        pre_elo = elo.predict(
            h_team,
            a_team,
            neutral_site=neutral,
            rest_diff_home=rest_diff,
            extra_home_elo=extra_elo,
        )
        elo_home_pre.append(pre_elo["home_elo"])
        elo_away_pre.append(pre_elo["away_elo"])
        elo_prob_home.append(pre_elo["home_win_prob"])
        elo_margin_home.append(pre_elo["expected_margin_home"])

        # Refit opponent-adjusted Ridge strictly on PAST games (zero leakage)
        if len(obs_history) >= 24 and (len(obs_history) - last_fit_count >= ridge_refit_step):
            current_ridge = fit_ridge_efficiency(
                obs_history[-ridge_window:],
                alpha=ridge_alpha,
                decay_half_life=ridge_half_life,
            )
            if has_eff and len(eff_history) >= 24:
                current_eff_ridge = fit_ridge_efficiency(
                    eff_history[-ridge_window:],
                    alpha=ridge_alpha,
                    decay_half_life=ridge_half_life,
                )
            last_fit_count = len(obs_history)

        if current_ridge is not None:
            rh, ra = current_ridge.project_scores(h_team, a_team, neutral_site=neutral)
            r_net = current_ridge.net_rating(h_team) - current_ridge.net_rating(a_team)
        else:
            rh, ra = default_score, default_score
            r_net = 0.0

        ridge_home_exp.append(round(rh, 3))
        ridge_away_exp.append(round(ra, 3))
        ridge_margin_home.append(round(rh - ra, 3))
        ridge_total_exp.append(round(rh + ra, 3))
        ridge_net_diff.append(round(r_net, 3))

        if has_eff:
            if current_eff_ridge is not None:
                eh = current_eff_ridge.league_avg_score + current_eff_ridge.offense.get(h_team, 0.0) + current_eff_ridge.defense.get(a_team, 0.0)
                ea = current_eff_ridge.league_avg_score + current_eff_ridge.offense.get(a_team, 0.0) + current_eff_ridge.defense.get(h_team, 0.0)
                enet = current_eff_ridge.net_rating(h_team) - current_eff_ridge.net_rating(a_team)
            else:
                eh, ea, enet = default_eff, default_eff, 0.0
            eff_home_exp.append(round(eh, 4))
            eff_away_exp.append(round(ea, 4))
            eff_net_diff.append(round(enet, 4))

        # Update engines AFTER recording pre-game predictions
        elo.update(
            h_team,
            a_team,
            h_score,
            a_score,
            season=season,
            neutral_site=neutral,
            rest_diff_home=rest_diff,
        )
        obs_history.append(
            GameScoreObs(
                home_team=h_team,
                away_team=a_team,
                home_score=h_score,
                away_score=a_score,
                neutral_site=neutral,
            )
        )
        if has_eff and metric_ridge_cols is not None:
            hm = pd.to_numeric(row.get(metric_ridge_cols[0]), errors="coerce")
            am = pd.to_numeric(row.get(metric_ridge_cols[1]), errors="coerce")
            if pd.notna(hm) and pd.notna(am):
                eff_history.append(
                    GameScoreObs(
                        home_team=h_team,
                        away_team=a_team,
                        home_score=float(hm),
                        away_score=float(am),
                        neutral_site=neutral,
                    )
                )

    work["elo_home_pre"] = elo_home_pre
    work["elo_away_pre"] = elo_away_pre
    work["elo_diff_home"] = work["elo_home_pre"] - work["elo_away_pre"]
    work["elo_prob_home"] = elo_prob_home
    work["elo_margin_home"] = elo_margin_home
    work["ridge_home_exp"] = ridge_home_exp
    work["ridge_away_exp"] = ridge_away_exp
    work["ridge_margin_home"] = ridge_margin_home
    work["ridge_total_exp"] = ridge_total_exp
    work["ridge_net_diff"] = ridge_net_diff

    if has_eff and metric_ridge_cols is not None:
        prefix = metric_ridge_cols[2]
        work[f"{prefix}_ridge_home"] = eff_home_exp
        work[f"{prefix}_ridge_away"] = eff_away_exp
        work[f"{prefix}_ridge_net_diff"] = eff_net_diff
    return work


def _compute_team_ewma_features(
    team_logs: pd.DataFrame,
    stat_cols: Sequence[str],
    ewma_span: int = 8,
    short_span: int | None = None,
    min_prior_games: int = 1,
) -> pd.DataFrame:
    """Compute strictly pre-game (shift(1)) multi-horizon EWMA and season rolling averages per team."""
    df = team_logs.sort_values(["team", "game_date", "game_id"]).copy()
    g = df.groupby("team", sort=False)

    df["prior_games"] = g.cumcount()
    df["prior_win_pct"] = g["won"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    ).fillna(0.5)

    for col in stat_cols:
        if col not in df.columns:
            continue
        series_num = pd.to_numeric(df[col], errors="coerce")
        df[col] = series_num
        league_mean = float(series_num.mean()) if series_num.notna().any() else 0.0
        ewma_pre = g[col].transform(
            lambda s: s.shift(1).ewm(span=ewma_span, min_periods=min_prior_games).mean()
        )
        season_pre = df.groupby(["team", "season"], sort=False)[col].transform(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        )
        df[f"{col}_ewma"] = ewma_pre.fillna(season_pre).fillna(league_mean)
        df[f"{col}_avg"] = season_pre.fillna(ewma_pre).fillna(league_mean)
        if short_span is not None:
            short_pre = g[col].transform(
                lambda s: s.shift(1).ewm(span=short_span, min_periods=min_prior_games).mean()
            )
            df[f"{col}_short"] = short_pre.fillna(df[f"{col}_ewma"]).fillna(league_mean)

    # Rest days & schedule density computed strictly from prior game date
    df["game_dt"] = pd.to_datetime(df["game_date"])
    prev_dt = df.groupby("team", sort=False)["game_dt"].shift(1)
    prev_2_dt = df.groupby("team", sort=False)["game_dt"].shift(2)
    prev_3_dt = df.groupby("team", sort=False)["game_dt"].shift(3)
    rest_days = (df["game_dt"] - prev_dt).dt.days.fillna(5).clip(1, 14)
    df["rest_days"] = rest_days.astype(int)
    df["is_b2b"] = (df["rest_days"] <= 1).astype(int)
    df["is_3_in_4"] = ((df["game_dt"] - prev_2_dt).dt.days.fillna(10) <= 3).astype(int)
    df["is_4_in_6"] = ((df["game_dt"] - prev_3_dt).dt.days.fillna(14) <= 5).astype(int)
    return df.drop(columns=["game_dt"])


def _merge_home_away_features(
    games_base: pd.DataFrame,
    team_feats: pd.DataFrame,
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    """Merge pre-game team features onto home and away sides of each game."""
    keep = ["game_id", "team", "prior_games", "prior_win_pct", "rest_days", "is_b2b", "is_3_in_4", "is_4_in_6"] + [
        c for c in feature_cols if c in team_feats.columns
    ]
    tf = team_feats[keep].drop_duplicates(subset=["game_id", "team"])

    home_rename = {c: f"home_{c}" for c in keep if c not in {"game_id", "team"}}
    away_rename = {c: f"away_{c}" for c in keep if c not in {"game_id", "team"}}

    merged = games_base.merge(
        tf.rename(columns={"team": "home_team", **home_rename}),
        on=["game_id", "home_team"],
        how="left",
    ).merge(
        tf.rename(columns={"team": "away_team", **away_rename}),
        on=["game_id", "away_team"],
        how="left",
    )
    merged["rest_diff_home"] = merged["home_rest_days"].fillna(3) - merged["away_rest_days"].fillna(3)
    return merged


# ---------------------------------------------------------------------------
# NFL Real Historical Dataset Builder (nflreadpy: schedules + QB Elo + EPA Ridge)
# ---------------------------------------------------------------------------


def _attach_nfl_qb_value_features(
    sched: pd.DataFrame,
    player_stats: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly leak-free FiveThirtyEight-style starting QB value & backup-QB delta.

    Tracks each QB's Bayesian-shrunk rolling EPA/dropback prior to kickoff, and compares today's
    named starter against that team's recent average QB value — immediately capturing backup-QB
    injury drops BEFORE team-level Elo/EPA catches up!
    """
    work = sched.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()

    # Map (season, week, player_id / player_name) -> single-game QB EPA & dropbacks
    qb_game_perf: dict[tuple[int, int, str], tuple[float, float]] = {}
    if not player_stats.empty:
        ps = player_stats.copy()
        pos_col = "position" if "position" in ps.columns else None
        if pos_col:
            ps = ps[ps[pos_col].astype(str).str.upper() == "QB"]
        id_col = "player_id" if "player_id" in ps.columns else ("gsis_id" if "gsis_id" in ps.columns else None)
        if id_col and "season" in ps.columns and "week" in ps.columns:
            p_epa = pd.to_numeric(ps.get("passing_epa", 0.0), errors="coerce").fillna(0.0)
            r_epa = pd.to_numeric(ps.get("rushing_epa", 0.0), errors="coerce").fillna(0.0)
            att = pd.to_numeric(ps.get("attempts", 0.0), errors="coerce").fillna(0.0)
            sacks = pd.to_numeric(ps.get("sacks_suffered", ps.get("sacks", 0.0)), errors="coerce").fillna(0.0)
            carries = pd.to_numeric(ps.get("carries", 0.0), errors="coerce").fillna(0.0)
            plays = att + sacks + carries
            tot_epa = p_epa + r_epa
            for s, w, pid, epa_v, pl_v in zip(
                ps["season"].astype(int),
                ps["week"].astype(int),
                ps[id_col].astype(str),
                tot_epa,
                plays,
            ):
                if pl_v >= 5.0:
                    qb_game_perf[(s, w, pid)] = (float(epa_v), float(pl_v))

    # Bayesian prior: unknown/rookie/backup starts at replacement-level -0.07 EPA/play with 140-play prior
    prior_epa_per_play = -0.07
    prior_plays = 140.0
    decay_per_game = 0.94  # Mild recency weighting across QB career starts

    qb_cum_epa: dict[str, float] = {}
    qb_cum_plays: dict[str, float] = {}
    team_qb_ewma: dict[str, float] = {}

    home_qb_val: list[float] = []
    away_qb_val: list[float] = []
    home_qb_delta: list[float] = []
    away_qb_delta: list[float] = []
    qb_elo_adj_home: list[float] = []

    has_qb_ids = "home_qb_id" in work.columns and "away_qb_id" in work.columns

    for _, r in work.iterrows():
        s = int(r["season"])
        w = int(r["week"])
        h_team = str(r["home_team"])
        a_team = str(r["away_team"])
        h_qb = str(r["home_qb_id"]) if has_qb_ids and pd.notna(r.get("home_qb_id")) else f"UNK_{h_team}"
        a_qb = str(r["away_qb_id"]) if has_qb_ids and pd.notna(r.get("away_qb_id")) else f"UNK_{a_team}"

        def _get_qb_rating(qid: str) -> float:
            ce = qb_cum_epa.get(qid, 0.0)
            cp = qb_cum_plays.get(qid, 0.0)
            return (ce + prior_epa_per_play * prior_plays) / (cp + prior_plays)

        hv = _get_qb_rating(h_qb)
        av = _get_qb_rating(a_qb)
        h_team_avg = team_qb_ewma.get(h_team, hv)
        a_team_avg = team_qb_ewma.get(a_team, av)

        # Delta vs team's recent baseline QB (catches sudden backup-QB injury drops immediately!)
        h_delta = hv - h_team_avg
        a_delta = av - a_team_avg

        home_qb_val.append(round(hv, 5))
        away_qb_val.append(round(av, 5))
        home_qb_delta.append(round(h_delta, 5))
        away_qb_delta.append(round(a_delta, 5))

        # Convert QB delta + absolute QB value edge into Elo adjustment (~35 plays * 25 Elo/pt * shrinkage)
        # +0.10 EPA/play QB delta ≈ ~3.2 NFL pts ≈ ~80 Elo points!
        elo_adj = ((h_delta - a_delta) * 750.0) + ((hv - av) * 260.0)
        qb_elo_adj_home.append(round(float(np.clip(elo_adj, -180.0, 180.0)), 2))

        # Update team QB baseline & individual QB career trackers AFTER pre-game snapshot
        team_qb_ewma[h_team] = 0.72 * h_team_avg + 0.28 * hv
        team_qb_ewma[a_team] = 0.72 * a_team_avg + 0.28 * av

        for qid in (h_qb, a_qb):
            perf = qb_game_perf.get((s, w, qid))
            if perf is not None:
                g_epa, g_plays = perf
                qb_cum_epa[qid] = qb_cum_epa.get(qid, 0.0) * decay_per_game + g_epa
                qb_cum_plays[qid] = qb_cum_plays.get(qid, 0.0) * decay_per_game + g_plays

    work["home_qb_value_pre"] = home_qb_val
    work["away_qb_value_pre"] = away_qb_val
    work["qb_value_diff_home"] = work["home_qb_value_pre"] - work["away_qb_value_pre"]
    work["home_qb_injury_delta"] = home_qb_delta
    work["away_qb_injury_delta"] = away_qb_delta
    work["qb_elo_adj_home"] = qb_elo_adj_home
    # Post-game QB state for live scoring: each team's most recent starter, rated AFTER his last game
    latest_qb: dict[str, dict[str, Any]] = {}
    for h_team, a_team, h_qb, a_qb in zip(
        work["home_team"].astype(str),
        work["away_team"].astype(str),
        work["home_qb_id"] if has_qb_ids else [None] * len(work),
        work["away_qb_id"] if has_qb_ids else [None] * len(work),
    ):
        for tm, qid in ((h_team, h_qb), (a_team, a_qb)):
            qid_s = str(qid) if qid is not None and pd.notna(qid) else f"UNK_{tm}"
            rating = (qb_cum_epa.get(qid_s, 0.0) + prior_epa_per_play * prior_plays) / (qb_cum_plays.get(qid_s, 0.0) + prior_plays)
            latest_qb[tm] = {"qb_id": qid_s, "qb_value_pre": round(rating, 5), "team_qb_baseline": round(team_qb_ewma.get(tm, rating), 5)}
    work.attrs["latest_qb_state"] = latest_qb
    return work


NFL_MARKET_POWER_DEFAULTS: dict[str, float] = {
    "k_margin": 0.6,
    "k_total": 0.6,
    "season_revert": 0.3,
    "hfa_init": 1.8,
    "hfa_lr": 0.01,
    "total_init": 45.0,
    "total_lr": 0.02,
}


def compute_nfl_market_power(
    games: pd.DataFrame,
    params: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Market-implied team power ratings learned ONLY from closing lines of *earlier* games.

    A closing spread is a ~13x lower-noise estimate of team strength than the final score, so an
    online rating fitted to prior weeks' closes is a far better prior than score-based Elo. Each
    game's pre-kickoff prediction uses strictly earlier games; its own line is never an input, so
    the features are leak-free and remain meaningful when later blended against today's market.

    Returns (per-game frame with `mkt_power_margin_home` / `mkt_power_total`, final rating state).
    """
    cfg = {**NFL_MARKET_POWER_DEFAULTS, **(params or {})}
    work = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    margin_r: dict[str, float] = {}
    total_r: dict[str, float] = {}
    hfa = float(cfg["hfa_init"])
    total_avg = float(cfg["total_init"])
    last_season: int | None = None
    pred_margin: list[float] = []
    pred_total: list[float] = []

    for season, h, a, neutral, spread, total in zip(
        work["season"].astype(int),
        work["home_team"].astype(str),
        work["away_team"].astype(str),
        work["neutral_site"].astype(int),
        pd.to_numeric(work.get("market_spread_home"), errors="coerce"),
        pd.to_numeric(work.get("market_total"), errors="coerce"),
    ):
        if last_season is not None and season != last_season:
            keep = 1.0 - float(cfg["season_revert"])
            margin_r = {k: v * keep for k, v in margin_r.items()}
            total_r = {k: v * keep for k, v in total_r.items()}
        last_season = season

        pm = margin_r.get(h, 0.0) - margin_r.get(a, 0.0) + (0.0 if neutral else hfa)
        pt = total_avg + total_r.get(h, 0.0) + total_r.get(a, 0.0)
        pred_margin.append(round(pm, 4))
        pred_total.append(round(pt, 4))

        if pd.notna(spread):
            err = -float(spread) - pm
            margin_r[h] = margin_r.get(h, 0.0) + 0.5 * float(cfg["k_margin"]) * err
            margin_r[a] = margin_r.get(a, 0.0) - 0.5 * float(cfg["k_margin"]) * err
            if not neutral:
                hfa += float(cfg["hfa_lr"]) * err
        if pd.notna(total):
            err_t = float(total) - pt
            total_r[h] = total_r.get(h, 0.0) + 0.5 * float(cfg["k_total"]) * err_t
            total_r[a] = total_r.get(a, 0.0) + 0.5 * float(cfg["k_total"]) * err_t
            total_avg += float(cfg["total_lr"]) * err_t

    out = work[["game_id"]].copy()
    out["mkt_power_margin_home"] = pred_margin
    out["mkt_power_total"] = pred_total
    state = {
        "margin_ratings": margin_r,
        "total_ratings": total_r,
        "hfa": hfa,
        "total_avg": total_avg,
        "last_season": last_season,
        "season_revert": float(cfg["season_revert"]),
    }
    return out, state


def project_nfl_market_power(
    state: dict[str, Any],
    home: str,
    away: str,
    neutral_site: bool = False,
    season: int | None = None,
) -> tuple[float, float]:
    """Pre-game (margin_home, total) implied by the market-power state for an upcoming matchup."""
    keep = 1.0
    if season is not None and state.get("last_season") is not None and int(season) != int(state["last_season"]):
        keep = 1.0 - float(state.get("season_revert", 0.0))
    mr, tr = state["margin_ratings"], state["total_ratings"]
    pm = keep * (mr.get(home, 0.0) - mr.get(away, 0.0)) + (0.0 if neutral_site else float(state["hfa"]))
    pt = float(state["total_avg"]) + keep * (tr.get(home, 0.0) + tr.get(away, 0.0))
    return round(pm, 4), round(pt, 4)


NFL_TEAM_STATE_FILE = "nfl_team_state.csv"


def fetch_and_cache_nfl(
    seasons: Sequence[int] = (2020, 2021, 2022, 2023, 2024, 2025, 2026),
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download/cache multi-season NFL schedules (with Vegas lines), QB Elo/value & EPA Ridge."""
    cache_path = Path(cache_dir) / "nfl_games.csv"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not force_refresh:
        return pd.read_csv(cache_path)

    import nflreadpy as nfl

    def _to_pd(obj: Any) -> pd.DataFrame:
        if isinstance(obj, pd.DataFrame):
            return obj.copy()
        if hasattr(obj, "to_dict"):
            try:
                return pd.DataFrame(obj.to_dict(as_series=False))
            except TypeError:
                return pd.DataFrame(obj.to_dict())
        return pd.DataFrame(obj)

    season_list = list(seasons)
    sched = _to_pd(nfl.load_schedules(seasons=season_list))

    sched = sched[sched["home_score"].notna() & sched["away_score"].notna()].copy()
    sched["game_date"] = pd.to_datetime(sched["gameday"]).dt.strftime("%Y-%m-%d")
    sched["home_score"] = sched["home_score"].astype(float)
    sched["away_score"] = sched["away_score"].astype(float)
    sched["home_win"] = (sched["home_score"] > sched["away_score"]).astype(int)
    sched["margin_home"] = sched["home_score"] - sched["away_score"]
    sched["total_points"] = sched["home_score"] + sched["away_score"]
    sched["is_dome"] = sched.get("roof", pd.Series("outdoors", index=sched.index)).isin(["dome", "closed"]).astype(int)
    sched["neutral_site"] = (sched.get("location", pd.Series("Home", index=sched.index)) == "Neutral").astype(int)
    sched["is_divisional"] = pd.to_numeric(sched.get("div_game", 0), errors="coerce").fillna(0).astype(int)
    sched["wind_mph"] = pd.to_numeric(sched.get("wind", 0), errors="coerce").fillna(0.0)
    sched["temp_f"] = pd.to_numeric(sched.get("temp", 65), errors="coerce").fillna(65.0)

    raw_spread = pd.to_numeric(sched.get("spread_line"), errors="coerce")
    home_ml = pd.to_numeric(sched.get("home_moneyline"), errors="coerce")
    away_ml = pd.to_numeric(sched.get("away_moneyline"), errors="coerce")
    valid_check = raw_spread.notna() & home_ml.notna()
    if valid_check.sum() > 20 and raw_spread[valid_check].corr(home_ml[valid_check]) < 0:
        sched["market_spread_home"] = -raw_spread
    else:
        sched["market_spread_home"] = raw_spread

    sched["market_total"] = pd.to_numeric(sched.get("total_line"), errors="coerce")
    sched["home_moneyline"] = home_ml
    sched["away_moneyline"] = away_ml
    sched["home_spread_odds"] = pd.to_numeric(sched.get("home_spread_odds"), errors="coerce").fillna(-110)
    sched["away_spread_odds"] = pd.to_numeric(sched.get("away_spread_odds"), errors="coerce").fillna(-110)
    sched["over_odds"] = pd.to_numeric(sched.get("over_odds"), errors="coerce").fillna(-110)
    sched["under_odds"] = pd.to_numeric(sched.get("under_odds"), errors="coerce").fillna(-110)

    fair_ml_probs: list[float] = []
    for h_o, a_o in zip(sched["home_moneyline"], sched["away_moneyline"]):
        if pd.notna(h_o) and pd.notna(a_o) and abs(h_o) >= 100 and abs(a_o) >= 100:
            fair, _ = remove_vig_multiway([int(h_o), int(a_o)], method="power")
            fair_ml_probs.append(round(fair[0], 6))
        else:
            fair_ml_probs.append(np.nan)
    sched["market_fair_prob_home"] = fair_ml_probs

    # Load weekly QB player stats for FiveThirtyEight-style QB-adjusted Elo & injury deltas
    try:
        ps = _to_pd(nfl.load_player_stats(seasons=season_list, summary_level="week"))
    except Exception:
        ps = pd.DataFrame()
    sched = _attach_nfl_qb_value_features(sched, ps)

    # Load weekly team stats (passing_epa, rushing_epa, sacks, turnovers, yards)
    try:
        ts = _to_pd(nfl.load_team_stats(seasons=season_list, summary_level="week"))
    except Exception:
        ts = pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for _, r in sched.iterrows():
        gid = str(r["game_id"])
        for side, opp_side in (("home", "away"), ("away", "home")):
            rows.append(
                {
                    "game_id": gid,
                    "season": int(r["season"]),
                    "week": int(r["week"]),
                    "game_date": r["game_date"],
                    "team": str(r[f"{side}_team"]),
                    "opp_team": str(r[f"{opp_side}_team"]),
                    "pts_for": float(r[f"{side}_score"]),
                    "pts_against": float(r[f"{opp_side}_score"]),
                    "pts_diff": float(r[f"{side}_score"]) - float(r[f"{opp_side}_score"]),
                    "won": 1.0 if float(r[f"{side}_score"]) > float(r[f"{opp_side}_score"]) else 0.0,
                }
            )
    team_logs = pd.DataFrame(rows)

    stat_cols = ["pts_for", "pts_against", "pts_diff"]
    game_epa_map: dict[tuple[str, str], float] = {}
    if not ts.empty and "team" in ts.columns and "season" in ts.columns and "week" in ts.columns:
        ts = ts.copy()
        ts["season"] = ts["season"].astype(int)
        ts["week"] = ts["week"].astype(int)
        pass_epa = pd.to_numeric(ts.get("passing_epa", 0.0), errors="coerce").fillna(0.0)
        rush_epa = pd.to_numeric(ts.get("rushing_epa", 0.0), errors="coerce").fillna(0.0)
        att = pd.to_numeric(ts.get("attempts", 32.0), errors="coerce").fillna(32.0)
        carries = pd.to_numeric(ts.get("carries", 26.0), errors="coerce").fillna(26.0)
        sacks_taken = pd.to_numeric(ts.get("sacks_suffered", ts.get("sacks", 2.0)), errors="coerce").fillna(2.0)
        dropbacks = np.maximum(1.0, att + sacks_taken)
        plays = np.maximum(1.0, dropbacks + carries)
        ints = pd.to_numeric(ts.get("passing_interceptions", ts.get("interceptions", 0.0)), errors="coerce").fillna(0.0)
        fumbles_lost = (
            pd.to_numeric(ts.get("rushing_fumbles_lost", 0.0), errors="coerce").fillna(0.0)
            + pd.to_numeric(ts.get("receiving_fumbles_lost", 0.0), errors="coerce").fillna(0.0)
            + pd.to_numeric(ts.get("sack_fumbles_lost", 0.0), errors="coerce").fillna(0.0)
        )
        turnovers_committed = ints + fumbles_lost
        pass_yds = pd.to_numeric(ts.get("passing_yards", 220.0), errors="coerce").fillna(220.0)
        rush_yds = pd.to_numeric(ts.get("rushing_yards", 110.0), errors="coerce").fillna(110.0)
        first_downs = (
            pd.to_numeric(ts.get("passing_first_downs", 0.0), errors="coerce").fillna(0.0)
            + pd.to_numeric(ts.get("rushing_first_downs", 0.0), errors="coerce").fillna(0.0)
        )

        # Weight passing EPA higher than rushing EPA inside composite efficiency
        off_epa_play = (pass_epa + rush_epa) / plays
        pass_epa_play = pass_epa / dropbacks
        rush_epa_play = rush_epa / np.maximum(1.0, carries)

        ts_clean = pd.DataFrame(
            {
                "season": ts["season"],
                "week": ts["week"],
                "team": ts["team"].astype(str),
                "off_epa_play": off_epa_play,
                "pass_epa_play": pass_epa_play,
                "rush_epa_play": rush_epa_play,
                "sack_rate_allowed": sacks_taken / dropbacks,
                "yards_per_play": (pass_yds + rush_yds) / plays,
                "success_proxy": first_downs / plays,
                "turnovers_lost": turnovers_committed,
                "plays_pg": plays,
            }
        ).drop_duplicates(subset=["season", "week", "team"])

        team_logs = team_logs.merge(ts_clean, on=["season", "week", "team"], how="left")
        opp_def = ts_clean.rename(
            columns={
                "team": "opp_team",
                "off_epa_play": "def_epa_allowed",
                "pass_epa_play": "def_pass_epa_allowed",
                "rush_epa_play": "def_rush_epa_allowed",
                "sack_rate_allowed": "def_sack_rate_for",
                "yards_per_play": "def_ypp_allowed",
                "turnovers_lost": "def_takeaways",
            }
        )[
            [
                "season",
                "week",
                "opp_team",
                "def_epa_allowed",
                "def_pass_epa_allowed",
                "def_rush_epa_allowed",
                "def_sack_rate_for",
                "def_ypp_allowed",
                "def_takeaways",
            ]
        ]
        team_logs = team_logs.merge(opp_def, on=["season", "week", "opp_team"], how="left")
        team_logs["turnover_margin"] = team_logs["def_takeaways"].fillna(0.0) - team_logs["turnovers_lost"].fillna(0.0)
        for gid, tm, epa_v in zip(team_logs["game_id"], team_logs["team"], team_logs["off_epa_play"]):
            if pd.notna(epa_v):
                game_epa_map[(str(gid), str(tm))] = float(epa_v)
        stat_cols.extend(
            [
                "off_epa_play",
                "pass_epa_play",
                "rush_epa_play",
                "sack_rate_allowed",
                "yards_per_play",
                "success_proxy",
                "plays_pg",
                "def_epa_allowed",
                "def_pass_epa_allowed",
                "def_rush_epa_allowed",
                "def_sack_rate_for",
                "def_ypp_allowed",
                "turnover_margin",
            ]
        )

    # One synthetic "next game" row per team so the shift(1) EWMAs on that row INCLUDE the team's most
    # recent completed game. Those rows become the live scoring state (never part of the training set).
    latest_qb_state = dict(sched.attrs.get("latest_qb_state", {}))
    last_rows = team_logs.sort_values(["game_date", "game_id"]).groupby("team", sort=False).tail(1)
    next_rows = pd.DataFrame(
        {
            "game_id": [f"__NEXT__{t}" for t in last_rows["team"]],
            "season": last_rows["season"].to_numpy(),
            "week": last_rows["week"].to_numpy() + 1,
            "game_date": (pd.to_datetime(last_rows["game_date"]) + pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d").to_numpy(),
            "team": last_rows["team"].to_numpy(),
            "opp_team": "__TBD__",
        }
    )
    team_feats_all = _compute_team_ewma_features(
        pd.concat([team_logs, next_rows], ignore_index=True), stat_cols=stat_cols, ewma_span=10, short_span=4
    )
    is_next = team_feats_all["game_id"].astype(str).str.startswith("__NEXT__")
    team_state = team_feats_all[is_next].copy()
    team_feats = team_feats_all[~is_next].copy()
    feat_names = (
        [f"{c}_ewma" for c in stat_cols]
        + [f"{c}_short" for c in ("off_epa_play", "pass_epa_play", "def_epa_allowed", "pts_diff") if f"{c}_short" in team_feats.columns]
        + [f"{c}_avg" for c in ("pts_for", "pts_against", "pts_diff")]
    )

    # Attach single-game actual EPA columns strictly for historical Opponent-Adjusted EPA Ridge fitting
    sched["_home_game_epa"] = [game_epa_map.get((str(g), str(t)), np.nan) for g, t in zip(sched["game_id"], sched["home_team"])]
    sched["_away_game_epa"] = [game_epa_map.get((str(g), str(t)), np.nan) for g, t in zip(sched["game_id"], sched["away_team"])]

    base_cols = [
        "game_id",
        "season",
        "week",
        "game_date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "home_win",
        "margin_home",
        "total_points",
        "is_dome",
        "neutral_site",
        "is_divisional",
        "wind_mph",
        "temp_f",
        "home_qb_value_pre",
        "away_qb_value_pre",
        "qb_value_diff_home",
        "home_qb_injury_delta",
        "away_qb_injury_delta",
        "qb_elo_adj_home",
        "market_spread_home",
        "market_total",
        "home_moneyline",
        "away_moneyline",
        "home_spread_odds",
        "away_spread_odds",
        "over_odds",
        "under_odds",
        "market_fair_prob_home",
        "_home_game_epa",
        "_away_game_epa",
    ]
    games = _merge_home_away_features(sched[base_cols], team_feats, feat_names)
    if "home_rest" in sched.columns and "away_rest" in sched.columns:
        rest_map = sched[["game_id", "home_rest", "away_rest"]].copy()
        games = games.merge(rest_map, on="game_id", how="left")
        games["home_rest_days"] = pd.to_numeric(games["home_rest"], errors="coerce").fillna(games["home_rest_days"])
        games["away_rest_days"] = pd.to_numeric(games["away_rest"], errors="coerce").fillna(games["away_rest_days"])
        games["rest_diff_home"] = games["home_rest_days"] - games["away_rest_days"]
        games = games.drop(columns=["home_rest", "away_rest"])

    games = _attach_elo_and_ridge_features(
        games,
        sport="NFL",
        ridge_alpha=12.0,
        ridge_half_life=55.0,
        ridge_refit_step=12,
        ridge_window=260,
        extra_home_elo_col="qb_elo_adj_home",
        metric_ridge_cols=("_home_game_epa", "_away_game_epa", "epa"),
    )
    # Keep single-game EPA (post-game actuals, never model features) so the live state builder can
    # refit the opponent-adjusted EPA Ridge through the most recent game.
    games = games.rename(columns={"_home_game_epa": "post_home_game_epa", "_away_game_epa": "post_away_game_epa"})
    mkt_power, _ = compute_nfl_market_power(games)
    games = games.merge(mkt_power, on="game_id", how="left")
    games.to_csv(cache_path, index=False)

    state_cols = ["team", "prior_games", "prior_win_pct"] + [c for c in feat_names if c in team_state.columns]
    team_state = team_state[state_cols].copy()
    team_state["last_game_date"] = team_state["team"].map(last_rows.set_index("team")["game_date"])
    team_state["qb_id"] = team_state["team"].map(lambda t: latest_qb_state.get(t, {}).get("qb_id"))
    team_state["qb_value_pre"] = team_state["team"].map(lambda t: latest_qb_state.get(t, {}).get("qb_value_pre"))
    team_state["team_qb_baseline"] = team_state["team"].map(lambda t: latest_qb_state.get(t, {}).get("team_qb_baseline"))
    team_state.to_csv(Path(cache_dir) / NFL_TEAM_STATE_FILE, index=False)
    return games


# ---------------------------------------------------------------------------
# NBA Real Historical Dataset Builder (nba_api -> Four Factors + ORtg/DRtg Ridge)
# ---------------------------------------------------------------------------

_ALTITUDE_NBA_TEAMS = {"DEN", "UTA"}

_ESPN_NBA_TO_CANON: dict[str, str] = {
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
}

_CANON_NBA_TEAMS: frozenset[str] = frozenset(
    {
        "ATL", "BKN", "BOS", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
        "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
        "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
    }
)


def _fetch_nba_raw_sportsdataverse(seasons: Sequence[str]) -> pd.DataFrame | None:
    """Download NBA team boxscores from SportsDataverse GitHub Releases (cloud/Hetzner-safe)."""
    import io
    import polars as pl
    import requests

    frames: list[pd.DataFrame] = []
    for s_str in seasons:
        season_int = int(s_str.split("-")[0])
        sdv_year = season_int + 1  # e.g. '2026-27' -> team_box_2027.parquet
        url = f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_team_boxscores/team_box_{sdv_year}.parquet"
        try:
            resp = requests.get(url, timeout=25)
            if resp.status_code != 200:
                continue
            pdf = pd.DataFrame(
                pl.read_parquet(io.BytesIO(resp.content)).filter(pl.col("season_type") == 2).to_dict(as_series=False)
            )
            if pdf.empty:
                continue
            abbr = pdf["team_abbreviation"].astype(str).str.upper().map(lambda x: _ESPN_NBA_TO_CANON.get(x, x))
            pdf["TEAM_ABBREVIATION"] = abbr
            pdf = pdf[pdf["TEAM_ABBREVIATION"].isin(_CANON_NBA_TEAMS)].copy()
            if pdf.empty:
                continue
            tov_col = "total_turnovers" if "total_turnovers" in pdf.columns else "turnovers"
            frames.append(
                pd.DataFrame(
                    {
                        "GAME_ID": pdf["game_id"].astype(str),
                        "GAME_DATE": pd.to_datetime(pdf["game_date"]).dt.strftime("%Y-%m-%d"),
                        "TEAM_ABBREVIATION": pdf["TEAM_ABBREVIATION"].astype(str),
                        "is_home": pdf["team_home_away"].astype(str).str.lower() == "home",
                        "PTS": pd.to_numeric(pdf["team_score"], errors="coerce").fillna(0.0),
                        "FGM": pd.to_numeric(pdf["field_goals_made"], errors="coerce").fillna(0.0),
                        "FGA": pd.to_numeric(pdf["field_goals_attempted"], errors="coerce").fillna(0.0),
                        "FG3M": pd.to_numeric(pdf["three_point_field_goals_made"], errors="coerce").fillna(0.0),
                        "FG3A": pd.to_numeric(pdf["three_point_field_goals_attempted"], errors="coerce").fillna(0.0),
                        "FTM": pd.to_numeric(pdf["free_throws_made"], errors="coerce").fillna(0.0),
                        "FTA": pd.to_numeric(pdf["free_throws_attempted"], errors="coerce").fillna(0.0),
                        "OREB": pd.to_numeric(pdf["offensive_rebounds"], errors="coerce").fillna(0.0),
                        "DREB": pd.to_numeric(pdf["defensive_rebounds"], errors="coerce").fillna(0.0),
                        "TOV": pd.to_numeric(pdf[tov_col], errors="coerce").fillna(0.0),
                        "AST": pd.to_numeric(pdf["assists"], errors="coerce").fillna(0.0),
                        "season": season_int,
                    }
                )
            )
        except Exception:
            continue
    return pd.concat(frames, ignore_index=True) if frames else None


def fetch_and_cache_nba(
    seasons: Sequence[str] = ("2022-23", "2023-24", "2024-25", "2025-26", "2026-27"),
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download/cache multi-season NBA boxscores (SportsDataverse primary, nba_api fallback) + ORtg/DRtg Ridge."""
    cache_path = Path(cache_dir) / "nba_games.csv"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not force_refresh:
        return pd.read_csv(cache_path)

    raw_all = _fetch_nba_raw_sportsdataverse(seasons)
    if raw_all is None or raw_all.empty:
        from nba_api.stats.endpoints import leaguegamefinder

        all_frames: list[pd.DataFrame] = []
        for s_str in seasons:
            season_int = int(s_str.split("-")[0])
            for attempt in range(3):
                try:
                    lgf = leaguegamefinder.LeagueGameFinder(
                        season_nullable=s_str,
                        league_id_nullable="00",
                        season_type_nullable="Regular Season",
                        timeout=30,
                    )
                    raw = lgf.get_data_frames()[0]
                    if not raw.empty:
                        raw["season"] = season_int
                        all_frames.append(raw)
                    time.sleep(0.8)
                    break
                except Exception:
                    if attempt == 2:
                        if all_frames:
                            break
                        raise
                    time.sleep(2.0 * (attempt + 1))

        raw_all = pd.concat(all_frames, ignore_index=True)
        raw_all["is_home"] = raw_all["MATCHUP"].astype(str).str.contains("vs.", regex=False)
    for col in ("PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "TOV", "AST"):
        raw_all[col] = pd.to_numeric(raw_all[col], errors="coerce").fillna(0.0)

    raw_all["poss"] = np.maximum(
        60.0,
        raw_all["FGA"] - raw_all["OREB"] + raw_all["TOV"] + 0.44 * raw_all["FTA"],
    )
    raw_all["efg_pct"] = (raw_all["FGM"] + 0.5 * raw_all["FG3M"]) / np.maximum(1.0, raw_all["FGA"])
    raw_all["tov_pct"] = 100.0 * raw_all["TOV"] / raw_all["poss"]
    raw_all["ftr"] = raw_all["FTA"] / np.maximum(1.0, raw_all["FGA"])
    raw_all["fg3a_rate"] = raw_all["FG3A"] / np.maximum(1.0, raw_all["FGA"])
    raw_all["fg3_pct"] = raw_all["FG3M"] / np.maximum(1.0, raw_all["FG3A"])

    home_df = raw_all[raw_all["is_home"]].drop_duplicates(subset=["GAME_ID"]).copy()
    away_df = raw_all[~raw_all["is_home"]].drop_duplicates(subset=["GAME_ID"]).copy()
    paired = home_df.merge(away_df, on=["GAME_ID", "season"], suffixes=("_h", "_a"))

    game_pace = 0.5 * (paired["poss_h"] + paired["poss_a"])
    paired["game_pace"] = game_pace
    paired["ortg_h"] = 100.0 * paired["PTS_h"] / game_pace
    paired["drtg_h"] = 100.0 * paired["PTS_a"] / game_pace
    paired["ortg_a"] = 100.0 * paired["PTS_a"] / game_pace
    paired["drtg_a"] = 100.0 * paired["PTS_h"] / game_pace
    paired["orb_pct_h"] = 100.0 * paired["OREB_h"] / np.maximum(1.0, paired["OREB_h"] + paired["DREB_a"])
    paired["orb_pct_a"] = 100.0 * paired["OREB_a"] / np.maximum(1.0, paired["OREB_a"] + paired["DREB_h"])

    t_rows: list[pd.DataFrame] = []
    for side, opp in (("h", "a"), ("a", "h")):
        t_rows.append(
            pd.DataFrame(
                {
                    "game_id": paired["GAME_ID"].astype(str),
                    "season": paired["season"].astype(int),
                    "game_date": pd.to_datetime(paired[f"GAME_DATE_{side}"]).dt.strftime("%Y-%m-%d"),
                    "team": paired[f"TEAM_ABBREVIATION_{side}"].astype(str),
                    "pts_for": paired[f"PTS_{side}"],
                    "pts_against": paired[f"PTS_{opp}"],
                    "pts_diff": paired[f"PTS_{side}"] - paired[f"PTS_{opp}"],
                    "won": (paired[f"PTS_{side}"] > paired[f"PTS_{opp}"]).astype(float),
                    "pace": paired["game_pace"],
                    "ortg": paired[f"ortg_{side}"],
                    "drtg": paired[f"drtg_{side}"],
                    "net_rtg": paired[f"ortg_{side}"] - paired[f"drtg_{side}"],
                    "efg_pct": paired[f"efg_pct_{side}"],
                    "opp_efg_pct": paired[f"efg_pct_{opp}"],
                    "tov_pct": paired[f"tov_pct_{side}"],
                    "opp_tov_pct": paired[f"tov_pct_{opp}"],
                    "orb_pct": paired[f"orb_pct_{side}"],
                    "ftr": paired[f"ftr_{side}"],
                    "fg3a_rate": paired[f"fg3a_rate_{side}"],
                    "fg3_pct": paired[f"fg3_pct_{side}"],
                    "opp_3p_pct": paired[f"fg3_pct_{opp}"],
                }
            )
        )
    team_logs = pd.concat(t_rows, ignore_index=True)

    stat_cols = [
        "pts_for",
        "pts_against",
        "pts_diff",
        "pace",
        "ortg",
        "drtg",
        "net_rtg",
        "efg_pct",
        "opp_efg_pct",
        "tov_pct",
        "opp_tov_pct",
        "orb_pct",
        "ftr",
        "fg3a_rate",
        "fg3_pct",
        "opp_3p_pct",
    ]
    team_feats = _compute_team_ewma_features(team_logs, stat_cols=stat_cols, ewma_span=18, short_span=6)
    feat_names = (
        [f"{c}_ewma" for c in stat_cols]
        + [f"{c}_short" for c in ("net_rtg", "ortg", "drtg", "pace", "efg_pct") if f"{c}_short" in team_feats.columns]
        + [f"{c}_avg" for c in ("pts_for", "pts_against", "pts_diff")]
    )

    games_base = pd.DataFrame(
        {
            "game_id": paired["GAME_ID"].astype(str),
            "season": paired["season"].astype(int),
            "game_date": pd.to_datetime(paired["GAME_DATE_h"]).dt.strftime("%Y-%m-%d"),
            "home_team": paired["TEAM_ABBREVIATION_h"].astype(str),
            "away_team": paired["TEAM_ABBREVIATION_a"].astype(str),
            "home_score": paired["PTS_h"].astype(float),
            "away_score": paired["PTS_a"].astype(float),
            "home_win": (paired["PTS_h"] > paired["PTS_a"]).astype(int),
            "margin_home": (paired["PTS_h"] - paired["PTS_a"]).astype(float),
            "total_points": (paired["PTS_h"] + paired["PTS_a"]).astype(float),
            "actual_pace": paired["game_pace"].astype(float),
            "_home_game_ortg": paired["ortg_h"].astype(float),
            "_away_game_ortg": paired["ortg_a"].astype(float),
            "neutral_site": 0,
            "altitude_home": paired["TEAM_ABBREVIATION_h"].isin(_ALTITUDE_NBA_TEAMS).astype(int),
        }
    )
    games = _merge_home_away_features(games_base, team_feats, feat_names)
    games = _attach_elo_and_ridge_features(
        games,
        sport="NBA",
        ridge_alpha=18.0,
        ridge_half_life=160.0,
        ridge_refit_step=35,
        ridge_window=650,
        metric_ridge_cols=("_home_game_ortg", "_away_game_ortg", "ortg"),
    )
    games = games.drop(columns=["_home_game_ortg", "_away_game_ortg"], errors="ignore")
    games.to_csv(cache_path, index=False)
    return games


# ---------------------------------------------------------------------------
# NHL Real Historical Dataset Builder (NHL Stats API -> Shots/PDO/Corsi Ridge)
# ---------------------------------------------------------------------------


def fetch_and_cache_nhl(
    seasons: Sequence[int] = (20222023, 20232024, 20242025, 20252026, 20262027),
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download/cache multi-season NHL game stats + Opponent-Adjusted Shot-Share (Corsi) Ridge."""
    cache_path = Path(cache_dir) / "nhl_games.csv"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not force_refresh:
        return pd.read_csv(cache_path)

    import requests

    all_rows: list[dict[str, Any]] = []
    base_url = "https://api.nhle.com/stats/rest/en/team/summary"
    for season_id in seasons:
        start = 0
        page_size = 500
        while True:
            resp = requests.get(
                base_url,
                params={
                    "isAggregate": "false",
                    "isGame": "true",
                    "sort": '[{"property":"gameDate","direction":"ASC"}]',
                    "start": start,
                    "limit": page_size,
                    "cayenneExp": f"gameTypeId=2 and seasonId={season_id}",
                },
                timeout=25,
            )
            resp.raise_for_status()
            payload = resp.json()
            chunk = payload.get("data", [])
            if not chunk:
                break
            for row in chunk:
                row["season"] = int(str(season_id)[:4])
                all_rows.append(row)
            total = int(payload.get("total", len(chunk)))
            start += len(chunk)
            if start >= total:
                break
            time.sleep(0.15)

    raw = pd.DataFrame(all_rows)
    if raw.empty:
        raise RuntimeError("No NHL game records returned from NHL stats API.")

    raw["game_id"] = raw["gameId"].astype(str)
    raw["game_date"] = pd.to_datetime(raw["gameDate"]).dt.strftime("%Y-%m-%d")
    raw["team"] = raw["teamFullName"].astype(str)
    raw["goals_for"] = pd.to_numeric(raw["goalsFor"], errors="coerce").fillna(0.0)
    raw["goals_against"] = pd.to_numeric(raw["goalsAgainst"], errors="coerce").fillna(0.0)
    raw["shots_for"] = pd.to_numeric(raw["shotsForPerGame"], errors="coerce").fillna(30.0)
    raw["shots_against"] = pd.to_numeric(raw["shotsAgainstPerGame"], errors="coerce").fillna(30.0)
    raw["pp_pct"] = pd.to_numeric(raw["powerPlayPct"], errors="coerce").fillna(0.21) * 100.0
    raw["pk_pct"] = pd.to_numeric(raw["penaltyKillPct"], errors="coerce").fillna(0.79) * 100.0
    raw["faceoff_pct"] = pd.to_numeric(raw["faceoffWinPct"], errors="coerce").fillna(0.50) * 100.0
    raw["is_home"] = raw["homeRoad"].astype(str).str.upper() == "H"
    raw["won"] = (pd.to_numeric(raw["wins"], errors="coerce").fillna(0) > 0).astype(float)

    reg_wins_col = (
        raw["regulationWins"]
        if "regulationWins" in raw.columns
        else (raw["winsInRegulation"] if "winsInRegulation" in raw.columns else pd.Series(1, index=raw.index))
    )
    ot_losses_col = raw["otLosses"] if "otLosses" in raw.columns else pd.Series(0, index=raw.index)
    raw["went_ot"] = (
        (pd.to_numeric(ot_losses_col, errors="coerce").fillna(0) > 0)
        | ((raw["won"] > 0) & (pd.to_numeric(reg_wins_col, errors="coerce").fillna(1) == 0))
    ).astype(int)

    raw["shot_share"] = 100.0 * raw["shots_for"] / np.maximum(1.0, raw["shots_for"] + raw["shots_against"])
    raw["sh_pct"] = 100.0 * raw["goals_for"] / np.maximum(1.0, raw["shots_for"])
    raw["sv_pct"] = 100.0 * (1.0 - raw["goals_against"] / np.maximum(1.0, raw["shots_against"]))
    raw["pdo"] = raw["sh_pct"] + raw["sv_pct"]
    raw["goal_diff"] = raw["goals_for"] - raw["goals_against"]

    home_raw = raw[raw["is_home"]].drop_duplicates(subset=["game_id"]).copy()
    away_raw = raw[~raw["is_home"]].drop_duplicates(subset=["game_id"]).copy()
    paired = home_raw.merge(away_raw, on=["game_id", "season"], suffixes=("_h", "_a"))
    paired["home_abbr"] = paired["opponentTeamAbbrev_a"].astype(str)
    paired["away_abbr"] = paired["opponentTeamAbbrev_h"].astype(str)

    t_rows: list[pd.DataFrame] = []
    for side, abbr_col in (("h", "home_abbr"), ("a", "away_abbr")):
        t_rows.append(
            pd.DataFrame(
                {
                    "game_id": paired["game_id"],
                    "season": paired["season"].astype(int),
                    "game_date": paired[f"game_date_{side}"],
                    "team": paired[abbr_col],
                    "goals_for": paired[f"goals_for_{side}"],
                    "goals_against": paired[f"goals_against_{side}"],
                    "goal_diff": paired[f"goal_diff_{side}"],
                    "won": paired[f"won_{side}"],
                    "shots_for": paired[f"shots_for_{side}"],
                    "shots_against": paired[f"shots_against_{side}"],
                    "shot_share": paired[f"shot_share_{side}"],
                    "sh_pct": paired[f"sh_pct_{side}"],
                    "sv_pct": paired[f"sv_pct_{side}"],
                    "pdo": paired[f"pdo_{side}"],
                    "pp_pct": paired[f"pp_pct_{side}"],
                    "pk_pct": paired[f"pk_pct_{side}"],
                    "faceoff_pct": paired[f"faceoff_pct_{side}"],
                }
            )
        )
    team_logs = pd.concat(t_rows, ignore_index=True)

    stat_cols = [
        "goals_for",
        "goals_against",
        "goal_diff",
        "shots_for",
        "shots_against",
        "shot_share",
        "sh_pct",
        "sv_pct",
        "pdo",
        "pp_pct",
        "pk_pct",
        "faceoff_pct",
    ]
    team_feats = _compute_team_ewma_features(team_logs, stat_cols=stat_cols, ewma_span=22, short_span=7)
    feat_names = (
        [f"{c}_ewma" for c in stat_cols]
        + [f"{c}_short" for c in ("shot_share", "goal_diff", "sv_pct", "pdo") if f"{c}_short" in team_feats.columns]
        + [f"{c}_avg" for c in ("goals_for", "goals_against", "goal_diff")]
    )

    games_base = pd.DataFrame(
        {
            "game_id": paired["game_id"],
            "season": paired["season"].astype(int),
            "game_date": paired["game_date_h"],
            "home_team": paired["home_abbr"],
            "away_team": paired["away_abbr"],
            "home_score": paired["goals_for_h"].astype(float),
            "away_score": paired["goals_for_a"].astype(float),
            "home_win": (paired["won_h"] > 0).astype(int),
            "margin_home": (paired["goals_for_h"] - paired["goals_for_a"]).astype(float),
            "total_points": (paired["goals_for_h"] + paired["goals_for_a"]).astype(float),
            "went_ot": np.maximum(paired["went_ot_h"], paired["went_ot_a"]).astype(int),
            "_home_game_shots": paired["shots_for_h"].astype(float),
            "_away_game_shots": paired["shots_for_a"].astype(float),
            "neutral_site": 0,
        }
    )
    games = _merge_home_away_features(games_base, team_feats, feat_names)
    games = _attach_elo_and_ridge_features(
        games,
        sport="NHL",
        ridge_alpha=26.0,
        ridge_half_life=200.0,
        ridge_refit_step=40,
        ridge_window=700,
        metric_ridge_cols=("_home_game_shots", "_away_game_shots", "shots"),
    )
    games = games.drop(columns=["_home_game_shots", "_away_game_shots"], errors="ignore")
    games.to_csv(cache_path, index=False)
    return games


def fetch_all_sports(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch and cache real multi-season NFL, NBA, and NHL datasets."""
    return {
        "NFL": fetch_and_cache_nfl(cache_dir=cache_dir, force_refresh=force_refresh),
        "NBA": fetch_and_cache_nba(cache_dir=cache_dir, force_refresh=force_refresh),
        "NHL": fetch_and_cache_nhl(cache_dir=cache_dir, force_refresh=force_refresh),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch & cache multi-sport historical datasets.")
    parser.add_argument("--force-refresh", action="store_true")
    parser.add_argument("--sports", nargs="+", default=["NFL", "NBA", "NHL"])
    args = parser.parse_args()
    req = {s.upper() for s in args.sports}
    if "NFL" in req:
        df = fetch_and_cache_nfl(force_refresh=args.force_refresh)
        print(f"NFL: {len(df)} games cached ({df['game_date'].min()} -> {df['game_date'].max()}), {len(df.columns)} columns")
    if "NBA" in req:
        df = fetch_and_cache_nba(force_refresh=args.force_refresh)
        print(f"NBA: {len(df)} games cached ({df['game_date'].min()} -> {df['game_date'].max()}), {len(df.columns)} columns")
    if "NHL" in req:
        df = fetch_and_cache_nhl(force_refresh=args.force_refresh)
        print(f"NHL: {len(df)} games cached ({df['game_date'].min()} -> {df['game_date'].max()}), {len(df.columns)} columns")
