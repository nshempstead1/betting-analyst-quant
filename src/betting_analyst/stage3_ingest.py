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
    # Compute strictly past-only expanding league mean in chronological order (zero future leakage)
    chrono = team_logs.sort_values(["game_date", "game_id", "team"]).copy()
    past_league_means: dict[str, pd.Series] = {}
    for col in stat_cols:
        if col not in chrono.columns:
            continue
        s_num = pd.to_numeric(chrono[col], errors="coerce")
        chrono[col] = s_num
        # Strictly prior dates/games only via shift(1) on chronologically sorted logs
        past_league_means[col] = s_num.shift(1).expanding(min_periods=1).mean().fillna(0.0)

    df = chrono.sort_values(["team", "game_date", "game_id"]).copy()
    g = df.groupby("team", sort=False)

    df["prior_games"] = g.cumcount()
    df["prior_win_pct"] = g["won"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    ).fillna(0.5)

    for col in stat_cols:
        if col not in df.columns:
            continue
        lg_past = past_league_means[col].reindex(df.index).fillna(0.0)
        ewma_pre = g[col].transform(
            lambda s: s.shift(1).ewm(span=ewma_span, min_periods=min_prior_games).mean()
        )
        season_pre = df.groupby(["team", "season"], sort=False)[col].transform(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        )
        df[f"{col}_ewma"] = ewma_pre.fillna(season_pre).fillna(lg_past)
        df[f"{col}_avg"] = season_pre.fillna(ewma_pre).fillna(lg_past)
        if short_span is not None:
            short_pre = g[col].transform(
                lambda s: s.shift(1).ewm(span=short_span, min_periods=min_prior_games).mean()
            )
            df[f"{col}_short"] = short_pre.fillna(df[f"{col}_ewma"]).fillna(lg_past)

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


def _compute_post_final_team_snapshots(
    team_logs: pd.DataFrame,
    stat_cols: Sequence[str],
    ewma_span: int = 8,
    short_span: int | None = None,
    extra_per_team: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute exact post-final-game rolling EWMA/avg/short/win_pct snapshots (NO shift(1) lag).

    Used by live serving (`_build_latest_sport_state`) so every team's most recent completed
    game is reflected in EWMA, short-horizon form, Four Factors, and win% with 0% train/serve drift.
    """
    if team_logs.empty:
        return {}
    df = team_logs.sort_values(["team", "game_date", "game_id"]).copy()
    max_season = int(df["season"].max()) if "season" in df.columns else 0
    lg_means: dict[str, float] = {}
    for col in stat_cols:
        if col in df.columns:
            s_num = pd.to_numeric(df[col], errors="coerce")
            df[col] = s_num
            lg_means[col] = float(s_num.mean()) if s_num.notna().any() else 0.0

    snaps: dict[str, dict[str, Any]] = {}
    for team, grp in df.groupby("team", sort=False):
        tc = str(team)
        snap: dict[str, Any] = {
            "prior_games": int(len(grp)),
            "prior_win_pct": round(float(pd.to_numeric(grp["won"], errors="coerce").mean()), 6) if "won" in grp.columns else 0.5,
            "last_game_date": str(grp["game_date"].iloc[-1]),
        }
        cur_s = grp[grp["season"] == max_season] if "season" in grp.columns else grp
        for col in stat_cols:
            if col not in grp.columns:
                continue
            s_all = grp[col].dropna()
            s_cur = cur_s[col].dropna()
            lg = lg_means.get(col, 0.0)
            ewma_v = float(s_all.ewm(span=ewma_span, min_periods=1).mean().iloc[-1]) if not s_all.empty else lg
            avg_v = float(s_cur.mean()) if not s_cur.empty else ewma_v
            snap[f"{col}_ewma"] = round(ewma_v, 6)
            snap[f"{col}_avg"] = round(avg_v, 6)
            if short_span is not None:
                sh_v = float(s_all.ewm(span=short_span, min_periods=1).mean().iloc[-1]) if not s_all.empty else ewma_v
                snap[f"{col}_short"] = round(sh_v, 6)
        if extra_per_team and tc in extra_per_team:
            snap.update(extra_per_team[tc])
        snaps[tc] = snap
    return snaps


def _save_latest_state_json(
    sport: str,
    cache_dir: str | Path,
    games: pd.DataFrame,
    team_snaps: dict[str, dict[str, Any]],
) -> None:
    """Persist exact post-final-game team snapshots alongside <sport>_games.csv."""
    import json

    if games.empty or not team_snaps:
        return
    p = Path(cache_dir) / f"{sport.lower()}_latest_state.json"
    payload = {
        "sport": sport.upper(),
        "n_games": int(len(games)),
        "max_game_date": str(games["game_date"].max()),
        "team_snaps": team_snaps,
    }
    p.write_text(json.dumps(payload), encoding="utf-8")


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

    team_last_qb: dict[str, str] = {}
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
        team_last_qb[h_team] = h_qb
        team_last_qb[a_team] = a_qb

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
    work.attrs["latest_team_qb_val"] = {
        tm: round(
            (qb_cum_epa.get(qid, 0.0) + prior_epa_per_play * prior_plays)
            / (qb_cum_plays.get(qid, 0.0) + prior_plays),
            5,
        )
        for tm, qid in team_last_qb.items()
    }
    return work


def _build_nfl_pbp_team_features(seasons: Sequence[int]) -> pd.DataFrame:
    """Aggregate NFL play-by-play per (season, week, team) strictly in Polars (zero pyarrow dependency).

    Produces per-game offensive, defensive, red-zone, tempo/script, and special-teams stats
    that are then fed into strictly pre-game `.shift(1)` EWMA calculations.
    """
    try:
        import nflreadpy as nfl
        import polars as pl
    except Exception:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    for s in seasons:
        try:
            pbp = nfl.load_pbp(seasons=[int(s)])
        except Exception:
            continue
        if pbp is None or len(pbp) == 0:
            continue

        needed = [
            "season", "week", "posteam", "defteam", "down", "pass", "rush", "epa",
            "cpoe", "qb_dropback", "success", "yards_gained", "yardline_100",
            "touchdown", "drive", "wp", "qtr", "special_teams_play", "qb_kneel", "qb_spike",
        ]
        avail = [c for c in needed if c in pbp.columns]
        if not {"season", "week", "posteam", "defteam", "epa"}.issubset(avail):
            continue
        sub = pbp.select(avail)

        # Clean scrimmage plays (no kneels, no spikes, non-null EPA)
        scrim = sub.filter(
            ((pl.col("pass").fill_null(0) == 1) | (pl.col("rush").fill_null(0) == 1))
            & (pl.col("qb_kneel").fill_null(0) == 0)
            & (pl.col("qb_spike").fill_null(0) == 0)
            & pl.col("epa").is_not_null()
            & pl.col("posteam").is_not_null()
            & pl.col("defteam").is_not_null()
        ).with_columns(
            (
                ((pl.col("pass").fill_null(0) == 1) & (pl.col("yards_gained").fill_null(0) >= 15))
                | ((pl.col("rush").fill_null(0) == 1) & (pl.col("yards_gained").fill_null(0) >= 10))
            )
            .cast(pl.Float64)
            .alias("_explosive"),
            pl.col("down").fill_null(0).cast(pl.Int32).is_in([1, 2]).alias("_early"),
            (
                pl.col("down").fill_null(0).cast(pl.Int32).is_in([1, 2])
                & pl.col("wp").cast(pl.Float64).is_between(0.20, 0.80)
                & (pl.col("qtr").fill_null(4).cast(pl.Int32) <= 3)
            ).alias("_neutral"),
            (
                (pl.col("qtr").fill_null(4).cast(pl.Int32) <= 3)
                | pl.col("wp").cast(pl.Float64).is_between(0.05, 0.95)
            ).alias("_non_gt"),
        )
        is_dropback = (
            (pl.col("qb_dropback").fill_null(0) == 1)
            if "qb_dropback" in avail
            else (pl.col("pass").fill_null(0) == 1)
        )
        is_clean_pass = pl.col("_non_gt") & is_dropback
        is_clean_rush = pl.col("_non_gt") & (pl.col("rush").fill_null(0) == 1) & (~is_dropback)

        off_aggs: list[Any] = [
            pl.col("epa").filter(pl.col("_early")).mean().alias("early_down_epa"),
            pl.col("success").cast(pl.Float64).mean().alias("pbp_success_rate"),
            pl.col("_explosive").mean().alias("explosive_rate"),
            pl.col("pass").cast(pl.Float64).filter(pl.col("_neutral")).mean().alias("neutral_pass_rate"),
            pl.col("epa").filter(pl.col("_non_gt")).mean().alias("clean_off_epa"),
            pl.col("epa").filter(is_clean_pass).mean().alias("clean_pass_epa"),
            pl.col("epa").filter(is_clean_rush).mean().alias("clean_rush_epa"),
        ]
        def_aggs: list[Any] = [
            pl.col("epa").filter(pl.col("_early")).mean().alias("def_early_down_epa"),
            pl.col("success").cast(pl.Float64).mean().alias("def_pbp_success_rate"),
            pl.col("_explosive").mean().alias("def_explosive_rate"),
            pl.col("epa").filter(pl.col("_non_gt")).mean().alias("def_clean_epa"),
            pl.col("epa").filter(is_clean_pass).mean().alias("def_clean_pass_epa"),
            pl.col("epa").filter(is_clean_rush).mean().alias("def_clean_rush_epa"),
        ]
        if "cpoe" in avail:
            off_aggs.append(pl.col("cpoe").filter(pl.col("_non_gt")).drop_nulls().mean().alias("clean_cpoe"))
            def_aggs.append(pl.col("cpoe").filter(pl.col("_non_gt")).drop_nulls().mean().alias("def_clean_cpoe"))

        off_agg = scrim.group_by(["season", "week", "posteam"]).agg(off_aggs).rename({"posteam": "team"})
        def_agg = scrim.group_by(["season", "week", "defteam"]).agg(def_aggs).rename({"defteam": "team"})

        # Red-zone drive TD conversion rate (drives reaching yardline_100 <= 20)
        rz_drives = (
            scrim.filter(pl.col("drive").is_not_null() & pl.col("yardline_100").is_not_null())
            .group_by(["season", "week", "posteam", "drive"])
            .agg(
                (pl.col("yardline_100").min() <= 20).alias("_in_rz"),
                (pl.col("touchdown").fill_null(0).max() >= 1).cast(pl.Float64).alias("_drive_td"),
            )
            .filter(pl.col("_in_rz"))
            .group_by(["season", "week", "posteam"])
            .agg(pl.col("_drive_td").mean().alias("rz_td_rate"))
            .rename({"posteam": "team"})
        )

        # Special teams EPA per game (clipped to avoid one freak punt-return TD dominating)
        st_agg = (
            sub.filter(
                (pl.col("special_teams_play").fill_null(0) == 1)
                & pl.col("epa").is_not_null()
                & pl.col("posteam").is_not_null()
            )
            .group_by(["season", "week", "posteam"])
            .agg(pl.col("epa").sum().clip(-6.0, 6.0).alias("st_epa_game"))
            .rename({"posteam": "team"})
        )

        joined = (
            off_agg.join(def_agg, on=["season", "week", "team"], how="left")
            .join(rz_drives, on=["season", "week", "team"], how="left")
            .join(st_agg, on=["season", "week", "team"], how="left")
        )
        pdf = pd.DataFrame(joined.to_dict(as_series=False))
        if not pdf.empty:
            pdf["season"] = pdf["season"].astype(int)
            pdf["week"] = pdf["week"].astype(int)
            pdf["team"] = pdf["team"].astype(str)
            frames.append(pdf)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["season", "week", "team"])


def _reweight_obs_by_season(
    hist: Sequence[tuple[int, GameScoreObs]],
    cur_season: int,
    prior_season_weight: float = 0.25,
) -> list[GameScoreObs]:
    """Exponentially discount prior-season observations at season boundaries (zero leakage)."""
    out: list[GameScoreObs] = []
    for s_i, g in hist:
        wt = 1.0 if s_i == cur_season else (prior_season_weight ** max(1, cur_season - s_i))
        out.append(GameScoreObs(g.home_team, g.away_team, g.home_score, g.away_score, g.neutral_site, weight=wt))
    return out


def _damp_blowout_pair_pts(a: float, b: float, cap: float = 20.0, scale: float = 10.0) -> tuple[float, float]:
    """Smooth Huber-like margin damping for opponent-adjusted Ridge inputs while preserving game total."""
    diff = a - b
    if abs(diff) <= cap:
        return a, b
    import math as _m

    damped = _m.copysign(cap + scale * _m.tanh((abs(diff) - cap) / scale), diff)
    mid = 0.5 * (a + b)
    return mid + 0.5 * damped, mid - 0.5 * damped


def _attach_nfl_clean_epa_ridges(df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly pre-game season-decayed clean EPA & Pass EPA Opponent-Adjusted Ridges."""
    work = df.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()
    has_clean = {"raw_clean_epa_home", "raw_clean_epa_away"}.issubset(work.columns)
    has_pass = {"raw_pass_epa_home", "raw_pass_epa_away"}.issubset(work.columns)
    if not (has_clean or has_pass):
        return work

    cepa_hist: list[tuple[int, GameScoreObs]] = []
    pass_hist: list[tuple[int, GameScoreObs]] = []
    cepa_r = None
    pass_r = None
    last_fit = -999
    c_net: list[float] = []
    p_h: list[float] = []
    p_a: list[float] = []
    p_net: list[float] = []

    for _, r in work.iterrows():
        s = int(r["season"])
        ht, at = str(r["home_team"]), str(r["away_team"])
        neu = bool(r.get("neutral_site", 0))
        if len(cepa_hist) >= 24 and (len(cepa_hist) - last_fit >= 10):
            cepa_r = fit_ridge_efficiency(_reweight_obs_by_season(cepa_hist[-360:], s, 0.25), alpha=14.0, decay_half_life=75.0)
            if len(pass_hist) >= 24:
                pass_r = fit_ridge_efficiency(_reweight_obs_by_season(pass_hist[-360:], s, 0.25), alpha=16.0, decay_half_life=75.0)
            last_fit = len(cepa_hist)
        cn = (cepa_r.net_rating(ht) - cepa_r.net_rating(at)) if cepa_r is not None else 0.0
        if pass_r is not None:
            ph = pass_r.league_avg_score + pass_r.offense.get(ht, 0.0) + pass_r.defense.get(at, 0.0)
            pa = pass_r.league_avg_score + pass_r.offense.get(at, 0.0) + pass_r.defense.get(ht, 0.0)
            pn = pass_r.net_rating(ht) - pass_r.net_rating(at)
        else:
            ph, pa, pn = 0.0, 0.0, 0.0
        c_net.append(round(cn, 4))
        p_h.append(round(ph, 4))
        p_a.append(round(pa, 4))
        p_net.append(round(pn, 4))

        if has_clean:
            ch = pd.to_numeric(r.get("raw_clean_epa_home"), errors="coerce")
            ca = pd.to_numeric(r.get("raw_clean_epa_away"), errors="coerce")
            if pd.notna(ch) and pd.notna(ca):
                cepa_hist.append((s, GameScoreObs(ht, at, float(ch), float(ca), neu)))
        if has_pass:
            ph_o = pd.to_numeric(r.get("raw_pass_epa_home"), errors="coerce")
            pa_o = pd.to_numeric(r.get("raw_pass_epa_away"), errors="coerce")
            if pd.notna(ph_o) and pd.notna(pa_o):
                pass_hist.append((s, GameScoreObs(ht, at, float(ph_o), float(pa_o), neu)))

    work["clean_epa_ridge_net_diff"] = c_net
    work["pass_epa_ridge_home"] = p_h
    work["pass_epa_ridge_away"] = p_a
    work["pass_epa_ridge_net_diff"] = p_net
    return work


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

    # Wire real play-by-play features via nflreadpy.load_pbp (Polars-native, zero pyarrow dependency)
    pbp_team_df = _build_nfl_pbp_team_features(season_list)
    clean_epa_map: dict[tuple[int, int, str], tuple[float, float]] = {}
    if not pbp_team_df.empty:
        team_logs = team_logs.merge(pbp_team_df, on=["season", "week", "team"], how="left")
        pbp_cols = [
            "early_down_epa",
            "def_early_down_epa",
            "pbp_success_rate",
            "def_pbp_success_rate",
            "explosive_rate",
            "def_explosive_rate",
            "rz_td_rate",
            "neutral_pass_rate",
            "st_epa_game",
            "clean_off_epa",
            "clean_pass_epa",
            "clean_rush_epa",
            "def_clean_epa",
            "def_clean_pass_epa",
            "def_clean_rush_epa",
            "clean_cpoe",
            "def_clean_cpoe",
        ]
        stat_cols.extend([c for c in pbp_cols if c in team_logs.columns])
        if {"clean_off_epa", "clean_pass_epa"}.issubset(pbp_team_df.columns):
            for r_pb in pbp_team_df.itertuples():
                clean_epa_map[(int(r_pb.season), int(r_pb.week), str(r_pb.team))] = (
                    float(r_pb.clean_off_epa) if pd.notna(r_pb.clean_off_epa) else np.nan,
                    float(r_pb.clean_pass_epa) if pd.notna(r_pb.clean_pass_epa) else np.nan,
                )

    team_feats = _compute_team_ewma_features(team_logs, stat_cols=stat_cols, ewma_span=10, short_span=4)
    feat_names = (
        [f"{c}_ewma" for c in stat_cols]
        + [
            f"{c}_short"
            for c in ("off_epa_play", "pass_epa_play", "def_epa_allowed", "early_down_epa", "pts_diff", "clean_off_epa", "clean_pass_epa", "def_clean_pass_epa")
            if f"{c}_short" in team_feats.columns
        ]
        + [f"{c}_avg" for c in ("pts_for", "pts_against", "pts_diff")]
    )

    # Attach single-game actual EPA columns strictly for historical Opponent-Adjusted EPA Ridge fitting
    sched["_home_game_epa"] = [game_epa_map.get((str(g), str(t)), np.nan) for g, t in zip(sched["game_id"], sched["home_team"])]
    sched["_away_game_epa"] = [game_epa_map.get((str(g), str(t)), np.nan) for g, t in zip(sched["game_id"], sched["away_team"])]
    sched["raw_clean_epa_home"] = [clean_epa_map.get((int(s), int(w), str(t)), (np.nan, np.nan))[0] for s, w, t in zip(sched["season"], sched["week"], sched["home_team"])]
    sched["raw_clean_epa_away"] = [clean_epa_map.get((int(s), int(w), str(t)), (np.nan, np.nan))[0] for s, w, t in zip(sched["season"], sched["week"], sched["away_team"])]
    sched["raw_pass_epa_home"] = [clean_epa_map.get((int(s), int(w), str(t)), (np.nan, np.nan))[1] for s, w, t in zip(sched["season"], sched["week"], sched["home_team"])]
    sched["raw_pass_epa_away"] = [clean_epa_map.get((int(s), int(w), str(t)), (np.nan, np.nan))[1] for s, w, t in zip(sched["season"], sched["week"], sched["away_team"])]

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
        "raw_clean_epa_home",
        "raw_clean_epa_away",
        "raw_pass_epa_home",
        "raw_pass_epa_away",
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
    games = games.rename(columns={"_home_game_epa": "raw_game_epa_home", "_away_game_epa": "raw_game_epa_away"})
    games = _attach_nfl_clean_epa_ridges(games)
    games.to_csv(cache_path, index=False)
    latest_qb_map = {tm: {"qb_value_pre": v} for tm, v in (sched.attrs.get("latest_team_qb_val") or {}).items()}
    post_snaps = _compute_post_final_team_snapshots(
        team_logs, stat_cols=stat_cols, ewma_span=10, short_span=4, extra_per_team=latest_qb_map
    )
    _save_latest_state_json("NFL", cache_dir, games, post_snaps)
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

    # Attach strictly pre-game historical NBA player-rotation & missing-player impact features
    rot_df, latest_rot = _build_nba_rotation_features(seasons)
    if not rot_df.empty:
        rot_cols = ["rot_gmsc_pre", "rot_missed_pts_pre", "rot_continuity_pre", "rot_top2_gmsc_pre"]
        h_rot = rot_df.rename(columns={"team": "home_team", **{c: f"home_{c}" for c in rot_cols}})
        a_rot = rot_df.rename(columns={"team": "away_team", **{c: f"away_{c}" for c in rot_cols}})
        games = games.merge(h_rot[["game_id", "home_team"] + [f"home_{c}" for c in rot_cols]], on=["game_id", "home_team"], how="left")
        games = games.merge(a_rot[["game_id", "away_team"] + [f"away_{c}" for c in rot_cols]], on=["game_id", "away_team"], how="left")

    games = _attach_elo_and_ridge_features(
        games,
        sport="NBA",
        ridge_alpha=18.0,
        ridge_half_life=160.0,
        ridge_refit_step=35,
        ridge_window=650,
        metric_ridge_cols=("_home_game_ortg", "_away_game_ortg", "ortg"),
    )
    games = games.rename(columns={"_home_game_ortg": "raw_game_ortg_home", "_away_game_ortg": "raw_game_ortg_away"})
    games = _attach_nba_travel_and_sd_ridge(games)
    games.to_csv(cache_path, index=False)
    post_snaps = _compute_post_final_team_snapshots(
        team_logs, stat_cols=stat_cols, ewma_span=18, short_span=6, extra_per_team=latest_rot
    )
    _save_latest_state_json("NBA", cache_dir, games, post_snaps)
    return games


NBA_ARENA_GEO: dict[str, tuple[float, float, int, int]] = {
    "ATL": (33.7573, -84.3963, -5, 1050),
    "BOS": (42.3662, -71.0621, -5, 20),
    "BKN": (40.6826, -73.9754, -5, 50),
    "CHA": (35.2251, -80.8392, -5, 750),
    "CHI": (41.8807, -87.6742, -6, 600),
    "CLE": (41.4965, -81.6882, -5, 650),
    "DAL": (32.7905, -96.8103, -6, 430),
    "DEN": (39.7487, -105.0077, -7, 5280),
    "DET": (42.3410, -83.0550, -5, 600),
    "GSW": (37.7680, -122.3877, -8, 15),
    "HOU": (29.7508, -95.3621, -6, 50),
    "IND": (39.7640, -86.1555, -5, 715),
    "LAC": (33.9448, -118.3426, -8, 130),
    "LAL": (34.0430, -118.2673, -8, 285),
    "MEM": (35.1382, -90.0506, -6, 260),
    "MIA": (25.7814, -80.1870, -5, 10),
    "MIL": (43.0451, -87.9172, -6, 610),
    "MIN": (44.9795, -93.2760, -6, 830),
    "NOP": (29.9490, -90.0821, -6, 5),
    "NYK": (40.7505, -73.9934, -5, 35),
    "OKC": (35.4634, -97.5151, -6, 1200),
    "ORL": (28.5392, -81.3839, -5, 100),
    "PHI": (39.9012, -75.1720, -5, 40),
    "PHX": (33.4457, -112.0712, -7, 1085),
    "POR": (45.5316, -122.6668, -8, 50),
    "SAC": (38.5802, -121.4997, -8, 30),
    "SAS": (29.4270, -98.4375, -6, 650),
    "TOR": (43.6435, -79.3791, -5, 250),
    "UTA": (40.7683, -111.9011, -7, 4226),
    "WAS": (38.8981, -77.0209, -5, 30),
}


def _haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    import math as _m

    r = 3958.8
    p1, p2 = _m.radians(lat1), _m.radians(lat2)
    x = _m.sin(_m.radians(lat2 - lat1) / 2.0) ** 2 + _m.cos(p1) * _m.cos(p2) * _m.sin(_m.radians(lon2 - lon1) / 2.0) ** 2
    return 2.0 * r * _m.asin(min(1.0, _m.sqrt(x)))


def _attach_nba_travel_and_sd_ridge(df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly pre-game NBA circadian timezone/road-trip features + season-decayed/current-season ORtg & Pace Ridges."""
    w = df.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()
    last_loc: dict[str, str] = {}
    road_st: dict[str, int] = {}
    home_st: dict[str, int] = {}
    ortg_hist: list[tuple[int, GameScoreObs]] = []
    cur_ortg_hist: list[GameScoreObs] = []
    pace_hist: list[tuple[int, GameScoreObs]] = []
    cur_s: int | None = None
    sd_ortg = None
    cur_ortg = None
    p_ridge = None
    last_fit = -999
    last_cur = -999

    cols: dict[str, list[float]] = {
        k: []
        for k in (
            "travel_diff_home",
            "tz_shift_edge_home",
            "away_road_trip_len",
            "home_homestand_len",
            "away_b2b_travel",
            "sd_ortg_ridge_home",
            "sd_ortg_ridge_away",
            "sd_ortg_ridge_net_diff",
            "cur_ortg_ridge_net_diff",
            "pace_ridge_home",
            "pace_ridge_away",
        )
    }

    for _, r in w.iterrows():
        s = int(r["season"])
        ht, at = str(r["home_team"]), str(r["away_team"])
        if cur_s is not None and s != cur_s:
            cur_ortg_hist = []
            last_cur = -999
            cur_ortg = None
            last_loc.clear()
            road_st.clear()
            home_st.clear()
        cur_s = s

        har = NBA_ARENA_GEO.get(ht, (39.0, -95.0, -6, 500))
        apar = NBA_ARENA_GEO.get(last_loc.get(at, at), NBA_ARENA_GEO.get(at, (39.0, -95.0, -6, 500)))
        hpar = NBA_ARENA_GEO.get(last_loc.get(ht, ht), har)
        am = _haversine_miles(apar[0], apar[1], har[0], har[1]) / 1000.0
        hm = _haversine_miles(hpar[0], hpar[1], har[0], har[1]) / 1000.0
        a_east, h_east = max(0, har[2] - apar[2]), max(0, har[2] - hpar[2])
        a_abs, h_abs = abs(har[2] - apar[2]), abs(har[2] - hpar[2])
        ab2b = float(r.get("away_is_b2b", 0))

        cols["travel_diff_home"].append(round(am - hm, 4))
        cols["tz_shift_edge_home"].append(float(a_east - h_east) + 0.5 * float(a_abs - h_abs))
        cols["away_road_trip_len"].append(float(min(8, road_st.get(at, 0) + 1)))
        cols["home_homestand_len"].append(float(min(8, home_st.get(ht, 0) + 1)))
        cols["away_b2b_travel"].append(round(ab2b * am, 4))

        if len(ortg_hist) >= 40 and (len(ortg_hist) - last_fit >= 35):
            sd_ortg = fit_ridge_efficiency(_reweight_obs_by_season(ortg_hist[-900:], s, 0.25), alpha=18.0, decay_half_life=220.0)
            p_ridge = fit_ridge_efficiency(_reweight_obs_by_season(pace_hist[-900:], s, 0.30), alpha=24.0, decay_half_life=240.0)
            last_fit = len(ortg_hist)
        cstep = 25 if len(cur_ortg_hist) < 250 else 40
        if len(cur_ortg_hist) >= 35 and (len(cur_ortg_hist) - last_cur >= cstep):
            cur_ortg = fit_ridge_efficiency(cur_ortg_hist, alpha=20.0, decay_half_life=300.0)
            last_cur = len(cur_ortg_hist)

        if sd_ortg is not None:
            oh, oa = sd_ortg.project_scores(ht, at, False)
            onet = sd_ortg.net_rating(ht) - sd_ortg.net_rating(at)
        else:
            oh, oa, onet = 113.0, 113.0, 0.0
        conet = (cur_ortg.net_rating(ht) - cur_ortg.net_rating(at)) if cur_ortg is not None else onet
        if p_ridge is not None:
            ph = p_ridge.league_avg_score + p_ridge.offense.get(ht, 0.0)
            pa = p_ridge.league_avg_score + p_ridge.offense.get(at, 0.0)
        else:
            ph, pa = 99.0, 99.0

        cols["sd_ortg_ridge_home"].append(round(oh, 3))
        cols["sd_ortg_ridge_away"].append(round(oa, 3))
        cols["sd_ortg_ridge_net_diff"].append(round(onet, 3))
        cols["cur_ortg_ridge_net_diff"].append(round(conet, 3))
        cols["pace_ridge_home"].append(round(ph, 2))
        cols["pace_ridge_away"].append(round(pa, 2))

        last_loc[ht] = ht
        last_loc[at] = ht
        home_st[ht] = home_st.get(ht, 0) + 1
        road_st[ht] = 0
        road_st[at] = road_st.get(at, 0) + 1
        home_st[at] = 0

        ho = pd.to_numeric(r.get("raw_game_ortg_home"), errors="coerce")
        ao = pd.to_numeric(r.get("raw_game_ortg_away"), errors="coerce")
        pc = pd.to_numeric(r.get("actual_pace"), errors="coerce")
        if pd.notna(ho) and pd.notna(ao):
            ho_d, ao_d = _damp_blowout_pair_pts(float(ho), float(ao), cap=20.0, scale=10.0)
            oo = GameScoreObs(ht, at, ho_d, ao_d, False)
            ortg_hist.append((s, oo))
            cur_ortg_hist.append(oo)
        if pd.notna(pc):
            pace_hist.append((s, GameScoreObs(ht, at, float(pc), float(pc), True)))

    for k, v in cols.items():
        w[k] = v
    return w


def _build_nba_rotation_features(
    seasons: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Build strictly pre-game (zero-leakage) NBA rotation impact & missing-player features.

    For each team game g, uses ONLY boxscores from games strictly < g:
      - rot_gmsc_pre: sum of prior shrunk GmSc of players who played in game g-1
      - rot_missed_pts_pre: shrunk point-spread value of regular rotation players (mpg>=16, gp>=4)
        who missed game g-1 (captures ongoing multi-game injuries faster than 18g EWMA)
      - rot_continuity_pre: share of prior rotation minutes active in game g-1
      - rot_top2_gmsc_pre: shrunk GmSc of top 2 active players from game g-1
    """
    import io
    import polars as pl
    import requests

    frames: list[pd.DataFrame] = []
    for s_str in seasons:
        season_int = int(s_str.split("-")[0])
        sdv_year = season_int + 1
        url = f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_{sdv_year}.parquet"
        try:
            resp = requests.get(url, timeout=25)
            if resp.status_code != 200:
                continue
            pl_df = pl.read_parquet(io.BytesIO(resp.content)).filter(pl.col("season_type") == 2)
            want = [
                c for c in (
                    "game_id", "game_date", "team_abbreviation", "athlete_id", "minutes",
                    "points", "rebounds", "assists", "steals", "blocks", "turnovers",
                    "field_goals_made", "field_goals_attempted",
                )
                if c in pl_df.columns
            ]
            pdf = pd.DataFrame(pl_df.select(want).to_dict(as_series=False))
            if pdf.empty:
                continue
            pdf["season"] = season_int
            frames.append(pdf)
        except Exception:
            continue

    if not frames:
        return pd.DataFrame(), {}

    raw = pd.concat(frames, ignore_index=True)
    raw["team"] = raw["team_abbreviation"].astype(str).str.upper().map(lambda x: _ESPN_NBA_TO_CANON.get(x, x))
    raw = raw[raw["team"].isin(_CANON_NBA_TEAMS)].copy()
    raw["game_id"] = raw["game_id"].astype(str)
    raw["game_date"] = pd.to_datetime(raw["game_date"]).dt.strftime("%Y-%m-%d")
    raw["athlete_id"] = raw["athlete_id"].astype(str)
    for c in ("minutes", "points", "rebounds", "assists", "steals", "blocks", "turnovers", "field_goals_made", "field_goals_attempted"):
        raw[c] = pd.to_numeric(raw.get(c, 0.0), errors="coerce").fillna(0.0)
    raw["gmsc"] = (
        raw["points"]
        + 0.7 * raw["rebounds"]
        + 0.7 * raw["assists"]
        + raw["steals"]
        + 0.7 * raw["blocks"]
        - 0.7 * raw["turnovers"]
        - 0.4 * np.maximum(0.0, raw["field_goals_attempted"] - raw["field_goals_made"])
    )

    # Strictly chronological per-team loop: record features BEFORE updating with game g!
    out_rows: list[dict[str, Any]] = []
    latest_per_team: dict[str, dict[str, float]] = {}

    # Global player career/rolling trackers (decayed per appearance)
    p_gmsc_ema: dict[str, float] = {}
    p_min_ema: dict[str, float] = {}
    p_gp: dict[str, int] = {}
    # Per-team recent roster map: team -> {athlete_id: last_game_idx}
    team_roster_last_seen: dict[str, dict[str, int]] = {}
    team_last_active: dict[str, set[str]] = {}
    team_game_idx: dict[str, int] = {}
    team_cur_season: dict[str, int] = {}

    def _compute_team_rot_snapshot(tm: str) -> dict[str, float]:
        cur_idx = team_game_idx.get(tm, 0)
        last_act = team_last_active.get(tm, set())
        roster = team_roster_last_seen.get(tm, {})
        if cur_idx == 0 or not last_act:
            return {
                "rot_gmsc_pre": 78.0,
                "rot_missed_pts_pre": 0.0,
                "rot_continuity_pre": 0.85,
                "rot_top2_gmsc_pre": 32.0,
            }
        # Shrunk GmSc (prior = 8.0 over 6 games)
        active_vals: list[float] = []
        active_mins = 0.0
        for aid in last_act:
            gp = p_gp.get(aid, 0)
            g_shrunk = (p_gmsc_ema.get(aid, 8.0) * gp + 8.0 * 6.0) / (gp + 6.0)
            active_vals.append(g_shrunk)
            active_mins += p_min_ema.get(aid, 15.0)
        active_vals.sort(reverse=True)
        rot_gmsc = float(sum(active_vals[:9]))
        top2 = float(sum(active_vals[:2])) if len(active_vals) >= 2 else (active_vals[0] if active_vals else 16.0)

        # Missing regular rotation players (played in last 10 team games, NOT in game g-1)
        missed_pts = 0.0
        missed_mins = 0.0
        for aid, last_seen in roster.items():
            gap = cur_idx - last_seen
            if 1 <= gap <= 8 and aid not in last_act:
                gp = p_gp.get(aid, 0)
                mpg = p_min_ema.get(aid, 0.0)
                if gp >= 4 and mpg >= 16.0:
                    g_shrunk = (p_gmsc_ema.get(aid, 8.0) * gp + 8.0 * 6.0) / (gp + 6.0)
                    pts_val = min(4.5, max(0.0, (g_shrunk - 7.5) * 0.21 + max(0.0, mpg - 18.0) * 0.055))
                    # Decay freshness if player has already been out >3 games (team EWMA absorbs it)
                    fresh = 1.0 if gap <= 2 else (0.55 if gap <= 4 else 0.25)
                    missed_pts += pts_val * fresh
                    missed_mins += mpg

        cont = active_mins / max(1.0, active_mins + missed_mins)
        return {
            "rot_gmsc_pre": round(rot_gmsc, 3),
            "rot_missed_pts_pre": round(min(7.5, missed_pts), 3),
            "rot_continuity_pre": round(float(np.clip(cont, 0.3, 1.0)), 4),
            "rot_top2_gmsc_pre": round(top2, 3),
        }

    # Iterate strictly chronologically by (game_date, game_id, team)
    for (g_date, gid, tm, season_i), grp in raw.groupby(["game_date", "game_id", "team", "season"], sort=True):
        tm_s = str(tm)
        s_i = int(season_i)
        if team_cur_season.get(tm_s) is not None and team_cur_season[tm_s] != s_i:
            # Reset team roster tracking at season boundary
            team_roster_last_seen[tm_s] = {}
            team_last_active[tm_s] = set()
            team_game_idx[tm_s] = 0
        team_cur_season[tm_s] = s_i

        # 1. Record strictly PRE-GAME rotation snapshot BEFORE seeing game g's minutes/boxscore!
        snap = _compute_team_rot_snapshot(tm_s)
        out_rows.append({"game_id": str(gid), "team": tm_s, **snap})

        # 2. Update trackers AFTER recording pre-game features
        new_idx = team_game_idx.get(tm_s, 0) + 1
        team_game_idx[tm_s] = new_idx
        played_grp = grp[grp["minutes"] > 0.0]
        act_set: set[str] = set()
        roster = team_roster_last_seen.setdefault(tm_s, {})
        for aid, mn, gs in zip(played_grp["athlete_id"], played_grp["minutes"], played_grp["gmsc"]):
            aid_s = str(aid)
            act_set.add(aid_s)
            roster[aid_s] = new_idx
            prev_gp = p_gp.get(aid_s, 0)
            if prev_gp == 0:
                p_gmsc_ema[aid_s] = float(gs)
                p_min_ema[aid_s] = float(mn)
            else:
                alpha_p = 0.14
                p_gmsc_ema[aid_s] = (1.0 - alpha_p) * p_gmsc_ema[aid_s] + alpha_p * float(gs)
                p_min_ema[aid_s] = (1.0 - alpha_p) * p_min_ema[aid_s] + alpha_p * float(mn)
            p_gp[aid_s] = prev_gp + 1
        team_last_active[tm_s] = act_set

    for tm_s in team_game_idx:
        latest_per_team[tm_s] = _compute_team_rot_snapshot(tm_s)

    return pd.DataFrame(out_rows), latest_per_team


# ---------------------------------------------------------------------------
# NHL Real Historical Dataset Builder (NHL Stats API -> Shots/PDO/Corsi Ridge)
# ---------------------------------------------------------------------------


def _fetch_nhl_api_paginated(
    endpoint: str,
    seasons: Sequence[int],
    page_size: int = 100,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Fetch paginated per-game records from the official NHL Stats REST API.

    Completed past seasons (`season_id < max(seasons)`) are cached locally under
    `<cache_dir>/nhl_seasons/` so daily refreshes only query the active season,
    avoiding NHL Stats API 429 rate limits.
    """
    import requests

    rows: list[dict[str, Any]] = []
    base_url = f"https://api.nhle.com/stats/rest/en/{endpoint}"
    # NHL Stats REST API enforces limit <= 100, seasonId range syntax, and endpoint-whitelisted sort keys.
    eff_limit = max(1, min(int(page_size), 100))
    sort_prop = "playerId" if endpoint.startswith("goalie/") else "teamId"
    sort_json = f'[{{"property":"{sort_prop}","direction":"ASC"}}]'
    max_season = max(int(s) for s in seasons) if seasons else 0
    ep_slug = endpoint.replace("/", "_")
    season_cache_dir = Path(cache_dir) / "nhl_seasons"

    for season_id in seasons:
        s_full = int(season_id)
        s_int = int(str(s_full)[:4])
        is_completed_season = s_full < max_season
        season_cache_path = season_cache_dir / f"{ep_slug}_{s_full}.json"
        if is_completed_season and season_cache_path.exists():
            try:
                cached_rows = json.loads(season_cache_path.read_text(encoding="utf-8"))
                if isinstance(cached_rows, list) and cached_rows:
                    rows.extend(cached_rows)
                    continue
            except Exception:
                pass

        season_rows: list[dict[str, Any]] = []
        start = 0
        while True:
            resp = None
            for attempt in range(6):
                resp = requests.get(
                    base_url,
                    params={
                        "isAggregate": "false",
                        "isGame": "true",
                        "sort": sort_json,
                        "start": start,
                        "limit": eff_limit,
                        "cayenneExp": f"gameTypeId=2 and seasonId<={s_full} and seasonId>={s_full}",
                    },
                    timeout=25,
                )
                if getattr(resp, "status_code", 200) in (429, 500, 502, 503, 504) and attempt < 5:
                    ra = None
                    try:
                        hdr = resp.headers.get("Retry-After") if hasattr(resp, "headers") else None
                        ra = float(hdr) if hdr else None
                    except Exception:
                        ra = None
                    time.sleep(ra if (ra and ra > 0) else min(20.0, 2.0 * (2**attempt)))
                    continue
                break
            assert resp is not None
            resp.raise_for_status()
            payload = resp.json()
            chunk = payload.get("data", [])
            if not chunk:
                break
            for row in chunk:
                row["season"] = s_int
                season_rows.append(row)
            total = int(payload.get("total", len(chunk)))
            start += len(chunk)
            if start >= total:
                break
            time.sleep(0.25)

        if is_completed_season and season_rows:
            try:
                season_cache_dir.mkdir(parents=True, exist_ok=True)
                season_cache_path.write_text(json.dumps(season_rows), encoding="utf-8")
            except Exception:
                pass
        rows.extend(season_rows)
    return rows


def _build_nhl_advanced_and_goalie_features(
    seasons: Sequence[int],
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]]]:
    """Fetch NHL 5v5 Fenwick/Corsi-Close/PDO (`team/percentages`) & strictly pre-game Goalie GSAx (`goalie/summary`).

    Returns:
      - pct_df: columns [game_id, is_home, fenwick_share, corsi_close, pdo_5v5]
      - goalie_df: columns [game_id, home_goalie_gsax_pre, away_goalie_gsax_pre]
      - latest_goalie_by_team: {team_abbr: {"goalie_gsax_pre": float}} for live serving parity
    """
    pct_df = pd.DataFrame()
    try:
        pct_rows = _fetch_nhl_api_paginated("team/percentages", seasons, cache_dir=cache_dir)
        if pct_rows:
            p = pd.DataFrame(pct_rows)
            p["game_id"] = p["gameId"].astype(str)
            p["is_home"] = p["homeRoad"].astype(str).str.upper() == "H"
            p["fenwick_share"] = pd.to_numeric(p.get("usatPct"), errors="coerce") * 100.0
            p["corsi_close"] = pd.to_numeric(p.get("satPctClose"), errors="coerce") * 100.0
            p["pdo_5v5"] = pd.to_numeric(p.get("shootingPlusSavePct5v5"), errors="coerce") * 100.0
            pct_df = p[["game_id", "is_home", "fenwick_share", "corsi_close", "pdo_5v5"]].drop_duplicates(
                subset=["game_id", "is_home"]
            )
    except Exception:
        pct_df = pd.DataFrame()

    goalie_df = pd.DataFrame()
    latest_goalie: dict[str, dict[str, float]] = {}
    try:
        g_rows = _fetch_nhl_api_paginated("goalie/summary", seasons, cache_dir=cache_dir)
        if g_rows:
            g = pd.DataFrame(g_rows)
            g["game_id"] = g["gameId"].astype(str)
            g["game_date"] = pd.to_datetime(g["gameDate"]).dt.strftime("%Y-%m-%d")
            g["is_home"] = g["homeRoad"].astype(str).str.upper() == "H"
            g["started"] = (pd.to_numeric(g.get("gamesStarted", 0), errors="coerce").fillna(0) >= 1)
            g["pid"] = g["playerId"].astype(str)
            g["team"] = g["teamAbbrev"].astype(str).str.upper()
            g["saves"] = pd.to_numeric(g.get("saves", 0.0), errors="coerce").fillna(0.0)
            g["sa"] = pd.to_numeric(g.get("shotsAgainst", 0.0), errors="coerce").fillna(0.0)
            g["season"] = g["season"].astype(int)

            # Strictly chronological loop: record starter's prior GSAx BEFORE updating with game g!
            g_cum_sv: dict[str, float] = {}
            g_cum_sa: dict[str, float] = {}
            lg_cum_sv = 0.0
            lg_cum_sa = 0.0
            team_season_starts: dict[tuple[int, str], dict[str, int]] = {}
            max_season = int(g["season"].max())

            def _goalie_gsax(pid_s: str, lg_sv: float) -> float:
                sa_v = g_cum_sa.get(pid_s, 0.0)
                if sa_v <= 0.0:
                    return 0.0
                sv_v = g_cum_sv.get(pid_s, 0.0)
                raw_gsax = ((sv_v / sa_v) - lg_sv) * 30.0 * (sa_v / (sa_v + 600.0))
                return round(float(np.clip(raw_gsax, -0.60, 0.60)), 4)

            game_out: list[dict[str, Any]] = []
            for (_gdate, gid), grp in g.groupby(["game_date", "game_id"], sort=True):
                lg_sv = (lg_cum_sv / lg_cum_sa) if lg_cum_sa > 1000.0 else 0.905
                h_gsax = 0.0
                a_gsax = 0.0
                starters = grp[grp["started"]]
                for _, sr in starters.iterrows():
                    val = _goalie_gsax(str(sr["pid"]), lg_sv)
                    if bool(sr["is_home"]):
                        h_gsax = val
                    else:
                        a_gsax = val
                game_out.append(
                    {
                        "game_id": str(gid),
                        "home_goalie_gsax_pre": h_gsax,
                        "away_goalie_gsax_pre": a_gsax,
                    }
                )
                # Update goalie & league trackers AFTER recording pre-game starter ratings
                for _, r in grp.iterrows():
                    pid_s = str(r["pid"])
                    sv_i = float(r["saves"])
                    sa_i = float(r["sa"])
                    if sa_i > 0.0:
                        g_cum_sv[pid_s] = g_cum_sv.get(pid_s, 0.0) * 0.992 + sv_i
                        g_cum_sa[pid_s] = g_cum_sa.get(pid_s, 0.0) * 0.992 + sa_i
                        lg_cum_sv += sv_i
                        lg_cum_sa += sa_i
                    if bool(r["started"]):
                        key = (int(r["season"]), str(r["team"]))
                        d_tm = team_season_starts.setdefault(key, {})
                        d_tm[pid_s] = d_tm.get(pid_s, 0) + 1

            goalie_df = pd.DataFrame(game_out).drop_duplicates(subset=["game_id"])
            lg_sv_final = (lg_cum_sv / lg_cum_sa) if lg_cum_sa > 1000.0 else 0.905
            for (s_i, tm_s), counts in team_season_starts.items():
                if s_i == max_season and counts:
                    top_pid = max(counts.items(), key=lambda kv: kv[1])[0]
                    latest_goalie[tm_s] = {"goalie_gsax_pre": _goalie_gsax(top_pid, lg_sv_final)}
    except Exception:
        goalie_df = pd.DataFrame()
        latest_goalie = {}

    return pct_df, goalie_df, latest_goalie


def _fetch_moneypuck_nhl_xg(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
    min_season: int = 2022,
    ttl_seconds: int = 43_200,
) -> pd.DataFrame:
    """Fetch & cache MoneyPuck NHL game-by-game flurry/score/venue-adjusted Expected Goals (xG) & HDxG."""
    import io
    import polars as pl
    import requests

    pq_path = Path(cache_dir) / "moneypuck_nhl_xg.parquet"
    pq_path.parent.mkdir(parents=True, exist_ok=True)
    if pq_path.exists() and not force_refresh:
        age = time.time() - pq_path.stat().st_mtime
        if age <= ttl_seconds:
            try:
                return pd.DataFrame(pl.read_parquet(pq_path).to_dict(as_series=False))
            except Exception:
                pass

    url = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"
    try:
        resp = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        df_pl = pl.read_csv(io.BytesIO(resp.content), ignore_errors=True)
        keep_cols = [
            c
            for c in (
                "team",
                "season",
                "gameId",
                "gameDate",
                "home_or_away",
                "situation",
                "playoffGame",
                "flurryScoreVenueAdjustedxGoalsFor",
                "flurryScoreVenueAdjustedxGoalsAgainst",
                "highDangerxGoalsFor",
                "highDangerxGoalsAgainst",
            )
            if c in df_pl.columns
        ]
        sub = df_pl.filter(pl.col("season") >= int(min_season)).select(keep_cols)
        if "playoffGame" in sub.columns:
            sub = sub.filter(pl.col("playoffGame") == 0)
        sub.write_parquet(pq_path)
        return pd.DataFrame(sub.to_dict(as_series=False))
    except Exception:
        if pq_path.exists():
            try:
                return pd.DataFrame(pl.read_parquet(pq_path).to_dict(as_series=False))
            except Exception:
                pass
        return pd.DataFrame()


def _attach_nhl_xg_ridges(df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly pre-game season-decayed Opponent-Adjusted xG & 5v5 xG Ridges."""
    work = df.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()
    has_xg = {"raw_game_xg_home", "raw_game_xg_away"}.issubset(work.columns)
    has_xg5 = {"raw_game_xg5_home", "raw_game_xg5_away"}.issubset(work.columns)
    if not has_xg:
        return work

    xg_hist: list[tuple[int, GameScoreObs]] = []
    xg5_hist: list[tuple[int, GameScoreObs]] = []
    xg_r = None
    xg5_r = None
    last_fit = -999
    xg_rh: list[float] = []
    xg_ra: list[float] = []
    xg_rnet: list[float] = []
    xg5_rnet: list[float] = []

    for _, r in work.iterrows():
        s = int(r["season"])
        ht, at = str(r["home_team"]), str(r["away_team"])
        if len(xg_hist) >= 40 and (len(xg_hist) - last_fit >= 40):
            xg_r = fit_ridge_efficiency(_reweight_obs_by_season(xg_hist[-1000:], s, 0.25), alpha=26.0, decay_half_life=240.0)
            if has_xg5 and len(xg5_hist) >= 40:
                xg5_r = fit_ridge_efficiency(_reweight_obs_by_season(xg5_hist[-1000:], s, 0.25), alpha=26.0, decay_half_life=240.0)
            last_fit = len(xg_hist)
        if xg_r is not None:
            xh, xa = xg_r.project_scores(ht, at, False)
            xnet = xg_r.net_rating(ht) - xg_r.net_rating(at)
        else:
            xh, xa, xnet = 3.0, 3.0, 0.0
        x5net = (xg5_r.net_rating(ht) - xg5_r.net_rating(at)) if xg5_r is not None else xnet
        xg_rh.append(round(xh, 4))
        xg_ra.append(round(xa, 4))
        xg_rnet.append(round(xnet, 4))
        xg5_rnet.append(round(x5net, 4))

        xh_o = pd.to_numeric(r.get("raw_game_xg_home"), errors="coerce")
        xa_o = pd.to_numeric(r.get("raw_game_xg_away"), errors="coerce")
        if pd.notna(xh_o) and pd.notna(xa_o):
            xg_hist.append((s, GameScoreObs(ht, at, float(xh_o), float(xa_o), False)))
        if has_xg5:
            x5h = pd.to_numeric(r.get("raw_game_xg5_home"), errors="coerce")
            x5a = pd.to_numeric(r.get("raw_game_xg5_away"), errors="coerce")
            if pd.notna(x5h) and pd.notna(x5a):
                xg5_hist.append((s, GameScoreObs(ht, at, float(x5h), float(x5a), False)))

    work["xg_ridge_home"] = xg_rh
    work["xg_ridge_away"] = xg_ra
    work["xg_ridge_net_diff"] = xg_rnet
    work["xg5_ridge_net_diff"] = xg5_rnet
    return work


def fetch_and_cache_nhl(
    seasons: Sequence[int] = (20222023, 20232024, 20242025, 20252026, 20262027),
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download/cache multi-season NHL game stats + 5v5 Fenwick/Corsi-Close/PDO + Goalie GSAx + MoneyPuck xG + Shot/xG Ridges."""
    cache_path = Path(cache_dir) / "nhl_games.csv"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not force_refresh:
        return pd.read_csv(cache_path)

    all_rows = _fetch_nhl_api_paginated("team/summary", seasons, cache_dir=cache_dir)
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

    pct_df, goalie_df, latest_goalie = _build_nhl_advanced_and_goalie_features(seasons, cache_dir=cache_dir)
    has_pct = not pct_df.empty
    if has_pct:
        raw = raw.merge(pct_df, on=["game_id", "is_home"], how="left")

    home_raw = raw[raw["is_home"]].drop_duplicates(subset=["game_id"]).copy()
    away_raw = raw[~raw["is_home"]].drop_duplicates(subset=["game_id"]).copy()
    paired = home_raw.merge(away_raw, on=["game_id", "season"], suffixes=("_h", "_a"))
    paired["home_abbr"] = paired["opponentTeamAbbrev_a"].astype(str)
    paired["away_abbr"] = paired["opponentTeamAbbrev_h"].astype(str)

    # Merge free MoneyPuck per-game flurry/score/venue-adjusted Expected Goals (xG) & HDxG
    mp_df = _fetch_moneypuck_nhl_xg(cache_dir=cache_dir, force_refresh=force_refresh)
    has_xg = False
    if not mp_df.empty and {"gameId", "home_or_away", "situation", "flurryScoreVenueAdjustedxGoalsFor", "highDangerxGoalsFor"}.issubset(mp_df.columns):
        mp_df["game_id"] = mp_df["gameId"].astype(str)
        mp_df["is_home"] = mp_df["home_or_away"].astype(str).str.upper() == "HOME"

        def _pair_mp_sit(df_sit: pd.DataFrame) -> pd.DataFrame:
            h_m = df_sit[df_sit["is_home"]].drop_duplicates(subset=["game_id"])
            a_m = df_sit[~df_sit["is_home"]].drop_duplicates(subset=["game_id"])
            return h_m[["game_id", "flurryScoreVenueAdjustedxGoalsFor", "highDangerxGoalsFor"]].merge(
                a_m[["game_id", "flurryScoreVenueAdjustedxGoalsFor", "highDangerxGoalsFor"]],
                on="game_id",
                suffixes=("_h", "_a"),
                how="inner",
            )

        m_all = _pair_mp_sit(mp_df[mp_df["situation"] == "all"])
        m_5v5 = _pair_mp_sit(mp_df[mp_df["situation"] == "5on5"])
        if not m_all.empty and not m_5v5.empty:
            paired = paired.merge(
                m_all.rename(
                    columns={
                        "flurryScoreVenueAdjustedxGoalsFor_h": "xg_for_h",
                        "flurryScoreVenueAdjustedxGoalsFor_a": "xg_for_a",
                        "highDangerxGoalsFor_h": "hdxg_for_h",
                        "highDangerxGoalsFor_a": "hdxg_for_a",
                    }
                ),
                on="game_id",
                how="left",
            ).merge(
                m_5v5.rename(
                    columns={
                        "flurryScoreVenueAdjustedxGoalsFor_h": "xg5_for_h",
                        "flurryScoreVenueAdjustedxGoalsFor_a": "xg5_for_a",
                        "highDangerxGoalsFor_h": "hdxg5_for_h",
                        "highDangerxGoalsFor_a": "hdxg5_for_a",
                    }
                ),
                on="game_id",
                how="left",
            )
            has_xg = paired["xg_for_h"].notna().sum() >= 100

    t_rows: list[pd.DataFrame] = []
    for side, opp, abbr_col in (("h", "a", "home_abbr"), ("a", "h", "away_abbr")):
        rec: dict[str, Any] = {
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
        if has_pct:
            rec["fenwick_share"] = paired[f"fenwick_share_{side}"]
            rec["corsi_close"] = paired[f"corsi_close_{side}"]
            rec["pdo_5v5"] = paired[f"pdo_5v5_{side}"]
        if has_xg:
            xgf = pd.to_numeric(paired[f"xg_for_{side}"], errors="coerce")
            xga = pd.to_numeric(paired[f"xg_for_{opp}"], errors="coerce")
            xg5f = pd.to_numeric(paired[f"xg5_for_{side}"], errors="coerce")
            xg5a = pd.to_numeric(paired[f"xg5_for_{opp}"], errors="coerce")
            hd5f = pd.to_numeric(paired[f"hdxg5_for_{side}"], errors="coerce")
            hd5a = pd.to_numeric(paired[f"hdxg5_for_{opp}"], errors="coerce")
            hdf = pd.to_numeric(paired[f"hdxg_for_{side}"], errors="coerce")
            hda = pd.to_numeric(paired[f"hdxg_for_{opp}"], errors="coerce")
            rec["xg_for"] = xgf
            rec["xg_against"] = xga
            rec["xg_diff"] = xgf - xga
            rec["xg_share_5v5"] = 100.0 * xg5f / np.maximum(0.05, xg5f + xg5a)
            rec["hdxg_share_5v5"] = 100.0 * hd5f / np.maximum(0.05, hd5f + hd5a)
            rec["hdxg_diff"] = hdf - hda
            rec["goals_above_xg"] = paired[f"goals_for_{side}"] - xgf
            rec["gsax_team_xg"] = xga - paired[f"goals_against_{side}"]
        t_rows.append(pd.DataFrame(rec))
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
    if has_pct:
        stat_cols.extend(["fenwick_share", "corsi_close", "pdo_5v5"])
    if has_xg:
        stat_cols.extend(
            ["xg_for", "xg_against", "xg_diff", "xg_share_5v5", "hdxg_share_5v5", "hdxg_diff", "goals_above_xg", "gsax_team_xg"]
        )

    team_feats = _compute_team_ewma_features(team_logs, stat_cols=stat_cols, ewma_span=22, short_span=7)
    feat_names = (
        [f"{c}_ewma" for c in stat_cols]
        + [
            f"{c}_short"
            for c in ("shot_share", "fenwick_share", "goal_diff", "sv_pct", "pdo", "xg_diff", "xg_share_5v5", "hdxg_share_5v5")
            if f"{c}_short" in team_feats.columns
        ]
        + [f"{c}_avg" for c in ("goals_for", "goals_against", "goal_diff")]
    )

    games_base_dict: dict[str, Any] = {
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
    if has_xg:
        games_base_dict["raw_game_xg_home"] = pd.to_numeric(paired["xg_for_h"], errors="coerce")
        games_base_dict["raw_game_xg_away"] = pd.to_numeric(paired["xg_for_a"], errors="coerce")
        games_base_dict["raw_game_xg5_home"] = pd.to_numeric(paired["xg5_for_h"], errors="coerce")
        games_base_dict["raw_game_xg5_away"] = pd.to_numeric(paired["xg5_for_a"], errors="coerce")
    games_base = pd.DataFrame(games_base_dict)

    games = _merge_home_away_features(games_base, team_feats, feat_names)
    if not goalie_df.empty:
        games = games.merge(goalie_df, on="game_id", how="left")
        games["home_goalie_gsax_pre"] = games["home_goalie_gsax_pre"].fillna(0.0)
        games["away_goalie_gsax_pre"] = games["away_goalie_gsax_pre"].fillna(0.0)
    games = _attach_elo_and_ridge_features(
        games,
        sport="NHL",
        ridge_alpha=26.0,
        ridge_half_life=200.0,
        ridge_refit_step=40,
        ridge_window=700,
        metric_ridge_cols=("_home_game_shots", "_away_game_shots", "shots"),
    )
    games = games.rename(columns={"_home_game_shots": "raw_game_shots_home", "_away_game_shots": "raw_game_shots_away"})
    if has_xg:
        games = _attach_nhl_xg_ridges(games)
    games.to_csv(cache_path, index=False)
    post_snaps = _compute_post_final_team_snapshots(
        team_logs, stat_cols=stat_cols, ewma_span=22, short_span=7, extra_per_team=latest_goalie
    )
    _save_latest_state_json("NHL", cache_dir, games, post_snaps)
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
