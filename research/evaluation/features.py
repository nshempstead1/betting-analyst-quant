"""Phase 5 — Strictly Point-in-Time Feature Generation & Simple Elo Benchmark.

Every feature computed for game `g` at decision cutoff `decision_cutoff_ts` ONLY reads
rows whose `available_at_ts <= decision_cutoff_ts`. Future games, future ratings,
post-game boxscore starters, and closing lines after the cutoff are strictly excluded.

Verified via future-row perturbation tests: modifying or appending any game after
`decision_cutoff_ts` produces bit-for-bit identical features for all games <= cutoff.
"""

from __future__ import annotations

import math
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from research.shared.db import ResearchDatabase
from research.shared.schema import ensure_utc


def build_point_in_time_game_features(
    db: ResearchDatabase,
    sport: str,
    *,
    horizon_hours: float = 6.0,
    elo_k: float = 22.0,
    elo_hca: float = 68.0,
    elo_season_regress: float = 0.25,
    ewma_alpha: float = 0.18,
    max_games: int | None = None,
) -> pd.DataFrame:
    """Build strictly chronological point-in-time game features & Simple Elo benchmark from DuckDB.

    For each game `g` with `event_ts`:
      - `decision_cutoff_ts = event_ts - timedelta(hours=horizon_hours)`
      - Only historical `team_statistics` with `available_at_ts <= decision_cutoff_ts`
        have been incorporated into team Elo, EWMA ORtg/DRtg/Four Factors, and rest days.
      - Point-in-time `team_ratings` (if present in lake) are joined strictly via
        latest `available_at_ts <= decision_cutoff_ts`.
    """
    sp = sport.upper()
    games = db.query_df(
        """
        SELECT
            g.game_id, g.sport, g.season, g.game_date, g.event_ts,
            g.home_team_id, g.away_team_id, g.home_team_name, g.away_team_name,
            g.home_conference, g.away_conference, g.is_conference_game, g.neutral_site,
            r.home_score, r.away_score, r.margin_home, r.total_points, r.home_win,
            r.settlement_status, r.is_final, r.available_at_ts AS result_available_at_ts
        FROM games g
        LEFT JOIN official_results r ON g.game_id = r.game_id
        WHERE g.sport = ?
        ORDER BY g.event_ts ASC, g.game_id ASC
        """,
        [sp],
    )
    if games.empty:
        return pd.DataFrame()
    if max_games is not None and max_games > 0:
        games = games.tail(max_games).reset_index(drop=True)

    # Load team_statistics once (ordered by available_at_ts) and apply strictly in chronological queue!
    stats = db.query_df(
        """
        SELECT
            game_id, team_id, is_home, points_for, points_against,
            possessions, off_rating, def_rating, efg_pct, tov_pct, orb_pct, ftr,
            available_at_ts
        FROM team_statistics
        WHERE sport = ?
        ORDER BY available_at_ts ASC, game_id ASC
        """,
        [sp],
    )
    stats_records = stats.to_dict(orient="records") if not stats.empty else []
    n_stats = len(stats_records)
    s_ptr = 0

    # Optional point-in-time external ratings (e.g. KenPom archive / BartTorvik Time Machine)
    ratings = db.query_df(
        """
        SELECT team_id, rating_system, adj_em, adj_oe, adj_de, adj_tempo, available_at_ts
        FROM team_ratings
        WHERE sport = ?
        ORDER BY available_at_ts ASC
        """,
        [sp],
    )
    rating_records = ratings.to_dict(orient="records") if not ratings.empty else []
    n_ratings = len(rating_records)
    r_ptr = 0

    # Causal state trackers updated ONLY when record.available_at_ts <= decision_cutoff_ts
    elo: dict[str, float] = {}
    last_season_seen: dict[str, int] = {}
    team_ortg: dict[str, float] = {}
    team_drtg: dict[str, float] = {}
    team_pace: dict[str, float] = {}
    team_efg: dict[str, float] = {}
    team_tov: dict[str, float] = {}
    team_games: dict[str, int] = {}
    team_last_ts: dict[str, pd.Timestamp] = {}
    latest_ext_rating: dict[str, dict[str, float]] = {}

    # Track paired game scores from team_statistics to update Elo strictly after result is available
    pending_elo_game: dict[str, dict[str, Any]] = {}
    elo_updated_games: set[str] = set()
    game_meta_map = {
        str(r["game_id"]): (int(r["season"]), bool(r["neutral_site"]))
        for r in games[["game_id", "season", "neutral_site"]].to_dict(orient="records")
    }

    default_ortg = 105.0 if sp in {"NCAAB", "NBA"} else (21.5 if sp == "NFL" else 3.0)
    default_pace = 68.5 if sp == "NCAAB" else (99.0 if sp == "NBA" else 65.0)

    def _get_elo(tid: str, season: int) -> float:
        cur = elo.get(tid, 1500.0)
        prev_s = last_season_seen.get(tid)
        if prev_s is not None and season > prev_s:
            cur = 1500.0 + (1.0 - elo_season_regress) * (cur - 1500.0)
            elo[tid] = cur
            last_season_seen[tid] = season
        elif prev_s is None:
            last_season_seen[tid] = season
        return cur

    def _advance_state_to(cutoff_ts: pd.Timestamp) -> pd.Timestamp:
        nonlocal s_ptr, r_ptr
        max_avail = cutoff_ts - timedelta(days=365)

        while r_ptr < n_ratings:
            rr = rating_records[r_ptr]
            rav = pd.Timestamp(rr["available_at_ts"]).tz_convert("UTC")
            if rav > cutoff_ts:
                break
            tid = str(rr["team_id"])
            latest_ext_rating[tid] = {
                "adj_em": float(rr["adj_em"]) if pd.notna(rr["adj_em"]) else np.nan,
                "adj_oe": float(rr["adj_oe"]) if pd.notna(rr["adj_oe"]) else np.nan,
                "adj_de": float(rr["adj_de"]) if pd.notna(rr["adj_de"]) else np.nan,
                "adj_tempo": float(rr["adj_tempo"]) if pd.notna(rr["adj_tempo"]) else np.nan,
            }
            if rav > max_avail:
                max_avail = rav
            r_ptr += 1

        while s_ptr < n_stats:
            sr = stats_records[s_ptr]
            sav = pd.Timestamp(sr["available_at_ts"]).tz_convert("UTC")
            if sav > cutoff_ts:
                break
            gid = str(sr["game_id"])
            tid = str(sr["team_id"])
            pf = sr.get("points_for")
            pa = sr.get("points_against")
            ortg = sr.get("off_rating")
            drtg = sr.get("def_rating")
            poss = sr.get("possessions")
            efg = sr.get("efg_pct")
            tov = sr.get("tov_pct")

            if pd.notna(ortg):
                team_ortg[tid] = (1.0 - ewma_alpha) * team_ortg.get(tid, float(ortg)) + ewma_alpha * float(ortg)
            elif pd.notna(pf):
                team_ortg[tid] = (1.0 - ewma_alpha) * team_ortg.get(tid, float(pf)) + ewma_alpha * float(pf)
            if pd.notna(drtg):
                team_drtg[tid] = (1.0 - ewma_alpha) * team_drtg.get(tid, float(drtg)) + ewma_alpha * float(drtg)
            elif pd.notna(pa):
                team_drtg[tid] = (1.0 - ewma_alpha) * team_drtg.get(tid, float(pa)) + ewma_alpha * float(pa)
            if pd.notna(poss):
                team_pace[tid] = (1.0 - ewma_alpha) * team_pace.get(tid, float(poss)) + ewma_alpha * float(poss)
            if pd.notna(efg):
                team_efg[tid] = (1.0 - ewma_alpha) * team_efg.get(tid, float(efg)) + ewma_alpha * float(efg)
            if pd.notna(tov):
                team_tov[tid] = (1.0 - ewma_alpha) * team_tov.get(tid, float(tov)) + ewma_alpha * float(tov)

            team_games[tid] = team_games.get(tid, 0) + 1
            team_last_ts[tid] = sav

            # Accumulate both sides of completed game for Elo update strictly once available_at_ts <= cutoff
            if gid not in elo_updated_games and pd.notna(pf) and pd.notna(pa):
                slot = pending_elo_game.setdefault(gid, {})
                if bool(sr["is_home"]):
                    slot["home_id"] = tid
                    slot["home_score"] = float(pf)
                    slot["away_score"] = float(pa)
                else:
                    slot["away_id"] = tid
                if "home_id" in slot and "away_id" in slot:
                    seas, neut = game_meta_map.get(gid, (2026, False))
                    he = _get_elo(slot["home_id"], seas)
                    ae = _get_elo(slot["away_id"], seas)
                    hca_eff = 0.0 if neut else elo_hca
                    exp_h = 1.0 / (1.0 + 10.0 ** (-((he + hca_eff - ae) / 400.0)))
                    margin = slot["home_score"] - slot["away_score"]
                    actual_h = 1.0 if margin > 0 else (0.0 if margin < 0 else 0.5)
                    mov_mult = math.log(abs(margin) + 1.0) * (2.2 / ((abs(he - ae) * 0.001) + 2.2))
                    delta = elo_k * max(0.5, mov_mult) * (actual_h - exp_h)
                    elo[slot["home_id"]] = he + delta
                    elo[slot["away_id"]] = ae - delta
                    elo_updated_games.add(gid)
                    pending_elo_game.pop(gid, None)

            if sav > max_avail:
                max_avail = sav
            s_ptr += 1

        return min(max_avail, cutoff_ts)

    out_rows: list[dict[str, Any]] = []
    for g in games.to_dict(orient="records"):
        ev_ts = pd.Timestamp(g["event_ts"]).tz_convert("UTC")
        cutoff_ts = ev_ts - timedelta(hours=float(horizon_hours))
        feat_avail_ts = _advance_state_to(cutoff_ts)

        hid = str(g["home_team_id"])
        aid = str(g["away_team_id"])
        seas = int(g["season"])
        neut = bool(g["neutral_site"])

        he = _get_elo(hid, seas)
        ae = _get_elo(aid, seas)
        hca_eff = 0.0 if neut else elo_hca
        elo_diff = (he + hca_eff) - ae
        elo_prob = 1.0 / (1.0 + 10.0 ** (-(elo_diff / 400.0)))
        elo_margin = elo_diff / 26.0

        h_o = team_ortg.get(hid, default_ortg)
        a_o = team_ortg.get(aid, default_ortg)
        h_d = team_drtg.get(hid, default_ortg)
        a_d = team_drtg.get(aid, default_ortg)
        h_p = team_pace.get(hid, default_pace)
        a_p = team_pace.get(aid, default_pace)
        exp_pace = 0.5 * (h_p + a_p)
        net_diff = (h_o - h_d) - (a_o - a_d)
        if sp in {"NCAAB", "NBA"}:
            exp_h = ((h_o + a_d) * 0.5) * (exp_pace / 100.0) + (0.0 if neut else 1.75)
            exp_a = ((a_o + h_d) * 0.5) * (exp_pace / 100.0) - (0.0 if neut else 1.75)
        else:
            exp_h = 0.5 * (h_o + a_d) + (0.0 if neut else 0.75)
            exp_a = 0.5 * (a_o + h_d) - (0.0 if neut else 0.75)

        h_rest = (cutoff_ts - team_last_ts[hid]).total_seconds() / 86400.0 if hid in team_last_ts else 7.0
        a_rest = (cutoff_ts - team_last_ts[aid]).total_seconds() / 86400.0 if aid in team_last_ts else 7.0

        h_ext = latest_ext_rating.get(hid, {})
        a_ext = latest_ext_rating.get(aid, {})
        ext_em_diff = (
            float(h_ext["adj_em"] - a_ext["adj_em"])
            if (pd.notna(h_ext.get("adj_em")) and pd.notna(a_ext.get("adj_em")))
            else np.nan
        )

        out_rows.append(
            {
                "game_id": g["game_id"],
                "sport": sp,
                "season": seas,
                "game_date": g["game_date"],
                "event_ts": ev_ts,
                "decision_cutoff_ts": cutoff_ts,
                "features_available_at_ts": feat_avail_ts,
                "home_team_id": hid,
                "away_team_id": aid,
                "home_team_name": g["home_team_name"],
                "away_team_name": g["away_team_name"],
                "neutral_site": neut,
                "is_conference_game": g["is_conference_game"],
                "actual_margin_home": g["margin_home"],
                "actual_total_points": g["total_points"],
                "outcome_home_win": g["home_win"],
                "is_final": bool(g["is_final"]) if pd.notna(g["is_final"]) else False,
                # Strictly causal features
                "elo_home_pre": round(he, 2),
                "elo_away_pre": round(ae, 2),
                "elo_diff_home": round(elo_diff, 2),
                "simple_elo_prob_home": round(float(elo_prob), 6),
                "simple_elo_margin_home": round(float(elo_margin), 3),
                "home_ortg_ewma": round(h_o, 3),
                "away_ortg_ewma": round(a_o, 3),
                "home_drtg_ewma": round(h_d, 3),
                "away_drtg_ewma": round(a_d, 3),
                "net_rtg_diff_home": round(net_diff, 3),
                "exp_pace": round(exp_pace, 2),
                "exp_total_ewma": round(exp_h + exp_a, 2),
                "exp_margin_ewma": round(exp_h - exp_a, 2),
                "home_efg_ewma": round(team_efg.get(hid, 0.50), 4),
                "away_efg_ewma": round(team_efg.get(aid, 0.50), 4),
                "efg_diff_home": round(team_efg.get(hid, 0.50) - team_efg.get(aid, 0.50), 4),
                "tov_diff_home": round(team_tov.get(aid, 17.0) - team_tov.get(hid, 17.0), 4),
                "rest_diff_home": round(min(14.0, h_rest) - min(14.0, a_rest), 2),
                "home_games_played": team_games.get(hid, 0),
                "away_games_played": team_games.get(aid, 0),
                "ext_adj_em_diff_home": round(ext_em_diff, 3) if pd.notna(ext_em_diff) else np.nan,
            }
        )

    return pd.DataFrame(out_rows)
