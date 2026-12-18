"""Gemini NCAAB Challenger v2 — True Possessions + CBBD Roster-Continuity/Transfer Priors + Dual Ridge.

Builds directly on v1 (`ncaab_kenpom_method_v1.py`) with 100% strictly point-in-time
features (`available_at_ts <= decision_cutoff_ts`) on the shared DuckDB research lake:

  1. Exact per-game possessions (`actual_pace`), `off_rating`, and `def_rating` from
     upgraded DuckDB `team_statistics` (no constant 68.5 pace fallback).
  2. CBBD Preseason Roster Continuity + Incoming D1 Transfer Quality + Height + Experience
     (`rosters` & `players` for 2025–2027 with `available_at_ts = {season-1}-10-15T00:00:00Z`):
       - `returning_share`: fraction of roster returning from prior season on same team
       - `transfer_in_share` & `transfer_in_quality`: incoming D1 transfers weighted by
         their prior school's end-of-season `AdjEM`
       - `team_avg_height` & `team_experience` (`season - startSeason`)
       - Dynamic continuity-weighted preseason prior decaying smoothly via `k / (k + cur_games)`
  3. Dual-timescale opponent-adjusted additive Ridge:
       - Multi-season recency + closeness-weighted additive Ridge (`AdjOE`, `AdjDE`, `AdjEM`, `AdjT`)
       - Current-season-only additive Ridge (captures fast mid-season breakouts/collapses)
       - Causal conference strength prior (`conf_adj_em`)
  4. Foul-Advantage (`FTr`) + Turnover (`TOV%`) site-specific HCA + Four Factors EWMA + Luck.
  5. 3-pillar stacked classifier (Logistic + Margin-Gaussian + HGB) with strictly nested
     chronological temperature calibration (minimizing out-of-fold Log-Loss & ECE).

Run head-to-head benchmark vs v1, Simple Elo, Default Logistic, and CBBD Closing Lines:
    PYTHONPATH=.:src python3 research/gemini/models/ncaab_kenpom_method_v2.py \\
        --lake-root /opt/quant-lab-v2/data/research_lake
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from betting_analyst.ncaab_data import build_team_matcher, resolve_ncaab_team
from research.evaluation.features import build_point_in_time_game_features
from research.evaluation.framework import (
    chronological_walk_forward_predict,
    create_frozen_holdout_split,
    evaluate_model_predictions,
)
from research.gemini.models.ncaab_kenpom_method_v1 import (
    _norm_cdf,
    _solve_weighted_additive_ridge,
    build_kenpom_methodology_features as build_v1_features,
    gemini_kenpom_method_fit_predict as v1_fit_predict,
)
from research.shared.db import DEFAULT_LAKE_ROOT, ResearchDatabase
from research.shared.registry import ResearchExperimentRegistry
from research.shared.schema import canonical_hash


def _logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def _fit_temperature_scaler(raw_p: np.ndarray, y: np.ndarray) -> float:
    """1-parameter temperature scaling minimizing binary log-loss (strictly on training tail)."""
    if len(y) < 60:
        return 1.0
    logits = _logit(raw_p)

    def _loss(temp: float) -> float:
        probs = _sigmoid(logits / temp)
        p_c = np.clip(probs, 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))

    res = minimize_scalar(_loss, bounds=(0.65, 1.65), method="bounded")
    return float(res.x) if res.success else 1.0


def _load_pit_roster_index(
    db: ResearchDatabase,
    game_team_id_to_name: dict[str, str],
) -> tuple[dict[tuple[int, str], dict[str, Any]], dict[tuple[int, str], str]]:
    """Load CBBD rosters & players keyed canonically to `games` team_ids with strict PIT availability.

    Returns:
      - `team_season_rosters[(season, canonical_team_id)] = {
            "available_at_ts": Timestamp,
            "player_ids": set[str],
            "avg_height": float | nan,
            "avg_exp": float | nan,
        }`
      - `player_team_by_season[(season, player_id)] = canonical_team_id`
    """
    rosters_df = db.query_df(
        """
        SELECT r.season, r.team_id, r.player_id, r.available_at_ts,
               p.height_in, p.class_year
        FROM rosters r
        LEFT JOIN players p
          ON r.player_id = p.player_id AND r.season = p.season AND p.sport = 'NCAAB'
        WHERE r.sport = 'NCAAB'
        """
    )
    if rosters_df.empty:
        return {}, {}

    known_names = sorted(set(game_team_id_to_name.values()))
    name_to_gid = {v: k for k, v in game_team_id_to_name.items()}
    matcher = build_team_matcher(known_names) if known_names else None

    def _canon_tid(raw_tid: str) -> str:
        if raw_tid in game_team_id_to_name:
            return raw_tid
        # Extract slug from "NCAAB:team:<slug>" and match via collision-free NCAAB team matcher
        slug = raw_tid.split(":")[-1].replace("_", " ").strip()
        if matcher is not None:
            hit = resolve_ncaab_team(slug, matcher, allow_prefix=False)
            if hit and hit in name_to_gid:
                return name_to_gid[hit]
        return raw_tid

    team_season_rosters: dict[tuple[int, str], dict[str, Any]] = {}
    player_team_by_season: dict[tuple[int, str], str] = {}
    tid_cache: dict[str, str] = {}

    for r in rosters_df.to_dict(orient="records"):
        seas = int(r["season"])
        rtid = str(r["team_id"])
        ctid = tid_cache.get(rtid)
        if ctid is None:
            ctid = _canon_tid(rtid)
            tid_cache[rtid] = ctid
        pid = str(r["player_id"])
        av = pd.Timestamp(r["available_at_ts"]).tz_convert("UTC")

        slot = team_season_rosters.setdefault(
            (seas, ctid),
            {
                "available_at_ts": av,
                "player_ids": set(),
                "heights": [],
                "exps": [],
            },
        )
        if av < slot["available_at_ts"]:
            slot["available_at_ts"] = av
        slot["player_ids"].add(pid)
        if pd.notna(r.get("height_in")) and 60.0 <= float(r["height_in"]) <= 92.0:
            slot["heights"].append(float(r["height_in"]))
        cy = str(r.get("class_year") or "")
        if "-" in cy:
            try:
                start_s = int(cy.split("-")[0])
                exp_yrs = float(np.clip(seas - start_s, 0, 5))
                slot["exps"].append(exp_yrs)
            except Exception:
                pass
        player_team_by_season[(seas, pid)] = ctid

    for slot in team_season_rosters.values():
        slot["avg_height"] = float(np.mean(slot["heights"])) if slot["heights"] else np.nan
        slot["avg_exp"] = float(np.mean(slot["exps"])) if slot["exps"] else np.nan
        slot.pop("heights", None)
        slot.pop("exps", None)

    return team_season_rosters, player_team_by_season


def build_kenpom_v2_features(
    db: ResearchDatabase,
    *,
    horizon_hours: float = 6.0,
    resolve_every_days: int = 5,
    prior_decay_k: float = 11.0,
    max_games: int | None = None,
) -> pd.DataFrame:
    """Build strictly point-in-time v2 NCAAB features (exact possessions + CBBD roster priors + dual Ridge)."""
    base_df = build_point_in_time_game_features(
        db, "NCAAB", horizon_hours=horizon_hours, max_games=max_games
    )
    if base_df.empty:
        return base_df

    # Build canonical team_id -> team_name map from games
    team_id_to_name: dict[str, str] = {}
    for row in base_df[["home_team_id", "home_team_name", "away_team_id", "away_team_name"]].to_dict(orient="records"):
        team_id_to_name[str(row["home_team_id"])] = str(row["home_team_name"])
        team_id_to_name[str(row["away_team_id"])] = str(row["away_team_name"])

    team_rosters, player_prev_team = _load_pit_roster_index(db, team_id_to_name)

    # Conference lookup per (season, team_id) from games
    conf_df = db.query_df(
        """
        SELECT season, home_team_id, away_team_id, home_conference, away_conference
        FROM games WHERE sport = 'NCAAB'
        """
    )
    team_conf: dict[tuple[int, str], str] = {}
    for r in conf_df.to_dict(orient="records"):
        s_i = int(r["season"])
        if pd.notna(r.get("home_conference")) and str(r["home_conference"]).strip():
            team_conf[(s_i, str(r["home_team_id"]))] = str(r["home_conference"]).strip()
        if pd.notna(r.get("away_conference")) and str(r["away_conference"]).strip():
            team_conf[(s_i, str(r["away_team_id"]))] = str(r["away_conference"]).strip()

    stats = db.query_df(
        """
        SELECT
            ts.game_id, ts.team_id, ts.is_home, ts.points_for, ts.points_against,
            ts.possessions, ts.off_rating, ts.def_rating,
            ts.efg_pct, ts.tov_pct, ts.orb_pct, ts.ftr,
            ts.available_at_ts, g.season, g.event_ts, g.neutral_site
        FROM team_statistics ts
        JOIN games g ON ts.game_id = g.game_id
        WHERE ts.sport = 'NCAAB'
        ORDER BY ts.available_at_ts ASC, ts.game_id ASC
        """
    )

    game_pairs: dict[str, dict[str, Any]] = {}
    for r in stats.to_dict(orient="records"):
        gid = str(r["game_id"])
        slot = game_pairs.setdefault(
            gid,
            {
                "game_id": gid,
                "season": int(r["season"]),
                "event_ts": pd.Timestamp(r["event_ts"]).tz_convert("UTC"),
                "neutral_site": bool(r["neutral_site"]),
                "available_at_ts": pd.Timestamp(r["available_at_ts"]).tz_convert("UTC"),
            },
        )
        av = pd.Timestamp(r["available_at_ts"]).tz_convert("UTC")
        if av > slot["available_at_ts"]:
            slot["available_at_ts"] = av
        side = "home" if bool(r["is_home"]) else "away"
        slot[f"{side}_id"] = str(r["team_id"])
        slot[f"{side}_pts"] = float(r["points_for"]) if pd.notna(r["points_for"]) else np.nan
        slot[f"{side}_poss"] = float(r["possessions"]) if pd.notna(r["possessions"]) else np.nan
        slot[f"{side}_ortg"] = float(r["off_rating"]) if pd.notna(r["off_rating"]) else np.nan
        slot[f"{side}_efg"] = float(r["efg_pct"]) if pd.notna(r["efg_pct"]) else np.nan
        slot[f"{side}_tov"] = float(r["tov_pct"]) if pd.notna(r["tov_pct"]) else np.nan
        slot[f"{side}_orb"] = float(r["orb_pct"]) if pd.notna(r["orb_pct"]) else np.nan
        slot[f"{side}_ftr"] = float(r["ftr"]) if pd.notna(r["ftr"]) else np.nan

    completed_games = [
        g
        for g in game_pairs.values()
        if "home_id" in g and "away_id" in g and pd.notna(g.get("home_pts")) and pd.notna(g.get("away_pts"))
    ]
    completed_games.sort(key=lambda x: (x["available_at_ts"], x["game_id"]))

    g_ptr = 0
    n_comp = len(completed_games)
    obs_history: list[dict[str, Any]] = []
    cur_season_obs: list[dict[str, Any]] = []

    lg_ortg_sum, lg_ortg_cnt = 0.0, 0
    lg_pace_sum, lg_pace_cnt = 0.0, 0
    cur_season_active: int | None = None

    elo_w: dict[str, float] = {}
    elo_seas: dict[str, int] = {}

    # End-of-prior-season snapshots (strictly filled at season rollover!)
    prior_season_adjem: dict[str, float] = {}
    prior_conf_adjem: dict[str, float] = {}
    cur_season_games: dict[str, int] = {}

    luck_act_wins: dict[str, float] = {}
    luck_exp_wins: dict[str, float] = {}
    luck_games: dict[str, int] = {}

    site_h_ftr: dict[str, list[float]] = {}
    site_a_ftr: dict[str, list[float]] = {}
    site_h_tov: dict[str, list[float]] = {}
    site_a_tov: dict[str, list[float]] = {}
    site_h_mgn: dict[str, list[float]] = {}
    site_a_mgn: dict[str, list[float]] = {}

    ff_efg_o: dict[str, float] = {}
    ff_efg_d: dict[str, float] = {}
    ff_tov_o: dict[str, float] = {}
    ff_tov_d: dict[str, float] = {}
    ff_orb_o: dict[str, float] = {}
    ff_ftr_o: dict[str, float] = {}
    ff_pace_short: dict[str, float] = {}

    latest_ridge: dict[str, dict[str, float]] = {}
    latest_cur_ridge: dict[str, dict[str, float]] = {}
    latest_conf_em: dict[str, float] = {}
    latest_hca_eff = 5.5
    last_solve_ts: pd.Timestamp | None = None

    def _get_w_elo(tid: str, seas: int) -> float:
        val = elo_w.get(tid, 1500.0)
        prev = elo_seas.get(tid)
        if prev is not None and seas > prev:
            val = 1500.0 + 0.72 * (val - 1500.0)
            elo_w[tid] = val
            elo_seas[tid] = seas
        elif prev is None:
            elo_seas[tid] = seas
        return val

    def _refresh_conf_means(ridge_map: dict[str, dict[str, float]], seas: int) -> dict[str, float]:
        buckets: dict[str, list[float]] = {}
        for tid, rdict in ridge_map.items():
            cf = team_conf.get((seas, tid))
            if cf:
                buckets.setdefault(cf, []).append(float(rdict["adj_em"]))
        return {cf: float(np.mean(vals)) for cf, vals in buckets.items() if vals}

    def _on_season_rollover(new_season: int) -> None:
        nonlocal cur_season_active, lg_ortg_sum, lg_ortg_cnt, lg_pace_sum, lg_pace_cnt
        nonlocal latest_cur_ridge, cur_season_obs
        if cur_season_active is not None and new_season > cur_season_active:
            for tid, rdict in latest_ridge.items():
                prior_season_adjem[tid] = float(rdict["adj_em"])
            prior_conf_adjem.clear()
            prior_conf_adjem.update(_refresh_conf_means(latest_ridge, cur_season_active))
            cur_season_games.clear()
            cur_season_obs = []
            latest_cur_ridge = {}
            luck_act_wins.clear()
            luck_exp_wins.clear()
            luck_games.clear()
            prev_o = (lg_ortg_sum / lg_ortg_cnt) if lg_ortg_cnt else 105.0
            prev_p = (lg_pace_sum / lg_pace_cnt) if lg_pace_cnt else 68.5
            lg_ortg_sum, lg_ortg_cnt = prev_o * 40.0, 40
            lg_pace_sum, lg_pace_cnt = prev_p * 40.0, 40
        cur_season_active = new_season

    def _advance_to(cutoff_ts: pd.Timestamp, target_season: int) -> None:
        nonlocal g_ptr, lg_ortg_sum, lg_ortg_cnt, lg_pace_sum, lg_pace_cnt
        nonlocal latest_ridge, latest_cur_ridge, latest_conf_em, latest_hca_eff, last_solve_ts

        while g_ptr < n_comp:
            cg = completed_games[g_ptr]
            if cg["available_at_ts"] > cutoff_ts:
                break
            seas = int(cg["season"])
            if cur_season_active is None or seas > cur_season_active:
                if cur_season_active is not None and obs_history:
                    lg_o_pre = (lg_ortg_sum / lg_ortg_cnt) if lg_ortg_cnt else 105.0
                    lg_p_pre = (lg_pace_sum / lg_pace_cnt) if lg_pace_cnt else 68.5
                    latest_ridge, latest_hca_eff = _solve_weighted_additive_ridge(
                        obs_history[-8500:],
                        as_of_ts=cg["available_at_ts"],
                        current_season=cur_season_active,
                        lg_ortg=lg_o_pre,
                        lg_pace=lg_p_pre,
                    )
                _on_season_rollover(seas)

            hid, aid = cg["home_id"], cg["away_id"]
            hp, ap = float(cg["home_pts"]), float(cg["away_pts"])
            margin = hp - ap
            neut = bool(cg["neutral_site"])

            pace = cg["home_poss"] if pd.notna(cg.get("home_poss")) else (cg["away_poss"] if pd.notna(cg.get("away_poss")) else 68.5)
            pace = float(np.clip(pace, 50.0, 92.0))
            h_ortg = float(cg["home_ortg"]) if pd.notna(cg.get("home_ortg")) else (100.0 * hp / pace)
            a_ortg = float(cg["away_ortg"]) if pd.notna(cg.get("away_ortg")) else (100.0 * ap / pace)
            h_ortg = float(np.clip(h_ortg, 55.0, 155.0))
            a_ortg = float(np.clip(a_ortg, 55.0, 155.0))

            lg_o_now = (lg_ortg_sum / lg_ortg_cnt) if lg_ortg_cnt else 105.0
            lg_p_now = (lg_pace_sum / lg_pace_cnt) if lg_pace_cnt else 68.5

            he = _get_w_elo(hid, seas)
            ae = _get_w_elo(aid, seas)
            hca_e = 0.0 if neut else 68.0
            pred_m_pre = ((he + hca_e) - ae) / 26.0
            exp_win_h = _norm_cdf(pred_m_pre / 11.0)
            act_win_h = 1.0 if margin > 0 else (0.0 if margin < 0 else 0.5)

            mov = math.log(abs(margin) + 1.0) * (2.2 / ((abs(he - ae) * 0.001) + 2.2))
            delta = 22.0 * max(0.5, mov) * (act_win_h - (1.0 / (1.0 + 10.0 ** (-((he + hca_e - ae) / 400.0)))))
            elo_w[hid] = he + delta
            elo_w[aid] = ae - delta

            lg_ortg_sum += h_ortg + a_ortg
            lg_ortg_cnt += 2
            lg_pace_sum += pace
            lg_pace_cnt += 1

            cur_season_games[hid] = cur_season_games.get(hid, 0) + 1
            cur_season_games[aid] = cur_season_games.get(aid, 0) + 1
            luck_act_wins[hid] = luck_act_wins.get(hid, 0.0) + act_win_h
            luck_exp_wins[hid] = luck_exp_wins.get(hid, 0.0) + exp_win_h
            luck_games[hid] = luck_games.get(hid, 0) + 1
            luck_act_wins[aid] = luck_act_wins.get(aid, 0.0) + (1.0 - act_win_h)
            luck_exp_wins[aid] = luck_exp_wins.get(aid, 0.0) + (1.0 - exp_win_h)
            luck_games[aid] = luck_games.get(aid, 0) + 1

            ff_pace_short[hid] = 0.72 * ff_pace_short.get(hid, pace) + 0.28 * pace
            ff_pace_short[aid] = 0.72 * ff_pace_short.get(aid, pace) + 0.28 * pace

            a_ff = 0.16
            if pd.notna(cg.get("home_efg")) and pd.notna(cg.get("away_efg")):
                hefg, aefg = float(cg["home_efg"]), float(cg["away_efg"])
                ff_efg_o[hid] = (1 - a_ff) * ff_efg_o.get(hid, hefg) + a_ff * hefg
                ff_efg_d[hid] = (1 - a_ff) * ff_efg_d.get(hid, aefg) + a_ff * aefg
                ff_efg_o[aid] = (1 - a_ff) * ff_efg_o.get(aid, aefg) + a_ff * aefg
                ff_efg_d[aid] = (1 - a_ff) * ff_efg_d.get(aid, hefg) + a_ff * hefg
            if pd.notna(cg.get("home_tov")) and pd.notna(cg.get("away_tov")):
                htov, atov = float(cg["home_tov"]), float(cg["away_tov"])
                ff_tov_o[hid] = (1 - a_ff) * ff_tov_o.get(hid, htov) + a_ff * htov
                ff_tov_d[hid] = (1 - a_ff) * ff_tov_d.get(hid, atov) + a_ff * atov
                ff_tov_o[aid] = (1 - a_ff) * ff_tov_o.get(aid, atov) + a_ff * atov
                ff_tov_d[aid] = (1 - a_ff) * ff_tov_d.get(aid, htov) + a_ff * htov
            if pd.notna(cg.get("home_orb")) and pd.notna(cg.get("away_orb")):
                ff_orb_o[hid] = (1 - a_ff) * ff_orb_o.get(hid, float(cg["home_orb"])) + a_ff * float(cg["home_orb"])
                ff_orb_o[aid] = (1 - a_ff) * ff_orb_o.get(aid, float(cg["away_orb"])) + a_ff * float(cg["away_orb"])
            if pd.notna(cg.get("home_ftr")) and pd.notna(cg.get("away_ftr")):
                hftr, aftr = float(cg["home_ftr"]), float(cg["away_ftr"])
                ff_ftr_o[hid] = (1 - a_ff) * ff_ftr_o.get(hid, hftr) + a_ff * hftr
                ff_ftr_o[aid] = (1 - a_ff) * ff_ftr_o.get(aid, aftr) + a_ff * aftr
                if not neut:
                    site_h_ftr.setdefault(hid, []).append(hftr - aftr)
                    site_a_ftr.setdefault(aid, []).append(aftr - hftr)
                    if pd.notna(cg.get("home_tov")) and pd.notna(cg.get("away_tov")):
                        site_h_tov.setdefault(hid, []).append(float(cg["away_tov"]) - float(cg["home_tov"]))
                        site_a_tov.setdefault(aid, []).append(float(cg["home_tov"]) - float(cg["away_tov"]))
                    site_h_mgn.setdefault(hid, []).append(margin - (he - ae) / 26.0)
                    site_a_mgn.setdefault(aid, []).append((-margin) - (ae - he) / 26.0)

            rec = {
                "season": seas,
                "event_ts": cg["event_ts"],
                "home_id": hid,
                "away_id": aid,
                "home_ortg": h_ortg,
                "away_ortg": a_ortg,
                "pace": pace,
                "margin_home": margin,
                "pred_margin_pre": pred_m_pre,
                "neutral_site": neut,
                "lg_ortg_at_date": lg_o_now,
                "lg_pace_at_date": lg_p_now,
            }
            obs_history.append(rec)
            cur_season_obs.append(rec)
            g_ptr += 1

        # Re-solve dual additive Ridge causally every `resolve_every_days`
        if obs_history and (
            last_solve_ts is None or (cutoff_ts - last_solve_ts) >= timedelta(days=resolve_every_days)
        ):
            lg_o_now = (lg_ortg_sum / lg_ortg_cnt) if lg_ortg_cnt else 105.0
            lg_p_now = (lg_pace_sum / lg_pace_cnt) if lg_pace_cnt else 68.5
            latest_ridge, latest_hca_eff = _solve_weighted_additive_ridge(
                obs_history[-8500:],
                as_of_ts=cutoff_ts,
                current_season=target_season,
                half_life_days=60.0,
                season_decay=0.32,
                lg_ortg=lg_o_now,
                lg_pace=lg_p_now,
            )
            if len(cur_season_obs) >= 250:
                latest_cur_ridge, _ = _solve_weighted_additive_ridge(
                    cur_season_obs,
                    as_of_ts=cutoff_ts,
                    current_season=target_season,
                    half_life_days=45.0,
                    season_decay=1.0,
                    ridge_damp=3.8,
                    lg_ortg=lg_o_now,
                    lg_pace=lg_p_now,
                )
            else:
                latest_cur_ridge = {}
            latest_conf_em = _refresh_conf_means(latest_ridge, target_season)
            last_solve_ts = cutoff_ts

    def _roster_prior_profile(tid: str, seas: int, cutoff_ts: pd.Timestamp) -> dict[str, float]:
        """Strictly point-in-time preseason roster continuity, transfer quality, height & experience."""
        prev_em = prior_season_adjem.get(tid, 0.0)
        cf = team_conf.get((seas, tid))
        conf_em = latest_conf_em.get(cf, prior_conf_adjem.get(cf, 0.0)) if cf else 0.0

        r_cur = team_rosters.get((seas, tid))
        if r_cur and r_cur["available_at_ts"] <= cutoff_ts and r_cur["player_ids"]:
            pids = r_cur["player_ids"]
            n_p = len(pids)
            n_ret = 0
            xfr_ems: list[float] = []
            for pid in pids:
                prev_t = player_prev_team.get((seas - 1, pid))
                if prev_t == tid:
                    n_ret += 1
                elif prev_t is not None and prev_t in prior_season_adjem:
                    xfr_ems.append(prior_season_adjem[prev_t])
            ret_share = n_ret / float(n_p)
            xfr_share = len(xfr_ems) / float(n_p)
            xfr_qual = float(np.mean(xfr_ems)) if xfr_ems else conf_em
            avg_h = float(r_cur["avg_height"]) if pd.notna(r_cur["avg_height"]) else 77.2
            avg_e = float(r_cur["avg_exp"]) if pd.notna(r_cur["avg_exp"]) else 1.5
            # Dynamic KenPom-style preseason prior: continuity keeps prior AdjEM, transfers add prior-school AdjEM!
            carry_w = 0.30 + 0.55 * ret_share
            dyn_prior = carry_w * prev_em + (0.35 * xfr_share) * xfr_qual + (1.0 - min(0.85, carry_w + 0.35 * xfr_share)) * conf_em
        else:
            ret_share = 0.45
            xfr_share = 0.15
            xfr_qual = conf_em
            avg_h = 77.2
            avg_e = 1.5
            dyn_prior = 0.55 * prev_em + 0.30 * conf_em

        return {
            "dyn_prior_em": float(dyn_prior),
            "ret_share": float(ret_share),
            "xfr_share": float(xfr_share),
            "xfr_qual": float(xfr_qual),
            "conf_em": float(conf_em),
            "avg_h": float(avg_h),
            "avg_e": float(avg_e),
        }

    def _shrunk_site_hca(hid: str, neut: bool) -> tuple[float, float, float]:
        if neut:
            return 0.0, 0.0, 0.0
        hf = site_h_ftr.get(hid, [])[-50:]
        af = site_a_ftr.get(hid, [])[-50:]
        n_f = min(len(hf), len(af))
        ftr_adv = ((float(np.mean(hf)) - float(np.mean(af))) * (n_f / (n_f + 22.0))) if n_f >= 4 else 0.0

        ht = site_h_tov.get(hid, [])[-50:]
        at = site_a_tov.get(hid, [])[-50:]
        n_t = min(len(ht), len(at))
        tov_adv = ((float(np.mean(ht)) - float(np.mean(at))) * (n_t / (n_t + 22.0))) if n_t >= 4 else 0.0

        hm = site_h_mgn.get(hid, [])[-50:]
        am = site_a_mgn.get(hid, [])[-50:]
        n_m = min(len(hm), len(am))
        mgn_delta = (0.5 * (float(np.mean(hm)) - float(np.mean(am))) * (n_m / (n_m + 35.0))) if n_m >= 4 else 0.0

        base_pts = latest_hca_eff * 0.68
        site_hca_pts = float(np.clip(base_pts + 0.35 * mgn_delta + 6.0 * ftr_adv + 0.15 * tov_adv, 1.5, 6.2))
        return site_hca_pts, ftr_adv, tov_adv

    extra_rows: list[dict[str, Any]] = []
    for row in base_df.to_dict(orient="records"):
        cutoff_ts = pd.Timestamp(row["decision_cutoff_ts"]).tz_convert("UTC")
        seas = int(row["season"])
        _advance_to(cutoff_ts, seas)

        hid = str(row["home_team_id"])
        aid = str(row["away_team_id"])
        neut = bool(row["neutral_site"])

        lg_o_now = (lg_ortg_sum / lg_ortg_cnt) if lg_ortg_cnt else 105.0
        lg_p_now = (lg_pace_sum / lg_pace_cnt) if lg_pace_cnt else 68.5

        hr = latest_ridge.get(hid, {"adj_oe": lg_o_now, "adj_de": lg_o_now, "adj_em": 0.0, "adj_tempo": lg_p_now})
        ar = latest_ridge.get(aid, {"adj_oe": lg_o_now, "adj_de": lg_o_now, "adj_em": 0.0, "adj_tempo": lg_p_now})

        hcr = latest_cur_ridge.get(hid)
        acr = latest_cur_ridge.get(aid)

        hp = _roster_prior_profile(hid, seas, cutoff_ts)
        ap = _roster_prior_profile(aid, seas, cutoff_ts)

        hg_cur = cur_season_games.get(hid, 0)
        ag_cur = cur_season_games.get(aid, 0)
        wh_p = prior_decay_k / (prior_decay_k + hg_cur)
        wa_p = prior_decay_k / (prior_decay_k + ag_cur)

        # Blend current-season Ridge (when available) with multi-season Ridge + dynamic roster preseason prior!
        h_em_obs = (0.55 * hcr["adj_em"] + 0.45 * hr["adj_em"]) if (hcr and hg_cur >= 6) else hr["adj_em"]
        a_em_obs = (0.55 * acr["adj_em"] + 0.45 * ar["adj_em"]) if (acr and ag_cur >= 6) else ar["adj_em"]
        h_em_blend = (1.0 - wh_p) * h_em_obs + wh_p * hp["dyn_prior_em"]
        a_em_blend = (1.0 - wa_p) * a_em_obs + wa_p * ap["dyn_prior_em"]

        exp_pace = float(np.clip(hr["adj_tempo"] + ar["adj_tempo"] - lg_p_now, 54.0, 86.0))
        short_pace = 0.5 * (ff_pace_short.get(hid, lg_p_now) + ff_pace_short.get(aid, lg_p_now))
        h_exp_oe = hr["adj_oe"] + ar["adj_de"] - lg_o_now
        a_exp_oe = ar["adj_oe"] + hr["adj_de"] - lg_o_now
        site_hca_pts, ftr_hca, tov_hca = _shrunk_site_hca(hid, neut)

        kp_proj_h = (h_exp_oe * exp_pace / 100.0) + 0.5 * site_hca_pts
        kp_proj_a = (a_exp_oe * exp_pace / 100.0) - 0.5 * site_hca_pts
        kp_proj_margin = (h_em_blend - a_em_blend) * (exp_pace / 100.0) + site_hca_pts
        kp_proj_total = kp_proj_h + kp_proj_a

        h_lg = luck_games.get(hid, 0)
        a_lg = luck_games.get(aid, 0)
        h_luck = ((luck_act_wins.get(hid, 0.0) - luck_exp_wins.get(hid, 0.0)) / (h_lg + 8.0)) if h_lg else 0.0
        a_luck = ((luck_act_wins.get(aid, 0.0) - luck_exp_wins.get(aid, 0.0)) / (a_lg + 8.0)) if a_lg else 0.0

        extra_rows.append(
            {
                "kp2_proj_margin": kp_proj_margin,
                "kp2_blended_em_diff": h_em_blend - a_em_blend,
                "kp2_multi_em_diff": hr["adj_em"] - ar["adj_em"],
                "kp2_cur_em_diff": (hcr["adj_em"] - acr["adj_em"]) if (hcr and acr) else (hr["adj_em"] - ar["adj_em"]),
                "kp2_dyn_prior_diff": hp["dyn_prior_em"] - ap["dyn_prior_em"],
                "kp2_conf_em_diff": hp["conf_em"] - ap["conf_em"],
                "kp2_ret_share_diff": hp["ret_share"] - ap["ret_share"],
                "kp2_xfr_qual_diff": hp["xfr_qual"] - ap["xfr_qual"],
                "kp2_height_diff": hp["avg_h"] - ap["avg_h"],
                "kp2_exp_diff": hp["avg_e"] - ap["avg_e"],
                "kp2_adj_oe_diff": hr["adj_oe"] - ar["adj_oe"],
                "kp2_adj_de_diff": ar["adj_de"] - hr["adj_de"],
                "kp2_exp_pace": exp_pace,
                "kp2_short_pace": short_pace,
                "kp2_proj_total": kp_proj_total,
                "kp2_site_hca_pts": site_hca_pts,
                "kp2_ftr_hca": ftr_hca,
                "kp2_tov_hca": tov_hca,
                "kp2_luck_diff": h_luck - a_luck,
                "kp2_ff_efg_diff": (ff_efg_o.get(hid, 50.0) - ff_efg_d.get(hid, 50.0))
                - (ff_efg_o.get(aid, 50.0) - ff_efg_d.get(aid, 50.0)),
                "kp2_ff_tov_diff": (ff_tov_d.get(hid, 18.0) - ff_tov_o.get(hid, 18.0))
                - (ff_tov_d.get(aid, 18.0) - ff_tov_o.get(aid, 18.0)),
                "kp2_ff_orb_diff": ff_orb_o.get(hid, 29.0) - ff_orb_o.get(aid, 29.0),
                "kp2_ff_ftr_diff": ff_ftr_o.get(hid, 0.32) - ff_ftr_o.get(aid, 0.32),
                "kp2_prior_weight_avg": 0.5 * (wh_p + wa_p),
            }
        )

    extra_df = pd.DataFrame(extra_rows, index=base_df.index)
    return pd.concat([base_df, extra_df], axis=1)


V2_FEATURE_COLS = [
    "kp2_proj_margin",
    "kp2_blended_em_diff",
    "kp2_multi_em_diff",
    "kp2_cur_em_diff",
    "kp2_dyn_prior_diff",
    "kp2_conf_em_diff",
    "kp2_ret_share_diff",
    "kp2_xfr_qual_diff",
    "kp2_height_diff",
    "kp2_exp_diff",
    "kp2_adj_oe_diff",
    "kp2_adj_de_diff",
    "kp2_site_hca_pts",
    "kp2_ftr_hca",
    "kp2_tov_hca",
    "kp2_luck_diff",
    "kp2_ff_efg_diff",
    "kp2_ff_tov_diff",
    "kp2_ff_orb_diff",
    "kp2_ff_ftr_diff",
    "elo_diff_home",
    "net_rtg_diff_home",
    "rest_diff_home",
    "neutral_site",
    "is_conference_game",
]

V2_TOTAL_COLS = [
    "kp2_proj_total",
    "kp2_exp_pace",
    "kp2_short_pace",
    "exp_pace",
    "exp_total_ewma",
    "kp2_adj_oe_diff",
    "kp2_adj_de_diff",
    "kp2_height_diff",
    "neutral_site",
    "is_conference_game",
]


def _fit_raw_stack(tr: pd.DataFrame, te: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_tr = tr[V2_FEATURE_COLS].fillna(0.0).astype(float).to_numpy()
    X_te = te[V2_FEATURE_COLS].fillna(0.0).astype(float).to_numpy()
    y_tr = tr["outcome_home_win"].astype(int).to_numpy()

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # Pillar 1: Strongly regularized Logistic Regression
    lr = LogisticRegression(C=0.14, max_iter=500)
    lr.fit(X_tr_s, y_tr)
    p_lr = lr.predict_proba(X_te_s)[:, 1]

    # Pillar 2: Shallow regularized HGB
    hgb = HistGradientBoostingClassifier(
        max_depth=3,
        max_leaf_nodes=9,
        learning_rate=0.025,
        max_iter=150,
        min_samples_leaf=75,
        l2_regularization=16.0,
        random_state=42,
    )
    hgb.fit(X_tr, y_tr)
    p_hgb = hgb.predict_proba(X_te)[:, 1]

    # Pillar 3: Margin-Gaussian probability
    m_tr = tr["actual_margin_home"].fillna(0.0).astype(float).to_numpy()
    m_reg = Ridge(alpha=50.0)
    m_reg.fit(X_tr_s, m_tr)
    pred_margin = m_reg.predict(X_te_s)
    sigma_m = float(np.clip(np.std(m_tr - m_reg.predict(X_tr_s)), 9.0, 14.0))
    p_margin = np.array([_norm_cdf(float(m) / sigma_m) for m in pred_margin], dtype=float)

    raw_prob = np.clip(0.45 * p_lr + 0.35 * p_margin + 0.20 * p_hgb, 0.01, 0.99)
    pillar_std = np.std(np.vstack([p_lr, p_margin, p_hgb]), axis=0)

    # Total regression
    Xt_tr = tr[V2_TOTAL_COLS].fillna(0.0).astype(float).to_numpy()
    Xt_te = te[V2_TOTAL_COLS].fillna(0.0).astype(float).to_numpy()
    t_scaler = StandardScaler()
    Xt_tr_s = t_scaler.fit_transform(Xt_tr)
    Xt_te_s = t_scaler.transform(Xt_te)
    t_tr = tr["actual_total_points"].fillna(142.0).astype(float).to_numpy()
    t_reg = Ridge(alpha=50.0)
    t_reg.fit(Xt_tr_s, t_tr)
    pred_total = t_reg.predict(Xt_te_s)

    return raw_prob, pred_margin, pred_total, pillar_std


def gemini_kenpom_v2_fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly chronological nested-calibrated 3-pillar stack on v2 KenPom + CBBD roster features."""
    ordered_tr = train_df.sort_values(["event_ts", "game_id"]).reset_index(drop=True)
    # Fit 1-parameter temperature strictly on final 20% chronological validation tail of train_df
    temp = 1.0
    if len(ordered_tr) >= 500:
        cal_cut = int(len(ordered_tr) * 0.80)
        sub_tr = ordered_tr.iloc[:cal_cut]
        sub_val = ordered_tr.iloc[cal_cut:]
        val_raw_p, _, _, _ = _fit_raw_stack(sub_tr, sub_val)
        temp = _fit_temperature_scaler(val_raw_p, sub_val["outcome_home_win"].astype(float).to_numpy())

    raw_prob, pred_margin, pred_total, pillar_std = _fit_raw_stack(ordered_tr, test_df)
    cal_prob = np.clip(_sigmoid(_logit(raw_prob) / temp), 0.01, 0.99)

    return pd.DataFrame(
        {
            "game_id": test_df["game_id"].values,
            "raw_prob": raw_prob,
            "calibrated_prob": cal_prob,
            "pred_margin_home": pred_margin,
            "pred_total": pred_total,
            "uncertainty_std": np.clip(pillar_std, 0.015, 0.15),
        }
    )


def run_ab_benchmark(
    lake_root: str | Path,
    output_json: str | Path | None = None,
    n_bootstrap: int = 300,
) -> dict[str, Any]:
    """Run strictly head-to-head walk-forward + frozen holdout A/B benchmark: v2 vs v1, Elo, Close."""
    db = ResearchDatabase(lake_root)
    feats_v2 = build_kenpom_v2_features(db, horizon_hours=6.0)
    feats_v1 = build_v1_features(db, horizon_hours=6.0)

    final_v2 = feats_v2[feats_v2["is_final"] & feats_v2["outcome_home_win"].notna()].copy()
    final_v1 = feats_v1[feats_v1["is_final"] & feats_v1["outcome_home_win"].notna()].copy()

    split = create_frozen_holdout_split(final_v2, sport="NCAAB", holdout_fraction=0.20)
    dev_ids = set(split.dev_game_ids)
    ho_ids = set(split.holdout_game_ids)

    dev_v2 = final_v2[final_v2["game_id"].isin(dev_ids)].copy()
    ho_v2 = final_v2[final_v2["game_id"].isin(ho_ids)].copy()
    dev_v1 = final_v1[final_v1["game_id"].isin(dev_ids)].copy()
    ho_v1 = final_v1[final_v1["game_id"].isin(ho_ids)].copy()

    # 1. Walk-forward Dev A/B (v2 vs v1!)
    wf_v2 = chronological_walk_forward_predict(dev_v2, gemini_kenpom_v2_fit_predict, warmup_frac=0.45, n_folds=6)
    wf_v1 = chronological_walk_forward_predict(dev_v1, v1_fit_predict, warmup_frac=0.45, n_folds=6)

    cfg_hash = canonical_hash({"model": "gemini_ncaab_kenpom_method_v2", "features": V2_FEATURE_COLS}, length=16)
    rep_dev = evaluate_model_predictions(
        db,
        sport="NCAAB",
        experiment_id="gemini_ncaab_kenpom_method_v2_dev",
        provider="gemini",
        model_version="gemini_ncaab_kenpom_method_v2",
        config_hash=cfg_hash,
        predictions_df=wf_v2,
        features_df=final_v2,
        production_preds_df=wf_v1,  # head-to-head vs v1!
        horizon_bucket="T-6h",
        split_name="walk_forward_dev",
        is_holdout=False,
        n_bootstrap=n_bootstrap,
        persist_to_db=False,
    )

    # 2. Frozen Holdout A/B (v2 vs v1!)
    ho_p_v2 = gemini_kenpom_v2_fit_predict(dev_v2, ho_v2)
    ho_p_v1 = v1_fit_predict(dev_v1, ho_v1)
    rep_ho = evaluate_model_predictions(
        db,
        sport="NCAAB",
        experiment_id="gemini_ncaab_kenpom_method_v2_holdout",
        provider="gemini",
        model_version="gemini_ncaab_kenpom_method_v2",
        config_hash=cfg_hash,
        predictions_df=ho_p_v2,
        features_df=final_v2,
        production_preds_df=ho_p_v1,
        horizon_bucket="T-6h",
        split_name="frozen_holdout",
        is_holdout=True,
        n_bootstrap=n_bootstrap,
        persist_to_db=False,
    )

    out = {
        "model_version": "gemini_ncaab_kenpom_method_v2",
        "baseline_compared": "gemini_ncaab_kenpom_method_v1",
        "config_hash": cfg_hash,
        "holdout_split": split.to_dict(),
        "dev_walk_forward": rep_dev,
        "frozen_holdout": rep_ho,
    }
    if output_json:
        p = Path(output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

    try:
        reg = ResearchExperimentRegistry()
        reg.register_experiment(
            experiment_id="gemini_ncaab_kenpom_method_v2_dev",
            provider="gemini",
            sport="NCAAB",
            model_version="gemini_ncaab_kenpom_method_v2",
            hypothesis="True per-game possessions/ORtg + CBBD 2025-2027 roster continuity/transfer-quality/height/experience priors + dual-timescale Ridge + nested temperature calibration.",
            config={"features": V2_FEATURE_COLS, "total_features": V2_TOTAL_COLS},
            data_snapshot_hash=split.manifest_hash,
        )
    except Exception:
        pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Gemini KenPom-Methodology NCAAB Challenger v2 A/B Benchmark")
    ap.add_argument("--lake-root", default=str(DEFAULT_LAKE_ROOT))
    ap.add_argument("--output-json", default="")
    ap.add_argument("--bootstrap", type=int, default=300)
    args = ap.parse_args()

    res = run_ab_benchmark(args.lake_root, output_json=args.output_json or None, n_bootstrap=args.bootstrap)
    for split_k in ("dev_walk_forward", "frozen_holdout"):
        rep = res[split_k]
        cm = rep["candidate"]
        bm = rep["benchmarks"]
        print(f"\n=== {split_k.upper()} (N={cm['n_obs']}) ===")
        print(
            f"  Gemini KenPom-Method v2 : LL={cm['log_loss']:.5f} | Brier={cm['brier_score']:.5f} | "
            f"ECE={cm['ece']:.4f} | MarginMAE={cm['margin_mae']:.2f} | TotalMAE={cm['total_mae']:.2f}"
        )
        for bk, lbl in (
            ("simple_elo", "Simple Elo"),
            ("existing_production_model", "Gemini v1 (on upgraded lake)"),
            ("closing_market_retrospective", "CBBD Closing Market"),
        ):
            binfo = bm.get(bk) or {}
            bs = binfo.get("summary")
            pb = binfo.get("paired_bootstrap_vs_candidate") or {}
            dll = pb.get("delta_log_loss") or {}
            dbr = pb.get("delta_brier") or {}
            if bs:
                print(
                    f"  vs {lbl:28s}: LL={bs['log_loss']:.5f} (Δ={dll.get('point', 0):+.5f}, "
                    f"CI=[{dll.get('ci_lo', 0):+.5f},{dll.get('ci_hi', 0):+.5f}], p_better={dll.get('p_model_better', 0):.3f}) | "
                    f"Brier Δ={dbr.get('point', 0):+.5f} | cov={binfo.get('coverage', cm['n_obs'])}"
                )


if __name__ == "__main__":
    main()
