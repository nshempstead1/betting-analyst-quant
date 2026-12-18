"""Gemini NCAAB Challenger v1 — Leak-Free KenPom-Methodology Features & Stacked Model.

Implements the four core public methodology principles from KenPom's blog notes
strictly point-in-time (`available_at_ts <= decision_cutoff_ts`) on the shared
DuckDB research lake (zero look-ahead bias, zero proprietary KenPom data leakage):

  1. Date-specific causal national baseline + additive opponent-adjusted Ridge
     ratings (`AdjOE`, `AdjDE`, `AdjEM`, `AdjT`) solved chronologically per block.
  2. Expected-closeness + actual-closeness + recency game weighting (KenPom v2.0):
     down-weights expected lopsided buy-games while giving full weight to competitive
     matchups and upsets (replaces brittle hard blowout caps).
  3. Site-specific Home Court Advantage trained on causal home-vs-road Foul
     Advantage (`FTr` diff) + Turnover diff + shrunk margin HCA (zero on neutral).
  4. Smooth preseason-prior decay (`k / (k + cur_season_games)`) + Correlated-Gaussian
     Luck regression (`actual_win_pct - expected_win_pct`).

Run against the shared DuckDB research lake:
    PYTHONPATH=.:src python3 research/gemini/models/ncaab_kenpom_method_v1.py \\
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
from scipy import sparse
from scipy.sparse.linalg import lsqr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from research.evaluation.features import build_point_in_time_game_features
from research.evaluation.framework import (
    chronological_walk_forward_predict,
    create_frozen_holdout_split,
    default_logistic_ridge_model,
    evaluate_model_predictions,
)
from research.shared.db import DEFAULT_LAKE_ROOT, ResearchDatabase
from research.shared.registry import ResearchExperimentRegistry
from research.shared.schema import canonical_hash


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _solve_weighted_additive_ridge(
    obs: list[dict[str, Any]],
    *,
    as_of_ts: pd.Timestamp,
    half_life_days: float = 55.0,
    season_decay: float = 0.35,
    current_season: int = 2027,
    c_exp: float = 16.0,
    c_act: float = 24.0,
    w_floor: float = 0.25,
    ridge_damp: float = 3.2,
    hca_prior_pts: float = 3.75,
    lg_ortg: float = 105.0,
    lg_pace: float = 68.5,
) -> tuple[dict[str, dict[str, float]], float]:
    """Solve weighted additive opponent-adjusted OE/DE/Tempo strictly from `obs` <= `as_of_ts`."""
    if len(obs) < 40:
        return {}, hca_prior_pts

    teams = sorted({o["home_id"] for o in obs} | {o["away_id"] for o in obs})
    t_idx = {t: i for i, t in enumerate(teams)}
    n_t = len(teams)
    n_g = len(obs)

    # Solve offense (0..n_t-1), defense (n_t..2*n_t-1), and single HCA intercept (2*n_t)
    # Equation for home team's efficiency in game i:
    #   (home_ortg - lg_ortg_i) = off[home] + def[away] + (0 if neutral else +0.5*hca_eff)
    # Equation for away team's efficiency in game i:
    #   (away_ortg - lg_ortg_i) = off[away] + def[home] + (0 if neutral else -0.5*hca_eff)
    row_idx: list[int] = []
    col_idx: list[int] = []
    data_v: list[float] = []
    y_eff = np.zeros(2 * n_g, dtype=float)

    p_rows: list[int] = []
    p_cols: list[int] = []
    p_vals: list[float] = []
    y_pace = np.zeros(n_g, dtype=float)
    w_pace = np.zeros(n_g, dtype=float)

    hca_col = 2 * n_t
    ln2 = math.log(2.0)

    for i, o in enumerate(obs):
        hi = t_idx[o["home_id"]]
        ai = t_idx[o["away_id"]]
        age_days = max(0.0, (as_of_ts - o["event_ts"]).total_seconds() / 86400.0)
        seas_diff = max(0, current_season - int(o["season"]))
        w_rec = math.exp(-ln2 * age_days / half_life_days) * (season_decay**seas_diff)

        # KenPom v2.0 closeness weighting: down-weight expected buy-game blowouts, keep upsets/close games
        exp_m = abs(float(o["pred_margin_pre"]))
        act_m = abs(float(o["margin_home"]))
        w_close = 1.0 / (1.0 + (exp_m / c_exp) ** 2 + (act_m / c_act) ** 2)
        w = max(0.02, w_rec * (w_floor + (1.0 - w_floor) * w_close))
        sw = math.sqrt(w)

        base_o = float(o["lg_ortg_at_date"])
        neut = bool(o["neutral_site"])
        h_sign = 0.0 if neut else 0.5

        r0 = 2 * i
        r1 = 2 * i + 1
        # Home offense vs away defense
        row_idx.extend([r0, r0])
        col_idx.extend([hi, n_t + ai])
        data_v.extend([sw, sw])
        if h_sign != 0.0:
            row_idx.append(r0)
            col_idx.append(hca_col)
            data_v.append(sw * h_sign)
        y_eff[r0] = sw * (float(o["home_ortg"]) - base_o)

        # Away offense vs home defense
        row_idx.extend([r1, r1])
        col_idx.extend([ai, n_t + hi])
        data_v.extend([sw, sw])
        if h_sign != 0.0:
            row_idx.append(r1)
            col_idx.append(hca_col)
            data_v.append(-sw * h_sign)
        y_eff[r1] = sw * (float(o["away_ortg"]) - base_o)

        # Tempo equation: pace_i - lg_pace_i = pace[home] + pace[away]
        p_rows.extend([i, i])
        p_cols.extend([hi, ai])
        p_vals.extend([sw, sw])
        y_pace[i] = sw * (float(o["pace"]) - float(o["lg_pace_at_date"]))
        w_pace[i] = w

    A_eff = sparse.csr_matrix((data_v, (row_idx, col_idx)), shape=(2 * n_g, 2 * n_t + 1))
    sol_eff = lsqr(A_eff, y_eff, damp=ridge_damp, atol=1e-5, btol=1e-5, iter_lim=250)[0]

    A_pace = sparse.csr_matrix((p_vals, (p_rows, p_cols)), shape=(n_g, n_t))
    sol_pace = lsqr(A_pace, y_pace, damp=ridge_damp * 1.4, atol=1e-5, btol=1e-5, iter_lim=200)[0]

    # Note: in additive form, positive def[t] means team t ALLOWS MORE points (worse defense),
    # so AdjOE = lg_ortg + off[t], AdjDE = lg_ortg + def[t], AdjEM = AdjOE - AdjDE = off[t] - def[t].
    est_hca_eff = float(np.clip(sol_eff[hca_col], 1.5, 8.0))
    ratings: dict[str, dict[str, float]] = {}
    for t, idx in t_idx.items():
        oe = lg_ortg + float(sol_eff[idx])
        de = lg_ortg + float(sol_eff[n_t + idx])
        tp = lg_pace + float(sol_pace[idx])
        ratings[t] = {
            "adj_oe": oe,
            "adj_de": de,
            "adj_em": oe - de,
            "adj_tempo": tp,
        }
    return ratings, est_hca_eff


def build_kenpom_methodology_features(
    db: ResearchDatabase,
    *,
    horizon_hours: float = 6.0,
    resolve_every_days: int = 7,
    prior_decay_k: float = 10.0,
    prior_carry_frac: float = 0.58,
    max_games: int | None = None,
) -> pd.DataFrame:
    """Build strictly point-in-time KenPom-methodology features for NCAAB from DuckDB."""
    base_df = build_point_in_time_game_features(
        db, "NCAAB", horizon_hours=horizon_hours, max_games=max_games
    )
    if base_df.empty:
        return base_df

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

    # Pair completed games strictly by available_at_ts (max of both rows)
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
        if "home_id" in g
        and "away_id" in g
        and pd.notna(g.get("home_pts"))
        and pd.notna(g.get("away_pts"))
    ]
    completed_games.sort(key=lambda x: (x["available_at_ts"], x["game_id"]))

    # Causal state updated strictly when completed_game.available_at_ts <= decision_cutoff_ts
    g_ptr = 0
    n_comp = len(completed_games)
    obs_history: list[dict[str, Any]] = []

    # Causal rolling national efficiency & tempo baseline (date-specific, no full-season leakage!)
    lg_ortg_sum = 0.0
    lg_ortg_cnt = 0
    lg_pace_sum = 0.0
    lg_pace_cnt = 0
    cur_season_active: int | None = None

    # Causal pre-game Elo solely for expected-closeness weighting (zero look-ahead)
    elo_w: dict[str, float] = {}
    elo_seas: dict[str, int] = {}

    # Causal preseason prior carry-over (end-of-prior-season AdjEM) + current-season game counts
    prior_season_adjem: dict[str, float] = {}
    cur_season_games: dict[str, int] = {}

    # Causal Luck tracker (actual wins vs Gaussian margin-expected wins)
    luck_act_wins: dict[str, float] = {}
    luck_exp_wins: dict[str, float] = {}
    luck_games: dict[str, int] = {}

    # Causal Site-Specific HCA components (Foul Advantage FTr diff, TOV diff, margin diff home vs away)
    site_h_ftr: dict[str, list[float]] = {}
    site_a_ftr: dict[str, list[float]] = {}
    site_h_tov: dict[str, list[float]] = {}
    site_a_tov: dict[str, list[float]] = {}
    site_h_mgn: dict[str, list[float]] = {}
    site_a_mgn: dict[str, list[float]] = {}

    # Causal Four Factors EWMA (eFG, TOV, ORB, FTr)
    ff_efg_o: dict[str, float] = {}
    ff_efg_d: dict[str, float] = {}
    ff_tov_o: dict[str, float] = {}
    ff_tov_d: dict[str, float] = {}
    ff_orb_o: dict[str, float] = {}
    ff_ftr_o: dict[str, float] = {}

    # Periodic weighted additive Ridge rating cache (re-solved every `resolve_every_days` causally)
    latest_ridge: dict[str, dict[str, float]] = {}
    latest_hca_eff = 5.5  # ~3.75 pts per 68 possessions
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

    def _on_season_rollover(new_season: int) -> None:
        nonlocal cur_season_active, lg_ortg_sum, lg_ortg_cnt, lg_pace_sum, lg_pace_cnt
        if cur_season_active is not None and new_season > cur_season_active:
            # Snapshot prior-season AdjEM as smooth preseason prior for the new season!
            for tid, rdict in latest_ridge.items():
                prior_season_adjem[tid] = float(rdict["adj_em"]) * prior_carry_frac
            cur_season_games.clear()
            luck_act_wins.clear()
            luck_exp_wins.clear()
            luck_games.clear()
            # Keep soft prior weight for date-specific national average so Day 1 is stable
            prev_o = (lg_ortg_sum / lg_ortg_cnt) if lg_ortg_cnt else 105.0
            prev_p = (lg_pace_sum / lg_pace_cnt) if lg_pace_cnt else 68.5
            lg_ortg_sum = prev_o * 40.0
            lg_ortg_cnt = 40
            lg_pace_sum = prev_p * 40.0
            lg_pace_cnt = 40
        cur_season_active = new_season

    def _advance_to(cutoff_ts: pd.Timestamp, target_season: int) -> None:
        nonlocal g_ptr, lg_ortg_sum, lg_ortg_cnt, lg_pace_sum, lg_pace_cnt
        nonlocal latest_ridge, latest_hca_eff, last_solve_ts

        while g_ptr < n_comp:
            cg = completed_games[g_ptr]
            if cg["available_at_ts"] > cutoff_ts:
                break
            seas = int(cg["season"])
            if cur_season_active is None or seas > cur_season_active:
                # Re-solve end of prior season before rollover so prior_season_adjem is fresh!
                if cur_season_active is not None and obs_history:
                    lg_o_pre = (lg_ortg_sum / lg_ortg_cnt) if lg_ortg_cnt else 105.0
                    lg_p_pre = (lg_pace_sum / lg_pace_cnt) if lg_pace_cnt else 68.5
                    latest_ridge, latest_hca_eff = _solve_weighted_additive_ridge(
                        obs_history[-7500:],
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

            # Estimate possessions/ORtg cleanly if missing in raw table
            pace = cg["home_poss"] if pd.notna(cg.get("home_poss")) else (cg["away_poss"] if pd.notna(cg.get("away_poss")) else 68.5)
            pace = float(np.clip(pace, 52.0, 90.0))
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

            # Update Elo
            mov = math.log(abs(margin) + 1.0) * (2.2 / ((abs(he - ae) * 0.001) + 2.2))
            delta = 22.0 * max(0.5, mov) * (act_win_h - (1.0 / (1.0 + 10.0 ** (-((he + hca_e - ae) / 400.0)))))
            elo_w[hid] = he + delta
            elo_w[aid] = ae - delta

            # Update causal date-specific national baseline
            lg_ortg_sum += h_ortg + a_ortg
            lg_ortg_cnt += 2
            lg_pace_sum += pace
            lg_pace_cnt += 1

            # Update current-season games & Luck tracker
            cur_season_games[hid] = cur_season_games.get(hid, 0) + 1
            cur_season_games[aid] = cur_season_games.get(aid, 0) + 1
            luck_act_wins[hid] = luck_act_wins.get(hid, 0.0) + act_win_h
            luck_exp_wins[hid] = luck_exp_wins.get(hid, 0.0) + exp_win_h
            luck_games[hid] = luck_games.get(hid, 0) + 1
            luck_act_wins[aid] = luck_act_wins.get(aid, 0.0) + (1.0 - act_win_h)
            luck_exp_wins[aid] = luck_exp_wins.get(aid, 0.0) + (1.0 - exp_win_h)
            luck_games[aid] = luck_games.get(aid, 0) + 1

            # Update causal Four Factors EWMA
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

                # KenPom Site-Specific HCA components (non-neutral games only): Foul Advantage (FTr diff), TOV diff, margin
                if not neut:
                    site_h_ftr.setdefault(hid, []).append(hftr - aftr)
                    site_a_ftr.setdefault(aid, []).append(aftr - hftr)
                    if pd.notna(cg.get("home_tov")) and pd.notna(cg.get("away_tov")):
                        site_h_tov.setdefault(hid, []).append(float(cg["away_tov"]) - float(cg["home_tov"]))
                        site_a_tov.setdefault(aid, []).append(float(cg["home_tov"]) - float(cg["away_tov"]))
                    site_h_mgn.setdefault(hid, []).append(margin - (he - ae) / 26.0)
                    site_a_mgn.setdefault(aid, []).append((-margin) - (ae - he) / 26.0)

            obs_history.append(
                {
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
            )
            g_ptr += 1

        # Re-solve weighted additive Ridge causally every `resolve_every_days` days
        if obs_history and (
            last_solve_ts is None
            or (cutoff_ts - last_solve_ts) >= timedelta(days=resolve_every_days)
        ):
            lg_o_now = (lg_ortg_sum / lg_ortg_cnt) if lg_ortg_cnt else 105.0
            lg_p_now = (lg_pace_sum / lg_pace_cnt) if lg_pace_cnt else 68.5
            latest_ridge, latest_hca_eff = _solve_weighted_additive_ridge(
                obs_history[-7500:],
                as_of_ts=cutoff_ts,
                current_season=target_season,
                lg_ortg=lg_o_now,
                lg_pace=lg_p_now,
            )
            last_solve_ts = cutoff_ts

    def _shrunk_site_hca(hid: str, neut: bool) -> tuple[float, float, float]:
        if neut:
            return 0.0, 0.0, 0.0
        # Foul advantage (home FTr diff - road FTr diff) shrunk heavily toward 0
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

        # Smooth preseason-prior decay: w_prior = k / (k + n_cur_season_games)
        hg_cur = cur_season_games.get(hid, 0)
        ag_cur = cur_season_games.get(aid, 0)
        wh_p = prior_decay_k / (prior_decay_k + hg_cur)
        wa_p = prior_decay_k / (prior_decay_k + ag_cur)
        h_prior = prior_season_adjem.get(hid, 0.0)
        a_prior = prior_season_adjem.get(aid, 0.0)
        h_em_blended = (1.0 - wh_p) * hr["adj_em"] + wh_p * (0.5 * hr["adj_em"] + 0.5 * h_prior)
        a_em_blended = (1.0 - wa_p) * ar["adj_em"] + wa_p * (0.5 * ar["adj_em"] + 0.5 * a_prior)

        # Additive efficiency projection (KenPom methodology update!)
        exp_pace = float(np.clip(hr["adj_tempo"] + ar["adj_tempo"] - lg_p_now, 54.0, 86.0))
        h_exp_oe = hr["adj_oe"] + ar["adj_de"] - lg_o_now
        a_exp_oe = ar["adj_oe"] + hr["adj_de"] - lg_o_now
        site_hca_pts, ftr_hca, tov_hca = _shrunk_site_hca(hid, neut)

        kp_proj_h = (h_exp_oe * exp_pace / 100.0) + 0.5 * site_hca_pts
        kp_proj_a = (a_exp_oe * exp_pace / 100.0) - 0.5 * site_hca_pts
        kp_proj_margin = kp_proj_h - kp_proj_a
        kp_proj_total = kp_proj_h + kp_proj_a

        # Correlated-Gaussian Luck (actual win% - expected win%), shrunk by sample size
        h_lg = luck_games.get(hid, 0)
        a_lg = luck_games.get(aid, 0)
        h_luck = ((luck_act_wins.get(hid, 0.0) - luck_exp_wins.get(hid, 0.0)) / (h_lg + 8.0)) if h_lg else 0.0
        a_luck = ((luck_act_wins.get(aid, 0.0) - luck_exp_wins.get(aid, 0.0)) / (a_lg + 8.0)) if a_lg else 0.0

        extra_rows.append(
            {
                "kp_adj_em_diff": hr["adj_em"] - ar["adj_em"],
                "kp_blended_em_diff": h_em_blended - a_em_blended,
                "kp_prior_em_diff": h_prior - a_prior,
                "kp_adj_oe_diff": hr["adj_oe"] - ar["adj_oe"],
                "kp_adj_de_diff": ar["adj_de"] - hr["adj_de"],  # positive favors home defense
                "kp_exp_pace": exp_pace,
                "kp_proj_margin": kp_proj_margin,
                "kp_proj_total": kp_proj_total,
                "kp_site_hca_pts": site_hca_pts,
                "kp_ftr_hca": ftr_hca,
                "kp_tov_hca": tov_hca,
                "kp_luck_diff": h_luck - a_luck,
                "kp_ff_efg_diff": (ff_efg_o.get(hid, 50.0) - ff_efg_d.get(hid, 50.0))
                - (ff_efg_o.get(aid, 50.0) - ff_efg_d.get(aid, 50.0)),
                "kp_ff_tov_diff": (ff_tov_d.get(hid, 18.0) - ff_tov_o.get(hid, 18.0))
                - (ff_tov_d.get(aid, 18.0) - ff_tov_o.get(aid, 18.0)),
                "kp_ff_orb_diff": ff_orb_o.get(hid, 29.0) - ff_orb_o.get(aid, 29.0),
                "kp_ff_ftr_diff": ff_ftr_o.get(hid, 0.32) - ff_ftr_o.get(aid, 0.32),
                "kp_min_games": float(min(hg_cur, ag_cur)),
            }
        )

    extra_df = pd.DataFrame(extra_rows, index=base_df.index)
    return pd.concat([base_df, extra_df], axis=1)


FEATURE_COLS = [
    "kp_proj_margin",
    "kp_blended_em_diff",
    "kp_adj_em_diff",
    "kp_prior_em_diff",
    "kp_adj_oe_diff",
    "kp_adj_de_diff",
    "kp_site_hca_pts",
    "kp_ftr_hca",
    "kp_tov_hca",
    "kp_luck_diff",
    "kp_ff_efg_diff",
    "kp_ff_tov_diff",
    "kp_ff_orb_diff",
    "kp_ff_ftr_diff",
    "elo_diff_home",
    "net_rtg_diff_home",
    "rest_diff_home",
    "neutral_site",
    "is_conference_game",
]

TOTAL_COLS = [
    "kp_proj_total",
    "kp_exp_pace",
    "exp_pace",
    "exp_total_ewma",
    "kp_adj_oe_diff",
    "kp_adj_de_diff",
    "neutral_site",
    "is_conference_game",
]


def gemini_kenpom_method_fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Stacked Logistic + HistGradientBoosting + Ridge margin/total predictor on KenPom-method features."""
    X_tr = train_df[FEATURE_COLS].fillna(0.0).astype(float).to_numpy()
    X_te = test_df[FEATURE_COLS].fillna(0.0).astype(float).to_numpy()
    y_tr = train_df["outcome_home_win"].astype(int).to_numpy()

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # Pillar 1: Strongly regularized Logistic Regression (calibrated linear backbone)
    lr = LogisticRegression(C=0.20, max_iter=500)
    lr.fit(X_tr_s, y_tr)
    p_lr = lr.predict_proba(X_te_s)[:, 1]

    # Pillar 2: Shallow regularized HistGradientBoosting (captures non-linear interactions e.g. Luck x HCA)
    hgb = HistGradientBoostingClassifier(
        max_depth=3,
        max_leaf_nodes=10,
        learning_rate=0.03,
        max_iter=140,
        min_samples_leaf=60,
        l2_regularization=12.0,
        random_state=42,
    )
    hgb.fit(X_tr, y_tr)
    p_hgb = hgb.predict_proba(X_te)[:, 1]

    # Pillar 3: Margin-based Gaussian probability (KenPom FanMatch principle: win prob from predicted margin!)
    m_tr = train_df["actual_margin_home"].fillna(0.0).astype(float).to_numpy()
    m_reg = Ridge(alpha=35.0)
    m_reg.fit(X_tr_s, m_tr)
    pred_margin = m_reg.predict(X_te_s)
    tr_resid = m_tr - m_reg.predict(X_tr_s)
    sigma_m = float(np.clip(np.std(tr_resid), 9.0, 14.0))
    p_margin = np.array([_norm_cdf(float(m) / sigma_m) for m in pred_margin], dtype=float)

    # Stacked blend (0.45 Logistic + 0.35 Margin-Gaussian + 0.20 HGB)
    raw_prob = np.clip(0.45 * p_lr + 0.35 * p_margin + 0.20 * p_hgb, 0.01, 0.99)

    # Total regression
    Xt_tr = train_df[TOTAL_COLS].fillna(0.0).astype(float).to_numpy()
    Xt_te = test_df[TOTAL_COLS].fillna(0.0).astype(float).to_numpy()
    t_scaler = StandardScaler()
    Xt_tr_s = t_scaler.fit_transform(Xt_tr)
    Xt_te_s = t_scaler.transform(Xt_te)
    t_tr = train_df["actual_total_points"].fillna(142.0).astype(float).to_numpy()
    t_reg = Ridge(alpha=40.0)
    t_reg.fit(Xt_tr_s, t_tr)
    pred_total = t_reg.predict(Xt_te_s)

    pillar_std = np.std(np.vstack([p_lr, p_margin, p_hgb]), axis=0)
    return pd.DataFrame(
        {
            "game_id": test_df["game_id"].values,
            "raw_prob": raw_prob,
            "calibrated_prob": raw_prob,
            "pred_margin_home": pred_margin,
            "pred_total": pred_total,
            "uncertainty_std": np.clip(pillar_std, 0.015, 0.15),
        }
    )


def run_benchmark(lake_root: str | Path, output_json: str | Path | None = None, n_bootstrap: int = 300) -> dict[str, Any]:
    db = ResearchDatabase(lake_root)
    feats = build_kenpom_methodology_features(db, horizon_hours=6.0)
    final_df = feats[feats["is_final"] & feats["outcome_home_win"].notna()].copy()
    split = create_frozen_holdout_split(final_df, sport="NCAAB", holdout_fraction=0.20)
    dev_df = final_df[final_df["game_id"].isin(set(split.dev_game_ids))].copy()
    holdout_df = final_df[final_df["game_id"].isin(set(split.holdout_game_ids))].copy()

    # 1. Walk-forward on Dev split (compare Gemini KenPom-Method v1 vs Default Logistic Baseline!)
    wf_cand = chronological_walk_forward_predict(
        dev_df, gemini_kenpom_method_fit_predict, warmup_frac=0.45, n_folds=6
    )
    wf_base = chronological_walk_forward_predict(
        dev_df, default_logistic_ridge_model, warmup_frac=0.45, n_folds=6
    )

    cfg_hash = canonical_hash({"model": "gemini_ncaab_kenpom_method_v1", "features": FEATURE_COLS}, length=16)
    exp_id = "gemini_ncaab_kenpom_method_v1_dev"

    report_dev = evaluate_model_predictions(
        db,
        sport="NCAAB",
        experiment_id=exp_id,
        provider="gemini",
        model_version="gemini_ncaab_kenpom_method_v1",
        config_hash=cfg_hash,
        predictions_df=wf_cand,
        features_df=final_df,
        production_preds_df=wf_base,  # compares directly vs baseline logistic ridge!
        horizon_bucket="T-6h",
        split_name="walk_forward_dev",
        is_holdout=False,
        n_bootstrap=n_bootstrap,
        persist_to_db=False,
    )

    # 2. Strict out-of-sample Frozen Holdout evaluation (train strictly on dev_df, predict on holdout_df)
    ho_cand = gemini_kenpom_method_fit_predict(dev_df, holdout_df)
    ho_base = default_logistic_ridge_model(dev_df, holdout_df)
    report_ho = evaluate_model_predictions(
        db,
        sport="NCAAB",
        experiment_id="gemini_ncaab_kenpom_method_v1_holdout",
        provider="gemini",
        model_version="gemini_ncaab_kenpom_method_v1",
        config_hash=cfg_hash,
        predictions_df=ho_cand,
        features_df=final_df,
        production_preds_df=ho_base,
        horizon_bucket="T-6h",
        split_name="frozen_holdout",
        is_holdout=True,
        n_bootstrap=n_bootstrap,
        persist_to_db=False,
    )

    out = {
        "model_version": "gemini_ncaab_kenpom_method_v1",
        "config_hash": cfg_hash,
        "holdout_split": split.to_dict(),
        "dev_walk_forward": report_dev,
        "frozen_holdout": report_ho,
    }
    if output_json:
        p = Path(output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

    # Log experiment cleanly into shared registry
    try:
        reg = ResearchExperimentRegistry()
        reg.register_experiment(
            experiment_id=exp_id,
            provider="gemini",
            sport="NCAAB",
            model_version="gemini_ncaab_kenpom_method_v1",
            hypothesis="Leak-free KenPom-methodology challenger: date-specific baseline additive Ridge, expected-closeness weighting, FTr/TOV site HCA, smooth preseason prior decay, Luck regression.",
            config={"features": FEATURE_COLS, "total_features": TOTAL_COLS},
            data_snapshot_hash=split.manifest_hash,
        )
    except Exception:
        pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Gemini KenPom-Methodology NCAAB Challenger Benchmark")
    ap.add_argument("--lake-root", default=str(DEFAULT_LAKE_ROOT))
    ap.add_argument("--output-json", default="")
    ap.add_argument("--bootstrap", type=int, default=300)
    args = ap.parse_args()

    res = run_benchmark(args.lake_root, output_json=args.output_json or None, n_bootstrap=args.bootstrap)
    for split_k in ("dev_walk_forward", "frozen_holdout"):
        rep = res[split_k]
        cm = rep["candidate"]
        bm = rep["benchmarks"]
        print(f"\n=== {split_k.upper()} (N={cm['n_obs']}) ===")
        print(
            f"  Gemini KenPom-Method v1 : LL={cm['log_loss']:.5f} | Brier={cm['brier_score']:.5f} | "
            f"ECE={cm['ece']:.4f} | MarginMAE={cm['margin_mae']:.2f} | TotalMAE={cm['total_mae']:.2f}"
        )
        for bk in ("simple_elo", "existing_production_model", "closing_market_retrospective"):
            binfo = bm.get(bk) or {}
            bs = binfo.get("summary")
            ci = binfo.get("paired_bootstrap_vs_candidate") or {}
            if bs:
                lbl = "Default Logistic Base" if bk == "existing_production_model" else bk
                ll_ci = ci.get("log_loss_delta") or {}
                print(
                    f"  vs {lbl:26s}: LL={bs['log_loss']:.5f} (Δ={ll_ci.get('mean_delta', 0):+.5f}, "
                    f"p_better={ll_ci.get('p_candidate_better', 0):.3f}) | "
                    f"Brier={bs['brier_score']:.5f} | cov={binfo.get('coverage', cm['n_obs'])}"
                )


if __name__ == "__main__":
    main()
