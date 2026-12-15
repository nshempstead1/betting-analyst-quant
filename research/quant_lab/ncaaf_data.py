"""Leak-Free NCAAF (FBS College Football) Historical Data & Feature Pipeline for Quant Lab V2.

Downloads multi-season FBS college football results (regular season + bowls/CFP) from the
free public ESPN College Football Scoreboard API (`groups=80` = FBS) and builds strictly
pre-game chronological features (zero lookahead):

  - Chronological Elo with season-boundary regression toward 1500 & neutral-site HCA=0
  - Chronological opponent-adjusted Ridge ratings (offense/defense/margin) with Huber
    blowout damping and season-boundary decay
  - Pre-game EWMA & short-window points for/against/differential, Pythagorean luck,
    rest days, conference-game flag, and neutral-site bowl/CFP flag
  - Optional ESPN closing Vegas spread & total (recorded strictly for evaluation benchmarks,
    NEVER used as model input features)
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ESPN_NCAAF_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard"
    "?dates={season}&seasontype={seasontype}&week={week}&groups=80&limit=250"
)


def _fetch_week(season: int, seasontype: int, week: int, timeout: int = 12) -> list[dict[str, Any]]:
    url = ESPN_NCAAF_URL.format(season=season, seasontype=seasontype, week=week)
    req = urllib.request.Request(url, headers={"User-Agent": "QuantLabV2-Research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []

    rows: list[dict[str, Any]] = []
    for ev in payload.get("events") or []:
        comps = ev.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        status = (comp.get("status") or {}).get("type") or {}
        if not status.get("completed", False):
            continue
        teams = comp.get("competitors") or []
        home = next((t for t in teams if t.get("homeAway") == "home"), None)
        away = next((t for t in teams if t.get("homeAway") == "away"), None)
        if not home or not away:
            continue
        try:
            hs = float(home["score"])
            as_ = float(away["score"])
        except Exception:
            continue
        if hs == as_:
            continue

        dt_str = str(comp.get("date") or ev.get("date") or "")[:10]
        if len(dt_str) != 10:
            continue

        h_team = str((home.get("team") or {}).get("abbreviation") or (home.get("team") or {}).get("id") or "").upper()
        a_team = str((away.get("team") or {}).get("abbreviation") or (away.get("team") or {}).get("id") or "").upper()
        if not h_team or not a_team:
            continue

        h_conf = str((home.get("team") or {}).get("conferenceId") or "")
        a_conf = str((away.get("team") or {}).get("conferenceId") or "")

        # Optional closing Vegas line (strictly benchmark metadata, never a model feature)
        spread_home = np.nan
        total_line = np.nan
        odds_list = comp.get("odds") or []
        if odds_list and isinstance(odds_list[0], dict):
            o0 = odds_list[0]
            if o0.get("overUnder") is not None:
                try:
                    total_line = float(o0["overUnder"])
                except Exception:
                    pass
            if o0.get("spread") is not None:
                try:
                    spread_home = float(o0["spread"])
                except Exception:
                    pass

        rows.append(
            {
                "game_id": f"{season}_{seasontype}_{week:02d}_{ev.get('id')}",
                "season": int(season),
                "week": int(week if seasontype == 2 else 16 + week),
                "is_postseason": int(seasontype == 3),
                "game_date": dt_str,
                "home_team": h_team,
                "away_team": a_team,
                "home_score": hs,
                "away_score": as_,
                "home_win": int(hs > as_),
                "margin_home": hs - as_,
                "total_points": hs + as_,
                "neutral_site": int(bool(comp.get("neutralSite", False))),
                "is_conference_game": int(bool(comp.get("conferenceCompetition", False)) or (bool(h_conf) and h_conf == a_conf)),
                "market_spread_home": spread_home,
                "market_total": total_line,
            }
        )
    return rows


def fetch_raw_ncaaf_games(seasons: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026), max_workers: int = 8) -> pd.DataFrame:
    """Download completed FBS games across multiple seasons from free ESPN Scoreboard API."""
    jobs: list[tuple[int, int, int]] = []
    for s in seasons:
        for w in range(1, 17):
            jobs.append((s, 2, w))  # regular season + conference championships
        jobs.append((s, 3, 1))      # bowls / CFP

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch_week, s, st, w) for s, st, w in jobs]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    if not all_rows:
        raise RuntimeError("No completed NCAAF games returned from ESPN API.")
    df = pd.DataFrame(all_rows).drop_duplicates(subset=["game_id"]).sort_values(["game_date", "game_id"]).reset_index(drop=True)
    return df


def _fit_chronological_ridge(
    history: list[tuple[str, str, float, float, int, float]],
    teams: list[str],
    lam: float = 18.0,
) -> tuple[dict[str, float], dict[str, float], float, float]:
    """Fit opponent-adjusted offensive & defensive Ridge ratings strictly on prior games."""
    if len(history) < 40 or len(teams) < 10:
        return {}, {}, 26.5, 2.8
    idx = {t: i for i, t in enumerate(teams)}
    n_t = len(teams)
    # Solve offense/defense ratings jointly with damped score targets
    n_g = len(history)
    X = np.zeros((2 * n_g, 2 * n_t + 2), dtype=np.float64)
    y = np.zeros(2 * n_g, dtype=np.float64)
    w_vec = np.zeros(2 * n_g, dtype=np.float64)

    for k, (ht, at, hs, as_, neu, wt) in enumerate(history):
        hi = idx.get(ht)
        ai = idx.get(at)
        if hi is None or ai is None:
            continue
        # Huber-style blowout damping on extreme CFB scorelines (cap margin distortion at 28 pts)
        tot = hs + as_
        raw_m = hs - as_
        damp_m = math.copysign(min(abs(raw_m), 28.0) + 0.25 * max(0.0, abs(raw_m) - 28.0), raw_m)
        dh = max(0.0, 0.5 * (tot + damp_m))
        da = max(0.0, 0.5 * (tot - damp_m))
        hca_val = 0.0 if neu else 0.5

        r0 = 2 * k
        X[r0, hi] = 1.0
        X[r0, n_t + ai] = 1.0
        X[r0, 2 * n_t] = 1.0
        X[r0, 2 * n_t + 1] = hca_val
        y[r0] = dh
        w_vec[r0] = wt

        r1 = 2 * k + 1
        X[r1, ai] = 1.0
        X[r1, n_t + hi] = 1.0
        X[r1, 2 * n_t] = 1.0
        X[r1, 2 * n_t + 1] = -hca_val
        y[r1] = da
        w_vec[r1] = wt

    sw = np.sqrt(np.maximum(w_vec, 1e-6))
    Xw = X * sw[:, None]
    yw = y * sw
    A = Xw.T @ Xw
    reg = np.full(2 * n_t + 2, lam, dtype=np.float64)
    reg[2 * n_t] = 1e-3      # intercept unpenalized
    reg[2 * n_t + 1] = 2.0   # gentle HCA prior
    A[np.diag_indices_from(A)] += reg
    b = Xw.T @ yw
    try:
        beta = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(A, b, rcond=None)[0]

    off_map = {t: float(beta[i]) for t, i in idx.items()}
    def_map = {t: float(beta[n_t + i]) for t, i in idx.items()}
    base_pts = float(np.clip(beta[2 * n_t], 18.0, 36.0))
    hca_pts = float(np.clip(beta[2 * n_t + 1], 0.5, 5.5))
    return off_map, def_map, base_pts, hca_pts


def build_leak_free_ncaaf_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly pre-game chronological Elo, Ridge, EWMA, rest & Pythagorean luck features."""
    work = raw_df.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()

    elo: dict[str, float] = {}
    games_played: dict[str, int] = {}
    wins: dict[str, int] = {}
    pts_for_sum: dict[str, float] = {}
    pts_ag_sum: dict[str, float] = {}
    ewma_pf: dict[str, float] = {}
    ewma_pa: dict[str, float] = {}
    short_diff: dict[str, float] = {}
    last_date: dict[str, pd.Timestamp] = {}

    ridge_history: list[tuple[str, str, float, float, int, float]] = []
    off_r: dict[str, float] = {}
    def_r: dict[str, float] = {}
    base_r = 26.5
    hca_r = 2.8

    cur_season: int | None = None
    last_ridge_refit = -999
    feats: list[dict[str, float]] = []

    for i, row in work.iterrows():
        season = int(row["season"])
        if cur_season is not None and season != cur_season:
            # Season-boundary regression (strictly between seasons, zero leakage)
            for t in list(elo.keys()):
                elo[t] = 0.65 * elo[t] + 0.35 * 1500.0
            # Decay prior-season ridge history weights
            ridge_history = [(h, a, hs, as_, neu, wt * 0.45) for h, a, hs, as_, neu, wt in ridge_history[-1600:]]
            last_ridge_refit = -999
        cur_season = season

        ht = str(row["home_team"])
        at = str(row["away_team"])
        neu = int(row["neutral_site"])
        gdate = pd.Timestamp(row["game_date"])

        # Periodic chronological Ridge refit (strictly using games < i)
        if i - last_ridge_refit >= 45 and len(ridge_history) >= 40:
            teams_seen = sorted({h for h, *_ in ridge_history} | {a for _, a, *_ in ridge_history})
            off_r, def_r, base_r, hca_r = _fit_chronological_ridge(ridge_history[-1400:], teams_seen, lam=18.0)
            last_ridge_refit = i

        he = elo.get(ht, 1500.0)
        ae = elo.get(at, 1500.0)
        hca_elo = 0.0 if neu else 58.0  # ~2.6 pts college HCA
        ediff = (he + hca_elo) - ae
        eprob = 1.0 / (1.0 + 10.0 ** (-ediff / 400.0))
        emargin = ediff / 22.0

        h_gp = games_played.get(ht, 0)
        a_gp = games_played.get(at, 0)
        h_wp = wins.get(ht, 0) / h_gp if h_gp > 0 else 0.5
        a_wp = wins.get(at, 0) / a_gp if a_gp > 0 else 0.5

        h_pfa = pts_for_sum.get(ht, 0.0) / h_gp if h_gp > 0 else 26.5
        h_paa = pts_ag_sum.get(ht, 0.0) / h_gp if h_gp > 0 else 26.5
        a_pfa = pts_for_sum.get(at, 0.0) / a_gp if a_gp > 0 else 26.5
        a_paa = pts_ag_sum.get(at, 0.0) / a_gp if a_gp > 0 else 26.5

        # Pythagorean expected win% (exponent 2.37 for football) & luck
        h_pyth = (max(h_pfa, 1.0) ** 2.37) / (max(h_pfa, 1.0) ** 2.37 + max(h_paa, 1.0) ** 2.37)
        a_pyth = (max(a_pfa, 1.0) ** 2.37) / (max(a_pfa, 1.0) ** 2.37 + max(a_paa, 1.0) ** 2.37)

        h_rest = min(21.0, float((gdate - last_date[ht]).days)) if ht in last_date else 7.0
        a_rest = min(21.0, float((gdate - last_date[at]).days)) if at in last_date else 7.0

        h_ew_pf = ewma_pf.get(ht, 26.5)
        h_ew_pa = ewma_pa.get(ht, 26.5)
        a_ew_pf = ewma_pf.get(at, 26.5)
        a_ew_pa = ewma_pa.get(at, 26.5)

        h_sh_d = short_diff.get(ht, 0.0)
        a_sh_d = short_diff.get(at, 0.0)

        h_hca_r = 0.0 if neu else 0.5 * hca_r
        rh_exp = max(6.0, base_r + off_r.get(ht, 0.0) + def_r.get(at, 0.0) + h_hca_r)
        ra_exp = max(6.0, base_r + off_r.get(at, 0.0) + def_r.get(ht, 0.0) - h_hca_r)

        feats.append(
            {
                "home_prior_games": h_gp,
                "away_prior_games": a_gp,
                "home_prior_win_pct": h_wp,
                "away_prior_win_pct": a_wp,
                "home_rest_days": h_rest,
                "away_rest_days": a_rest,
                "rest_diff_home": h_rest - a_rest,
                "home_pts_for_avg": h_pfa,
                "home_pts_against_avg": h_paa,
                "home_pts_diff_avg": h_pfa - h_paa,
                "away_pts_for_avg": a_pfa,
                "away_pts_against_avg": a_paa,
                "away_pts_diff_avg": a_pfa - a_paa,
                "home_pts_for_ewma": h_ew_pf,
                "home_pts_against_ewma": h_ew_pa,
                "home_pts_diff_ewma": h_ew_pf - h_ew_pa,
                "away_pts_for_ewma": a_ew_pf,
                "away_pts_against_ewma": a_ew_pa,
                "away_pts_diff_ewma": a_ew_pf - a_ew_pa,
                "pts_diff_ewma_edge_home": (h_ew_pf - h_ew_pa) - (a_ew_pf - a_ew_pa),
                "home_pts_diff_short": h_sh_d,
                "away_pts_diff_short": a_sh_d,
                "short_diff_edge_home": h_sh_d - a_sh_d,
                "home_pyth_luck_pre": h_wp - h_pyth,
                "away_pyth_luck_pre": a_wp - a_pyth,
                "pyth_luck_diff_home": (h_wp - h_pyth) - (a_wp - a_pyth),
                "elo_home_pre": he,
                "elo_away_pre": ae,
                "elo_diff_home": ediff,
                "elo_prob_home": eprob,
                "elo_margin_home": emargin,
                "ridge_home_exp": rh_exp,
                "ridge_away_exp": ra_exp,
                "ridge_margin_home": rh_exp - ra_exp,
                "ridge_total_exp": rh_exp + ra_exp,
                "ridge_net_diff": (off_r.get(ht, 0.0) - def_r.get(ht, 0.0)) - (off_r.get(at, 0.0) - def_r.get(at, 0.0)),
            }
        )

        # --- POST-GAME STATE UPDATE (strictly AFTER recording pre-game features) ---
        hs = float(row["home_score"])
        as_ = float(row["away_score"])
        hwin = float(row["home_win"])
        margin = hs - as_
        # MOV-adjusted Elo update (FiveThirtyEight log-margin dampening)
        mov_mult = math.log(abs(margin) + 1.0) * (2.2 / ((abs(ediff) * 0.001) + 2.2))
        k_elo = 24.0 * mov_mult
        delta = k_elo * (hwin - eprob)
        elo[ht] = he + delta
        elo[at] = ae - delta

        games_played[ht] = h_gp + 1
        games_played[at] = a_gp + 1
        wins[ht] = wins.get(ht, 0) + int(hwin)
        wins[at] = wins.get(at, 0) + int(1.0 - hwin)
        pts_for_sum[ht] = pts_for_sum.get(ht, 0.0) + hs
        pts_ag_sum[ht] = pts_ag_sum.get(ht, 0.0) + as_
        pts_for_sum[at] = pts_for_sum.get(at, 0.0) + as_
        pts_ag_sum[at] = pts_ag_sum.get(at, 0.0) + hs

        a_long = 0.24
        a_short = 0.45
        ewma_pf[ht] = hs if h_gp == 0 else (a_long * hs + (1 - a_long) * h_ew_pf)
        ewma_pa[ht] = as_ if h_gp == 0 else (a_long * as_ + (1 - a_long) * h_ew_pa)
        ewma_pf[at] = as_ if a_gp == 0 else (a_long * as_ + (1 - a_long) * a_ew_pf)
        ewma_pa[at] = hs if a_gp == 0 else (a_long * hs + (1 - a_long) * a_ew_pa)
        short_diff[ht] = margin if h_gp == 0 else (a_short * margin + (1 - a_short) * h_sh_d)
        short_diff[at] = -margin if a_gp == 0 else (a_short * (-margin) + (1 - a_short) * a_sh_d)

        last_date[ht] = gdate
        last_date[at] = gdate
        ridge_history.append((ht, at, hs, as_, neu, 1.0))

    feat_df = pd.DataFrame(feats)
    return pd.concat([work.reset_index(drop=True), feat_df], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free NCAAF FBS historical CSV for Quant Lab V2.")
    parser.add_argument("--out", type=Path, required=True, help="Output CSV path (e.g. ncaaf_games.csv)")
    parser.add_argument("--seasons", type=str, default="2022,2023,2024,2025,2026")
    args = parser.parse_args()

    seasons = tuple(int(s.strip()) for s in args.seasons.split(",") if s.strip())
    t0 = time.monotonic()
    raw = fetch_raw_ncaaf_games(seasons=seasons)
    full = build_leak_free_ncaaf_features(raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(args.out, index=False)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "rows": len(full),
                "seasons": sorted(full["season"].unique().tolist()),
                "date_range": [str(full["game_date"].min()), str(full["game_date"].max())],
                "with_spread": int(full["market_spread_home"].notna().sum()),
                "elapsed_sec": round(time.monotonic() - t0, 1),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
