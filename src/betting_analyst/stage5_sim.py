"""Stage 5: Vectorized Sport-Specific Monte Carlo Simulators (NFL, NBA, NHL) & Correlated SGP Engine."""

from __future__ import annotations

import random
import statistics
from typing import Iterable, Sequence

import numpy as np

from betting_analyst.stage1_odds import validate_sgp_legs


def simulate_normal_matchup(
    mean_home: float,
    mean_away: float,
    std_home: float,
    std_away: float,
    corr: float = 0.2,
    n_sims: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Simulate correlated home/away scoring outcomes for spreads, totals, and alt lines."""
    rng = random.Random(seed)
    home_wins = 0
    margins: list[float] = []
    totals: list[float] = []

    scale_corr = (1.0 - corr ** 2) ** 0.5
    for _ in range(n_sims):
        z1 = rng.gauss(0.0, 1.0)
        z2 = corr * z1 + scale_corr * rng.gauss(0.0, 1.0)
        h_score = max(0.0, mean_home + std_home * z1)
        a_score = max(0.0, mean_away + std_away * z2)
        if h_score > a_score:
            home_wins += 1
        margins.append(h_score - a_score)
        totals.append(h_score + a_score)

    return {
        "home_win_prob": round(home_wins / n_sims, 4),
        "mean_margin_home": round(statistics.mean(margins), 2),
        "mean_total": round(statistics.mean(totals), 2),
        "p90_total": round(sorted(totals)[int(0.9 * n_sims)], 2),
    }


def _evaluate_line_probs(
    margins: np.ndarray,
    totals: np.ndarray,
    home_scores: np.ndarray,
    away_scores: np.ndarray,
    spread_lines_home: Sequence[float] = (),
    total_lines: Sequence[float] = (),
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate cover/win, loss, and push probabilities for arbitrary spreads and totals.

    Convention: `spread_home` = -3.5 means home must win by 4+ (`margin + spread_home > 0`).
    """
    spreads_out: dict[str, dict[str, float]] = {}
    for line in spread_lines_home:
        adj = margins + line
        cover = float(np.mean(adj > 1e-9))
        push = float(np.mean(np.abs(adj) <= 1e-9))
        non_push = max(1e-9, 1.0 - push)
        spreads_out[f"{line:+.1f}"] = {
            "home_cover_prob": round(cover, 5),
            "away_cover_prob": round(1.0 - cover - push, 5),
            "push_prob": round(push, 5),
            "home_cover_no_push": round(cover / non_push, 5),
            "away_cover_no_push": round((1.0 - cover - push) / non_push, 5),
        }

    totals_out: dict[str, dict[str, float]] = {}
    for line in total_lines:
        diff = totals - line
        over = float(np.mean(diff > 1e-9))
        push = float(np.mean(np.abs(diff) <= 1e-9))
        non_push = max(1e-9, 1.0 - push)
        totals_out[f"{line:.1f}"] = {
            "over_prob": round(over, 5),
            "under_prob": round(1.0 - over - push, 5),
            "push_prob": round(push, 5),
            "over_no_push": round(over / non_push, 5),
            "under_no_push": round((1.0 - over - push) / non_push, 5),
        }

    return {
        "spreads": spreads_out,
        "totals": totals_out,
        "team_totals": {
            "home_mean": round(float(np.mean(home_scores)), 2),
            "away_mean": round(float(np.mean(away_scores)), 2),
            "home_p75": round(float(np.percentile(home_scores, 75)), 2),
            "away_p75": round(float(np.percentile(away_scores, 75)), 2),
        },
    }


def _snap_to_nfl_scores(raw_scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Generate realistic discrete NFL team scores (TDs=7/6/8, FGs=3, safeties=2) preserving mean/variance.

    Models each team's regulation score as discrete touchdowns + field goals matched to the
    continuous draw, capturing NFL key numbers (3, 7, 6, 10, 14, 17, 20, 21, 24, 27...).
    """
    clipped = np.clip(raw_scores, 0.0, 75.0)
    # Decompose continuous score into expected TD share (~74% of NFL points) & FG share (~26%)
    td_lambda = np.maximum(0.05, (clipped * 0.74) / 7.0)
    fg_lambda = np.maximum(0.05, (clipped * 0.26) / 3.0)
    # Blend continuous draw directly with discrete TD/FG rounding so we keep exact team variance
    n_tds = np.round(td_lambda + rng.normal(0.0, 0.35, size=clipped.shape)).clip(0, 10)
    rem = np.maximum(0.0, clipped - 7.0 * n_tds)
    n_fgs = np.round(rem / 3.0).clip(0, 8)
    scores = n_tds * 7.0 + n_fgs * 3.0
    # Missed XP / 2pt conversion / safety perturbations (~9% of team games shift by -1 or +1)
    xp_shift = rng.choice(np.array([-1.0, 0.0, 1.0]), size=clipped.shape, p=[0.06, 0.89, 0.05])
    scores = np.where(n_tds >= 1, np.maximum(0.0, scores + xp_shift), scores)
    return scores.astype(np.float64)


def simulate_nfl_game(
    mean_home: float,
    mean_away: float,
    std_home: float = 9.9,
    std_away: float = 9.9,
    corr: float = 0.12,
    spread_lines_home: Sequence[float] = (-7.0, -3.5, -3.0, -2.5, 0.0, 2.5, 3.0, 3.5, 7.0),
    total_lines: Sequence[float] = (38.5, 41.5, 44.5, 47.5, 50.5),
    n_sims: int = 25_000,
    seed: int = 42,
    df_t: float | None = 8.0,
) -> dict[str, object]:
    """Vectorized key-number-aware NFL Monte Carlo simulator with optional Student-t tails & OT resolution."""
    rng = np.random.default_rng(seed)
    z1 = rng.standard_normal(n_sims)
    z2 = corr * z1 + ((1.0 - corr ** 2) ** 0.5) * rng.standard_normal(n_sims)
    if df_t is not None and df_t > 2.5:
        # Correlated bivariate Student-t with exact unit variance via chi-square scaling
        chi2 = rng.chisquare(df_t, size=n_sims)
        scale_t = np.sqrt((df_t - 2.0) / np.maximum(1e-6, chi2))
        z1 = z1 * scale_t
        z2 = z2 * scale_t

    raw_h = mean_home + std_home * z1
    raw_a = mean_away + std_away * z2
    h_scores = _snap_to_nfl_scores(raw_h, rng)
    a_scores = _snap_to_nfl_scores(raw_a, rng)

    # Overtime resolution for regulation ties (~6% of NFL games)
    tied = h_scores == a_scores
    n_tied = int(np.sum(tied))
    if n_tied > 0:
        # Slight edge to stronger team in OT
        ot_home_prob = float(np.clip(0.5 + (mean_home - mean_away) * 0.015, 0.35, 0.65))
        # OT outcomes: ~55% TD (+6), ~41% FG (+3), ~4% tie (0)
        ot_pts = rng.choice(np.array([3.0, 6.0, 0.0]), size=n_tied, p=[0.41, 0.55, 0.04])
        ot_home_wins = rng.random(n_tied) < ot_home_prob
        h_scores[tied] += np.where(ot_home_wins, ot_pts, 0.0)
        a_scores[tied] += np.where(~ot_home_wins, ot_pts, 0.0)

    margins = h_scores - a_scores
    totals = h_scores + a_scores
    home_wins = float(np.mean(margins > 0))
    ties = float(np.mean(margins == 0))
    home_ml_no_tie = home_wins / max(1e-9, 1.0 - ties)

    lines = _evaluate_line_probs(margins, totals, h_scores, a_scores, spread_lines_home, total_lines)

    # Track NFL key-number exact-margin frequencies (3, 7, 6, 10, 14)
    abs_m = np.abs(margins)
    key_freq = {str(k): round(float(np.mean(abs_m == k)), 4) for k in (3, 7, 6, 4, 10, 14)}

    return {
        "sport": "NFL",
        "n_sims": n_sims,
        "home_win_prob": round(home_ml_no_tie, 5),
        "away_win_prob": round(1.0 - home_ml_no_tie, 5),
        "ot_rate": round(n_tied / n_sims, 4),
        "mean_home_score": round(float(np.mean(h_scores)), 2),
        "mean_away_score": round(float(np.mean(a_scores)), 2),
        "mean_margin_home": round(float(np.mean(margins)), 2),
        "mean_total": round(float(np.mean(totals)), 2),
        "key_number_freq": key_freq,
        **lines,
    }


def simulate_nba_game(
    mean_home: float,
    mean_away: float,
    projected_pace: float = 99.0,
    std_home: float = 11.97,
    std_away: float = 11.97,
    corr: float = 0.26,
    spread_lines_home: Sequence[float] = (-10.5, -7.5, -4.5, -2.5, 2.5, 4.5, 7.5, 10.5),
    total_lines: Sequence[float] = (210.5, 218.5, 224.5, 230.5, 238.5),
    n_sims: int = 25_000,
    seed: int = 42,
    extra_std_home: float = 0.0,
    extra_std_away: float = 0.0,
) -> dict[str, object]:
    """Vectorized pace-and-efficiency NBA Monte Carlo simulator with OT, calibrated OOS variance & GTD uncertainty."""
    rng = np.random.default_rng(seed)
    # Shared pace shock (~3.6 possessions std) creates natural positive score correlation
    pace_draw = np.clip(rng.normal(projected_pace, 3.6, size=n_sims), 82.0, 118.0)
    pace_ratio = pace_draw / max(1.0, projected_pace)

    # Combine base team scoring std with any stochastic Questionable-player availability std
    tot_std_h = (std_home ** 2 + max(0.0, extra_std_home) ** 2) ** 0.5
    tot_std_a = (std_away ** 2 + max(0.0, extra_std_away) ** 2) ** 0.5

    # Residual efficiency noise after accounting for pace variance
    # Variance from pace ≈ (mean * 3.6 / pace)^2; keep total team std aligned with tot_std_h/tot_std_a
    pace_std_h = mean_home * (3.6 / max(1.0, projected_pace))
    pace_std_a = mean_away * (3.6 / max(1.0, projected_pace))
    eff_std_h = max(4.0, (max(0.0, tot_std_h ** 2 - pace_std_h ** 2)) ** 0.5)
    eff_std_a = max(4.0, (max(0.0, tot_std_a ** 2 - pace_std_a ** 2)) ** 0.5)

    # Mild residual correlation for officiating/foul environment
    res_corr = max(0.0, min(0.5, corr - 0.14))
    z1 = rng.standard_normal(n_sims)
    z2 = res_corr * z1 + ((1.0 - res_corr ** 2) ** 0.5) * rng.standard_normal(n_sims)

    h_scores = np.round(np.maximum(65.0, mean_home * pace_ratio + eff_std_h * z1))
    a_scores = np.round(np.maximum(65.0, mean_away * pace_ratio + eff_std_a * z2))

    # Resolve NBA ties with realistic 5-minute overtime periods (can go to 2OT+)
    ot_mask = h_scores == a_scores
    ot_count = int(np.sum(ot_mask))
    for _ in range(4):
        tied = h_scores == a_scores
        k = int(np.sum(tied))
        if k == 0:
            break
        # 5 min ≈ 10.4% of 48-min regulation scoring
        ot_h = np.round(np.maximum(0.0, rng.normal(mean_home * 0.104, 3.3, size=k)))
        ot_a = np.round(np.maximum(0.0, rng.normal(mean_away * 0.104, 3.3, size=k)))
        h_scores[tied] += ot_h
        a_scores[tied] += ot_a
    # Break any ultra-rare 5OT ties
    still_tied = h_scores == a_scores
    if np.any(still_tied):
        h_scores[still_tied] += np.where(rng.random(int(np.sum(still_tied))) < 0.52, 2.0, 0.0)
        a_scores[still_tied] += np.where(h_scores[still_tied] == a_scores[still_tied], 2.0, 0.0)

    margins = h_scores - a_scores
    totals = h_scores + a_scores
    home_win_prob = float(np.mean(margins > 0))
    blowout_prob = float(np.mean(np.abs(margins) >= 15.0))

    lines = _evaluate_line_probs(margins, totals, h_scores, a_scores, spread_lines_home, total_lines)
    return {
        "sport": "NBA",
        "n_sims": n_sims,
        "home_win_prob": round(home_win_prob, 5),
        "away_win_prob": round(1.0 - home_win_prob, 5),
        "ot_rate": round(ot_count / n_sims, 4),
        "blowout_15plus_prob": round(blowout_prob, 4),
        "mean_home_score": round(float(np.mean(h_scores)), 2),
        "mean_away_score": round(float(np.mean(a_scores)), 2),
        "mean_margin_home": round(float(np.mean(margins)), 2),
        "mean_total": round(float(np.mean(totals)), 2),
        **lines,
    }


def simulate_ncaab_game(
    mean_home: float,
    mean_away: float,
    projected_pace: float = 68.5,
    std_home: float = 10.6,
    std_away: float = 10.6,
    pace_std: float = 3.4,
    corr: float = 0.22,
    ot_scale: float = 0.125,
    spread_lines_home: Sequence[float] = (-10.5, -6.5, -3.5, 3.5, 6.5, 10.5),
    total_lines: Sequence[float] = (132.5, 138.5, 144.5, 150.5),
    n_sims: int = 25_000,
    seed: int = 42,
) -> dict[str, object]:
    """Vectorized 40-min D1 college basketball pace-and-efficiency Monte Carlo simulator with 5-min OT."""
    rng = np.random.default_rng(seed)
    pace_draw = np.clip(rng.normal(projected_pace, pace_std, size=n_sims), 52.0, 88.0)
    pace_ratio = pace_draw / max(1.0, projected_pace)

    pace_std_h = mean_home * (pace_std / max(1.0, projected_pace))
    pace_std_a = mean_away * (pace_std / max(1.0, projected_pace))
    eff_std_h = max(4.0, (max(0.0, std_home ** 2 - pace_std_h ** 2)) ** 0.5)
    eff_std_a = max(4.0, (max(0.0, std_away ** 2 - pace_std_a ** 2)) ** 0.5)

    res_corr = max(0.0, min(0.5, corr - 0.12))
    z1 = rng.standard_normal(n_sims)
    z2 = res_corr * z1 + ((1.0 - res_corr ** 2) ** 0.5) * rng.standard_normal(n_sims)

    h_scores = np.round(np.maximum(32.0, mean_home * pace_ratio + eff_std_h * z1))
    a_scores = np.round(np.maximum(32.0, mean_away * pace_ratio + eff_std_a * z2))

    # Resolve 40-minute regulation ties with 5-minute OT periods (~12.5% of regulation)
    ot_count = int(np.sum(h_scores == a_scores))
    for _ in range(4):
        tied = h_scores == a_scores
        k = int(np.sum(tied))
        if k == 0:
            break
        ot_h = np.round(np.maximum(0.0, rng.normal(mean_home * ot_scale, 3.0, size=k)))
        ot_a = np.round(np.maximum(0.0, rng.normal(mean_away * ot_scale, 3.0, size=k)))
        h_scores[tied] += ot_h
        a_scores[tied] += ot_a
    still_tied = h_scores == a_scores
    if np.any(still_tied):
        h_scores[still_tied] += np.where(rng.random(int(np.sum(still_tied))) < 0.51, 2.0, 0.0)
        a_scores[still_tied] += np.where(h_scores[still_tied] == a_scores[still_tied], 2.0, 0.0)

    margins = h_scores - a_scores
    totals = h_scores + a_scores
    home_win_prob = float(np.mean(margins > 0))
    lines = _evaluate_line_probs(margins, totals, h_scores, a_scores, spread_lines_home, total_lines)
    return {
        "sport": "NCAAB",
        "n_sims": n_sims,
        "home_win_prob": round(home_win_prob, 5),
        "away_win_prob": round(1.0 - home_win_prob, 5),
        "ot_rate": round(ot_count / n_sims, 4),
        "mean_home_score": round(float(np.mean(h_scores)), 2),
        "mean_away_score": round(float(np.mean(a_scores)), 2),
        "mean_margin_home": round(float(np.mean(margins)), 2),
        "mean_total": round(float(np.mean(totals)), 2),
        **lines,
    }


def simulate_nhl_game(
    lambda_home_reg: float,
    lambda_away_reg: float,
    shared_pace_lambda: float = 0.35,
    total_lines: Sequence[float] = (5.0, 5.5, 6.0, 6.5, 7.0),
    puck_lines_home: Sequence[float] = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5),
    n_sims: int = 25_000,
    seed: int = 42,
    shared_log_sigma: float = 0.12,
    home_goalie_mixture: dict[str, float] | None = None,
    away_goalie_mixture: dict[str, float] | None = None,
) -> dict[str, object]:
    """Vectorized Overdispersed Bivariate Poisson NHL simulator with Goalie Mixture, ENG & 3v3 OT/SO.

    Accurately prices Moneyline, 60-min Regulation 3-way (Home/Draw/Away),
    Puck Lines (-1.5 / +1.5), and Totals (5.5 / 6.0 / 6.5).
    """
    rng = np.random.default_rng(seed)
    lam0 = max(0.0, min(shared_pace_lambda, 0.45 * min(lambda_home_reg, lambda_away_reg)))
    # Strip ~0.22 expected empty-net goals from regulation core before re-adding conditionally
    eng_offset = 0.11
    lam_h_base = max(0.25, lambda_home_reg - lam0 - eng_offset)
    lam_a_base = max(0.25, lambda_away_reg - lam0 - eng_offset)

    # Zero-mean goalie starter/backup mixture perturbation when starter is unconfirmed
    # (mean shift is already reflected in lambda_home_reg / lambda_away_reg; mixture widens tails)
    lam_h_vec = np.full(n_sims, lam_h_base, dtype=np.float64)
    lam_a_vec = np.full(n_sims, lam_a_base, dtype=np.float64)
    if away_goalie_mixture:
        st_g = float(away_goalie_mixture.get("starter_gsax", 0.0))
        bk_g = float(away_goalie_mixture.get("backup_gsax", 0.0))
        bk_p = float(np.clip(away_goalie_mixture.get("backup_prob", 0.0), 0.0, 1.0))
        if abs(st_g - bk_g) > 1e-4 and 0.0 < bk_p < 1.0:
            g_mean = (1.0 - bk_p) * st_g + bk_p * bk_g
            g_draw = np.where(rng.random(n_sims) < bk_p, bk_g, st_g)
            lam_h_vec = np.maximum(0.20, lam_h_vec - (g_draw - g_mean))
    if home_goalie_mixture:
        st_g = float(home_goalie_mixture.get("starter_gsax", 0.0))
        bk_g = float(home_goalie_mixture.get("backup_gsax", 0.0))
        bk_p = float(np.clip(home_goalie_mixture.get("backup_prob", 0.0), 0.0, 1.0))
        if abs(st_g - bk_g) > 1e-4 and 0.0 < bk_p < 1.0:
            g_mean = (1.0 - bk_p) * st_g + bk_p * bk_g
            g_draw = np.where(rng.random(n_sims) < bk_p, bk_g, st_g)
            lam_a_vec = np.maximum(0.20, lam_a_vec - (g_draw - g_mean))

    # Shared log-normal latent game-environment intensity (mean-preserving E[exp(u)] = 1)
    if shared_log_sigma > 1e-4:
        u_g = rng.normal(-0.5 * (shared_log_sigma ** 2), shared_log_sigma, size=n_sims)
        env_mult = np.exp(np.clip(u_g, -0.75, 0.75))
        lam_h_vec = np.maximum(0.20, lam_h_vec * env_mult)
        lam_a_vec = np.maximum(0.20, lam_a_vec * env_mult)

    shared = rng.poisson(lam0, size=n_sims)
    h_reg = shared + rng.poisson(lam_h_vec)
    a_reg = shared + rng.poisson(lam_a_vec)

    # Empty-Net Goal (ENG) modeling when leading by 1 or 2 goals in final ~2 minutes:
    # Leading team scores ENG ~31% when up by 1, ~18% when up by 2; trailing team scores 6v5 ~10%
    diff_pre_en = h_reg - a_reg
    u_en = rng.random(n_sims)
    # Home up 1 -> home ENG or away 6v5 equalizer
    home_up_1 = diff_pre_en == 1
    h_reg = np.where(home_up_1 & (u_en < 0.31), h_reg + 1, h_reg)
    a_reg = np.where(home_up_1 & (u_en >= 0.31) & (u_en < 0.41), a_reg + 1, a_reg)
    # Away up 1 -> away ENG or home 6v5 equalizer
    away_up_1 = diff_pre_en == -1
    a_reg = np.where(away_up_1 & (u_en < 0.31), a_reg + 1, a_reg)
    h_reg = np.where(away_up_1 & (u_en >= 0.31) & (u_en < 0.41), h_reg + 1, h_reg)
    # Up 2 -> occasional empty-netter
    h_reg = np.where((diff_pre_en == 2) & (u_en < 0.16), h_reg + 1, h_reg)
    a_reg = np.where((diff_pre_en == -2) & (u_en < 0.16), a_reg + 1, a_reg)

    # 60-minute regulation 3-way probabilities
    reg_home_win = float(np.mean(h_reg > a_reg))
    reg_draw = float(np.mean(h_reg == a_reg))
    reg_away_win = float(np.mean(h_reg < a_reg))

    # 3v3 Overtime + Shootout resolution (winner gets +1 final goal)
    h_final = h_reg.astype(np.float64).copy()
    a_final = a_reg.astype(np.float64).copy()
    tied = h_reg == a_reg
    n_tied = int(np.sum(tied))
    if n_tied > 0:
        # 3v3 OT + SO is closer to 50/50 than 5v5, with small edge to stronger team
        ot_home_prob = float(np.clip(0.5 + (lambda_home_reg - lambda_away_reg) * 0.08, 0.40, 0.60))
        home_ot_win = rng.random(n_tied) < ot_home_prob
        h_final[tied] += np.where(home_ot_win, 1.0, 0.0)
        a_final[tied] += np.where(~home_ot_win, 1.0, 0.0)

    margins = h_final - a_final
    totals = h_final + a_final
    home_ml = float(np.mean(margins > 0))
    lines = _evaluate_line_probs(margins, totals, h_final, a_final, puck_lines_home, total_lines)

    return {
        "sport": "NHL",
        "n_sims": n_sims,
        "home_win_prob": round(home_ml, 5),
        "away_win_prob": round(1.0 - home_ml, 5),
        "reg_home_win_prob": round(reg_home_win, 5),
        "reg_draw_prob": round(reg_draw, 5),
        "reg_away_win_prob": round(reg_away_win, 5),
        "ot_rate": round(reg_draw, 4),
        "mean_home_score": round(float(np.mean(h_final)), 2),
        "mean_away_score": round(float(np.mean(a_final)), 2),
        "mean_margin_home": round(float(np.mean(margins)), 3),
        "mean_total": round(float(np.mean(totals)), 2),
        **lines,
    }


def simulate_correlated_sgp(
    sport: str,
    leg_probs: Sequence[float],
    corr_matrix: Sequence[Sequence[float]],
    leg_tags: Iterable[str] = (),
    n_sims: int = 25_000,
    seed: int = 42,
) -> dict[str, object]:
    """Simulate a correlated Same-Game Parlay (SGP) via Gaussian Copula + SGP conflict check.

    Compares true correlated joint hit probability against naive independent product probability.
    """
    probs = np.asarray(leg_probs, dtype=np.float64)
    if probs.ndim != 1 or len(probs) < 2:
        raise ValueError("Need at least 2 legs for an SGP simulation.")
    if np.any((probs <= 0.0) | (probs >= 1.0)):
        raise ValueError("All leg probabilities must be strictly between 0 and 1.")

    corr = np.asarray(corr_matrix, dtype=np.float64)
    if corr.shape != (len(probs), len(probs)):
        raise ValueError("corr_matrix must be N x N matching leg_probs.")

    from scipy.stats import norm

    # Ensure PSD correlation matrix via Cholesky (with tiny jitter fallback)
    try:
        chol = np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 1e-6)
        corr_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
        d = np.sqrt(np.diag(corr_psd))
        corr_psd = corr_psd / np.outer(d, d)
        chol = np.linalg.cholesky(corr_psd)

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_sims, len(probs))) @ chol.T
    thresholds = norm.ppf(probs)
    hits = z < thresholds
    joint_prob = float(np.mean(np.all(hits, axis=1)))
    indep_prob = float(np.prod(probs))
    warnings = validate_sgp_legs(sport, leg_tags)

    return {
        "sport": sport.strip().upper(),
        "n_legs": len(probs),
        "independent_prob": round(indep_prob, 6),
        "correlated_prob": round(joint_prob, 6),
        "correlation_multiplier": round(joint_prob / max(1e-9, indep_prob), 4),
        "conflict_warnings": warnings,
    }
