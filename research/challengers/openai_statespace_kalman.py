"""OpenAI / Codex Challenger Architecture — Dynamic 2D Multivariate Kalman State-Space Model.

Mathematical design (completely independent of ConfigurableEnsemble, sklearn, and batch Ridge):
1. Pure sequential state-space model with per-team 2D latent state vector theta_i = [off_i, def_i]^T
   and full 2x2 team covariance matrix P_i (explicit offense-defense uncertainty & correlation).
2. Dynamic global home-field advantage state hca_t with its own posterior variance, updated
   online on non-neutral games.
3. Time-varying process noise proportional to calendar days elapsed between games, plus explicit
   offseason regime-transition mean reversion (theta <- phi * theta, P <- phi^2 * P + Q_season).
4. Robust Huber-damped innovation updates so extreme blowouts do not corrupt latent team strength.
5. Strictly causal O(N) whole-date-batched prediction BEFORE observation update (guaranteed zero
   same-day or future leakage — modifying any future row cannot alter any earlier prediction).
6. Dynamic predictive variance scaling directly with team posterior covariance P_i + P_j + P_hca.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


STATE_SPACE_PARAMS: dict[str, dict[str, float]] = {
    "NFL": {
        "obs_score_var": 96.0,
        "init_var": 28.0,
        "q_per_day": 0.045,
        "q_game": 0.45,
        "season_carry": 0.68,
        "season_q": 14.0,
        "init_hca": 1.8,
        "hca_var": 1.2,
        "hca_q_per_game": 0.002,
        "init_mu": 22.5,
        "mu_lr": 0.006,
        "huber_k": 24.0,
        "score_corr": -0.05,
        "rest_coef": 0.16,
    },
    "NBA": {
        "obs_score_var": 118.0,
        "init_var": 32.0,
        "q_per_day": 0.06,
        "q_game": 0.35,
        "season_carry": 0.72,
        "season_q": 12.0,
        "init_hca": 2.4,
        "hca_var": 1.0,
        "hca_q_per_game": 0.001,
        "init_mu": 112.5,
        "mu_lr": 0.005,
        "huber_k": 22.0,
        "score_corr": 0.22,
        "rest_coef": 0.48,
    },
    "NHL": {
        "obs_score_var": 2.65,
        "init_var": 0.35,
        "q_per_day": 0.0012,
        "q_game": 0.008,
        "season_carry": 0.65,
        "season_q": 0.18,
        "init_hca": 0.22,
        "hca_var": 0.08,
        "hca_q_per_game": 0.0001,
        "init_mu": 3.05,
        "mu_lr": 0.004,
        "huber_k": 4.0,
        "score_corr": 0.04,
        "rest_coef": 0.06,
    },
    "NCAAB": {
        "obs_score_var": 98.0,
        "init_var": 56.0,
        "q_per_day": 0.055,
        "q_game": 0.42,
        "season_carry": 0.60,
        "season_q": 26.0,
        "init_hca": 3.4,
        "hca_var": 1.2,
        "hca_q_per_game": 0.001,
        "init_mu": 72.5,
        "mu_lr": 0.004,
        "huber_k": 20.0,
        "score_corr": 0.18,
        "rest_coef": 0.10,
    },
    "NCAAF": {
        "obs_score_var": 136.0,
        "init_var": 72.0,
        "q_per_day": 0.06,
        "q_game": 0.65,
        "season_carry": 0.64,
        "season_q": 30.0,
        "init_hca": 2.6,
        "hca_var": 1.5,
        "hca_q_per_game": 0.002,
        "init_mu": 28.0,
        "mu_lr": 0.005,
        "huber_k": 28.0,
        "score_corr": 0.06,
        "rest_coef": 0.14,
    },
}


def _clip_prob(p: float, eps: float = 1e-4) -> float:
    return float(min(1.0 - eps, max(eps, p)))


def _parse_date_col(df: pd.DataFrame) -> pd.Series:
    for col in ("game_date", "date", "event_date"):
        if col in df.columns:
            return pd.to_datetime(df[col], errors="coerce").dt.strftime("%Y-%m-%d")
    raise ValueError("Dataset missing game_date/date column")


def _huber_damp(val: float, k: float) -> float:
    if abs(val) <= k:
        return val
    return math.copysign(k + 0.30 * (abs(val) - k), val)


class OpenAIStateSpaceModel:
    """Antigravity-developed Sequential 2D Multivariate Kalman State-Space Research Baseline.

    NOTE: Built internally by Antigravity during the 2026-12-22 independent audit as a
    mathematically differentiated reference baseline — NOT an independent Codex submission.
    """

    provider = "antigravity_research_baseline"
    developer = "antigravity"
    is_independent_provider_submission = False
    architecture = "dynamic_2d_kalman_statespace"

    def __init__(self, sport: str, *, params: dict[str, float] | None = None) -> None:
        self.sport = sport.strip().upper()
        base = dict(STATE_SPACE_PARAMS.get(self.sport, STATE_SPACE_PARAMS["NCAAB"]))
        if params:
            base.update(params)
        self.p = base
        self.model_version = f"ag_baseline_statespace_kalman_{self.sport.lower()}_v1"
        self.reset()

    def reset(self) -> None:
        self.theta: dict[str, np.ndarray] = {}  # team -> [off, def]
        self.cov: dict[str, np.ndarray] = {}  # team -> 2x2 matrix
        self.last_date: dict[str, pd.Timestamp] = {}
        self.last_season: dict[str, Any] = {}
        self.games_played: dict[str, int] = {}
        self.hca_mean: float = float(self.p["init_hca"])
        self.hca_var: float = float(self.p["hca_var"])
        self.mu_score: float = float(self.p["init_mu"])
        self.margin_res_var: float = 2.0 * float(self.p["obs_score_var"]) * (1.0 - float(self.p["score_corr"]))
        self.total_res_var: float = 2.0 * float(self.p["obs_score_var"]) * (1.0 + float(self.p["score_corr"]))

    def _ensure_team(self, team: str) -> None:
        if team not in self.theta:
            iv = float(self.p["init_var"])
            self.theta[team] = np.zeros(2, dtype=float)
            self.cov[team] = np.array([[iv, 0.0], [0.0, iv]], dtype=float)
            self.games_played[team] = 0

    def _propagate_state(self, team: str, dt: pd.Timestamp, season: Any) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute time-propagated prior state WITHOUT mutating self (pure pregame query)."""
        self._ensure_team(team)
        th = self.theta[team].copy()
        P = self.cov[team].copy()
        rest_days = 4.0
        if team in self.last_date and pd.notna(dt):
            gap = max(0.0, float((dt - self.last_date[team]).days))
            rest_days = float(np.clip(gap, 1.0, 10.0))
            if season is not None and team in self.last_season and self.last_season[team] != season:
                phi = float(self.p["season_carry"])
                sq = float(self.p["season_q"])
                th = phi * th
                P = (phi * phi) * P + np.array([[sq, 0.0], [0.0, sq]], dtype=float)
            else:
                q_add = float(self.p["q_per_day"]) * min(gap, 30.0) + float(self.p["q_game"])
                P = P + np.array([[q_add, 0.0], [0.0, q_add]], dtype=float)
        return th, P, rest_days

    def predict_game_state(
        self,
        home_team: str,
        away_team: str,
        dt: pd.Timestamp,
        *,
        season: Any = None,
        neutral_site: bool = False,
        spread_home_line: float | None = None,
        total_line: float | None = None,
    ) -> dict[str, Any]:
        th_h, P_h, rest_h = self._propagate_state(home_team, dt, season)
        th_a, P_a, rest_a = self._propagate_state(away_team, dt, season)

        hca_flag = 0.0 if neutral_site else 1.0
        rest_adj = float(self.p["rest_coef"]) * float(np.clip(rest_h - rest_a, -4.0, 4.0))

        exp_home = max(0.3, self.mu_score + th_h[0] + th_a[1] + 0.5 * hca_flag * self.hca_mean + 0.5 * rest_adj)
        exp_away = max(0.3, self.mu_score + th_a[0] + th_h[1] - 0.5 * hca_flag * self.hca_mean - 0.5 * rest_adj)
        exp_margin = exp_home - exp_away
        exp_total = exp_home + exp_away

        # Exact dynamic state covariance projection onto margin = (off_h - def_h) - (off_a - def_a) + hca
        # and total = (off_h + def_h) + (off_a + def_a)
        v_m_vec = np.array([1.0, -1.0])
        v_t_vec = np.array([1.0, 1.0])
        state_var_m = float(v_m_vec @ P_h @ v_m_vec + v_m_vec @ P_a @ v_m_vec + hca_flag * self.hca_var)
        state_var_t = float(v_t_vec @ P_h @ v_t_vec + v_t_vec @ P_a @ v_t_vec)

        pred_margin_sd = math.sqrt(max(self.margin_res_var + state_var_m, 0.5))
        pred_total_sd = math.sqrt(max(self.total_res_var + state_var_t, 0.5))

        if self.sport == "NHL":
            # Dynamic-uncertainty Poisson-Normal mixture approximation (exact Skellam + variance inflation)
            lam_h = float(np.clip(exp_home, 1.2, 6.0))
            lam_a = float(np.clip(exp_away, 1.2, 6.0))
            k = np.arange(0, 14)
            mat = np.outer(stats.poisson.pmf(k, lam_h), stats.poisson.pmf(k, lam_a))
            p_reg_h = float(np.tril(mat, k=-1).sum())
            p_tie = float(np.trace(mat))
            # Shrink extreme OT probabilities when state uncertainty is high
            unc_scale = math.sqrt(max(1.0, (self.margin_res_var + state_var_m) / max(self.margin_res_var, 0.5)))
            p_ot_h = float(stats.norm.cdf(exp_margin / (2.0 * unc_scale)))
            p_home = _clip_prob(p_reg_h + p_tie * p_ot_h)
        else:
            p_home = _clip_prob(float(stats.norm.cdf(exp_margin / pred_margin_sd)))

        p_home_cover: float | None = None
        if spread_home_line is not None and np.isfinite(spread_home_line):
            p_home_cover = _clip_prob(float(stats.norm.cdf((exp_margin + float(spread_home_line)) / pred_margin_sd)))

        p_over: float | None = None
        if total_line is not None and np.isfinite(total_line):
            p_over = _clip_prob(float(1.0 - stats.norm.cdf((float(total_line) - exp_total) / pred_total_sd)))

        return {
            "p_home": p_home,
            "pred_margin": exp_margin,
            "pred_total": exp_total,
            "exp_home": exp_home,
            "exp_away": exp_away,
            "pred_margin_sd": pred_margin_sd,
            "pred_total_sd": pred_total_sd,
            "state_var_margin": state_var_m,
            "p_home_cover": p_home_cover,
            "p_over": p_over,
        }

    def _update_after_game(
        self,
        home_team: str,
        away_team: str,
        home_score: float,
        away_score: float,
        dt: pd.Timestamp,
        *,
        season: Any = None,
        neutral_site: bool = False,
    ) -> None:
        """Exact sequential 2-observation Kalman update on (home_score, away_score)."""
        th_h, P_h, _ = self._propagate_state(home_team, dt, season)
        th_a, P_a, _ = self._propagate_state(away_team, dt, season)
        hca_flag = 0.0 if neutral_site else 1.0

        # Joint state vector s = [off_h, def_h, off_a, def_a, hca]^T (5x1)
        s = np.array([th_h[0], th_h[1], th_a[0], th_a[1], self.hca_mean], dtype=float)
        P = np.zeros((5, 5), dtype=float)
        P[0:2, 0:2] = P_h
        P[2:4, 2:4] = P_a
        P[4, 4] = self.hca_var + float(self.p["hca_q_per_game"])

        # Observation matrix H for [home_score - mu, away_score - mu]^T
        H = np.array([
            [1.0, 0.0, 0.0, 1.0, 0.5 * hca_flag],
            [0.0, 1.0, 1.0, 0.0, -0.5 * hca_flag],
        ], dtype=float)

        obs_v = float(self.p["obs_score_var"])
        rho = float(self.p["score_corr"])
        R = np.array([[obs_v, rho * obs_v], [rho * obs_v, obs_v]], dtype=float)

        y_obs = np.array([home_score - self.mu_score, away_score - self.mu_score], dtype=float)
        y_pred = H @ s
        innov = y_obs - y_pred

        # Huber-damped innovation to prevent single blowout from exploding state
        hk = float(self.p["huber_k"])
        innov_damped = np.array([_huber_damp(float(innov[0]), hk), _huber_damp(float(innov[1]), hk)], dtype=float)

        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        s_new = s + K @ innov_damped
        I5 = np.eye(5)
        IKH = I5 - K @ H
        # Joseph form for guaranteed PSD covariance stability
        P_new = IKH @ P @ IKH.T + K @ R @ K.T

        self.theta[home_team] = s_new[0:2]
        self.theta[away_team] = s_new[2:4]
        self.cov[home_team] = 0.5 * (P_new[0:2, 0:2] + P_new[0:2, 0:2].T)
        self.cov[away_team] = 0.5 * (P_new[2:4, 2:4] + P_new[2:4, 2:4].T)
        self.hca_mean = float(s_new[4])
        self.hca_var = float(max(0.02, P_new[4, 4]))

        # Online EWMA update of league mean and empirical residual variances (strictly causal)
        lr = float(self.p["mu_lr"])
        self.mu_score = (1.0 - lr) * self.mu_score + lr * 0.5 * (home_score + away_score)
        raw_m_err = (home_score - away_score) - float(y_pred[0] - y_pred[1])
        raw_t_err = (home_score + away_score) - float(2.0 * self.mu_score + y_pred[0] + y_pred[1])
        self.margin_res_var = 0.992 * self.margin_res_var + 0.008 * min(raw_m_err * raw_m_err, 4.0 * self.margin_res_var)
        self.total_res_var = 0.992 * self.total_res_var + 0.008 * min(raw_t_err * raw_t_err, 4.0 * self.total_res_var)

        self.last_date[home_team] = dt
        self.last_date[away_team] = dt
        self.last_season[home_team] = season
        self.last_season[away_team] = season
        self.games_played[home_team] = self.games_played.get(home_team, 0) + 1
        self.games_played[away_team] = self.games_played.get(away_team, 0) + 1

    def run_walk_forward(
        self,
        df: pd.DataFrame,
        *,
        warmup_frac: float = 0.45,
        min_prior_games: int = 4,
    ) -> pd.DataFrame:
        """Strictly whole-date-batched causal sequential walk-forward evaluation."""
        self.reset()
        work = df.copy()
        work["_date_key"] = _parse_date_col(work)
        work["_dt"] = pd.to_datetime(work["_date_key"], errors="coerce")
        work = work.dropna(subset=["_dt", "home_team", "away_team", "home_score", "away_score"])
        work = work.sort_values("_date_key", kind="mergesort").reset_index(drop=True)

        n = len(work)
        raw_start = max(40, int(n * warmup_frac))
        start_date = str(work.iloc[raw_start]["_date_key"])

        rows: list[dict[str, Any]] = []
        # Process strictly date by date: predict ALL games on date d BEFORE updating state with any game on date d!
        for d_key, grp in work.groupby("_date_key", sort=True):
            d_str = str(d_key)
            if d_str >= start_date:
                for idx, r in grp.iterrows():
                    ht = str(r["home_team"])
                    at = str(r["away_team"])
                    if min(self.games_played.get(ht, 0), self.games_played.get(at, 0)) < min_prior_games:
                        continue
                    sp_line = float(r["spread_line"]) if ("spread_line" in r and pd.notna(r["spread_line"])) else None
                    tot_line = float(r["total_line"]) if ("total_line" in r and pd.notna(r["total_line"])) else None
                    pred = self.predict_game_state(
                        ht,
                        at,
                        r["_dt"],
                        season=r.get("season"),
                        neutral_site=bool(float(r.get("neutral_site", 0) or 0) > 0.5),
                        spread_home_line=sp_line,
                        total_line=tot_line,
                    )
                    hs = float(r["home_score"])
                    as_ = float(r["away_score"])
                    hw = int(r["home_win"]) if ("home_win" in r and pd.notna(r["home_win"])) else int(hs > as_)
                    rows.append({
                        "game_idx": int(idx),
                        "game_date": d_str,
                        "season": r.get("season"),
                        "home_team": ht,
                        "away_team": at,
                        "neutral_site": int(float(r.get("neutral_site", 0) or 0) > 0.5),
                        "home_score": hs,
                        "away_score": as_,
                        "actual_margin": hs - as_,
                        "actual_total": hs + as_,
                        "home_win": hw,
                        "provider": self.provider,
                        "model_version": self.model_version,
                        "p_home": pred["p_home"],
                        "pred_margin": pred["pred_margin"],
                        "pred_total": pred["pred_total"],
                        "pred_margin_sd": pred["pred_margin_sd"],
                        "pred_total_sd": pred["pred_total_sd"],
                        "p_home_cover": pred["p_home_cover"],
                        "p_over": pred["p_over"],
                        "train_cutoff_date": d_str,
                    })

            # Now update state after all games on date d_str have been predicted
            for _, r in grp.iterrows():
                self._update_after_game(
                    str(r["home_team"]),
                    str(r["away_team"]),
                    float(r["home_score"]),
                    float(r["away_score"]),
                    r["_dt"],
                    season=r.get("season"),
                    neutral_site=bool(float(r.get("neutral_site", 0) or 0) > 0.5),
                )

        return pd.DataFrame(rows)
