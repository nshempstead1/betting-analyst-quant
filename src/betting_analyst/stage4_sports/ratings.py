"""Stage 4 Core: Opponent-Adjusted Dynamic Elo & Time-Decayed Ridge Efficiency Engines."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class SportEloConfig:
    k_factor: float
    home_advantage: float
    season_revert: float
    margin_scale: float
    elo_to_points: float


SPORT_ELO_CONFIGS: dict[str, SportEloConfig] = {
    "NFL": SportEloConfig(
        k_factor=24.0,
        home_advantage=48.0,   # ~1.9 pts modern NFL HFA
        season_revert=0.33,
        margin_scale=2.2,
        elo_to_points=25.0,    # 25 Elo pts ≈ 1.0 NFL point
    ),
    "NBA": SportEloConfig(
        k_factor=20.0,
        home_advantage=65.0,   # ~2.3 pts modern NBA HCA
        season_revert=0.25,
        margin_scale=7.5,
        elo_to_points=28.0,    # 28 Elo pts ≈ 1.0 NBA point
    ),
    "NHL": SportEloConfig(
        k_factor=10.0,
        home_advantage=32.0,   # ~54.5% home win rate at equal strength
        season_revert=0.30,
        margin_scale=1.5,
        elo_to_points=140.0,   # 140 Elo pts ≈ 1.0 NHL goal
    ),
    "NCAAB": SportEloConfig(
        k_factor=22.0,
        home_advantage=92.0,   # ~3.55 pts D1 college basketball HCA
        season_revert=0.35,
        margin_scale=7.0,
        elo_to_points=26.0,    # 26 Elo pts ≈ 1.0 NCAAB point
    ),
    "NCAAF": SportEloConfig(
        k_factor=25.0,
        home_advantage=68.0,   # ~2.7 pts college football HFA
        season_revert=0.35,
        margin_scale=2.5,
        elo_to_points=25.0,
    ),
}


class DynamicEloEngine:
    """Margin-of-victory & autocorrelation-adjusted Elo engine (strictly chronological)."""

    def __init__(
        self,
        sport: str,
        base_elo: float = 1500.0,
        config_override: SportEloConfig | None = None,
    ) -> None:
        self.sport = sport.strip().upper()
        if config_override is not None:
            self.config = config_override
        else:
            if self.sport not in SPORT_ELO_CONFIGS:
                raise ValueError(f"Unsupported sport '{sport}'. Expected one of {sorted(SPORT_ELO_CONFIGS)}.")
            self.config = SPORT_ELO_CONFIGS[self.sport]
        self.base_elo = base_elo
        self.ratings: dict[str, float] = {}
        self.games_played: dict[str, int] = {}
        self._current_season: int | None = None

    def get_rating(self, team: str) -> float:
        return self.ratings.get(team, self.base_elo)

    def start_new_season(self, season: int) -> None:
        """Apply mean-reversion across all teams at a season boundary."""
        if self._current_season is not None and season != self._current_season:
            r = self.config.season_revert
            for team in list(self.ratings.keys()):
                self.ratings[team] = (1.0 - r) * self.ratings[team] + r * self.base_elo
            self.games_played = {t: 0 for t in self.ratings}
        self._current_season = season

    def predict(
        self,
        home_team: str,
        away_team: str,
        neutral_site: bool = False,
        rest_diff_home: float = 0.0,
        extra_home_elo: float = 0.0,
    ) -> dict[str, float]:
        """Predict pre-game win probability and expected margin from current Elo ratings."""
        h_elo = self.get_rating(home_team)
        a_elo = self.get_rating(away_team)
        hfa = 0.0 if neutral_site else self.config.home_advantage

        # Sport-specific rest adjustment (capped to avoid outlier leverage)
        rest_clipped = max(-3.0, min(3.0, rest_diff_home))
        rest_elo = rest_clipped * (8.0 if self.sport == "NBA" else 5.0 if self.sport == "NFL" else 4.5)

        elo_diff = (h_elo - a_elo) + hfa + rest_elo + extra_home_elo
        win_prob_home = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))
        expected_margin = elo_diff / self.config.elo_to_points

        return {
            "home_elo": round(h_elo, 2),
            "away_elo": round(a_elo, 2),
            "elo_diff_home": round(elo_diff, 2),
            "home_win_prob": round(win_prob_home, 6),
            "expected_margin_home": round(expected_margin, 3),
        }

    def update(
        self,
        home_team: str,
        away_team: str,
        home_score: float,
        away_score: float,
        season: int | None = None,
        neutral_site: bool = False,
        rest_diff_home: float = 0.0,
    ) -> dict[str, float]:
        """Record a completed game and update both teams' Elo ratings.

        Returns the pre-game prediction dict (for leak-free logging).
        """
        if season is not None:
            self.start_new_season(season)

        pre = self.predict(
            home_team,
            away_team,
            neutral_site=neutral_site,
            rest_diff_home=rest_diff_home,
        )
        expected_home = pre["home_win_prob"]
        elo_diff = pre["elo_diff_home"]

        if home_score > away_score:
            actual_home = 1.0
        elif home_score < away_score:
            actual_home = 0.0
        else:
            actual_home = 0.5

        margin = abs(home_score - away_score)
        winner_elo_diff = elo_diff if actual_home >= 0.5 else -elo_diff

        # FiveThirtyEight-style autocorrelation-adjusted MOV multiplier
        mov_mult = math.log(margin + 1.0) * (
            self.config.margin_scale / (winner_elo_diff * 0.001 + self.config.margin_scale)
        )
        mov_mult = max(0.5, min(2.75, mov_mult)) if margin > 0 else 1.0

        delta = self.config.k_factor * mov_mult * (actual_home - expected_home)
        self.ratings[home_team] = self.get_rating(home_team) + delta
        self.ratings[away_team] = self.get_rating(away_team) - delta
        self.games_played[home_team] = self.games_played.get(home_team, 0) + 1
        self.games_played[away_team] = self.games_played.get(away_team, 0) + 1
        return pre


@dataclass
class GameScoreObs:
    home_team: str
    away_team: str
    home_score: float
    away_score: float
    neutral_site: bool = False
    weight: float = 1.0


@dataclass
class RidgeTeamRatings:
    league_avg_score: float
    home_advantage_pts: float
    offense: dict[str, float] = field(default_factory=dict)
    defense: dict[str, float] = field(default_factory=dict)  # negative = suppresses opp scoring

    def project_scores(
        self,
        home_team: str,
        away_team: str,
        neutral_site: bool = False,
    ) -> tuple[float, float]:
        """Project expected (home_score, away_score) from opponent-adjusted ridge ratings."""
        h_off = self.offense.get(home_team, 0.0)
        h_def = self.defense.get(home_team, 0.0)
        a_off = self.offense.get(away_team, 0.0)
        a_def = self.defense.get(away_team, 0.0)
        hfa_half = 0.0 if neutral_site else (self.home_advantage_pts * 0.5)

        exp_home = max(0.5, self.league_avg_score + h_off + a_def + hfa_half)
        exp_away = max(0.5, self.league_avg_score + a_off + h_def - hfa_half)
        return exp_home, exp_away

    def net_rating(self, team: str) -> float:
        """Net points per game above average (offense - defense_allowed)."""
        return self.offense.get(team, 0.0) - self.defense.get(team, 0.0)


def fit_ridge_efficiency(
    games: Iterable[GameScoreObs],
    alpha: float = 12.0,
    decay_half_life: float | None = None,
) -> RidgeTeamRatings:
    """Fit time-decayed opponent-adjusted Offensive & Defensive Ridge Ratings.

    Each game produces two weighted observations:
      home_score ≈ mu + off[home] + def[away] + 0.5 * hfa
      away_score ≈ mu + off[away] + def[home] - 0.5 * hfa
    where positive `off` means stronger scoring and negative `def` means stronger defense.
    """
    obs = list(games)
    if not obs:
        return RidgeTeamRatings(league_avg_score=0.0, home_advantage_pts=0.0)

    teams = sorted({g.home_team for g in obs} | {g.away_team for g in obs})
    idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    # Parameters: [off_0..off_{T-1}, def_0..def_{T-1}, hfa_half]
    n_params = 2 * n_teams + 1
    n_games = len(obs)

    # Recency exponential weights (most recent game has weight 1.0)
    game_weights = np.empty(n_games, dtype=np.float64)
    for i, g in enumerate(obs):
        age = (n_games - 1) - i
        decay = (0.5 ** (age / decay_half_life)) if (decay_half_life and decay_half_life > 0) else 1.0
        game_weights[i] = max(1e-4, g.weight * decay)

    all_scores = np.array([s for g in obs for s in (g.home_score, g.away_score)], dtype=np.float64)
    w_rep = np.repeat(game_weights, 2)
    league_avg = float(np.sum(w_rep * all_scores) / np.sum(w_rep))

    # Assemble normal equations directly: (X^T W X + R) beta = X^T W (y - mu)
    xtx = np.zeros((n_params, n_params), dtype=np.float64)
    xty = np.zeros(n_params, dtype=np.float64)
    hfa_col = 2 * n_teams

    for i, g in enumerate(obs):
        w = game_weights[i]
        h = idx[g.home_team]
        a = idx[g.away_team]
        hfa_sign = 0.0 if g.neutral_site else 1.0

        # Row 1: home score = mu + off[h] + def[a] + hfa_sign * hfa_half
        y1 = g.home_score - league_avg
        cols1 = [h, n_teams + a]
        vals1 = [1.0, 1.0]
        if hfa_sign != 0.0:
            cols1.append(hfa_col)
            vals1.append(hfa_sign)
        for c1, v1 in zip(cols1, vals1):
            xty[c1] += w * v1 * y1
            for c2, v2 in zip(cols1, vals1):
                xtx[c1, c2] += w * v1 * v2

        # Row 2: away score = mu + off[a] + def[h] - hfa_sign * hfa_half
        y2 = g.away_score - league_avg
        cols2 = [a, n_teams + h]
        vals2 = [1.0, 1.0]
        if hfa_sign != 0.0:
            cols2.append(hfa_col)
            vals2.append(-hfa_sign)
        for c1, v1 in zip(cols2, vals2):
            xty[c1] += w * v1 * y2
            for c2, v2 in zip(cols2, vals2):
                xtx[c1, c2] += w * v1 * v2

    # Ridge regularization on team offense/defense (weak prior on HFA)
    reg = np.full(n_params, alpha, dtype=np.float64)
    reg[hfa_col] = max(1.0, alpha * 0.25)
    xtx[np.diag_indices(n_params)] += reg

    beta = np.linalg.solve(xtx, xty)
    off_vec = beta[:n_teams]
    def_vec = beta[n_teams : 2 * n_teams]
    # Re-center offense and defense around zero for clean interpretability
    off_vec = off_vec - np.mean(off_vec)
    def_vec = def_vec - np.mean(def_vec)
    hfa_pts = float(2.0 * beta[hfa_col])

    return RidgeTeamRatings(
        league_avg_score=round(league_avg, 4),
        home_advantage_pts=round(hfa_pts, 4),
        offense={t: round(float(off_vec[i]), 4) for i, t in enumerate(teams)},
        defense={t: round(float(def_vec[i]), 4) for i, t in enumerate(teams)},
    )
