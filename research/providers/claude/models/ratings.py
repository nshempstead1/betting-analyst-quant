"""State-space team ratings: a Kalman filter over every team's attack and defence.

Each game gives two observations, one per side:

    home = base + home_edge/2 + attack[home] - defence[away] + noise
    away = base - home_edge/2 + attack[away] - defence[home] + noise

The two noises are correlated (pace, weather). Ratings drift a little each day and are pulled
toward their conference or league mean between seasons. Unlike Elo, the filter knows how
uncertain each rating is, so a team with three games moves faster than one with thirty.

All games on one date are predicted before any of them updates the ratings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RatingParams:
    """Scales are in units of the observed score. `sd_*` are standard deviations."""

    noise: float  # game-to-game noise of one side's score
    corr: float  # correlation between the two sides' noise
    sd_team: float  # spread of team attack (and defence) ratings
    drift: float  # rating drift per day
    keep: float  # share of a rating that carries into the next season
    sd_conf: float = 0.0  # spread of conference ratings (college only)
    home_edge: float = 0.0  # starting home advantage


class TeamRatings:
    """Online filter. States: base, home edge, then attack/defence per team and conference."""

    def __init__(self, params: RatingParams, base: float) -> None:
        self.p = params
        self.index: dict[tuple[str, str], int] = {}
        self.x = np.array([base, params.home_edge])
        self.P = np.diag([(0.1 * params.noise) ** 2, (0.1 * params.noise) ** 2])
        self.prior = np.diag(self.P).copy()
        self.season: Any = None
        self.day: pd.Timestamp | None = None

    def _state(self, kind: str, name: str, sd: float) -> int:
        key = (kind, name)
        if key not in self.index:
            n = len(self.x)
            self.index[key] = n
            self.x = np.append(self.x, 0.0)
            grown = np.zeros((n + 1, n + 1))
            grown[:n, :n] = self.P
            grown[n, n] = sd**2
            self.P = grown
            self.prior = np.append(self.prior, sd**2)
        return self.index[key]

    def _design(self, home: str, away: str, neutral: bool, hc: str | None, ac: str | None) -> tuple[np.ndarray, np.ndarray]:
        sd = self.p.sd_team
        idx = [0, 1] + [self._state(k, t, sd) for t in (home, away) for k in ("att", "def")]
        edge = 0.0 if neutral else 0.5
        rows = [[1.0, edge, 1.0, 0.0, 0.0, -1.0], [1.0, -edge, 0.0, -1.0, 1.0, 0.0]]
        if self.p.sd_conf > 0 and hc and ac and hc != ac:
            idx += [self._state(k, c, self.p.sd_conf) for c in (hc, ac) for k in ("catt", "cdef")]
            rows[0] += [1.0, 0.0, 0.0, -1.0]
            rows[1] += [0.0, -1.0, 1.0, 0.0]
        return np.array(idx), np.array(rows)

    def advance(self, day: pd.Timestamp, season: Any) -> None:
        """Move the clock forward. Safe to call repeatedly for one date."""
        if self.season is not None and season != self.season:
            k = np.full(len(self.x), self.p.keep)
            k[:2] = 1.0
            for (kind, _), i in self.index.items():
                if kind.startswith("c"):  # conferences change slowly
                    k[i] = np.sqrt(self.p.keep)
            self.x *= k
            self.P *= np.outer(k, k)
            self.P[np.diag_indices_from(self.P)] += (1 - k**2) * self.prior
        elif self.day is not None:
            days = min(max((day - self.day).days, 0), 21)
            step = np.full(len(self.x), days * self.p.drift**2)
            step[:2] *= 0.05
            self.P[np.diag_indices_from(self.P)] += step
        self.season, self.day = season, day

    def predict(self, home: str, away: str, *, neutral: bool = False, hc: str | None = None, ac: str | None = None):
        """Expected (home, away) scores and their covariance, including game noise."""
        idx, H = self._design(home, away, neutral, hc, ac)
        r = self.p.noise**2
        R = r * np.array([[1.0, self.p.corr], [self.p.corr, 1.0]])
        return H @ self.x[idx], H @ self.P[np.ix_(idx, idx)] @ H.T + R

    def update(self, home: str, away: str, score: np.ndarray, *, neutral: bool = False, hc: str | None = None, ac: str | None = None) -> None:
        idx, H = self._design(home, away, neutral, hc, ac)
        mean, S = self.predict(home, away, neutral=neutral, hc=hc, ac=ac)
        PH = self.P[:, idx] @ H.T
        gain = np.linalg.solve(S, PH.T).T
        self.x = self.x + gain @ (score - mean)
        self.P -= gain @ PH.T


def run_ratings(
    games: pd.DataFrame, params: RatingParams, cols: tuple[str, str], *, base: float
) -> tuple[pd.DataFrame, TeamRatings]:
    """Pre-game predictions for every row of a date-sorted frame, and the final filter state."""
    f = TeamRatings(params, base)
    conf = {"home_conf", "away_conf"}.issubset(games.columns) and params.sd_conf > 0
    n = len(games)
    out = np.zeros((n, 5))
    days = pd.to_datetime(games["game_date"]).to_numpy()
    home, away = games["home_team"].astype(str).to_numpy(), games["away_team"].astype(str).to_numpy()
    neutral = games["neutral_site"].fillna(0).astype(bool).to_numpy()
    hc = games["home_conf"].astype(str).to_numpy() if conf else [None] * n
    ac = games["away_conf"].astype(str).to_numpy() if conf else [None] * n
    season = games["season"].to_numpy()
    y = games[list(cols)].to_numpy(dtype=float)
    start = 0
    while start < n:
        stop = start
        while stop < n and days[stop] == days[start]:
            stop += 1
        f.advance(pd.Timestamp(days[start]), season[start])
        for i in range(start, stop):
            m, S = f.predict(home[i], away[i], neutral=neutral[i], hc=hc[i], ac=ac[i])
            out[i] = (m[0], m[1], S[0, 0] + S[1, 1] - 2 * S[0, 1], S[0, 0] + S[1, 1] + 2 * S[0, 1], S[0, 1])
        for i in range(start, stop):
            if np.isfinite(y[i]).all():
                f.update(home[i], away[i], y[i], neutral=neutral[i], hc=hc[i], ac=ac[i])
        start = stop
    res = pd.DataFrame(
        {
            "margin": out[:, 0] - out[:, 1],
            "total": out[:, 0] + out[:, 1],
            "margin_var": out[:, 2],
            "total_var": out[:, 3],
        },
        index=games.index,
    )
    return res, f


def rating_nll(pred: pd.DataFrame, games: pd.DataFrame, cols: tuple[str, str], rows: slice) -> float:
    """Mean predictive negative log-likelihood of margin and total, used to choose parameters."""
    h, a = games[cols[0]].to_numpy(float), games[cols[1]].to_numpy(float)
    total = 0.0
    for name, actual in (("margin", h - a), ("total", h + a)):
        e = (actual - pred[name].to_numpy())[rows]
        v = pred[f"{name}_var"].to_numpy()[rows]
        total += float(np.nanmean(0.5 * np.log(v) + 0.5 * e**2 / v))
    return total
