"""Claude's game model: team ratings, then a shrunken regression, then one score distribution.

Stage 1 (`ratings.py`) gives leak-free expected margins and totals from two signals: scores,
and a steadier efficiency signal (EPA, points per 100 possessions, or shots).

Stage 2 corrects them with the platform's pre-game features. Three win-probability views are
blended with weights learned on inner walk-forward folds: a core view (ratings and one roster
fact), a regression margin, and a direct logistic model. A shallow boosted model is a fourth view.

Stage 3 turns the expected margin and total into whole-number distributions, so moneyline,
spread and total probabilities always agree with each other.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from betting_analyst.model_lab import derive_sport_features
from research.providers.claude.models.ratings import RatingParams, run_ratings
from research.providers.claude.models.tune_ratings import SIGNALS

HERE = Path(__file__).resolve().parent
FEATURE_CONFIG = {"NFL": "nfl_v6", "NBA": "nba_v8", "NHL": "nhl_v8", "NCAAB": "ncaab_v12"}
# The core view uses ratings plus the one roster fact that matters most in each sport.
ROSTER = {"NFL": ["qb_value_diff_home"], "NBA": ["rot_missed_edge_home", "fatigue_edge_home"],
          "NHL": ["goalie_gsax_diff_home", "fatigue_edge_home"], "NCAAB": []}
VIEWS = ["core", "regression", "logistic", "boosted"]


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(q / (1 - q))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _as_logit(mean: np.ndarray, sd: np.ndarray | float) -> np.ndarray:
    return _logit(norm.cdf(mean / sd))


class ClaudeGameModel:
    def __init__(self, sport: str, *, feature_dir: Path = Path("configs/models"), alpha: float = 300.0,
                 half_life: float = 6000.0, logistic_c: float = 0.003, line_weight: float = 0.8, past_lines: bool = False) -> None:
        self.sport = sport.upper()
        self.alpha, self.half_life, self.logistic_c = alpha, half_life, logistic_c
        # Share of the training target taken from a PAST game's closing line. A line is a much
        # less noisy measure of a matchup than one result. claude_v1 used lines for the NFL only;
        # claude_v2 uses them everywhere, so the two are the same model in the NFL.
        uses_lines = past_lines or self.sport == "NFL"
        self.version = "claude_v2" if past_lines else "claude_v1"
        self.signals = {k: v for k, v in SIGNALS[self.sport].items() if k != "line" or uses_lines}
        self.line_weight = line_weight if uses_lines else 0.0
        raw_feats = json.loads((Path(feature_dir) / f"{FEATURE_CONFIG[self.sport]}.json").read_text())["features"]
        self.features = [f for f in raw_feats if not str(f).startswith(("kalman_", "k3_"))]
        self.rating_cfg = json.loads((HERE / "rating_params.json").read_text())[self.sport]
        self.filters: dict[str, Any] = {}
        signals = list(self.signals)
        self.margin_cols = [f"kf_{s}_margin" for s in signals]
        self.total_cols = [f"kf_{s}_total" for s in signals]
        self.rating_cols = self.margin_cols + self.total_cols + ["kf_margin_sd"]
        self.core_cols = self.margin_cols + ROSTER[self.sport]

    # ---- stage 1 -------------------------------------------------------------------------
    def prepare(self, games: pd.DataFrame) -> pd.DataFrame:
        """Attach derived features and pre-game ratings. `games` must be date-sorted."""
        work = derive_sport_features(games, self.sport)
        for signal, cols in self.signals.items():
            cfg = self.rating_cfg[signal]
            pred, self.filters[signal] = run_ratings(games, RatingParams(**cfg["params"]), cols, base=cfg["base"])
            work[f"kf_{signal}_margin"], work[f"kf_{signal}_total"] = pred["margin"], pred["total"]
            if signal == "score":
                work["kf_margin_sd"] = np.sqrt(pred["margin_var"])
        return work

    def live_ratings(self, home: str, away: str, day: pd.Timestamp, season: int, neutral: bool, hc: str | None, ac: str | None) -> dict[str, float]:
        """Ratings for an upcoming game. Call in date order after `prepare`."""
        out = {}
        for signal, f in self.filters.items():
            f.advance(pd.Timestamp(day), season)
            m, S = f.predict(home, away, neutral=neutral, hc=hc, ac=ac)
            out[f"kf_{signal}_margin"], out[f"kf_{signal}_total"] = float(m[0] - m[1]), float(m[0] + m[1])
            if signal == "score":
                out["kf_margin_sd"] = float(np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1]))
        return out

    # ---- stage 2 -------------------------------------------------------------------------
    def _x(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.features + self.rating_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        return np.where(np.isfinite(x), x, self.fill)

    def _targets(self, tr: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        margin, total, win = (np.array(tr[c], dtype=float) for c in ("margin_home", "total_points", "home_win"))
        if self.line_weight > 0:
            for arr, line in ((margin, -tr["market_spread_home"]), (total, tr["market_total"]), (win, tr["market_fair_prob_home"])):
                has = line.notna().to_numpy()
                arr[has] += self.line_weight * (line.to_numpy(float)[has] - arr[has])
        return margin, total, win

    def _fit_views(self, tr: pd.DataFrame) -> None:
        raw = tr[self.features + self.rating_cols].apply(pd.to_numeric, errors="coerce")
        self.fill = raw.median().fillna(0.0).to_numpy()
        self.scaler = StandardScaler().fit(self._x(tr))
        X = self.scaler.transform(self._x(tr))
        w = 0.5 ** (np.arange(len(tr))[::-1] / self.half_life)
        margin, total, win = self._targets(tr)
        self.core_m, self.core_t = self._core(tr, self.core_cols, margin, w), self._core(tr, self.total_cols, total, w)
        km, kt = self._core_predict(self.core_m, tr), self._core_predict(self.core_t, tr)
        cap = 2.5 * tr["margin_home"].std()
        # The regressions predict what the ratings miss, so heavy shrinkage returns the ratings.
        self.m_reg = Ridge(alpha=self.alpha).fit(X, np.clip(margin, -cap, cap) - km, sample_weight=w)
        self.t_reg = Ridge(alpha=self.alpha).fit(X, total - kt, sample_weight=w)
        # Soft win labels enter as one weighted win and one weighted loss per game.
        self.log = LogisticRegression(C=self.logistic_c, max_iter=2000).fit(
            np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], sample_weight=np.r_[w * win, w * (1 - win)])
        self.xgb = XGBRegressor(n_estimators=120, max_depth=2, learning_rate=0.03, subsample=0.7, colsample_bytree=0.5,
                                min_child_weight=40, reg_lambda=40.0, n_jobs=2, random_state=7)
        self.xgb.fit(X, np.clip(margin, -cap, cap) - km, sample_weight=w)

    @staticmethod
    def _core(tr: pd.DataFrame, cols: list[str], y: np.ndarray, w: np.ndarray) -> tuple:
        X = tr[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        mean, sd = X.mean().to_numpy(), X.std().replace(0, 1.0).to_numpy()
        return cols, mean, sd, Ridge(alpha=25.0).fit((X.to_numpy() - mean) / sd, y, sample_weight=w)

    @staticmethod
    def _core_predict(core: tuple, df: pd.DataFrame) -> np.ndarray:
        cols, mean, sd, reg = core
        return reg.predict((df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy() - mean) / sd)

    def _views(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.scaler.transform(self._x(df))
        km, kt = self._core_predict(self.core_m, df), self._core_predict(self.core_t, df)
        return pd.DataFrame({
            "m_core": km,
            "m_regression": km + self.m_reg.predict(X),
            "m_boosted": km + self.xgb.predict(X),
            "z_logistic": self.log.decision_function(X),
            "t_core": kt,
            "t_regression": kt + self.t_reg.predict(X),
        }, index=df.index)

    def fit(self, tr: pd.DataFrame, folds: int = 4) -> "ClaudeGameModel":
        """Learn blend weights and spreads on inner walk-forward folds, then refit on everything."""
        n = len(tr)
        edges = np.linspace(int(0.4 * n), n, folds + 1).astype(int)
        parts = []
        for a, b in zip(edges[:-1], edges[1:]):
            self._fit_views(tr.iloc[:a])
            parts.append(self._views(tr.iloc[a:b]))
        oof = pd.concat(parts)
        y = tr.loc[oof.index]
        margin, total = y["margin_home"].to_numpy(float), y["total_points"].to_numpy(float)
        soft_margin, soft_total, win = self._targets(y)
        self.sd = {k: float(np.std(margin - oof[f"m_{k}"])) for k in ("core", "regression", "boosted")}

        def softmax(v: np.ndarray) -> np.ndarray:
            e = np.exp(v - v.max())
            return e / e.sum()

        Z = self._z(oof)

        def win_loss(v: np.ndarray) -> float:
            z = np.exp(v[0]) * (Z @ softmax(np.append(v[1:], 0.0)))
            # Prior: slope 1, equal weights. No free intercept: it chases noise in home win rate.
            return float(np.mean(np.logaddexp(0, z) - win * z)) + (10.0 * v[0] ** 2 + 0.5 * np.sum(v[1:] ** 2)) / len(win)

        v = minimize(win_loss, np.zeros(len(VIEWS)), method="BFGS").x
        self.slope, self.weights = float(np.exp(v[0])), softmax(np.append(v[1:], 0.0))

        M = oof[["m_core", "m_regression", "m_boosted"]].to_numpy()
        self.m_weights = self._convex(M, soft_margin)
        T = oof[["t_core", "t_regression"]].to_numpy()
        self.t_weights = self._convex(T, soft_total)
        # Recent scoring level: half-way to the mean error of the latest games, if any remains.
        self.t_shift = 0.5 * float(np.mean((total - T @ self.t_weights)[-400:]))
        mu_m, mu_t = M @ self.m_weights, T @ self.t_weights + self.t_shift
        self.margin_sd, self.total_sd = float(np.std(margin - mu_m)), float(np.std(total - mu_t))
        self.margin_lift = self._lattice_lift(margin, mu_m, self.margin_sd, symmetric=True)
        self.total_lift = self._lattice_lift(total, mu_t, self.total_sd, symmetric=False)
        self._fit_views(tr)
        return self

    @staticmethod
    def _convex(P: np.ndarray, y: np.ndarray) -> np.ndarray:
        k = P.shape[1]
        s = np.var(y)

        def loss(w: np.ndarray) -> float:
            return float(np.mean((y - P @ w) ** 2) / s + 5.0 / len(y) * np.sum((w - 1 / k) ** 2))

        res = minimize(loss, np.full(k, 1 / k), bounds=[(0, 1)] * k, constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
        return res.x

    def _z(self, v: pd.DataFrame) -> np.ndarray:
        return np.column_stack([
            _as_logit(v["m_core"].to_numpy(), self.sd["core"]),
            _as_logit(v["m_regression"].to_numpy(), self.sd["regression"]),
            v["z_logistic"].to_numpy(),
            _as_logit(v["m_boosted"].to_numpy(), self.sd["boosted"]),
        ])

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        v = self._views(df)
        z = self.slope * (self._z(v) @ self.weights)
        return pd.DataFrame({
            "p_home": _sigmoid(z),
            "margin": v[["m_core", "m_regression", "m_boosted"]].to_numpy() @ self.m_weights,
            "total": v[["t_core", "t_regression"]].to_numpy() @ self.t_weights + self.t_shift,
        }, index=df.index)

    # ---- stage 3 -------------------------------------------------------------------------
    def _lattice_lift(self, actual: np.ndarray, mu: np.ndarray, sd: float, *, symmetric: bool) -> dict[int, float]:
        """How much more often each whole number occurs than a normal curve says (3 and 7 in the NFL)."""
        keys = np.arange(int(actual.min()) - 1, int(actual.max()) + 2)
        expected = np.array([np.sum(norm.cdf((k + 0.5 - mu) / sd) - norm.cdf((k - 0.5 - mu) / sd)) for k in keys])
        seen = np.array([np.sum(actual == k) for k in keys], dtype=float)
        if symmetric:
            by = {abs(int(k)): [0.0, 0.0] for k in keys}
            for k, s, e in zip(keys, seen, expected):
                by[abs(int(k))][0] += s
                by[abs(int(k))][1] += e
            seen = np.array([by[abs(int(k))][0] for k in keys])
            expected = np.array([by[abs(int(k))][1] for k in keys])
        shrink = 15.0
        lift = (seen + shrink) / (expected + shrink)
        if symmetric:  # overtime rules out most ties; allow the observed rate only
            lift[keys == 0] = seen[keys == 0] / max(expected[keys == 0][0], 1e-9)
        return {int(k): float(v) for k, v in zip(keys, lift)}

    def _pmf(self, mu: float, sd: float, lift: dict[int, float], lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        k = np.arange(lo, hi + 1)
        p = norm.cdf((k + 0.5 - mu) / sd) - norm.cdf((k - 0.5 - mu) / sd)
        p = p * np.array([lift.get(int(i), 1.0) for i in k])
        return k, p / p.sum()

    def margin_pmf(self, margin: float, p_home: float) -> tuple[np.ndarray, np.ndarray]:
        """Whole-number margin distribution, shifted so that it implies exactly `p_home`."""
        p_home = min(max(p_home, 1e-4), 1 - 1e-4)  # a rounded 100% has no matching distribution
        reach = int(6 * self.margin_sd + abs(margin)) + 2

        def gap(mu: float) -> float:
            k, p = self._pmf(mu, self.margin_sd, self.margin_lift, -reach, reach)
            return p[k > 0].sum() / max(1e-12, p[k != 0].sum()) - p_home

        mu = brentq(gap, -5 * self.margin_sd, 5 * self.margin_sd, xtol=1e-6)
        return self._pmf(mu, self.margin_sd, self.margin_lift, -reach, reach)

    def cover_prob(self, margin: float, p_home: float, home_line: float) -> float:
        """P(home covers `home_line`), given no push. A line of -3.5 means home gives 3.5."""
        k, p = self.margin_pmf(margin, p_home)
        win, lose = p[k + home_line > 1e-9].sum(), p[k + home_line < -1e-9].sum()
        return float(win / max(win + lose, 1e-12))

    def over_prob(self, total: float, line: float) -> float:
        """P(total goes over `line`), given no push."""
        k, p = self._pmf(total, self.total_sd, self.total_lift, 0, int(total + 7 * self.total_sd) + 2)
        over, under = p[k > line + 1e-9].sum(), p[k < line - 1e-9].sum()
        return float(over / max(over + under, 1e-12))
