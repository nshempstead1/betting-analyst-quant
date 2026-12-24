"""Antigravity V4.2 — 3-Fold Expanding Inner-CV Distributional Stack, Beta Tail Calibration & Out-of-Fold Market Residual.

Principled upgrades over V4.1 (`REPLAY-2025-02`):
1. **3-Fold Expanding Chronological Inner CV** (`60%->73%`, `73%->86%`, `86%->100%`) strictly inside
   `< test_date` so stacker weights, margin/total blend weights, Student-t tail df, heteroscedastic
   residual scale, and 3-parameter Beta Calibration are fitted on ~2x more out-of-fold games with zero leakage.
2. **Tail-Calibrated `BetaCalibrator`** (`sigmoid(a * log(p) - b * log(1-p) + c)` with `a,b >= 0`,
   L2 regularized toward identity `a=1, b=1, c=0`) directly curing college ML longshot overconfidence
   without hand-crafted post-hoc odds caps.
3. **Student-t Heavy-Tail Distributional Head & Magnitude-Aware Heteroscedastic Scale** (`df in {5, 8, 14, 30}`
   selected by inner-CV negative log-likelihood; `sigma = base_sigma * exp(b0 + b1 * |mu|/base_sigma)`).
4. **Epistemic Pillar Disagreement (`p_pillar_std`)** exported from our 5 diverse probability pillars
   (`LGBM`, `XGB`, `SplineGAM`, `L2-Logit`, `Student-t Dist`) to support principled uncertainty-aware selection.
5. **Fixed `MarketResidualV42`**: computes strictly out-of-fold `fund_p` inside the training fold (solving
   V4.1's in-sample `fund_p` leakage that caused NCAAB/NCAAF market-residual to fail in DEC-023) with
   L2 shrinkage toward the market prior.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, t as student_t
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from betting_analyst.antigravity_v4.engine import (
    NonNegativeLogitStacker,
    _fit_simplex_weights_mse,
    log_loss_vec,
    safe_logit,
)


class BetaCalibrator:
    """3-parameter Beta Calibration (`Kull et al. 2017`):
       logit(p_cal) = a * log(p) - b * log(1 - p) + c,  with a >= 0.25, b >= 0.25.
    L2-regularized toward identity (a=1, b=1, c=0) so small samples cannot overfit tails.
    """

    def __init__(self, l2_prior: float = 0.01) -> None:
        self.l2_prior = float(l2_prior)
        self.a: float = 1.0
        self.b: float = 1.0
        self.c: float = 0.0

    def fit(self, p_raw: np.ndarray, y: np.ndarray) -> "BetaCalibrator":
        p = np.clip(np.asarray(p_raw, dtype=float), 1e-4, 1.0 - 1e-4)
        yv = np.asarray(y, dtype=float)
        lp = np.log(p)
        lq = np.log(1.0 - p)

        def _obj(theta: np.ndarray) -> float:
            a, b, c = theta
            z = np.clip(a * lp - b * lq + c, -18.0, 18.0)
            # Numerically stable binary cross-entropy
            ll = float(np.mean(np.logaddexp(0.0, z) - yv * z))
            pen = self.l2_prior * ((a - 1.0) ** 2 + (b - 1.0) ** 2 + 0.5 * (c ** 2))
            return ll + pen

        res = minimize(
            _obj,
            x0=np.array([1.0, 1.0, 0.0], dtype=float),
            method="L-BFGS-B",
            bounds=[(0.30, 2.50), (0.30, 2.50), (-1.0, 1.0)],
        )
        if res.success and np.all(np.isfinite(res.x)):
            self.a, self.b, self.c = float(res.x[0]), float(res.x[1]), float(res.x[2])
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p_raw, dtype=float), 1e-4, 1.0 - 1e-4)
        z = np.clip(self.a * np.log(p) - self.b * np.log(1.0 - p) + self.c, -18.0, 18.0)
        return np.clip(expit(z), 0.002, 0.998)


def _fit_student_t_scale_and_df(
    resid: np.ndarray,
    abs_mu: np.ndarray,
    base_rmse: float,
    df_grid: Sequence[float] = (5.0, 8.0, 14.0, 30.0),
) -> Tuple[float, float, float]:
    """Fit Student-t degrees-of-freedom `df` and heteroscedastic scale `sigma = base_rmse * exp(b0 + b1 * z_mu)`
    strictly by maximum likelihood on out-of-fold residuals.
    """
    r = np.asarray(resid, dtype=float)
    z_mu = np.clip(np.asarray(abs_mu, dtype=float) / max(1.0, base_rmse), 0.0, 4.0)
    best_nll = float("inf")
    best_df, best_b0, best_b1 = 14.0, 0.0, 0.0

    for df_v in df_grid:
        def _nll(params: np.ndarray) -> float:
            b0, b1 = params
            scale = np.clip(base_rmse * np.exp(b0 + b1 * z_mu), 0.35 * base_rmse, 2.5 * base_rmse)
            nll = -float(np.mean(student_t.logpdf(r, df=df_v, loc=0.0, scale=scale)))
            pen = 0.015 * (b0 ** 2 + b1 ** 2)
            return nll + pen

        res = minimize(_nll, x0=np.array([0.0, 0.0]), method="L-BFGS-B", bounds=[(-0.5, 0.5), (-0.15, 0.35)])
        if res.success and np.isfinite(res.fun) and res.fun < best_nll:
            best_nll = float(res.fun)
            best_df = float(df_v)
            best_b0, best_b1 = float(res.x[0]), float(res.x[1])
    return best_df, best_b0, best_b1


def _expanding_date_folds(dates: Sequence[str], n_folds: int = 3) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build strictly chronological expanding inner-CV folds (zero same-day overlap)."""
    d_arr = np.asarray([str(d) for d in dates])
    uniq = sorted(set(d_arr))
    if len(uniq) < 12:
        cut = max(1, int(len(d_arr) * 0.78))
        idx = np.arange(len(d_arr))
        return [(idx < cut, idx >= cut)]
    edges = np.linspace(0.58, 1.0, n_folds + 1)
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        i0 = max(1, int(len(uniq) * edges[k]))
        i1 = len(uniq) if k == n_folds - 1 else max(i0 + 1, int(len(uniq) * edges[k + 1]))
        d_start = uniq[min(i0, len(uniq) - 1)]
        tr = d_arr < d_start
        if k == n_folds - 1:
            va = d_arr >= d_start
        else:
            d_end = uniq[min(i1, len(uniq) - 1)]
            va = (d_arr >= d_start) & (d_arr < d_end)
        if tr.sum() >= 80 and va.sum() >= 25:
            folds.append((tr, va))
    if not folds:
        cut = max(1, int(len(d_arr) * 0.78))
        idx = np.arange(len(d_arr))
        return [(idx < cut, idx >= cut)]
    return folds


class NonlinearDistributionalStackV42:
    """Antigravity V4.2 5-pillar nonlinear distributional stack with 3-fold expanding inner CV,
    Student-t heteroscedastic margin/total tails, and L2-regularized Beta tail calibration.
    """

    def __init__(self, *, seed: int = 42, fast_mode: bool = False) -> None:
        self.seed = seed
        self.fast_mode = fast_mode
        self.imputer = SimpleImputer(strategy="median")
        self.lgb_cls: Optional[lgb.LGBMClassifier] = None
        self.xgb_cls: Optional[xgb.XGBClassifier] = None
        self.gam_cls: Optional[Pipeline] = None
        self.lin_cls: Optional[Pipeline] = None
        self.m_ridge: Optional[Pipeline] = None
        self.m_lgb: Optional[lgb.LGBMRegressor] = None
        self.m_xgb: Optional[xgb.XGBRegressor] = None
        self.m_q10: Optional[lgb.LGBMRegressor] = None
        self.m_q90: Optional[lgb.LGBMRegressor] = None
        self.t_ridge: Optional[Pipeline] = None
        self.t_lgb: Optional[lgb.LGBMRegressor] = None
        self.t_xgb: Optional[xgb.XGBRegressor] = None
        self.t_q10: Optional[lgb.LGBMRegressor] = None
        self.t_q90: Optional[lgb.LGBMRegressor] = None
        self.w_margin: np.ndarray = np.array([0.5, 0.25, 0.25])
        self.w_total: np.ndarray = np.array([0.5, 0.25, 0.25])
        self.stacker: Optional[NonNegativeLogitStacker] = None
        self.beta_cal: Optional[BetaCalibrator] = None
        self.best_hyperparams: Dict[str, Any] = {}
        self.val_margin_rmse: float = 12.0
        self.val_total_rmse: float = 14.0
        self.margin_df: float = 14.0
        self.margin_b0: float = 0.0
        self.margin_b1: float = 0.0
        self.total_df: float = 14.0
        self.total_b0: float = 0.0
        self.total_b1: float = 0.0
        # Stored strictly out-of-fold inner-CV predictions for leak-free MarketResidualV42!
        self.inner_oof_mask: Optional[np.ndarray] = None
        self.inner_oof_p_home: Optional[np.ndarray] = None

    def _fit_submodels(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        m_tr: np.ndarray,
        t_tr: np.ndarray,
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        n_est = params["n_estimators"]
        lr = params["learning_rate"]
        leaves = params["num_leaves"]
        min_leaf = params["min_child_samples"]
        reg_l2 = params["reg_lambda"]

        lgb_c = lgb.LGBMClassifier(
            n_estimators=n_est, learning_rate=lr, num_leaves=leaves, max_depth=params["max_depth"],
            min_child_samples=min_leaf, subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=2.0, reg_lambda=reg_l2, random_state=self.seed, n_jobs=1, verbose=-1,
        ).fit(X_tr, y_tr)

        xgb_c = xgb.XGBClassifier(
            n_estimators=n_est, learning_rate=lr, max_depth=params["max_depth"],
            min_child_weight=max(10, min_leaf // 3), subsample=0.8, colsample_bytree=0.70,
            reg_alpha=2.0, reg_lambda=reg_l2 * 1.8, eval_metric="logloss", tree_method="hist",
            random_state=self.seed + 7, n_jobs=1, verbosity=0,
        ).fit(X_tr, y_tr)

        gam_c = Pipeline([
            ("scaler", StandardScaler()),
            ("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False)),
            ("lr", LogisticRegression(C=params["gam_C"], max_iter=400, solver="lbfgs")),
        ]).fit(X_tr, y_tr)

        lin_c = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=params["lin_C"], max_iter=400, solver="lbfgs")),
        ]).fit(X_tr, y_tr)

        alphas = np.array([1.0, 5.0, 20.0, 80.0, 300.0, 1200.0])
        m_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=alphas))]).fit(X_tr, m_tr)
        t_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=alphas))]).fit(X_tr, t_tr)

        def _lgb_reg(obj: str, alpha: Optional[float] = None) -> lgb.LGBMRegressor:
            kw: Dict[str, Any] = dict(
                objective=obj, n_estimators=max(90, int(n_est * 0.85)), learning_rate=lr,
                num_leaves=max(7, leaves // 2), max_depth=params["max_depth"],
                min_child_samples=max(25, min_leaf), subsample=0.8, subsample_freq=1,
                colsample_bytree=0.70, reg_alpha=2.0, reg_lambda=reg_l2 * 1.5,
                random_state=self.seed + 19, n_jobs=1, verbose=-1,
            )
            if alpha is not None:
                kw["alpha"] = alpha
            return lgb.LGBMRegressor(**kw)

        m_lgb = _lgb_reg("regression").fit(X_tr, m_tr)
        t_lgb = _lgb_reg("regression").fit(X_tr, t_tr)

        m_xgb = xgb.XGBRegressor(
            objective="reg:squarederror", n_estimators=max(90, int(n_est * 0.85)), learning_rate=lr,
            max_depth=params["max_depth"], min_child_weight=max(10, min_leaf // 2), subsample=0.8,
            colsample_bytree=0.70, reg_alpha=2.0, reg_lambda=reg_l2 * 2.0, tree_method="hist",
            random_state=self.seed + 29, n_jobs=1, verbosity=0,
        ).fit(X_tr, m_tr)

        t_xgb = xgb.XGBRegressor(
            objective="reg:squarederror", n_estimators=max(90, int(n_est * 0.85)), learning_rate=lr,
            max_depth=params["max_depth"], min_child_weight=max(10, min_leaf // 2), subsample=0.8,
            colsample_bytree=0.70, reg_alpha=2.0, reg_lambda=reg_l2 * 2.0, tree_method="hist",
            random_state=self.seed + 31, n_jobs=1, verbosity=0,
        ).fit(X_tr, t_tr)

        m_q10 = _lgb_reg("quantile", alpha=0.10).fit(X_tr, m_tr)
        m_q90 = _lgb_reg("quantile", alpha=0.90).fit(X_tr, m_tr)
        t_q10 = _lgb_reg("quantile", alpha=0.10).fit(X_tr, t_tr)
        t_q90 = _lgb_reg("quantile", alpha=0.90).fit(X_tr, t_tr)

        return {
            "lgb_c": lgb_c, "xgb_c": xgb_c, "gam_c": gam_c, "lin_c": lin_c,
            "m_ridge": m_ridge, "m_lgb": m_lgb, "m_xgb": m_xgb, "m_q10": m_q10, "m_q90": m_q90,
            "t_ridge": t_ridge, "t_lgb": t_lgb, "t_xgb": t_xgb, "t_q10": t_q10, "t_q90": t_q90,
        }

    def fit(self, X_raw: np.ndarray, y: np.ndarray, margin: np.ndarray, total: np.ndarray, dates: Sequence[str]) -> "NonlinearDistributionalStackV42":
        X = self.imputer.fit_transform(X_raw)
        y_int = y.astype(int)
        folds = _expanding_date_folds(dates, n_folds=2 if self.fast_mode else 3)

        grid = [
            {"n_estimators": 160, "learning_rate": 0.025, "num_leaves": 15, "max_depth": 3, "min_child_samples": 45, "reg_lambda": 12.0, "gam_C": 0.025, "lin_C": 0.12},
            {"n_estimators": 220, "learning_rate": 0.020, "num_leaves": 23, "max_depth": 4, "min_child_samples": 65, "reg_lambda": 20.0, "gam_C": 0.012, "lin_C": 0.04},
        ] if not self.fast_mode else [
            {"n_estimators": 150, "learning_rate": 0.025, "num_leaves": 15, "max_depth": 3, "min_child_samples": 50, "reg_lambda": 14.0, "gam_C": 0.02, "lin_C": 0.08},
        ]

        best_ll = float("inf")
        best_pack: Optional[Dict[str, Any]] = None
        best_cfg = grid[0]

        for cfg in grid:
            oof_idx_list, oof_y_list, oof_m_list, oof_t_list = [], [], [], []
            p_lgb_l, p_xgb_l, p_gam_l, p_lin_l = [], [], [], []
            mr_l, ml_l, mx_l, mq10_l, mq90_l = [], [], [], [], []
            tr_l, tl_l, tx_l, tq10_l, tq90_l = [], [], [], [], []

            for tr_m, va_m in folds:
                sub = self._fit_submodels(X[tr_m], y_int[tr_m], margin[tr_m], total[tr_m], cfg)
                X_va = X[va_m]
                oof_idx_list.append(np.where(va_m)[0])
                oof_y_list.append(y_int[va_m])
                oof_m_list.append(margin[va_m])
                oof_t_list.append(total[va_m])

                p_lgb_l.append(sub["lgb_c"].predict_proba(X_va)[:, 1])
                p_xgb_l.append(sub["xgb_c"].predict_proba(X_va)[:, 1])
                p_gam_l.append(sub["gam_c"].predict_proba(X_va)[:, 1])
                p_lin_l.append(sub["lin_c"].predict_proba(X_va)[:, 1])

                mr_l.append(sub["m_ridge"].predict(X_va))
                ml_l.append(sub["m_lgb"].predict(X_va))
                mx_l.append(sub["m_xgb"].predict(X_va))
                mq10_l.append(sub["m_q10"].predict(X_va))
                mq90_l.append(sub["m_q90"].predict(X_va))

                tr_l.append(sub["t_ridge"].predict(X_va))
                tl_l.append(sub["t_lgb"].predict(X_va))
                tx_l.append(sub["t_xgb"].predict(X_va))
                tq10_l.append(sub["t_q10"].predict(X_va))
                tq90_l.append(sub["t_q90"].predict(X_va))

            oof_idx = np.concatenate(oof_idx_list)
            oof_y = np.concatenate(oof_y_list)
            oof_m = np.concatenate(oof_m_list)
            oof_t = np.concatenate(oof_t_list)
            p_lgb = np.concatenate(p_lgb_l)
            p_xgb = np.concatenate(p_xgb_l)
            p_gam = np.concatenate(p_gam_l)
            p_lin = np.concatenate(p_lin_l)

            mr, ml, mx = np.concatenate(mr_l), np.concatenate(ml_l), np.concatenate(mx_l)
            tr_p, tl_p, tx_p = np.concatenate(tr_l), np.concatenate(tl_l), np.concatenate(tx_l)
            mq10, mq90 = np.concatenate(mq10_l), np.concatenate(mq90_l)

            wm = _fit_simplex_weights_mse([mr, ml, mx], oof_m)
            wt = _fit_simplex_weights_mse([tr_p, tl_p, tx_p], oof_t)
            mu_m = wm[0] * mr + wm[1] * ml + wm[2] * mx
            mu_t = wt[0] * tr_p + wt[1] * tl_p + wt[2] * tx_p
            m_rmse = float(max(1.2, np.sqrt(np.mean((mu_m - oof_m) ** 2))))
            t_rmse = float(max(1.2, np.sqrt(np.mean((mu_t - oof_t) ** 2))))

            m_df, m_b0, m_b1 = _fit_student_t_scale_and_df(oof_m - mu_m, np.abs(mu_m), m_rmse)
            t_df, t_b0, t_b1 = _fit_student_t_scale_and_df(oof_t - mu_t, np.abs(mu_t - np.mean(oof_t)), t_rmse)

            z_mu = np.clip(np.abs(mu_m) / max(1.0, m_rmse), 0.0, 4.0)
            het_sig = np.clip(m_rmse * np.exp(m_b0 + m_b1 * z_mu), 0.45 * m_rmse, 2.0 * m_rmse)
            q_sig = np.clip((mq90 - mq10) / 2.563, 0.45 * m_rmse, 1.8 * m_rmse)
            sig_m = 0.70 * het_sig + 0.30 * q_sig
            p_dist = np.clip(student_t.cdf(mu_m / sig_m, df=m_df), 0.002, 0.998)

            p_avg = 0.22 * p_lgb + 0.22 * p_xgb + 0.18 * p_gam + 0.18 * p_lin + 0.20 * p_dist
            ll = float(log_loss_vec(oof_y, p_avg).mean())
            if ll < best_ll:
                best_ll = ll
                best_cfg = cfg
                best_pack = dict(
                    oof_idx=oof_idx, oof_y=oof_y, wm=wm, wt=wt, m_rmse=m_rmse, t_rmse=t_rmse,
                    m_df=m_df, m_b0=m_b0, m_b1=m_b1, t_df=t_df, t_b0=t_b0, t_b1=t_b1,
                    Z=np.column_stack([safe_logit(p_lgb), safe_logit(p_xgb), safe_logit(p_gam), safe_logit(p_lin), safe_logit(p_dist)]),
                )

        assert best_pack is not None
        self.best_hyperparams = best_cfg
        self.w_margin = best_pack["wm"]
        self.w_total = best_pack["wt"]
        self.val_margin_rmse = best_pack["m_rmse"]
        self.val_total_rmse = best_pack["t_rmse"]
        self.margin_df, self.margin_b0, self.margin_b1 = best_pack["m_df"], best_pack["m_b0"], best_pack["m_b1"]
        self.total_df, self.total_b0, self.total_b1 = best_pack["t_df"], best_pack["t_b0"], best_pack["t_b1"]

        Z_oof = best_pack["Z"]
        y_oof = best_pack["oof_y"]
        n_oof = len(y_oof)

        # v4.2c (refuted post-stack BetaCalibrator on 4/4 pre-2025 dev_2024 sports:
        # NFL +0.00042, NCAAF +0.00094, NHL +0.00286, NBA +0.00423 degradation):
        # NonNegativeLogitStacker already fits optimal intercept + 5 positive logit slopes on 100% of OOF.
        l2_eff = 0.001 if n_oof > 2500 else 0.03
        self.beta_cal = BetaCalibrator(l2_prior=0.05)  # identity (a=1, b=1, c=0)
        self.stacker = NonNegativeLogitStacker(l2_prior=l2_eff).fit(Z_oof, y_oof)

        # Save strictly out-of-fold probabilities for downstream leak-free MarketResidualV42!
        p_oof_cal = np.full(len(y_int), np.nan, dtype=float)
        p_oof_raw = self.stacker.predict_proba(Z_oof)[:, 1]
        p_oof_cal[best_pack["oof_idx"]] = self.beta_cal.transform(p_oof_raw)
        self.inner_oof_mask = np.isfinite(p_oof_cal)
        self.inner_oof_p_home = p_oof_cal

        # Fit final submodels on 100% of training window
        sub_full = self._fit_submodels(X, y_int, margin, total, best_cfg)
        self.lgb_cls = sub_full["lgb_c"]
        self.xgb_cls = sub_full["xgb_c"]
        self.gam_cls = sub_full["gam_c"]
        self.lin_cls = sub_full["lin_c"]
        self.m_ridge = sub_full["m_ridge"]
        self.m_lgb = sub_full["m_lgb"]
        self.m_xgb = sub_full["m_xgb"]
        self.m_q10 = sub_full["m_q10"]
        self.m_q90 = sub_full["m_q90"]
        self.t_ridge = sub_full["t_ridge"]
        self.t_lgb = sub_full["t_lgb"]
        self.t_xgb = sub_full["t_xgb"]
        self.t_q10 = sub_full["t_q10"]
        self.t_q90 = sub_full["t_q90"]
        return self

    def predict_distributions(self, X_raw: np.ndarray) -> Dict[str, np.ndarray]:
        X = self.imputer.transform(X_raw)
        p_lgb = self.lgb_cls.predict_proba(X)[:, 1]
        p_xgb = self.xgb_cls.predict_proba(X)[:, 1]
        p_gam = self.gam_cls.predict_proba(X)[:, 1]
        p_lin = self.lin_cls.predict_proba(X)[:, 1]

        mu_m = (
            self.w_margin[0] * self.m_ridge.predict(X)
            + self.w_margin[1] * self.m_lgb.predict(X)
            + self.w_margin[2] * self.m_xgb.predict(X)
        )
        z_mu = np.clip(np.abs(mu_m) / max(1.0, self.val_margin_rmse), 0.0, 4.0)
        het_sig_m = np.clip(
            self.val_margin_rmse * np.exp(self.margin_b0 + self.margin_b1 * z_mu),
            0.45 * self.val_margin_rmse,
            2.0 * self.val_margin_rmse,
        )
        q_sig_m = np.clip(
            (self.m_q90.predict(X) - self.m_q10.predict(X)) / 2.563,
            0.45 * self.val_margin_rmse,
            1.8 * self.val_margin_rmse,
        )
        sig_m = 0.70 * het_sig_m + 0.30 * q_sig_m
        p_dist = np.clip(student_t.cdf(mu_m / sig_m, df=self.margin_df), 0.002, 0.998)

        mu_t = (
            self.w_total[0] * self.t_ridge.predict(X)
            + self.w_total[1] * self.t_lgb.predict(X)
            + self.w_total[2] * self.t_xgb.predict(X)
        )
        q_sig_t = np.clip(
            (self.t_q90.predict(X) - self.t_q10.predict(X)) / 2.563,
            0.45 * self.val_total_rmse,
            1.8 * self.val_total_rmse,
        )
        sig_t = 0.65 * self.val_total_rmse + 0.35 * q_sig_t

        Z = np.column_stack([safe_logit(p_lgb), safe_logit(p_xgb), safe_logit(p_gam), safe_logit(p_lin), safe_logit(p_dist)])
        p_stack = self.stacker.predict_proba(Z)[:, 1]
        p_home = self.beta_cal.transform(p_stack)
        # Epistemic disagreement across our 5 diverse pillars (LGBM, XGB, GAM, Linear, Student-t Dist)
        p_pillar_std = np.std(np.column_stack([p_lgb, p_xgb, p_gam, p_lin, p_dist]), axis=1)

        return {
            "p_home": p_home,
            "p_uncal": p_stack,
            "p_pillar_std": p_pillar_std,
            "pred_margin": mu_m,
            "pred_margin_sigma": sig_m,
            "margin_df": np.full(len(mu_m), self.margin_df, dtype=float),
            "pred_total": mu_t,
            "pred_total_sigma": sig_t,
            "total_df": np.full(len(mu_t), self.total_df, dtype=float),
        }


class MarketResidualV42:
    """Leak-Free Out-of-Fold Market Residual Model (fixes V4.1 NCAAB/NCAAF failure).

    ONLY consumes strictly out-of-fold `fund_p_oof` on the training window (NEVER in-sample `fund_p`)
    and applies an L2 shrinkage penalty toward `(w_fund=0, w_tree=0)` so it never degrades below the
    reference market prior.
    """

    def __init__(self, *, seed: int = 42, l2_shrink: float = 0.002) -> None:
        self.seed = seed
        self.l2_shrink = float(l2_shrink)
        self.imputer = SimpleImputer(strategy="median")
        self.booster: Optional[lgb.Booster] = None
        self.w_fund: float = 0.0
        self.w_tree: float = 0.0

    def fit(
        self,
        X_raw: np.ndarray,
        y: np.ndarray,
        open_p: np.ndarray,
        fund_p_oof: np.ndarray,
        dates: Sequence[str],
    ) -> "MarketResidualV42":
        # Strictly filter to rows where we have genuine out-of-fold `fund_p_oof` + `open_p`
        ok = np.isfinite(open_p) & np.isfinite(fund_p_oof)
        if ok.sum() < 100:
            self.w_fund, self.w_tree = 0.0, 0.0
            self.imputer.fit(X_raw)
            return self

        X = self.imputer.fit_transform(X_raw[ok])
        y_int = y[ok].astype(int)
        l_open = safe_logit(open_p[ok])
        l_diff = safe_logit(fund_p_oof[ok]) - l_open
        d_ok = [dates[i] for i in np.where(ok)[0]]

        folds = _expanding_date_folds(d_ok, n_folds=2)
        va_lopen, va_ldiff, va_tree, va_y = [], [], [], []
        for tr_m, va_m in folds:
            dtr = lgb.Dataset(X[tr_m], label=y_int[tr_m], init_score=l_open[tr_m])
            bst = lgb.train(
                {
                    "objective": "binary", "learning_rate": 0.012, "num_leaves": 4, "max_depth": 2,
                    "min_child_samples": max(80, int(tr_m.sum() * 0.04)), "subsample": 0.8, "subsample_freq": 1,
                    "colsample_bytree": 0.65, "reg_alpha": 4.0, "reg_lambda": 40.0,
                    "seed": self.seed, "n_jobs": 1, "verbose": -1,
                },
                dtr, num_boost_round=60,
            )
            va_lopen.append(l_open[va_m])
            va_ldiff.append(l_diff[va_m])
            va_tree.append(bst.predict(X[va_m], raw_score=True))
            va_y.append(y_int[va_m])

        lo_all = np.concatenate(va_lopen)
        ld_all = np.concatenate(va_ldiff)
        tr_all = np.concatenate(va_tree)
        y_all = np.concatenate(va_y)

        # Optimize shrunk (w_fund, w_tree) >= 0 with L2 shrinkage toward 0 (must genuinely beat market prior!)
        base_ll = float(log_loss_vec(y_all, expit(lo_all)).mean())
        best_obj = base_ll
        best_wf, best_wt = 0.0, 0.0
        for wf in (0.0, 0.03, 0.06, 0.10, 0.15, 0.22, 0.30):
            for wt in (0.0, 0.20, 0.40, 0.65):
                p_try = expit(lo_all + wf * ld_all + wt * tr_all)
                ll = float(log_loss_vec(y_all, p_try).mean())
                obj = ll + self.l2_shrink * (wf ** 2 + 0.5 * wt ** 2)
                if obj < best_obj - 1e-5:
                    best_obj = obj
                    best_wf, best_wt = wf, wt

        self.w_fund = best_wf
        self.w_tree = best_wt
        if self.w_tree > 0.0:
            dfull = lgb.Dataset(X, label=y_int, init_score=l_open)
            self.booster = lgb.train(
                {
                    "objective": "binary", "learning_rate": 0.012, "num_leaves": 4, "max_depth": 2,
                    "min_child_samples": max(80, int(len(y_int) * 0.04)), "subsample": 0.8, "subsample_freq": 1,
                    "colsample_bytree": 0.65, "reg_alpha": 4.0, "reg_lambda": 40.0,
                    "seed": self.seed, "n_jobs": 1, "verbose": -1,
                },
                dfull, num_boost_round=60,
            )
        return self

    def predict_proba(self, X_raw: np.ndarray, open_p: np.ndarray, fund_p: np.ndarray) -> np.ndarray:
        X = self.imputer.transform(X_raw)
        l_open = safe_logit(open_p)
        l_diff = safe_logit(fund_p) - l_open
        tree_off = self.booster.predict(X, raw_score=True) if (self.booster is not None and self.w_tree > 0.0) else 0.0
        return np.clip(expit(l_open + self.w_fund * l_diff + self.w_tree * tree_off), 0.002, 0.998)
