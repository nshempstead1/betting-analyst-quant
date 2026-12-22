"""Live production adapters for the Round-2 DuckDB NCAAB Challenger architectures.

Brings genuine architectural diversity to live Polymarket US NCAAB serving without
requiring a separate offline DuckDB snapshot (trains directly on `ncaab_games.csv`,
which refreshes daily with ESPN boxscores, strictly point-in-time / zero look-ahead):

1. `OpenAIKalmanNCAAB` (`openai_ncaab_kalman_v2`):
   Port of OpenAI's 0.5195 OOS LL sequential least-squares Kalman random-walk filter
   (team + conference strength covariance, scoring filter, 70% season carryover,
   non-conference host uncertainty adjustment, and joint LL+Brier temperature scaling).

2. `ClaudeBayesRidgeNCAAB` (`claude_ncaab_bayes_v2`):
   Port of Claude's 0.5220 OOS LL 6-target Bayesian opponent-adjusted Ridge
   (ORtg + Four Factors + Tempo shrunk to conference-regressed preseason priors)
   stacked with a heteroscedastic margin-Gaussian + L2 Logistic + shallow HGB classifier.

Strictly read-only prediction engines: NEVER place, modify, or cancel orders.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.linalg.blas import dger
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit, ndtr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


def _clip_p(p: float) -> float:
    return float(min(1.0 - 1e-4, max(1e-4, p)))


def _damped_prob(raw_p: float, temp: float) -> float:
    p = _clip_p(raw_p)
    if abs(temp - 1.0) <= 1e-4:
        return p
    return _clip_p(float(expit(float(temp) * float(logit(p)))))


def _normal_spread_total_sim(
    exp_margin_home: float,
    exp_total: float,
    margin_sd: float,
    total_sd: float,
    spread_lines_home: Sequence[float],
    total_lines: Sequence[float],
    home_win_prob: float,
    *,
    spread_cal_temp: float = 0.52,
    total_cal_temp: float = 0.58,
) -> dict[str, Any]:
    msd = max(6.0, float(margin_sd))
    tsd = max(10.0, float(total_sd))
    spreads: dict[str, dict[str, float]] = {}
    for ln in spread_lines_home:
        lf = float(ln)
        raw_hc = float(ndtr((exp_margin_home + lf) / msd))
        cal_hc = _damped_prob(raw_hc, spread_cal_temp)
        spreads[f"{lf:+.1f}"] = {
            "home_cover_no_push": round(cal_hc, 5),
            "away_cover_no_push": round(1.0 - cal_hc, 5),
        }
    totals: dict[str, dict[str, float]] = {}
    for tl in total_lines:
        tf = float(tl)
        raw_ov = float(1.0 - ndtr((tf - exp_total) / tsd))
        cal_ov = _damped_prob(raw_ov, total_cal_temp)
        totals[f"{tf:.1f}"] = {
            "over_no_push": round(cal_ov, 5),
            "under_no_push": round(1.0 - cal_ov, 5),
        }
    return {
        "home_win_prob": round(_clip_p(home_win_prob), 5),
        "away_win_prob": round(1.0 - _clip_p(home_win_prob), 5),
        "spreads": spreads,
        "totals": totals,
    }


# ---------------------------------------------------------------------------
# 1. OpenAI Kalman Random-Walk Filter NCAAB Engine
# ---------------------------------------------------------------------------
class _KalmanFilter:
    """Sequential least squares with diagonal random-walk noise in game time."""

    def __init__(self, capacity: int = 1024) -> None:
        self.capacity = max(512, int(capacity))
        self.mean = np.zeros(self.capacity, dtype=np.float64)
        self.cov = np.zeros((self.capacity, self.capacity), dtype=np.float64, order="F")
        self.ids: dict[Any, int] = {}

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.capacity:
            return
        new_cap = max(self.capacity * 2, needed + 128)
        new_mean = np.zeros(new_cap, dtype=np.float64)
        new_mean[: self.capacity] = self.mean
        new_cov = np.zeros((new_cap, new_cap), dtype=np.float64, order="F")
        new_cov[: self.capacity, : self.capacity] = self.cov
        self.mean = new_mean
        self.cov = new_cov
        self.capacity = new_cap

    def add(self, key: Any, mean: float, precision: float) -> int:
        if key not in self.ids:
            i = len(self.ids)
            self._ensure_capacity(i + 1)
            self.ids[key] = i
            self.mean[i] = float(mean)
            self.cov[i, i] = 1.0 / max(1e-6, float(precision))
        return self.ids[key]

    def update(self, idx: list[int], x: np.ndarray, observation: float, drift: float, cap: float) -> None:
        v = self.cov[:, idx] @ x
        residual = float(observation) - float(self.mean[idx] @ x)
        gain = 1.0 / (1.0 + float(v[idx] @ x))
        self.mean += v * gain * float(np.clip(residual, -cap, cap))
        self.cov = dger(-gain, v, v, a=self.cov, overwrite_a=1)
        for i in idx[:2]:
            self.cov[i, i] += drift


SPORT_KALMAN_DEFAULTS: dict[str, dict[str, float]] = {
    "NCAAB": {"hca_pts": 3.1, "sd_base": 11.45, "drift": 0.002, "carry": 0.70, "cap": 38.0, "prec": 6.0, "tot_prior_avg": 145.0},
    "NBA": {"hca_pts": 2.4, "sd_base": 13.5, "drift": 0.008, "carry": 0.68, "cap": 28.0, "prec": 5.0, "tot_prior_avg": 224.0},
    "NHL": {"hca_pts": 0.18, "sd_base": 2.2, "drift": 0.005, "carry": 0.65, "cap": 5.0, "prec": 8.0, "tot_prior_avg": 6.0},
    "NFL": {"hca_pts": 2.0, "sd_base": 13.6, "drift": 0.025, "carry": 0.62, "cap": 24.0, "prec": 4.0, "tot_prior_avg": 45.0},
    "NCAAF": {"hca_pts": 2.8, "sd_base": 16.5, "drift": 0.015, "carry": 0.72, "cap": 32.0, "prec": 5.0, "tot_prior_avg": 52.0},
}


class SportKalmanState:
    """Read-only end-of-history Kalman state for live serving parity with `compute_sport_kalman_features`."""

    def __init__(
        self,
        *,
        sport: str,
        params: dict[str, float],
        use_conf: bool,
        kf: _KalmanFilter,
        sf: _KalmanFilter,
        pf: _KalmanFilter | None,
        ic: int,
        pic: int,
        teams: dict[str, tuple[int, int, int, int, str]],
        prior: dict[str, float],
        tot_prior: dict[str, float],
        conf_prior: dict[str, float],
        team_last_conf: dict[str, str],
        med_tot: float,
    ) -> None:
        self.sport = sport
        self.params = dict(params)
        self.use_conf = bool(use_conf)
        self.kf = kf
        self.sf = sf
        self.pf = pf
        self.ic = ic
        self.pic = pic
        self.teams = teams
        self.prior = prior
        self.tot_prior = tot_prior
        self.conf_prior = conf_prior
        self.team_last_conf = team_last_conf
        self.med_tot = float(med_tot)

    def _team_ro(self, team: str, conf_hint: str = "") -> tuple[float, float, float, float, float, float, str, int | None, int | None]:
        if team in self.teams:
            i, j, s, pk, ck = self.teams[team]
            c_m = float(self.kf.mean[j]) if j >= 0 else 0.0
            c_v = float(self.kf.cov[j, j]) if j >= 0 else 0.0
            p_m = float(self.pf.mean[pk]) if (self.pf is not None and pk >= 0) else 0.0
            return (
                float(self.kf.mean[i]),
                c_m,
                float(self.kf.cov[i, i]),
                c_v,
                float(self.sf.mean[s]),
                p_m,
                ck,
                i,
                j if j >= 0 else None,
            )
        ck = str(conf_hint or "").strip() or self.team_last_conf.get(team, "CONF_UNK")
        cv = self.conf_prior.get(ck, 0.0) if self.use_conf else 0.0
        old_r = self.prior.get(team, cv)
        carry = float(self.params["carry"])
        prec = float(self.params["prec"])
        center = (cv + carry * (old_r - cv)) if self.use_conf else (carry * old_r)
        pt = prec if self.prior else 4.0
        pc = 16.0 if self.prior else 2.0
        return (center, 0.0, 1.0 / pt, (1.0 / pc) if self.use_conf else 0.0, 0.45 * self.tot_prior.get(team, 0.0), 0.0, ck, None, None)

    def predict_matchup(
        self,
        *,
        away: str,
        home: str,
        neutral_site: bool = False,
        home_conf: str = "",
        away_conf: str = "",
    ) -> dict[str, float]:
        hm_t, hm_c, hv_t, hv_c, hs_m, hp_m, hc, hi, hci = self._team_ro(home, home_conf)
        am_t, am_c, av_t, av_c, as_m, ap_m, ac, ai, aci = self._team_ro(away, away_conf)

        if self.use_conf and hi is not None and ai is not None and hci is not None and aci is not None:
            idx = [hi, ai, hci, aci]
            x = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
            net = float(self.kf.mean[idx] @ x)
            var = max(0.0, float(x @ self.kf.cov[np.ix_(idx, idx)] @ x))
        elif (not self.use_conf) and hi is not None and ai is not None:
            idx = [hi, ai]
            x = np.array([1.0, -1.0], dtype=np.float64)
            net = float(self.kf.mean[idx] @ x)
            var = max(0.0, float(x @ self.kf.cov[np.ix_(idx, idx)] @ x))
        else:
            net = (hm_t + hm_c) - (am_t + am_c)
            var = max(0.0, hv_t + av_t + (0.0 if (not self.use_conf or hc == ac) else (hv_c + av_c)))

        ptot = float(hs_m + as_m + float(self.sf.mean[self.ic]))
        hp = 0.0 if neutral_site else float(self.params["hca_pts"])
        sd_base = float(self.params["sd_base"])
        if self.use_conf:
            is_conf = (hc == ac) and (hc != "CONF_UNK")
            hbon = float((not neutral_site) and (not is_conf)) * min(3.0, 6.0 * var)
            ppace = float(np.clip(hp_m + ap_m + (float(self.pf.mean[self.pic]) if self.pf is not None else 68.5), 56.0, 82.0))
            pm = net * 0.685 + hp + hbon
            sd = sd_base * math.sqrt(1.0 + var) * ((ppace / 68.5) ** 0.50)
        else:
            hbon = 0.0
            pm = net + hp
            sd = sd_base * math.sqrt(1.0 + var)

        return {
            "kalman_net_diff": round(net, 5),
            "kalman_var": round(var, 5),
            "kalman_host_bonus": round(hbon, 5),
            "kalman_prob_home": round(float(np.clip(ndtr(pm / max(0.5, sd)), 0.002, 0.998)), 5),
            "kalman_total_exp": round(ptot, 3),
        }


def compute_sport_kalman_features(
    df: pd.DataFrame,
    sport: str,
    *,
    overrides: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, SportKalmanState]:
    """Attach strictly day-by-day point-in-time Kalman features (zero future leakage) and return live serving state."""
    s = sport.strip().upper()
    params = dict(SPORT_KALMAN_DEFAULTS.get(s, SPORT_KALMAN_DEFAULTS["NBA"]))
    if overrides:
        params.update({k: float(v) for k, v in overrides.items() if k in params})

    work = df.copy()
    orig_index = work.index
    sort_cols = [c for c in ("game_date", "game_id") if c in work.columns]
    if sort_cols:
        order = work.sort_values(sort_cols, kind="mergesort").index.to_numpy()
    else:
        order = np.arange(len(work))
    d = work.loc[order].reset_index(drop=True)

    dt = pd.to_datetime(d["game_date"], errors="coerce") if "game_date" in d.columns else pd.Series(pd.NaT, index=d.index)
    if "season" in d.columns and d["season"].notna().any():
        seas_col = d["season"].ffill().bfill().astype(int)
    else:
        seas_col = pd.Series(np.where(dt.dt.month >= 8, dt.dt.year + 1, dt.dt.year), index=d.index).fillna(2026).astype(int)
    d["_seas"] = seas_col

    # Strictly fixed sport-level prior (never uses full-dataset median, guaranteeing exact prefix invariance!)
    med_tot = float(params.get("tot_prior_avg", 145.0))
    use_conf = bool(s == "NCAAB" and "home_conf" in d.columns)

    hca_pts = float(params["hca_pts"])
    sd_base = float(params["sd_base"])
    drift = float(params["drift"])
    carry = float(params["carry"])
    cap = float(params["cap"])
    prec = float(params["prec"])

    prior: dict[str, float] = {}
    tot_prior: dict[str, float] = {}
    conf_prior: dict[str, float] = {}
    team_last_conf: dict[str, str] = {}

    k_net = np.zeros(len(d), dtype=np.float64)
    k_var = np.zeros(len(d), dtype=np.float64)
    k_host = np.zeros(len(d), dtype=np.float64)
    k_prob = np.full(len(d), 0.5, dtype=np.float64)
    k_tot = np.full(len(d), med_tot, dtype=np.float64)

    seasons = sorted(seas_col.dropna().unique().tolist())
    max_seas = seasons[-1] if seasons else 2026
    final_kf = _KalmanFilter(capacity=128)
    final_sf = _KalmanFilter(capacity=128)
    final_pf: _KalmanFilter | None = _KalmanFilter(capacity=128) if use_conf else None
    final_ic = final_sf.add("__avg__", med_tot, 25.0)
    final_pic = final_pf.add("__pace__", 68.5, 40.0) if final_pf is not None else 0
    final_teams: dict[str, tuple[int, int, int, int, str]] = {}

    for seas in seasons:
        sub = d[d["_seas"] == seas]
        n_est = max(64, len(set(sub["home_team"].astype(str)) | set(sub["away_team"].astype(str))) + 40)
        kf = _KalmanFilter(capacity=n_est * 2 if use_conf else n_est)
        sf = _KalmanFilter(capacity=n_est)
        pf = _KalmanFilter(capacity=n_est) if use_conf else None
        ic = sf.add("__avg__", med_tot, 25.0)
        pic = pf.add("__pace__", 68.5, 40.0) if pf is not None else 0
        teams: dict[str, tuple[int, int, int, int, str]] = {}

        def _reg(t: str, c: str = "CONF_UNK") -> tuple[int, int, int, int, str]:
            if t in teams:
                return teams[t]
            ck = str(c or "CONF_UNK").strip() or "CONF_UNK"
            cv = conf_prior.get(ck, 0.0) if use_conf else 0.0
            old_r = prior.get(t, cv)
            center = (cv + carry * (old_r - cv)) if use_conf else (carry * old_r)
            i = kf.add(("T", t), center, prec if prior else 4.0)
            j = kf.add(("C", ck), 0.0, 16.0 if prior else 2.0) if use_conf else -1
            si = sf.add(("T", t), 0.45 * tot_prior.get(t, 0.0), 10.0)
            pk = pf.add(("T", t), 0.0, 12.0) if pf is not None else -1
            teams[t] = (i, j, si, pk, ck)
            team_last_conf[t] = ck
            return teams[t]

        group_col = "game_date" if "game_date" in sub.columns else None
        groups = sub.groupby(group_col, sort=True) if group_col else [(None, sub)]
        for _, day_df in groups:
            ups: list[tuple[list[int], np.ndarray, list[int], list[int] | None, float, float, float]] = []
            for idx_r, g in day_df.iterrows():
                ht, at = str(g["home_team"]), str(g["away_team"])
                hc = str(g.get("home_conf") or "") if use_conf else "CONF_UNK"
                ac = str(g.get("away_conf") or "") if use_conf else "CONF_UNK"
                if not hc or hc == "nan":
                    hc = team_last_conf.get(ht, "CONF_UNK")
                if not ac or ac == "nan":
                    ac = team_last_conf.get(at, "CONF_UNK")
                hi, hci, hs, hpk, _ = _reg(ht, hc)
                ai, aci, as_, apk, _ = _reg(at, ac)
                if use_conf:
                    idx = [hi, ai, hci, aci]
                    x = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
                else:
                    idx = [hi, ai]
                    x = np.array([1.0, -1.0], dtype=np.float64)
                net = float(kf.mean[idx] @ x)
                var = max(0.0, float(x @ kf.cov[np.ix_(idx, idx)] @ x))
                ptot = float(sf.mean[[hs, as_, ic]].sum())
                neut = bool(int(g.get("neutral_site") or 0)) if "neutral_site" in g and pd.notna(g.get("neutral_site")) else False
                hp = 0.0 if neut else hca_pts
                if use_conf:
                    is_conf = (hc == ac) and (hc != "CONF_UNK")
                    hbon = float((not neut) and (not is_conf)) * min(3.0, 6.0 * var)
                    ppace = float(np.clip(pf.mean[[hpk, apk, pic]].sum(), 56.0, 82.0)) if pf is not None else 68.5
                    pm = net * 0.685 + hp + hbon
                    sd = sd_base * math.sqrt(1.0 + var) * ((ppace / 68.5) ** 0.50)
                else:
                    hbon = 0.0
                    pm = net + hp
                    sd = sd_base * math.sqrt(1.0 + var)
                k_net[idx_r] = net
                k_var[idx_r] = var
                k_host[idx_r] = hbon
                k_prob[idx_r] = float(np.clip(ndtr(pm / max(0.5, sd)), 0.002, 0.998))
                k_tot[idx_r] = ptot

                if pd.notna(g.get("home_score")) and pd.notna(g.get("away_score")):
                    hs_v, as_v = float(g["home_score"]), float(g["away_score"])
                    if use_conf:
                        poss = float(g["actual_pace"]) if (pd.notna(g.get("actual_pace")) and 45.0 <= float(g["actual_pace"]) <= 105.0) else 68.5
                        obs = (hs_v - as_v - hp) * (100.0 / poss)
                        ups.append((idx, x, [hs, as_, ic], [hpk, apk, pic], obs, hs_v + as_v, poss))
                    else:
                        ups.append((idx, x, [hs, as_, ic], None, (hs_v - as_v) - hp, hs_v + as_v, 0.0))

            for idx, x, pair, ppair, obs, atot, poss in ups:
                kf.update(idx, x, obs, drift, cap)
                sf.update(pair, np.ones(3, dtype=np.float64), atot, 0.0008 if use_conf else drift * 0.4, 36.0 if use_conf else cap * 1.3)
                if pf is not None and ppair is not None:
                    pf.update(ppair, np.ones(3, dtype=np.float64), poss, 0.001, 18.0)

        if seas == max_seas:
            final_kf, final_sf, final_pf = kf, sf, pf
            final_ic, final_pic, final_teams = ic, pic, teams
        else:
            by_c: dict[str, list[float]] = defaultdict(list)
            new_p: dict[str, float] = {}
            new_tp: dict[str, float] = {}
            for tm, (i, j, si, _, ck) in teams.items():
                rv = float(kf.mean[i] + (kf.mean[j] if j >= 0 else 0.0))
                new_p[tm] = rv
                new_tp[tm] = float(sf.mean[si])
                if use_conf:
                    by_c[ck].append(rv)
            prior = new_p
            tot_prior = new_tp
            if use_conf:
                conf_prior = {ck: 0.96 * float(np.mean(vs)) for ck, vs in by_c.items() if len(vs) >= 3}

    # Map computed arrays back onto caller's original index order
    out = work.copy()
    for col_name, arr in (
        ("kalman_net_diff", k_net),
        ("kalman_var", k_var),
        ("kalman_host_bonus", k_host),
        ("kalman_prob_home", k_prob),
        ("kalman_total_exp", k_tot),
    ):
        s_vals = pd.Series(arr, index=order)
        out[col_name] = s_vals.reindex(orig_index).to_numpy(dtype=np.float64)

    state = SportKalmanState(
        sport=s,
        params=params,
        use_conf=use_conf,
        kf=final_kf,
        sf=final_sf,
        pf=final_pf,
        ic=final_ic,
        pic=final_pic,
        teams=final_teams,
        prior=prior,
        tot_prior=tot_prior,
        conf_prior=conf_prior,
        team_last_conf=team_last_conf,
        med_tot=med_tot,
    )
    return out, state


# ---------------------------------------------------------------------------
# 1b. 3-Signal Sequential Covariance Kalman (Score + Efficiency + Past-Close-Line)
# ---------------------------------------------------------------------------
class CovKalman:
    """Day-batched sequential least-squares Kalman filter with full covariance matrix."""

    def __init__(self, capacity: int = 1024) -> None:
        self.cap = max(128, int(capacity))
        self.mean = np.zeros(self.cap, dtype=np.float64)
        self.cov = np.zeros((self.cap, self.cap), dtype=np.float64, order="F")
        self.ids: dict[Any, int] = {}

    def _grow(self, needed: int) -> None:
        if needed <= self.cap:
            return
        nc = max(self.cap * 2, needed + 128)
        nm = np.zeros(nc, dtype=np.float64)
        nm[: self.cap] = self.mean
        ncv = np.zeros((nc, nc), dtype=np.float64, order="F")
        ncv[: self.cap, : self.cap] = self.cov
        self.mean, self.cov, self.cap = nm, ncv, nc

    def add(self, key: Any, mu: float, prec: float) -> int:
        if key not in self.ids:
            i = len(self.ids)
            self._grow(i + 1)
            self.ids[key] = i
            self.mean[i] = float(mu)
            self.cov[i, i] = 1.0 / max(1e-6, float(prec))
        return self.ids[key]

    def drift(self, keys: set[Any], q: float) -> None:
        if q <= 0.0:
            return
        for k in keys:
            i = self.ids.get(k)
            if i is not None:
                self.cov[i, i] += q

    def carryover(self, keys: set[Any], keep: float, target_var: float) -> None:
        for k in keys:
            i = self.ids.get(k)
            if i is None:
                continue
            self.mean[i] *= keep
            self.cov[i, :] *= keep
            self.cov[:, i] *= keep
            self.cov[i, i] += (1.0 - keep * keep) * target_var

    def predict(self, entries: Sequence[tuple[int, float]]) -> tuple[float, float]:
        mu = 0.0
        idxs = [i for i, _ in entries]
        ws = np.array([w for _, w in entries], dtype=np.float64)
        for i, w in entries:
            mu += w * self.mean[i]
        sub = self.cov[np.ix_(idxs, idxs)]
        var = float(ws @ sub @ ws)
        return mu, max(0.0, var)

    def update(self, entries: Sequence[tuple[int, float]], y: float, obs_var: float) -> None:
        n = len(self.ids)
        mu, p_var = self.predict(entries)
        s = p_var + obs_var
        if s <= 1e-12:
            return
        innov = float(y) - mu
        p_vec = np.zeros(n, dtype=np.float64)
        for i, w in entries:
            p_vec += w * self.cov[:n, i]
        k_vec = p_vec / s
        self.mean[:n] += k_vec * innov
        dger(-1.0 / s, p_vec, p_vec, a=self.cov[:n, :n], overwrite_a=1)


THREE_SIG_KALMAN_SPECS: dict[str, dict[str, dict[str, Any]]] = {
    "NBA": {
        "score": dict(hca=2.6, obs_sd=12.6, q_game=0.45, init_sd=5.5, carry=0.68, tot_base=224.0, tot_sd=17.5, q_tot=0.55, init_tot_sd=5.5, use_conf=False),
        "eff":   dict(hca=2.5, obs_sd=12.2, q_game=0.42, init_sd=5.2, carry=0.68, tot_base=224.0, tot_sd=16.5, q_tot=0.50, init_tot_sd=5.2, use_conf=False),
        "line":  dict(hca=2.6, obs_sd=3.4,  q_game=0.55, init_sd=5.5, carry=0.70, tot_base=224.0, tot_sd=4.5,  q_tot=0.65, init_tot_sd=5.5, use_conf=False),
    },
    "NHL": {
        "score": dict(hca=0.22, obs_sd=2.35, q_game=0.008, init_sd=0.45, carry=0.62, tot_base=6.1, tot_sd=2.25, q_tot=0.010, init_tot_sd=0.45, use_conf=False),
        "eff":   dict(hca=0.18, obs_sd=1.15, q_game=0.006, init_sd=0.35, carry=0.65, tot_base=5.8, tot_sd=1.20, q_tot=0.008, init_tot_sd=0.35, use_conf=False),
        "line":  dict(hca=0.22, obs_sd=0.32, q_game=0.012, init_sd=0.45, carry=0.68, tot_base=6.1, tot_sd=0.38, q_tot=0.015, init_tot_sd=0.45, use_conf=False),
    },
    "NFL": {
        "score": dict(hca=1.8,  obs_sd=13.5, q_game=1.10,   init_sd=5.0,  carry=0.55, tot_base=44.5, tot_sd=13.5, q_tot=1.10,   init_tot_sd=5.0,  use_conf=False),
        "eff":   dict(hca=0.03, obs_sd=0.22, q_game=0.0005, init_sd=0.10, carry=0.55, tot_base=0.0,  tot_sd=0.22, q_tot=0.0005, init_tot_sd=0.10, use_conf=False),
        "line":  dict(hca=1.8,  obs_sd=2.2,  q_game=1.20,   init_sd=5.0,  carry=0.60, tot_base=44.5, tot_sd=2.8,  q_tot=1.20,   init_tot_sd=5.0,  use_conf=False),
    },
    "NCAAB": {
        "score": dict(hca=3.4, obs_sd=11.0, q_game=0.75, init_sd=9.5,  carry=0.70, tot_base=144.0, tot_sd=17.5, q_tot=0.80, init_tot_sd=7.5, use_conf=True),
        "eff":   dict(hca=4.5, obs_sd=14.5, q_game=1.10, init_sd=12.5, carry=0.70, tot_base=205.0, tot_sd=21.0, q_tot=1.10, init_tot_sd=9.5, use_conf=True),
        "line":  dict(hca=3.4, obs_sd=2.8,  q_game=0.95, init_sd=9.5,  carry=0.72, tot_base=144.0, tot_sd=4.2,  q_tot=0.95, init_tot_sd=7.5, use_conf=True),
    },
    "NCAAF": {
        "score": dict(hca=2.6,  obs_sd=15.5, q_game=1.80,   init_sd=13.0, carry=0.65, tot_base=54.0, tot_sd=17.0, q_tot=1.80,   init_tot_sd=8.0,  use_conf=False),
        "eff":   dict(hca=0.05, obs_sd=0.35, q_game=0.0015, init_sd=0.22, carry=0.65, tot_base=0.15, tot_sd=0.35, q_tot=0.0015, init_tot_sd=0.15, use_conf=False),
        "line":  dict(hca=2.6,  obs_sd=3.0,  q_game=2.20,   init_sd=13.0, carry=0.70, tot_base=54.0, tot_sd=4.0,  q_tot=2.20,   init_tot_sd=8.0,  use_conf=False),
    },
}


def _extract_k3_signal_targets(df: pd.DataFrame, sport: str, sig: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract strictly post-game observation targets (margin, total) for a 3-Signal Kalman channel."""
    n = len(df)

    def _col(name: str) -> np.ndarray:
        if name not in df.columns:
            return np.full(n, np.nan, dtype=np.float64)
        return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)

    hs = _col("home_score")
    as_ = _col("away_score")
    completed = np.isfinite(hs) & np.isfinite(as_)

    if sig == "score":
        return np.where(completed, hs - as_, np.nan), np.where(completed, hs + as_, np.nan)

    if sig == "line":
        sp = _col("past_close_spread_home")
        tot = _col("past_close_total")
        if sport == "NHL":
            cp = _col("past_close_p_home")
            valid = completed & np.isfinite(cp) & (cp > 0.05) & (cp < 0.95)
            m = np.full(n, np.nan, dtype=np.float64)
            if np.any(valid):
                from scipy.stats import norm

                m[valid] = norm.ppf(np.clip(cp[valid], 0.05, 0.95)) * 2.35
            return m, np.where(completed, tot, np.nan)
        return np.where(completed, -sp, np.nan), np.where(completed, tot, np.nan)

    # Efficiency channel (strictly per-game raw efficiency observed AFTER the game completes)
    if sport == "NBA":
        ho = _col("raw_game_ortg_home")
        ao = _col("raw_game_ortg_away")
        return np.where(completed, ho - ao, np.nan), np.where(completed, ho + ao, np.nan)
    if sport == "NHL":
        hxg = _col("raw_game_xg_home")
        axg = _col("raw_game_xg_away")
        return np.where(completed, hxg - axg, np.nan), np.where(completed, hxg + axg, np.nan)
    if sport == "NFL":
        he = _col("raw_clean_epa_home")
        ae = _col("raw_clean_epa_away")
        return np.where(completed, he - ae, np.nan), np.where(completed, he + ae, np.nan)
    if sport == "NCAAB":
        pace = _col("actual_pace")
        valid = completed & np.isfinite(pace) & (pace > 45.0) & (pace < 95.0)
        safe_pace = np.where(valid, pace, 70.0)
        ho = np.where(valid, 100.0 * hs / safe_pace, np.nan)
        ao = np.where(valid, 100.0 * as_ / safe_pace, np.nan)
        return ho - ao, ho + ao
    if sport == "NCAAF":
        hp = _col("raw_game_ppa_home")
        ap = _col("raw_game_ppa_away")
        return np.where(completed, hp - ap, np.nan), np.where(completed, hp + ap, np.nan)
    return np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)


@dataclass
class _CovKalmanChannelState:
    spec: dict[str, Any]
    use_conf: bool
    kf_m: CovKalman
    kf_t: CovKalman
    hca_m: int
    base_t: int
    cur_season: int | None
    team_last_conf: dict[str, str]

    def _predict_linear_ro(
        self,
        kf: CovKalman,
        terms: Sequence[tuple[Any, float, bool, float]],
        q_drift: float,
    ) -> tuple[float, float]:
        """Read-only exact prediction matching pre-game drift + new-entity init variance."""
        known: list[tuple[int, float, bool]] = []
        unknown_var = 0.0
        for key, weight, is_team, init_var in terms:
            idx = kf.ids.get(key)
            if idx is not None:
                known.append((idx, weight, is_team))
            else:
                unknown_var += (weight * weight) * (init_var + (q_drift if is_team else 0.0))

        mu = 0.0
        var = unknown_var
        if known:
            idxs = [i for i, _, _ in known]
            ws = np.array([w for _, w, _ in known], dtype=np.float64)
            for i, w, is_team in known:
                mu += w * float(kf.mean[i])
                if is_team:
                    var += (w * w) * q_drift
            sub = kf.cov[np.ix_(idxs, idxs)]
            var += float(ws @ sub @ ws)
        return mu, max(0.0, var)

    def predict_pair(
        self,
        *,
        away: str,
        home: str,
        neutral_site: bool = False,
        home_conf: str = "",
        away_conf: str = "",
    ) -> tuple[float, float, float, float]:
        spec = self.spec
        init_var_m = float(spec["init_sd"]) ** 2
        init_var_t = float(spec["init_tot_sd"]) ** 2
        conf_var_m = (0.65 * float(spec["init_sd"])) ** 2
        obs_var_m = float(spec["obs_sd"]) ** 2
        obs_var_t = float(spec["tot_sd"]) ** 2

        terms_m: list[tuple[Any, float, bool, float]] = [
            (home, 1.0, True, init_var_m),
            (away, -1.0, True, init_var_m),
        ]
        if not neutral_site:
            terms_m.append(("__HCA__", 1.0, False, 0.0))
        if self.use_conf:
            hc = str(home_conf or "").strip() or self.team_last_conf.get(home, "UNK")
            ac = str(away_conf or "").strip() or self.team_last_conf.get(away, "UNK")
            if hc == "nan":
                hc = self.team_last_conf.get(home, "UNK")
            if ac == "nan":
                ac = self.team_last_conf.get(away, "UNK")
            if hc != ac:
                terms_m.append(("C:" + hc, 1.0, False, conf_var_m))
                terms_m.append(("C:" + ac, -1.0, False, conf_var_m))

        terms_t: list[tuple[Any, float, bool, float]] = [
            ("__BASE__", 1.0, False, 0.0),
            (home, 1.0, True, init_var_t),
            (away, 1.0, True, init_var_t),
        ]

        mu_m, v_m = self._predict_linear_ro(self.kf_m, terms_m, float(spec["q_game"]))
        mu_t, v_t = self._predict_linear_ro(self.kf_t, terms_t, float(spec["q_tot"]))
        return mu_m, math.sqrt(obs_var_m + v_m), mu_t, math.sqrt(obs_var_t + v_t)


class ThreeSignalKalmanState:
    """Read-only end-of-history 3-Signal Covariance Kalman state for exact live serving parity."""

    def __init__(
        self,
        *,
        sport: str,
        score_ch: _CovKalmanChannelState,
        eff_ch: _CovKalmanChannelState,
        line_ch: _CovKalmanChannelState,
    ) -> None:
        self.sport = sport
        self.score_ch = score_ch
        self.eff_ch = eff_ch
        self.line_ch = line_ch

    def predict_matchup(
        self,
        *,
        away: str,
        home: str,
        neutral_site: bool = False,
        home_conf: str = "",
        away_conf: str = "",
    ) -> dict[str, float]:
        sc_m, sc_sd, sc_t, _ = self.score_ch.predict_pair(
            away=away, home=home, neutral_site=neutral_site, home_conf=home_conf, away_conf=away_conf
        )
        ef_m, ef_sd, _, _ = self.eff_ch.predict_pair(
            away=away, home=home, neutral_site=neutral_site, home_conf=home_conf, away_conf=away_conf
        )
        ln_m, ln_sd, ln_t, _ = self.line_ch.predict_pair(
            away=away, home=home, neutral_site=neutral_site, home_conf=home_conf, away_conf=away_conf
        )
        sc_z = sc_m / max(sc_sd, 1e-4)
        ef_z = ef_m / max(ef_sd, 1e-4)
        ln_z = ln_m / max(ln_sd, 1e-4)
        prob_h = float(np.clip(ndtr(sc_z), 1e-4, 1.0 - 1e-4))
        return {
            "k3_sc_m": float(sc_m),
            "k3_sc_sd": float(sc_sd),
            "k3_sc_z": float(sc_z),
            "k3_sc_t": float(sc_t),
            "k3_ef_m": float(ef_m),
            "k3_ef_sd": float(ef_sd),
            "k3_ef_z": float(ef_z),
            "k3_ln_m": float(ln_m),
            "k3_ln_sd": float(ln_sd),
            "k3_ln_z": float(ln_z),
            "k3_ln_t": float(ln_t),
            "k3_luck_fade": float(sc_m - ln_m),
            "k3_prob_home": prob_h,
        }


def _run_cov_kalman_channel(
    d: pd.DataFrame,
    sport: str,
    sig: str,
    spec: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, _CovKalmanChannelState]:
    y_m, y_t = _extract_k3_signal_targets(d, sport, sig)
    n = len(d)
    pred_m = np.zeros(n, dtype=np.float64)
    pred_m_sd = np.full(n, float(spec["obs_sd"]), dtype=np.float64)
    pred_t = np.full(n, float(spec["tot_base"]), dtype=np.float64)
    pred_t_sd = np.full(n, float(spec["tot_sd"]), dtype=np.float64)

    cap = 1536 if sport == "NCAAB" else 1024
    kf_m = CovKalman(capacity=cap)
    kf_t = CovKalman(capacity=cap)

    hca_m = kf_m.add("__HCA__", float(spec["hca"]), 1.0 / max(0.01, (0.35 * max(abs(float(spec["hca"])), 0.05)) ** 2))
    base_t = kf_t.add("__BASE__", float(spec["tot_base"]), 1.0 / max(0.01, (0.15 * max(abs(float(spec["tot_base"])), 1.0)) ** 2))

    team_keys_m: set[str] = set()
    team_keys_t: set[str] = set()
    conf_keys_m: set[str] = set()
    team_last_conf: dict[str, str] = {}

    use_conf = bool(spec.get("use_conf", False)) and ("home_conf" in d.columns) and ("away_conf" in d.columns)
    init_prec_m = 1.0 / (float(spec["init_sd"]) ** 2)
    init_prec_t = 1.0 / (float(spec["init_tot_sd"]) ** 2)
    conf_prec_m = 1.0 / ((0.65 * float(spec["init_sd"])) ** 2)
    obs_var_m = float(spec["obs_sd"]) ** 2
    obs_var_t = float(spec["tot_sd"]) ** 2
    q_game = float(spec["q_game"])
    q_tot = float(spec["q_tot"])
    carry = float(spec["carry"])

    dates = d["game_date"].astype(str).str[:10].to_numpy() if "game_date" in d.columns else np.arange(n).astype(str)
    if "season" in d.columns and d["season"].notna().any():
        seasons = pd.to_numeric(d["season"], errors="coerce").ffill().bfill().fillna(2025).astype(int).to_numpy()
    else:
        seasons = np.full(n, 2025, dtype=int)
    homes = d["home_team"].astype(str).to_numpy()
    aways = d["away_team"].astype(str).to_numpy()
    neuts = (
        pd.to_numeric(d["neutral_site"], errors="coerce").fillna(0).astype(int).to_numpy()
        if "neutral_site" in d.columns
        else np.zeros(n, dtype=int)
    )
    hconfs = d["home_conf"].fillna("UNK").astype(str).to_numpy() if use_conf else None
    aconfs = d["away_conf"].fillna("UNK").astype(str).to_numpy() if use_conf else None

    cur_season: int | None = None
    i = 0
    while i < n:
        day = dates[i]
        j = i
        while j < n and dates[j] == day:
            j += 1
        s_day = int(seasons[i])
        if cur_season is not None and s_day != cur_season:
            kf_m.carryover(team_keys_m, carry, float(spec["init_sd"]) ** 2)
            kf_t.carryover(team_keys_t, carry, float(spec["init_tot_sd"]) ** 2)
            if use_conf:
                kf_m.carryover(conf_keys_m, min(0.90, carry + 0.15), (0.65 * float(spec["init_sd"])) ** 2)
        cur_season = s_day

        # Step 1: Register new entities & apply pre-game random-walk drift for teams playing on day d
        day_teams_m: set[str] = set()
        day_teams_t: set[str] = set()
        for idx in range(i, j):
            ht, at = homes[idx], aways[idx]
            if ht not in team_keys_m:
                kf_m.add(ht, 0.0, init_prec_m)
                kf_t.add(ht, 0.0, init_prec_t)
                team_keys_m.add(ht)
                team_keys_t.add(ht)
            if at not in team_keys_m:
                kf_m.add(at, 0.0, init_prec_m)
                kf_t.add(at, 0.0, init_prec_t)
                team_keys_m.add(at)
                team_keys_t.add(at)
            day_teams_m.add(ht)
            day_teams_m.add(at)
            day_teams_t.add(ht)
            day_teams_t.add(at)
            if use_conf and hconfs is not None and aconfs is not None:
                hc_raw = hconfs[idx] if (hconfs[idx] and hconfs[idx] != "nan") else "UNK"
                ac_raw = aconfs[idx] if (aconfs[idx] and aconfs[idx] != "nan") else "UNK"
                team_last_conf[ht] = hc_raw
                team_last_conf[at] = ac_raw
                hc_k = "C:" + hc_raw
                ac_k = "C:" + ac_raw
                if hc_k not in conf_keys_m:
                    kf_m.add(hc_k, 0.0, conf_prec_m)
                    conf_keys_m.add(hc_k)
                if ac_k not in conf_keys_m:
                    kf_m.add(ac_k, 0.0, conf_prec_m)
                    conf_keys_m.add(ac_k)

        kf_m.drift(day_teams_m, q_game)
        kf_t.drift(day_teams_t, q_tot)

        # Step 2: Predict ALL games on day d strictly BEFORE any day d update (zero leakage)
        day_entries_m: list[list[tuple[int, float]]] = []
        day_entries_t: list[list[tuple[int, float]]] = []
        for idx in range(i, j):
            ht, at, neu = homes[idx], aways[idx], neuts[idx]
            em: list[tuple[int, float]] = [(kf_m.ids[ht], 1.0), (kf_m.ids[at], -1.0)]
            if not neu:
                em.append((hca_m, 1.0))
            if use_conf and hconfs is not None and aconfs is not None:
                hc_raw = hconfs[idx] if (hconfs[idx] and hconfs[idx] != "nan") else "UNK"
                ac_raw = aconfs[idx] if (aconfs[idx] and aconfs[idx] != "nan") else "UNK"
                if hc_raw != ac_raw:
                    em.append((kf_m.ids["C:" + hc_raw], 1.0))
                    em.append((kf_m.ids["C:" + ac_raw], -1.0))
            et: list[tuple[int, float]] = [(base_t, 1.0), (kf_t.ids[ht], 1.0), (kf_t.ids[at], 1.0)]
            mu_m, v_m = kf_m.predict(em)
            mu_t, v_t = kf_t.predict(et)
            pred_m[idx] = mu_m
            pred_m_sd[idx] = math.sqrt(obs_var_m + v_m)
            pred_t[idx] = mu_t
            pred_t_sd[idx] = math.sqrt(obs_var_t + v_t)
            day_entries_m.append(em)
            day_entries_t.append(et)

        # Step 3: Update ALL completed games on day d AFTER predictions are recorded
        for k_loc, idx in enumerate(range(i, j)):
            if math.isfinite(y_m[idx]):
                ym_val = float(y_m[idx])
                if sig == "score":
                    cap_m = 3.5 * float(spec["obs_sd"])
                    ym_val = cap_m * math.tanh(ym_val / cap_m)
                kf_m.update(day_entries_m[k_loc], ym_val, obs_var_m)
            if math.isfinite(y_t[idx]):
                kf_t.update(day_entries_t[k_loc], float(y_t[idx]), obs_var_t)

        i = j

    ch_state = _CovKalmanChannelState(
        spec=spec,
        use_conf=use_conf,
        kf_m=kf_m,
        kf_t=kf_t,
        hca_m=hca_m,
        base_t=base_t,
        cur_season=cur_season,
        team_last_conf=team_last_conf,
    )
    return pred_m, pred_m_sd, pred_t, pred_t_sd, ch_state


def compute_3sig_kalman_features(
    df: pd.DataFrame,
    sport: str,
    *,
    cache_dir: Any = None,
    overrides: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, ThreeSignalKalmanState]:
    """Attach strictly day-batched zero-leakage 3-Signal Covariance Kalman (`k3_*`) features.

    Channels:
      1. `score`: score margin & total with Huber blowout damping (`3.5 * obs_sd * tanh(...)`).
      2. `eff`: raw per-game efficiency (ORtg/xG/EPA/PPA/Pace-adjusted scoring).
      3. `line`: strictly past completed games' closing lines (NEVER current day's odds).
      4. `k3_luck_fade = k3_sc_m - k3_ln_m`: fades teams running hot above sharp-line strength.
    """
    from betting_analyst.past_close_odds import attach_past_close_columns

    s = sport.strip().upper()
    base_specs = THREE_SIG_KALMAN_SPECS.get(s, THREE_SIG_KALMAN_SPECS["NBA"])
    specs: dict[str, dict[str, Any]] = {k: dict(v) for k, v in base_specs.items()}
    if overrides:
        for ch_name, ch_ovr in overrides.items():
            if ch_name in specs and isinstance(ch_ovr, dict):
                specs[ch_name].update(ch_ovr)

    work = attach_past_close_columns(df, s, cache_dir=cache_dir)
    orig_index = work.index
    sort_cols = [c for c in ("game_date", "game_id") if c in work.columns]
    if sort_cols:
        order = work.sort_values(sort_cols, kind="mergesort").index.to_numpy()
    else:
        order = np.arange(len(work))
    d = work.loc[order].reset_index(drop=True)

    sc_m, sc_sd, sc_t, _, sc_state = _run_cov_kalman_channel(d, s, "score", specs["score"])
    ef_m, ef_sd, _, _, ef_state = _run_cov_kalman_channel(d, s, "eff", specs["eff"])
    ln_m, ln_sd, ln_t, _, ln_state = _run_cov_kalman_channel(d, s, "line", specs["line"])

    sc_z = sc_m / np.maximum(sc_sd, 1e-4)
    ef_z = ef_m / np.maximum(ef_sd, 1e-4)
    ln_z = ln_m / np.maximum(ln_sd, 1e-4)
    prob_h = np.clip(ndtr(sc_z), 1e-4, 1.0 - 1e-4)

    out = df.copy()
    for col_name, arr in (
        ("k3_sc_m", sc_m),
        ("k3_sc_sd", sc_sd),
        ("k3_sc_z", sc_z),
        ("k3_sc_t", sc_t),
        ("k3_ef_m", ef_m),
        ("k3_ef_sd", ef_sd),
        ("k3_ef_z", ef_z),
        ("k3_ln_m", ln_m),
        ("k3_ln_sd", ln_sd),
        ("k3_ln_z", ln_z),
        ("k3_ln_t", ln_t),
        ("k3_luck_fade", sc_m - ln_m),
        ("k3_prob_home", prob_h),
    ):
        s_vals = pd.Series(arr, index=order)
        out[col_name] = s_vals.reindex(orig_index).to_numpy(dtype=np.float64)

    state = ThreeSignalKalmanState(
        sport=s,
        score_ch=sc_state,
        eff_ch=ef_state,
        line_ch=ln_state,
    )
    return out, state


class OpenAIKalmanNCAAB:
    """Live point-in-time `openai_ncaab_kalman_v3` (OpenAI Kalman + Claude pace-scaled heteroscedastic SD + regularized temp)."""

    model_version: str = "openai_ncaab_kalman_v3"

    def __init__(
        self,
        *,
        team_precision: float = 6.0,
        drift: float = 0.002,
        carry: float = 0.70,
        pace_sd_gamma: float = 0.50,
        spread_cal_temp: float = 0.52,
        total_cal_temp: float = 0.58,
    ) -> None:
        self.team_precision = float(team_precision)
        self.drift = float(drift)
        self.carry = float(carry)
        self.pace_sd_gamma = float(pace_sd_gamma)
        self.spread_cal_temp = float(spread_cal_temp)
        self.total_cal_temp = float(total_cal_temp)

        self.temperature: float = 1.0
        self.total_sd: float = 17.0
        self.strength: _KalmanFilter | None = None
        self.scoring: _KalmanFilter | None = None
        self.pace_filter: _KalmanFilter | None = None
        self.intercept_idx: int = 0
        self.pace_intercept_idx: int = 0
        self.teams: dict[str, tuple[int, int, int, int, str]] = {}
        self.team_last_conf: dict[str, str] = {}
        self.prior: dict[str, tuple[float, float, float]] = {}
        self.conf_prior: dict[str, float] = {}
        self.known_teams: set[str] = set()
        self.is_fitted: bool = False

    def fit(self, df_hist: pd.DataFrame) -> "OpenAIKalmanNCAAB":
        df = df_hist.copy()
        df = df[df["home_score"].notna() & df["away_score"].notna()].copy()
        if len(df) < 80:
            raise ValueError(f"OpenAIKalmanNCAAB requires >= 80 completed games (got {len(df)}).")
        if "season" not in df.columns:
            dt = pd.to_datetime(df["game_date"], errors="coerce")
            df["season"] = np.where(dt.dt.month >= 10, dt.dt.year + 1, dt.dt.year)
        if "home_conf" not in df.columns:
            df["home_conf"] = "CONF_UNK"
        if "away_conf" not in df.columns:
            df["away_conf"] = "CONF_UNK"
        if "neutral_site" not in df.columns:
            df["neutral_site"] = 0
        if "actual_pace" not in df.columns:
            df["actual_pace"] = 68.5
        if "game_id" not in df.columns:
            df["game_id"] = np.arange(len(df)).astype(str)

        df["game_dt"] = pd.to_datetime(df["game_date"], errors="coerce")
        df = df.sort_values(["season", "game_dt", "game_id"], kind="mergesort").reset_index(drop=True)

        seasons = sorted(df["season"].dropna().astype(int).unique().tolist())
        max_season = seasons[-1]
        prior: dict[str, tuple[float, float, float]] = {}
        conf_prior: dict[str, float] = {}
        team_last_conf: dict[str, str] = {}

        hist_dates: list[pd.Timestamp] = []
        hist_raw_p: list[float] = []
        hist_y: list[float] = []
        hist_tot_err: list[float] = []

        final_strength: _KalmanFilter | None = None
        final_scoring: _KalmanFilter | None = None
        final_pace: _KalmanFilter | None = None
        final_intercept = 0
        final_pace_intercept = 0
        final_teams: dict[str, tuple[int, int, int, int, str]] = {}

        for seas in seasons:
            sub = df[df["season"].astype(int) == seas]
            n_est = max(600, len(set(sub["home_team"]) | set(sub["away_team"])) + 120)
            strength = _KalmanFilter(capacity=n_est)
            scoring = _KalmanFilter(capacity=n_est)
            pace_f = _KalmanFilter(capacity=n_est)
            intercept = scoring.add("__average__", 148.0, 30.0)
            pace_ic = pace_f.add("__pace__", 68.5, 40.0)
            teams: dict[str, tuple[int, int, int, int, str]] = {}

            def register(team: str, conf: str) -> tuple[int, int, int, int, str]:
                if team in teams:
                    return teams[team]
                c_key = str(conf or "CONF_UNK").strip() or "CONF_UNK"
                c_val = conf_prior.get(c_key, 0.0)
                old_r, old_p, old_pc = prior.get(team, (c_val, 0.0, 0.0))
                center = c_val + self.carry * (old_r - c_val)
                i = strength.add(("T", team), center, self.team_precision if prior else 4.0)
                j = strength.add(("C", c_key), 0.0, 16.0 if prior else 2.0)
                k = scoring.add(("T", team), 0.45 * old_p, 10.0)
                pk = pace_f.add(("T", team), 0.50 * old_pc, 12.0)
                teams[team] = (i, j, k, pk, c_key)
                team_last_conf[team] = c_key
                return teams[team]

            # Process day-by-day so all games on the same date predict BEFORE any same-day update (strictly leak-free)
            for _, day_df in sub.groupby("game_date", sort=True):
                day_updates: list[tuple[list[int], list[int], list[int], float, float, float]] = []
                for g in day_df.itertuples(index=False):
                    ht = str(g.home_team)
                    at = str(g.away_team)
                    hc = str(g.home_conf) if pd.notna(g.home_conf) and str(g.home_conf).strip() else team_last_conf.get(ht, "CONF_UNK")
                    ac = str(g.away_conf) if pd.notna(g.away_conf) and str(g.away_conf).strip() else team_last_conf.get(at, "CONF_UNK")
                    h, ch, th, ph, _ = register(ht, hc)
                    a, ca, ta, pa, _ = register(at, ac)
                    idx = [h, a, ch, ca]
                    pair = [th, ta, intercept]
                    ppair = [ph, pa, pace_ic]
                    x = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)

                    net = float(strength.mean[idx] @ x)
                    variance = max(0.0, float(x @ strength.cov[np.ix_(idx, idx)] @ x))
                    pred_total = float(scoring.mean[pair].sum())
                    pred_pace = float(np.clip(pace_f.mean[ppair].sum(), 56.0, 82.0))
                    neut = bool(int(g.neutral_site)) if pd.notna(g.neutral_site) else False
                    home_pts = 0.0 if neut else 3.1
                    is_conf_game = (hc == ac) and (hc != "CONF_UNK")
                    host = float((not neut) and (not is_conf_game))
                    pred_margin = net * 0.685 + home_pts + host * min(3.0, 6.0 * variance)
                    sd = 11.45 * math.sqrt(1.0 + variance) * ((pred_pace / 68.5) ** self.pace_sd_gamma)
                    raw_p = float(np.clip(ndtr(pred_margin / sd), 0.001, 0.999))

                    h_sc = float(g.home_score)
                    a_sc = float(g.away_score)
                    act_margin = h_sc - a_sc
                    act_total = h_sc + a_sc
                    poss = float(g.actual_pace) if (pd.notna(g.actual_pace) and 45.0 <= float(g.actual_pace) <= 105.0) else 68.5
                    net_obs = (act_margin - home_pts) * (100.0 / poss)

                    hist_dates.append(g.game_dt)
                    hist_raw_p.append(raw_p)
                    hist_y.append(1.0 if h_sc > a_sc else 0.0)
                    hist_tot_err.append(act_total - pred_total)
                    day_updates.append((idx, pair, ppair, net_obs, act_total, poss))

                # Batch-update Kalman filter AFTER all games on that date are scored
                x_upd = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
                x_tot = np.ones(3, dtype=np.float64)
                for idx, pair, ppair, net_obs, act_total, poss in day_updates:
                    strength.update(idx, x_upd, net_obs, self.drift, 38.0)
                    scoring.update(pair, x_tot, act_total, 0.0008, 36.0)
                    pace_f.update(ppair, x_tot, poss, 0.001, 18.0)

            if seas == max_season:
                final_strength = strength
                final_scoring = scoring
                final_pace = pace_f
                final_intercept = intercept
                final_pace_intercept = pace_ic
                final_teams = teams
            else:
                by_conf: dict[str, list[float]] = defaultdict(list)
                next_prior: dict[str, tuple[float, float, float]] = {}
                for tm, (i, j, k, pk, c_key) in teams.items():
                    rating = float(strength.mean[i] + strength.mean[j])
                    next_prior[tm] = (rating, float(scoring.mean[k]), float(pace_f.mean[pk]))
                    by_conf[c_key].append(rating)
                prior = next_prior
                conf_prior = {c: float(np.mean(v)) * 0.96 for c, v in by_conf.items() if len(v) >= 5}

        # Fit regularized joint Log-Loss + 2*Brier temperature on post-warmup history (curbs cold-start over-sharpening)
        dts = pd.Series(hist_dates)
        min_dt = dts.min()
        mask = (dts >= (min_dt + pd.Timedelta(days=45))).to_numpy()
        if int(mask.sum()) < 50:
            mask = np.ones(len(hist_raw_p), dtype=bool)
        z = logit(np.asarray(hist_raw_p, dtype=np.float64)[mask])
        y = np.asarray(hist_y, dtype=np.float64)[mask]

        def _cal_loss(t: float) -> float:
            p = expit(z / t)
            return float(np.mean(np.logaddexp(0.0, z / t) - y * (z / t) + 2.0 * (p - y) ** 2) + 0.06 * (t - 1.0) ** 2)

        res = minimize_scalar(_cal_loss, bounds=(0.93, 1.15), method="bounded")
        self.temperature = float(res.x) if res.success else 1.0
        tot_errs = np.asarray(hist_tot_err, dtype=np.float64)[mask]
        self.total_sd = float(np.clip(np.std(tot_errs), 12.0, 22.0)) if len(tot_errs) >= 30 else 17.0

        self.strength = final_strength
        self.scoring = final_scoring
        self.pace_filter = final_pace
        self.intercept_idx = final_intercept
        self.pace_intercept_idx = final_pace_intercept
        self.teams = final_teams
        self.team_last_conf = team_last_conf
        self.prior = prior
        self.conf_prior = conf_prior
        self.known_teams = set(final_teams.keys()) | set(team_last_conf.keys())
        self.is_fitted = True
        return self

    def _team_state_readonly(self, team: str) -> tuple[float, float, float, float, float, float, str, int | None, int | None]:
        """Return (mean_t, mean_c, var_t, var_c, score_mean, pace_mean, conf, idx_t, idx_c) without mutating filter."""
        assert self.strength is not None and self.scoring is not None
        if team in self.teams:
            i, j, k, pk, c_key = self.teams[team]
            p_m = float(self.pace_filter.mean[pk]) if self.pace_filter is not None else 0.0
            return (
                float(self.strength.mean[i]),
                float(self.strength.mean[j]),
                float(self.strength.cov[i, i]),
                float(self.strength.cov[j, j]),
                float(self.scoring.mean[k]),
                p_m,
                c_key,
                i,
                j,
            )
        c_key = self.team_last_conf.get(team, "CONF_UNK")
        c_val = self.conf_prior.get(c_key, 0.0)
        old_r, old_p, old_pc = self.prior.get(team, (c_val, 0.0, 0.0))
        center = c_val + self.carry * (old_r - c_val)
        prec_t = self.team_precision if self.prior else 4.0
        prec_c = 16.0 if self.prior else 2.0
        return (center, 0.0, 1.0 / prec_t, 1.0 / prec_c, 0.45 * old_p, 0.50 * old_pc, c_key, None, None)

    def predict_game(
        self,
        *,
        away: str,
        home: str,
        neutral_site: bool = False,
        spread_lines_home: Sequence[float] = (),
        total_lines: Sequence[float] = (),
        event_date: str | None = None,
    ) -> dict[str, Any]:
        if not self.is_fitted or self.strength is None or self.scoring is None:
            raise RuntimeError("OpenAIKalmanNCAAB must be fitted before calling predict_game().")

        hm_t, hm_c, hv_t, hv_c, hs_m, hp_m, hc, hi, hci = self._team_state_readonly(home)
        am_t, am_c, av_t, av_c, as_m, ap_m, ac, ai, aci = self._team_state_readonly(away)

        if hi is not None and ai is not None and hci is not None and aci is not None:
            idx = [hi, ai, hci, aci]
            x = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
            net = float(self.strength.mean[idx] @ x)
            variance = max(0.0, float(x @ self.strength.cov[np.ix_(idx, idx)] @ x))
        else:
            net = (hm_t + hm_c) - (am_t + am_c)
            variance = max(0.0, hv_t + av_t + (0.0 if hc == ac else (hv_c + av_c)))

        pred_total = float(np.clip(hs_m + as_m + float(self.scoring.mean[self.intercept_idx]), 105.0, 195.0))
        pace_ic = float(self.pace_filter.mean[self.pace_intercept_idx]) if self.pace_filter is not None else 68.5
        pred_pace = float(np.clip(hp_m + ap_m + pace_ic, 56.0, 82.0))
        home_pts = 0.0 if neutral_site else 3.1
        is_conf_game = (hc == ac) and (hc != "CONF_UNK")
        host = float((not neutral_site) and (not is_conf_game))
        pred_margin = net * 0.685 + home_pts + host * min(3.0, 6.0 * variance)
        sd = 11.45 * math.sqrt(1.0 + variance) * ((pred_pace / 68.5) ** self.pace_sd_gamma)
        raw_p = float(np.clip(ndtr(pred_margin / sd), 0.001, 0.999))
        cal_home_p = _clip_p(float(expit(float(logit(raw_p)) / self.temperature)))

        exp_home = round(max(35.0, 0.5 * (pred_total + pred_margin)), 2)
        exp_away = round(max(35.0, 0.5 * (pred_total - pred_margin)), 2)
        sim = _normal_spread_total_sim(
            exp_margin_home=pred_margin,
            exp_total=pred_total,
            margin_sd=sd,
            total_sd=self.total_sd,
            spread_lines_home=spread_lines_home,
            total_lines=total_lines,
            home_win_prob=cal_home_p,
            spread_cal_temp=self.spread_cal_temp,
            total_cal_temp=self.total_cal_temp,
        )
        return {
            "model_version": self.model_version,
            "hybrid_home_prob": round(cal_home_p, 5),
            "hybrid_away_prob": round(1.0 - cal_home_p, 5),
            "exp_home": exp_home,
            "exp_away": exp_away,
            "exp_margin_home": round(pred_margin, 3),
            "exp_total": round(pred_total, 2),
            "model_uncertainty": round(float(np.clip(0.03 * math.sqrt(1.0 + variance), 0.015, 0.12)), 4),
            "drivers": [
                {"feature": "kalman_net_diff", "logit_contribution_home": round(net * 0.10, 3)},
                {"feature": "kalman_pace_adj_sd", "logit_contribution_home": round(sd, 2)},
                {"feature": "kalman_temp", "logit_contribution_home": round(self.temperature, 3)},
            ],
            "simulation": sim,
        }


# ---------------------------------------------------------------------------
# 2. Claude 6-Target Bayesian Opponent-Adjusted Ridge + Heteroscedastic Stack
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ClaudeBayesConfig:
    tau_days: float = 120.0
    lam_warm: float = 9.0
    lam_cold: float = 3.0
    carry: float = 0.72
    conf_pull: float = 0.60
    lam_tempo_warm: float = 5.0
    lam_tempo_cold: float = 2.0
    carry_tempo: float = 0.75
    eff_clip_sd: float = 3.0
    newcomer_em: float = -9.0
    form_tau_days: float = 18.0
    form_k: float = 2.5
    hca_k: float = 14.0
    vol_k: float = 6.0
    lam_hca: float = 25.0
    margin_alpha: float = 30.0
    total_alpha: float = 30.0
    logit_c: float = 0.08
    w_gauss: float = 0.45
    w_logit: float = 0.35
    w_hgb: float = 0.20
    refit_step_days: int = 10
    spread_cal_temp: float = 0.52
    total_cal_temp: float = 0.58


def _solve_joint_six_target_ridge(
    ti: np.ndarray,
    oi: np.ndarray,
    hs: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    t_n: int,
    m_off: np.ndarray,
    m_def: np.ndarray,
    mu0: np.ndarray,
    hca0: np.ndarray,
    lam: np.ndarray,
    lam_hca: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve Claude's joint weighted Bayesian Ridge across K=5 efficiency/Four-Factor targets."""
    k_dim = y.shape[1]
    if len(ti) == 0:
        return m_off.copy(), m_def.copy(), mu0.copy(), hca0.copy()
    p = 2 * t_n + 2
    prior_pred = mu0[None, :] + m_off[ti] + m_def[oi] + hs[:, None] * hca0[None, :]
    resid = y - prior_pred
    c_off = ti
    c_def = t_n + oi
    c_mu = np.full(len(ti), 2 * t_n, dtype=np.int64)
    c_hc = np.full(len(ti), 2 * t_n + 1, dtype=np.int64)
    cols = (c_off, c_def, c_mu, c_hc)
    vals = (np.ones(len(ti)), np.ones(len(ti)), np.ones(len(ti)), hs)

    a = np.zeros(p * p, dtype=np.float64)
    for ca, va in zip(cols, vals):
        for cb, vb in zip(cols, vals):
            np.add.at(a, ca * p + cb, w * va * vb)
    a = a.reshape(p, p)
    b = np.zeros((p, k_dim), dtype=np.float64)
    for ca, va in zip(cols, vals):
        wv = w * va
        for k in range(k_dim):
            b[:, k] += np.bincount(ca, weights=wv * resid[:, k], minlength=p)
    diag = np.concatenate([lam, lam, [2.0, lam_hca]])
    a[np.diag_indices(p)] += diag
    theta = np.linalg.solve(a, b)
    return (
        m_off + theta[:t_n],
        m_def + theta[t_n : 2 * t_n],
        mu0 + theta[2 * t_n],
        hca0 + theta[2 * t_n + 1],
    )


def _solve_tempo_ridge(
    hi_idx: np.ndarray,
    ai_idx: np.ndarray,
    poss: np.ndarray,
    w: np.ndarray,
    t_n: int,
    m_t: np.ndarray,
    mu_t0: float,
    lam_t: np.ndarray,
) -> tuple[np.ndarray, float]:
    if len(hi_idx) == 0:
        return m_t.copy(), float(mu_t0)
    p = t_n + 1
    resid = poss - (mu_t0 + m_t[hi_idx] + m_t[ai_idx])
    c_mu = np.full(len(hi_idx), t_n, dtype=np.int64)
    cols = (hi_idx, ai_idx, c_mu)
    a = np.zeros(p * p, dtype=np.float64)
    for ca in cols:
        for cb in cols:
            np.add.at(a, ca * p + cb, w)
    a = a.reshape(p, p)
    b = np.zeros(p, dtype=np.float64)
    for ca in cols:
        b += np.bincount(ca, weights=w * resid, minlength=p)
    a[np.diag_indices(p)] += np.concatenate([lam_t, [2.0]])
    theta = np.linalg.solve(a, b)
    return m_t + theta[:t_n], float(mu_t0) + float(theta[t_n])


class ClaudeBayesRidgeNCAAB:
    """Live point-in-time `claude_ncaab_bayes_v3` (Claude 6-target Bayes-Ridge + OpenAI non-conf host uncertainty + joint LL/Brier temp)."""

    model_version: str = "claude_ncaab_bayes_v3"

    FEATURE_COLS: tuple[str, ...] = (
        "c_margin_core",
        "c_em_diff",
        "c_off_diff",
        "c_def_diff",
        "c_pace",
        "c_hca_pts",
        "c_site",
        "c_team_hca",
        "c_nonconf_host",
        "c_form_diff",
        "c_vol_sum",
        "c_unc",
        "c_pw_avg",
        "c_pw_prior_em_diff",
        "c_pw_conf_em_diff",
        "c_cold_diff",
        "x_efg_diff",
        "x_tov_diff",
        "x_orb_diff",
        "x_ftr_diff",
        "c_rest_diff",
        "c_roster_prior",
    )

    TOTAL_COLS: tuple[str, ...] = (
        "c_total_core",
        "c_eff_sum",
        "c_pace",
        "x_efg_sum",
        "x_tov_sum",
        "x_orb_sum",
        "x_ftr_sum",
        "c_site",
    )

    def __init__(self, cfg: ClaudeBayesConfig = ClaudeBayesConfig()) -> None:
        self.cfg = cfg
        self.t_idx: dict[str, int] = {}
        self.team_last_conf: dict[int, str] = {}
        self.latest_state: dict[str, Any] | None = None
        self.latest_day: int = 0
        self.prev_final_em: np.ndarray = np.zeros(0)
        self.prev_conf_em: np.ndarray = np.zeros(0)
        self.prev_team_hca: np.ndarray = np.zeros(0)
        self.has_prior: np.ndarray = np.zeros(0, dtype=bool)
        self.last_day: np.ndarray = np.zeros(0, dtype=np.int64)
        self.known_teams: set[str] = set()

        self.scaler = StandardScaler()
        self.margin_reg = Ridge(alpha=cfg.margin_alpha)
        self.total_reg = Ridge(alpha=cfg.total_alpha)
        self.logit_clf = LogisticRegression(C=cfg.logit_c, max_iter=500)
        self.hgb_clf = HistGradientBoostingClassifier(
            max_iter=140,
            learning_rate=0.03,
            max_depth=3,
            min_samples_leaf=80,
            l2_regularization=10.0,
            random_state=42,
        )
        self.sigma_base: float = 11.2
        self.sigma_pace_slope: float = 0.08
        self.sigma_unc_slope: float = 4.5
        self.total_sd: float = 17.0
        self.temperature: float = 1.0
        self.is_fitted: bool = False

    def _fit_season_state(
        self,
        ti: np.ndarray,
        oi: np.ndarray,
        hs: np.ndarray,
        y_mat: np.ndarray,
        g_hi: np.ndarray,
        g_ai: np.ndarray,
        g_poss: np.ndarray,
        r_day: np.ndarray,
        g_day: np.ndarray,
        day_now: int,
        t_n: int,
        m_off: np.ndarray,
        m_def: np.ndarray,
        m_t: np.ndarray,
        mu0: np.ndarray,
        hca0: np.ndarray,
        mu_t0: float,
        has_prior: np.ndarray,
        eff_sd_ref: float,
    ) -> dict[str, Any]:
        cfg = self.cfg
        lam = np.where(has_prior, cfg.lam_warm, cfg.lam_cold)
        lam_t = np.where(has_prior, cfg.lam_tempo_warm, cfg.lam_tempo_cold)
        if len(ti) == 0:
            return {
                "off": m_off.copy(),
                "def": m_def.copy(),
                "mu": mu0.copy(),
                "hca": hca0.copy(),
                "tempo": m_t.copy(),
                "mu_t": float(mu_t0),
                "n_eff": np.zeros(t_n),
                "n_raw": np.zeros(t_n),
                "form": np.zeros(t_n),
                "vol": np.full(t_n, eff_sd_ref),
                "lg_vol": eff_sd_ref,
                "team_hca": np.zeros(t_n),
                "lam": lam,
            }
        age_r = np.maximum(0.0, float(day_now) - r_day.astype(float))
        w_r = np.exp(-age_r / cfg.tau_days)
        age_g = np.maximum(0.0, float(day_now) - g_day.astype(float))
        w_g = np.exp(-age_g / cfg.tau_days)

        # Winsorize single-game efficiency outliers at +/- eff_clip_sd
        y_use = y_mat.copy()
        eff_mu = float(np.mean(y_use[:, 0]))
        eff_sd = max(8.0, float(np.std(y_use[:, 0])))
        y_use[:, 0] = np.clip(y_use[:, 0], eff_mu - cfg.eff_clip_sd * eff_sd, eff_mu + cfg.eff_clip_sd * eff_sd)

        off, de, mu, hca = _solve_joint_six_target_ridge(
            ti, oi, hs, y_use, w_r, t_n, m_off, m_def, mu0, hca0, lam, cfg.lam_hca
        )
        tempo, mu_t = _solve_tempo_ridge(g_hi, g_ai, g_poss, w_g, t_n, m_t, mu_t0, lam_t)

        # Residual recent form, team volatility, and team-specific HCA
        pred_off = mu[0] + off[ti, 0] + de[oi, 0] + hs * hca[0]
        res_off = y_use[:, 0] - pred_off
        # Even rows are home, odd rows are away -> paired game residual net
        n_rows = len(ti)
        pair_idx = np.where((np.arange(n_rows) % 2) == 0, np.arange(n_rows) + 1, np.arange(n_rows) - 1)
        pair_idx = np.clip(pair_idx, 0, max(0, n_rows - 1))
        res_net = res_off - res_off[pair_idx]

        n_eff = np.bincount(ti, weights=w_r, minlength=t_n)
        n_raw = np.bincount(ti, minlength=t_n).astype(float)
        w_form = np.exp(-age_r / cfg.form_tau_days)
        form = np.bincount(ti, weights=w_form * res_net, minlength=t_n) / (
            np.bincount(ti, weights=w_form, minlength=t_n) + cfg.form_k
        )
        sq = np.bincount(ti, weights=res_net**2, minlength=t_n)
        lg_var = float(np.mean(res_net**2)) if len(res_net) else eff_sd_ref**2
        vol = np.sqrt((sq + cfg.vol_k * lg_var) / (n_raw + cfg.vol_k))
        hm, aw = hs > 0, hs < 0
        h_sum = np.bincount(ti[hm], weights=res_net[hm], minlength=t_n)
        h_cnt = np.bincount(ti[hm], minlength=t_n)
        a_sum = np.bincount(ti[aw], weights=res_net[aw], minlength=t_n)
        a_cnt = np.bincount(ti[aw], minlength=t_n)
        team_hca = 0.5 * (h_sum / (h_cnt + cfg.hca_k) - a_sum / (a_cnt + cfg.hca_k))
        return {
            "off": off,
            "def": de,
            "mu": mu,
            "hca": hca,
            "tempo": tempo,
            "mu_t": mu_t,
            "n_eff": n_eff,
            "n_raw": n_raw,
            "form": form,
            "vol": vol,
            "lg_vol": math.sqrt(max(1.0, lg_var)),
            "team_hca": team_hca,
            "lam": lam,
        }

    def _build_game_row(
        self,
        st: dict[str, Any],
        h: int,
        a: int,
        neut: bool,
        day_now: int,
        last_day: np.ndarray,
        has_prior: np.ndarray,
        prev_final_em: np.ndarray,
        prev_conf_em: np.ndarray,
        prev_team_hca: np.ndarray,
        roster_prior_diff: float = 0.0,
        is_conf_game: bool = False,
    ) -> dict[str, float]:
        site = 0.0 if neut else 1.0
        off, de, mu, hca = st["off"], st["def"], st["mu"], st["hca"]
        em = off[:, 0] - de[:, 0]
        pw = st["lam"] / (st["n_eff"] + st["lam"])
        pace = float(np.clip(st["mu_t"] + st["tempo"][h] + st["tempo"][a], 55.0, 85.0))
        eff_h = float(mu[0] + off[h, 0] + de[a, 0])
        eff_a = float(mu[0] + off[a, 0] + de[h, 0])
        hca_eff = float(2.0 * hca[0] * site)
        em_diff = float(em[h] - em[a])
        m_core = (em_diff + hca_eff) * pace / 100.0
        t_core = (eff_h + eff_a) * pace / 100.0

        ff: dict[str, float] = {}
        for k, name in enumerate(("efg", "tov", "orb", "ftr"), start=1):
            eh = float(off[h, k] + de[a, k])
            ea = float(off[a, k] + de[h, k])
            ff[f"x_{name}_diff"] = eh - ea
            ff[f"x_{name}_sum"] = eh + ea

        rest_h = float(np.clip(day_now - int(last_day[h]), 1, 10)) if int(last_day[h]) > -10**8 else 7.0
        rest_a = float(np.clip(day_now - int(last_day[a]), 1, 10)) if int(last_day[a]) > -10**8 else 7.0
        unc = math.sqrt(1.0 / (float(st["n_eff"][h]) + float(st["lam"][h])) + 1.0 / (float(st["n_eff"][a]) + float(st["lam"][a])))
        nonconf_host = float((not neut) and (not is_conf_game)) * min(3.0, 6.0 * (unc ** 2))
        thca_h = (float(st["team_hca"][h]) * float(st["n_raw"][h]) + float(prev_team_hca[h]) * 10.0) / (float(st["n_raw"][h]) + 10.0)
        thca_a = (float(st["team_hca"][a]) * float(st["n_raw"][a]) + float(prev_team_hca[a]) * 10.0) / (float(st["n_raw"][a]) + 10.0)
        warm_h, warm_a = float(has_prior[h]), float(has_prior[a])
        return {
            "c_margin_core": float(m_core),
            "c_total_core": float(t_core),
            "c_em_diff": float(em_diff),
            "c_off_diff": float(off[h, 0] - off[a, 0]),
            "c_def_diff": float(de[a, 0] - de[h, 0]),
            "c_eff_sum": float(eff_h + eff_a),
            "c_pace": pace,
            "c_hca_pts": float(hca_eff * pace / 100.0),
            "c_site": site,
            "c_team_hca": float((thca_h + thca_a) * site),
            "c_nonconf_host": float(nonconf_host),
            "c_form_diff": float(st["form"][h] - st["form"][a]),
            "c_vol_sum": float(st["vol"][h] + st["vol"][a] - 2.0 * st["lg_vol"]),
            "c_unc": float(unc),
            "c_pw_avg": float(0.5 * (pw[h] + pw[a])),
            "c_pw_prior_em_diff": float(pw[h] * warm_h * prev_final_em[h] - pw[a] * warm_a * prev_final_em[a]),
            "c_pw_conf_em_diff": float(pw[h] * prev_conf_em[h] - pw[a] * prev_conf_em[a]),
            "c_cold_diff": float((1.0 - warm_h) * pw[h] - (1.0 - warm_a) * pw[a]),
            "c_rest_diff": rest_h - rest_a,
            "c_roster_prior": float(roster_prior_diff) if np.isfinite(roster_prior_diff) else 0.0,
            **ff,
        }

    def fit(self, df_hist: pd.DataFrame) -> "ClaudeBayesRidgeNCAAB":
        cfg = self.cfg
        df = df_hist.copy()
        df = df[df["home_score"].notna() & df["away_score"].notna()].copy()
        if len(df) < 120:
            raise ValueError(f"ClaudeBayesRidgeNCAAB requires >= 120 completed games (got {len(df)}).")
        if "season" not in df.columns:
            dt = pd.to_datetime(df["game_date"], errors="coerce")
            df["season"] = np.where(dt.dt.month >= 10, dt.dt.year + 1, dt.dt.year)
        for col, default in (
            ("home_conf", "CONF_UNK"),
            ("away_conf", "CONF_UNK"),
            ("neutral_site", 0),
            ("actual_pace", 68.5),
            ("efg_h", 0.505),
            ("efg_a", 0.505),
            ("tov_pct_h", 17.5),
            ("tov_pct_a", 17.5),
            ("orb_pct_h", 29.5),
            ("orb_pct_a", 29.5),
            ("ftr_h", 0.34),
            ("ftr_a", 0.34),
            ("roster_prior_em_diff", 0.0),
        ):
            if col not in df.columns:
                df[col] = default
            else:
                df[col] = df[col].fillna(default)
        if "game_id" not in df.columns:
            df["game_id"] = np.arange(len(df)).astype(str)

        df["game_dt"] = pd.to_datetime(df["game_date"], errors="coerce")
        df = df.sort_values(["season", "game_dt", "game_id"], kind="mergesort").reset_index(drop=True)
        df["day_int"] = df["game_dt"].to_numpy(dtype="datetime64[D]").astype(np.int64)

        all_teams = sorted(set(df["home_team"].astype(str)) | set(df["away_team"].astype(str)))
        t_idx = {t: i for i, t in enumerate(all_teams)}
        t_n = len(all_teams)

        # Build paired team-game arrays per season
        m_off = np.zeros((t_n, 5), dtype=np.float64)
        m_def = np.zeros((t_n, 5), dtype=np.float64)
        m_t = np.zeros(t_n, dtype=np.float64)
        has_prior = np.zeros(t_n, dtype=bool)
        mu0 = np.array([106.0, 50.5, 17.5, 29.5, 34.0], dtype=np.float64)
        hca0 = np.array([2.2, 0.6, -0.3, 0.3, 1.2], dtype=np.float64)
        mu_t0 = 68.0
        prev_final_em = np.zeros(t_n, dtype=np.float64)
        prev_conf_em = np.zeros(t_n, dtype=np.float64)
        prev_team_hca = np.zeros(t_n, dtype=np.float64)
        eff_sd_ref = 16.0
        last_day = np.full(t_n, -10**9, dtype=np.int64)
        team_last_conf: dict[int, str] = {}

        seasons = sorted(df["season"].dropna().astype(int).unique().tolist())
        feat_rows: list[dict[str, float]] = []
        y_win: list[int] = []
        y_margin: list[float] = []
        y_total: list[float] = []
        row_days: list[int] = []
        final_state: dict[str, Any] | None = None
        final_day_int = int(df["day_int"].max())

        for seas in seasons:
            sub = df[df["season"].astype(int) == seas].reset_index(drop=True)
            g_hi = sub["home_team"].astype(str).map(t_idx).to_numpy(dtype=np.int64)
            g_ai = sub["away_team"].astype(str).map(t_idx).to_numpy(dtype=np.int64)
            g_day = sub["day_int"].to_numpy(dtype=np.int64)
            g_neut = sub["neutral_site"].astype(int).to_numpy() != 0
            g_poss = np.clip(sub["actual_pace"].to_numpy(dtype=float), 48.0, 96.0)
            h_sc = sub["home_score"].to_numpy(dtype=float)
            a_sc = sub["away_score"].to_numpy(dtype=float)
            h_ortg = 100.0 * h_sc / g_poss
            a_ortg = 100.0 * a_sc / g_poss

            efg_h = sub["efg_h"].to_numpy(dtype=float)
            efg_a = sub["efg_a"].to_numpy(dtype=float)
            if np.nanmedian(efg_h) <= 1.5:
                efg_h = 100.0 * efg_h
                efg_a = 100.0 * efg_a
            tov_h = sub["tov_pct_h"].to_numpy(dtype=float)
            tov_a = sub["tov_pct_a"].to_numpy(dtype=float)
            if np.nanmedian(tov_h) <= 1.0:
                tov_h = 100.0 * tov_h
                tov_a = 100.0 * tov_a
            orb_h = sub["orb_pct_h"].to_numpy(dtype=float)
            orb_a = sub["orb_pct_a"].to_numpy(dtype=float)
            if np.nanmedian(orb_h) <= 1.0:
                orb_h = 100.0 * orb_h
                orb_a = 100.0 * orb_a
            ftr_h = sub["ftr_h"].to_numpy(dtype=float)
            ftr_a = sub["ftr_a"].to_numpy(dtype=float)
            if np.nanmedian(ftr_h) <= 1.5:
                ftr_h = 100.0 * ftr_h
                ftr_a = 100.0 * ftr_a
            rp_diff = sub["roster_prior_em_diff"].to_numpy(dtype=float)

            # Track team conferences strictly within observed season
            for i in range(len(sub)):
                hc = str(sub["home_conf"].iat[i] or "").strip()
                ac = str(sub["away_conf"].iat[i] or "").strip()
                if hc and hc != "nan":
                    team_last_conf[int(g_hi[i])] = hc
                if ac and ac != "nan":
                    team_last_conf[int(g_ai[i])] = ac

            # Build interleaved home/away team-game rows for joint ridge
            n_g = len(sub)
            r_ti = np.empty(2 * n_g, dtype=np.int64)
            r_oi = np.empty(2 * n_g, dtype=np.int64)
            r_hs = np.empty(2 * n_g, dtype=np.float64)
            r_day = np.empty(2 * n_g, dtype=np.int64)
            r_y = np.empty((2 * n_g, 5), dtype=np.float64)

            r_ti[0::2], r_ti[1::2] = g_hi, g_ai
            r_oi[0::2], r_oi[1::2] = g_ai, g_hi
            r_hs[0::2] = np.where(g_neut, 0.0, 1.0)
            r_hs[1::2] = np.where(g_neut, 0.0, -1.0)
            r_day[0::2], r_day[1::2] = g_day, g_day
            r_y[0::2] = np.column_stack([h_ortg, efg_h, tov_h, orb_h, ftr_h])
            r_y[1::2] = np.column_stack([a_ortg, efg_a, tov_a, orb_a, ftr_a])

            # Step chronologically through season in `refit_step_days` chunks (strictly pre-game!)
            unique_days = np.unique(g_day)
            step = max(1, int(cfg.refit_step_days))
            d_idx = 0
            while d_idx < len(unique_days):
                chunk_start = int(unique_days[d_idx])
                chunk_end = int(unique_days[min(len(unique_days) - 1, d_idx + step - 1)])
                # Fit ONLY on games strictly BEFORE chunk_start (zero leakage!)
                g_cut = int(np.searchsorted(g_day, chunk_start, side="left"))
                r_cut = 2 * g_cut
                st = self._fit_season_state(
                    r_ti[:r_cut], r_oi[:r_cut], r_hs[:r_cut], r_y[:r_cut],
                    g_hi[:g_cut], g_ai[:g_cut], g_poss[:g_cut],
                    r_day[:r_cut], g_day[:g_cut], chunk_start, t_n,
                    m_off, m_def, m_t, mu0, hca0, mu_t0, has_prior, eff_sd_ref,
                )
                # Score all games in [chunk_start .. chunk_end]
                g_end = int(np.searchsorted(g_day, chunk_end, side="right"))
                for gi in range(g_cut, g_end):
                    h_i, a_i = int(g_hi[gi]), int(g_ai[gi])
                    d_i = int(g_day[gi])
                    hc_g = str(sub["home_conf"].iat[gi] or "").strip() or team_last_conf.get(h_i, "CONF_UNK")
                    ac_g = str(sub["away_conf"].iat[gi] or "").strip() or team_last_conf.get(a_i, "CONF_UNK")
                    is_conf_g = bool(hc_g and ac_g and hc_g != "CONF_UNK" and hc_g == ac_g)
                    feat_rows.append(
                        self._build_game_row(
                            st, h_i, a_i, bool(g_neut[gi]), d_i, last_day,
                            has_prior, prev_final_em, prev_conf_em, prev_team_hca,
                            roster_prior_diff=float(rp_diff[gi]),
                            is_conf_game=is_conf_g,
                        )
                    )
                    y_win.append(1 if h_sc[gi] > a_sc[gi] else 0)
                    y_margin.append(float(h_sc[gi] - a_sc[gi]))
                    y_total.append(float(h_sc[gi] + a_sc[gi]))
                    row_days.append(d_i)
                    # Update rest tracker AFTER recording features
                    last_day[h_i] = max(int(last_day[h_i]), d_i)
                    last_day[a_i] = max(int(last_day[a_i]), d_i)
                d_idx += step

            # Full end-of-season (or current-date) Bayesian 6-target Ridge fit
            end_day = int(g_day.max()) if len(g_day) else final_day_int
            st_end = self._fit_season_state(
                r_ti, r_oi, r_hs, r_y,
                g_hi, g_ai, g_poss,
                r_day, g_day, end_day, t_n,
                m_off, m_def, m_t, mu0, hca0, mu_t0, has_prior, eff_sd_ref,
            )

            if seas == seasons[-1]:
                final_state = st_end
                final_day_int = end_day
            else:
                # Rollover prior into next season (conference-regressed carryover)
                played = np.bincount(r_ti, minlength=t_n) > 0
                f_off, f_def = st_end["off"], st_end["def"]
                em_final = f_off[:, 0] - f_def[:, 0]
                conf_members: dict[str, list[int]] = defaultdict(list)
                for i in range(t_n):
                    cf = team_last_conf.get(i)
                    if cf and played[i]:
                        conf_members[cf].append(i)
                new_off = np.zeros((t_n, 5), dtype=np.float64)
                new_def = np.zeros((t_n, 5), dtype=np.float64)
                new_t = np.zeros(t_n, dtype=np.float64)
                conf_em_now = np.zeros(t_n, dtype=np.float64)
                for i in range(t_n):
                    mem = conf_members.get(team_last_conf.get(i, ""), [])
                    if len(mem) >= 3:
                        c_off = f_off[mem].mean(axis=0)
                        c_def = f_def[mem].mean(axis=0)
                        c_t = float(st_end["tempo"][mem].mean())
                        conf_em_now[i] = float(em_final[mem].mean())
                    else:
                        c_off = np.zeros(5, dtype=np.float64)
                        c_def = np.zeros(5, dtype=np.float64)
                        c_t = 0.0
                        if not played[i]:
                            c_off[0], c_def[0] = cfg.newcomer_em / 2.0, -cfg.newcomer_em / 2.0
                            conf_em_now[i] = cfg.newcomer_em
                    if played[i]:
                        new_off[i] = cfg.carry * f_off[i] + (1.0 - cfg.carry) * cfg.conf_pull * c_off
                        new_def[i] = cfg.carry * f_def[i] + (1.0 - cfg.carry) * cfg.conf_pull * c_def
                        new_t[i] = cfg.carry_tempo * st_end["tempo"][i] + (1.0 - cfg.carry_tempo) * cfg.conf_pull * c_t
                    else:
                        new_off[i] = cfg.conf_pull * c_off if len(mem) >= 3 else c_off
                        new_def[i] = cfg.conf_pull * c_def if len(mem) >= 3 else c_def
                        new_t[i] = cfg.conf_pull * c_t
                m_off, m_def, m_t = new_off, new_def, new_t
                has_prior = played.copy()
                mu0, hca0, mu_t0 = st_end["mu"].copy(), st_end["hca"].copy(), float(st_end["mu_t"])
                prev_final_em = np.where(played, em_final, conf_em_now)
                prev_conf_em = conf_em_now
                prev_team_hca = st_end["team_hca"].copy()

        # Fit Claude's 3-pillar stack (Heteroscedastic Gaussian + L2 Logistic + HGB) + chronological tail calibration
        fdf = pd.DataFrame(feat_rows)
        y_w = np.asarray(y_win, dtype=np.int64)
        y_m = np.asarray(y_margin, dtype=np.float64)
        y_t = np.asarray(y_total, dtype=np.float64)
        r_days = np.asarray(row_days, dtype=np.int64)
        # Drop first 30 days cold start
        warm_mask = r_days >= (int(r_days.min()) + 30)
        if int(warm_mask.sum()) < 80:
            warm_mask = np.ones(len(fdf), dtype=bool)
        fdf_w = fdf.loc[warm_mask].reset_index(drop=True)
        y_w = y_w[warm_mask]
        y_m = y_m[warm_mask]
        y_t = y_t[warm_mask]

        X_all = fdf_w[list(self.FEATURE_COLS)].to_numpy(dtype=np.float64)
        X_tot = fdf_w[list(self.TOTAL_COLS)].to_numpy(dtype=np.float64)
        split_i = max(60, int(len(X_all) * 0.75))

        # Fit base stack on first 75% to calibrate temperature strictly out-of-sample on chronological 25% tail
        if len(X_all) - split_i >= 40:
            sc_c = StandardScaler().fit(X_all[:split_i])
            X_tr_s, X_va_s = sc_c.transform(X_all[:split_i]), sc_c.transform(X_all[split_i:])
            m_c = Ridge(alpha=cfg.margin_alpha).fit(X_tr_s, y_m[:split_i])
            l_c = LogisticRegression(C=cfg.logit_c, max_iter=500).fit(X_tr_s, y_w[:split_i])
            h_c = HistGradientBoostingClassifier(
                max_iter=140, learning_rate=0.03, max_depth=3, min_samples_leaf=min(80, max(10, split_i // 10)),
                l2_regularization=10.0, random_state=42,
            ).fit(X_all[:split_i], y_w[:split_i])
            tr_res = y_m[:split_i] - m_c.predict(X_tr_s)
            sig_base = float(np.clip(np.std(tr_res), 8.5, 14.5))
            va_m = m_c.predict(X_va_s)
            va_sig = np.clip(
                sig_base + 0.08 * (fdf_w["c_pace"].iloc[split_i:].to_numpy() - 68.0) + 4.5 * (fdf_w["c_unc"].iloc[split_i:].to_numpy() - 0.30),
                8.5, 16.5,
            )
            p_g = np.clip(ndtr(va_m / va_sig), 1e-4, 1.0 - 1e-4)
            p_l = np.clip(l_c.predict_proba(X_va_s)[:, 1], 1e-4, 1.0 - 1e-4)
            p_h = np.clip(h_c.predict_proba(X_all[split_i:])[:, 1], 1e-4, 1.0 - 1e-4)
            z_va = cfg.w_gauss * logit(p_g) + cfg.w_logit * logit(p_l) + cfg.w_hgb * logit(p_h)
            y_va = y_w[split_i:].astype(float)

            def _t_loss(t: float) -> float:
                p_cal = expit(z_va / t)
                return float(
                    np.mean(np.logaddexp(0.0, z_va / t) - y_va * (z_va / t) + 2.0 * (p_cal - y_va) ** 2)
                    + 0.04 * (t - 1.0) ** 2
                )

            tres = minimize_scalar(_t_loss, bounds=(0.90, 1.18), method="bounded")
            self.temperature = float(tres.x) if tres.success else 1.0
        else:
            self.temperature = 1.0

        # Refit final serving stack on 100% of completed historical games
        X_all_s = self.scaler.fit_transform(X_all)
        self.margin_reg.fit(X_all_s, y_m)
        self.total_reg.fit(X_tot, y_t)
        self.logit_clf.fit(X_all_s, y_w)
        self.hgb_clf = HistGradientBoostingClassifier(
            max_iter=140, learning_rate=0.03, max_depth=3, min_samples_leaf=min(80, max(10, len(X_all) // 12)),
            l2_regularization=10.0, random_state=42,
        ).fit(X_all, y_w)

        full_res = y_m - self.margin_reg.predict(X_all_s)
        self.sigma_base = float(np.clip(np.std(full_res), 8.5, 14.5))
        tot_res = y_t - self.total_reg.predict(X_tot)
        self.total_sd = float(np.clip(np.std(tot_res), 12.0, 22.0))

        self.t_idx = t_idx
        self.team_last_conf = team_last_conf
        self.latest_state = final_state
        self.latest_day = final_day_int
        self.prev_final_em = prev_final_em
        self.prev_conf_em = prev_conf_em
        self.prev_team_hca = prev_team_hca
        self.has_prior = has_prior
        self.last_day = last_day
        self.known_teams = set(t_idx.keys())
        self.is_fitted = True
        return self

    def predict_game(
        self,
        *,
        away: str,
        home: str,
        neutral_site: bool = False,
        spread_lines_home: Sequence[float] = (),
        total_lines: Sequence[float] = (),
        event_date: str | None = None,
    ) -> dict[str, Any]:
        if not self.is_fitted or self.latest_state is None:
            raise RuntimeError("ClaudeBayesRidgeNCAAB must be fitted before calling predict_game().")
        if home not in self.t_idx or away not in self.t_idx:
            raise KeyError(f"Team not in ClaudeBayesRidgeNCAAB index: {away} @ {home}")

        h = self.t_idx[home]
        a = self.t_idx[away]
        day_now = self.latest_day + 1
        if event_date:
            try:
                day_now = int(np.datetime64(str(event_date)[:10], "D").astype(np.int64))
            except Exception:
                pass
        hc_now = self.team_last_conf.get(h, "CONF_UNK")
        ac_now = self.team_last_conf.get(a, "CONF_UNK")
        is_conf_now = bool(hc_now and ac_now and hc_now != "CONF_UNK" and hc_now == ac_now)
        row = self._build_game_row(
            self.latest_state, h, a, bool(neutral_site), day_now, self.last_day,
            self.has_prior, self.prev_final_em, self.prev_conf_em, self.prev_team_hca,
            roster_prior_diff=0.0,
            is_conf_game=is_conf_now,
        )
        X_raw = np.array([[row[c] for c in self.FEATURE_COLS]], dtype=np.float64)
        X_s = self.scaler.transform(X_raw)
        X_t = np.array([[row[c] for c in self.TOTAL_COLS]], dtype=np.float64)

        pred_margin = float(self.margin_reg.predict(X_s)[0])
        pred_total = float(np.clip(self.total_reg.predict(X_t)[0], 105.0, 195.0))
        sig = float(
            np.clip(
                self.sigma_base + self.sigma_pace_slope * (row["c_pace"] - 68.0) + self.sigma_unc_slope * (row["c_unc"] - 0.30),
                8.5, 16.5,
            )
        )
        p_g = _clip_p(float(ndtr(pred_margin / sig)))
        p_l = _clip_p(float(self.logit_clf.predict_proba(X_s)[0, 1]))
        p_h = _clip_p(float(self.hgb_clf.predict_proba(X_raw)[0, 1]))

        cfg = self.cfg
        z_comb = cfg.w_gauss * float(logit(p_g)) + cfg.w_logit * float(logit(p_l)) + cfg.w_hgb * float(logit(p_h))
        cal_home_p = _clip_p(float(expit(z_comb / self.temperature)))

        exp_home = round(max(35.0, 0.5 * (pred_total + pred_margin)), 2)
        exp_away = round(max(35.0, 0.5 * (pred_total - pred_margin)), 2)
        sim = _normal_spread_total_sim(
            exp_margin_home=pred_margin,
            exp_total=pred_total,
            margin_sd=sig,
            total_sd=self.total_sd,
            spread_lines_home=spread_lines_home,
            total_lines=total_lines,
            home_win_prob=cal_home_p,
            spread_cal_temp=cfg.spread_cal_temp,
            total_cal_temp=cfg.total_cal_temp,
        )
        pillar_std = float(np.std([p_g, p_l, p_h]))
        return {
            "model_version": self.model_version,
            "hybrid_home_prob": round(cal_home_p, 5),
            "hybrid_away_prob": round(1.0 - cal_home_p, 5),
            "exp_home": exp_home,
            "exp_away": exp_away,
            "exp_margin_home": round(pred_margin, 3),
            "exp_total": round(pred_total, 2),
            "model_uncertainty": round(float(np.clip(pillar_std + 0.02, 0.015, 0.14)), 4),
            "pillar_probs": {"gaussian": round(p_g, 4), "logistic": round(p_l, 4), "hgb": round(p_h, 4)},
            "drivers": [
                {"feature": "bayes_6target_em_diff", "logit_contribution_home": round(row["c_em_diff"] * 0.10, 3)},
                {"feature": "hetero_sigma", "logit_contribution_home": round(sig, 2)},
                {"feature": "four_factors_efg_diff", "logit_contribution_home": round(row["x_efg_diff"] * 0.05, 3)},
            ],
            "simulation": sim,
        }
