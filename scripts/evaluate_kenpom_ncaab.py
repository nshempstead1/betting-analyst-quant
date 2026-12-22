#!/usr/bin/env python3
"""Independent Point-in-Time Official KenPom NCAAB Research Evaluation Suite.

Evaluates strictly point-in-time official KenPom archive ratings (`archive_date <= game_date - 1 day`,
all 13 retrospective/final fields stripped & hard-asserted absent) against:
  - Frozen Antigravity incumbent (`prod_antigravity`, ncaab_v12)
  - Preserved Codex sequential Kalman benchmark (`codex_seq_kalman`)
  - Frozen Codex V3.1 independent models (`codex_full`, `codex_informed`, `codex_residual_open`)
  - Claude independent NCAAB model (explicitly marked UNAVAILABLE until submitted)
  - Opening and closing sportsbook benchmarks (ML, spread, total — pushes included in MAE!)
  - Chronologically trained OOF KenPom-enhanced versions & multi-model combinations

Evaluates moneylines, spreads, and totals separately, computes pairwise and market-relative
correlations, and segments performance by month, conference/non-conference, power/mid-major,
neutral/tournament site, home/away favorite band, and early/mid/late season.

Strictly read-only research evaluation. Never mutates production models or protected holdouts.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from betting_analyst.kenpom_api import (
    PROVENANCE_OFFICIAL_KENPOM_API,
    PointInTimeKenPomStore,
    assert_no_kenpom_leakage,
)
from betting_analyst.ncaab_data import build_team_matcher, resolve_ncaab_team

EPS = 1e-6
POWER_CONFS = frozenset({"ACC", "B10", "B12", "BE", "SEC"})

# Extra explicit KenPom -> ESPN canonical aliases to maximize match coverage cleanly
KENPOM_EXTRA_ALIASES: dict[str, str] = {
    "connecticut": "uconn",
    "nc state": "nc state",
    "north carolina st.": "nc state",
    "miami fl": "miami",
    "miami oh": "miami (oh)",
    "st. john's": "st. john's",
    "saint mary's": "saint mary's",
    "ole miss": "ole miss",
    "pitt": "pittsburgh",
    "umass": "massachusetts",
    "utsa": "utsa",
    "utep": "utep",
    "unlv": "unlv",
    "usc": "usc",
    "ucla": "ucla",
    "ucf": "ucf",
    "vcu": "vcu",
    "smu": "smu",
    "tcu": "tcu",
    "lsu": "lsu",
    "byu": "byu",
    "uab": "uab",
    "fiu": "fiu",
    "fau": "florida atlantic",
    "siu edwardsville": "siu edwardsville",
    "ut martin": "ut martin",
    "ut arlington": "ut arlington",
    "ut rio grande valley": "ut rio grande valley",
    "texas a&m corpus chris": "texas a&m-corpus christi",
    "texas a&m commerce": "east texas a&m",
    "east texas a&m": "east texas a&m",
    "queens": "queens university",
    "louisiana monroe": "ul monroe",
    "st. thomas": "st. thomas",
    "cal st. bakersfield": "cal state bakersfield",
    "cal st. fullerton": "cal state fullerton",
    "cal st. northridge": "cal state northridge",
    "arkansas pine bluff": "arkansas-pine bluff",
    "bethune cookman": "bethune-cookman",
    "grambling st.": "grambling",
    "prairie view a&m": "prairie view a&m",
    "southeast missouri st.": "southeast missouri state",
    "southern miss": "southern miss",
    "appalachian st.": "app state",
    "sam houston st.": "sam houston",
    "mcneese st.": "mcneese",
    "nicholls st.": "nicholls",
    "northwestern st.": "northwestern state",
    "southeastern louisiana": "se louisiana",
    "stephen f. austin": "stephen f. austin",
    "tarleton st.": "tarleton state",
    "mississippi valley st.": "mississippi valley state",
    "mount st. mary's": "mount st. mary's",
    "charleston": "charleston",
    "college of charleston": "charleston",
    "detroit mercy": "detroit mercy",
    "green bay": "green bay",
    "milwaukee": "milwaukee",
    "iu indy": "iu indianapolis",
    "iupui": "iu indianapolis",
    "loyola chicago": "loyola chicago",
    "loyola md": "loyola maryland",
    "loyola marymount": "loyola marymount",
    "omaha": "omaha",
    "nebraska omaha": "omaha",
    "purdue fort wayne": "purdue fort wayne",
    "st. francis pa": "saint francis",
    "saint francis": "saint francis",
    "st. bonaventure": "st. bonaventure",
    "st. peter's": "saint peter's",
    "saint joseph's": "saint joseph's",
    "saint louis": "saint louis",
    "west georgia": "west georgia",
    "mercyhurst": "mercyhurst",
    "le moyne": "le moyne",
    "stonehill": "stonehill",
    "lindenwood": "lindenwood",
    "southern indiana": "southern indiana",
    "utah tech": "utah tech",
    "uc san diego": "uc san diego",
    "uc davis": "uc davis",
    "uc irvine": "uc irvine",
    "uc riverside": "uc riverside",
    "uc santa barbara": "uc santa barbara",
    "cal poly": "cal poly",
    "long beach st.": "long beach state",
    "hawaii": "hawai'i",
    "san jose st.": "san josé state",
    "gardner webb": "gardner-webb",
    "usc upstate": "south carolina upstate",
    "unc wilmington": "unc wilmington",
    "unc greensboro": "unc greensboro",
    "unc asheville": "unc asheville",
    "charleston southern": "charleston southern",
    "liu": "long island university",
    "fdu": "fairleigh dickinson",
    "njit": "njit",
    "umbc": "umbc",
    "umass lowell": "umass lowell",
    "albany": "ualbany",
    "central connecticut": "central connecticut",
    "sacred heart": "sacred heart",
    "merrimack": "merrimack",
    "n.c. a&t": "north carolina a&t",
    "n.c. central": "north carolina central",
    "south carolina st.": "south carolina state",
    "alabama a&m": "alabama a&m",
    "alabama st.": "alabama state",
    "alcorn st.": "alcorn state",
    "jackson st.": "jackson state",
    "tennessee st.": "tennessee state",
    "tennessee tech": "tennessee tech",
    "tennessee martin": "ut martin",
    "kansas city": "kansas city",
    "umkc": "kansas city",
    "missouri st.": "missouri state",
    "illinois chicago": "uic",
    "illinois st.": "illinois state",
    "indiana st.": "indiana state",
    "murray st.": "murray state",
    "kent st.": "kent state",
    "ball st.": "ball state",
    "boise st.": "boise state",
    "fresno st.": "fresno state",
    "colorado st.": "colorado state",
    "san diego st.": "san diego state",
    "utah st.": "utah state",
    "new mexico st.": "new mexico state",
    "weber st.": "weber state",
    "idaho st.": "idaho state",
    "montana st.": "montana state",
    "portland st.": "portland state",
    "sacramento st.": "sacramento state",
    "arizona st.": "arizona state",
    "florida st.": "florida state",
    "georgia st.": "georgia state",
    "iowa st.": "iowa state",
    "kansas st.": "kansas state",
    "michigan st.": "michigan state",
    "mississippi st.": "mississippi state",
    "ohio st.": "ohio state",
    "oklahoma st.": "oklahoma state",
    "oregon st.": "oregon state",
    "penn st.": "penn state",
    "washington st.": "washington state",
    "wichita st.": "wichita state",
    "wright st.": "wright state",
    "youngstown st.": "youngstown state",
    "cleveland st.": "cleveland state",
    "morehead st.": "morehead state",
    "norfolk st.": "norfolk state",
    "morgan st.": "morgan state",
    "coppin st.": "coppin state",
    "delaware st.": "delaware state",
    "chicago st.": "chicago state",
    "jacksonville st.": "jacksonville state",
    "kennesaw st.": "kennesaw state",
    "mcneese": "mcneese",
    "north dakota st.": "north dakota state",
    "south dakota st.": "south dakota state",
    "east tennessee st.": "east tennessee state",
    "middle tennessee": "middle tennessee",
    "western kentucky": "western kentucky",
    "western michigan": "western michigan",
    "central michigan": "central michigan",
    "eastern michigan": "eastern michigan",
    "northern illinois": "northern illinois",
    "eastern illinois": "eastern illinois",
    "western illinois": "western illinois",
    "southern illinois": "southern illinois",
    "eastern kentucky": "eastern kentucky",
    "northern kentucky": "northern kentucky",
    "eastern washington": "eastern washington",
    "northern arizona": "northern arizona",
    "northern colorado": "northern colorado",
    "northern iowa": "northern iowa",
    "southern utah": "southern utah",
    "texas st.": "texas state",
    "arkansas st.": "arkansas state",
    "louisiana": "louisiana",
    "louisiana tech": "louisiana tech",
    "florida gulf coast": "florida gulf coast",
    "south florida": "south florida",
    "central arkansas": "central arkansas",
    "coastal carolina": "coastal carolina",
    "western carolina": "western carolina",
    "east carolina": "east carolina",
    "south alabama": "south alabama",
    "north alabama": "north alabama",
    "north florida": "north florida",
    "north texas": "north texas",
    "west virginia": "west virginia",
    "virginia tech": "virginia tech",
    "georgia tech": "georgia tech",
    "texas tech": "texas tech",
    "boston college": "boston college",
    "wake forest": "wake forest",
    "notre dame": "notre dame",
    "seton hall": "seton hall",
    "saint mary's": "saint mary's",
    "san francisco": "san francisco",
    "santa clara": "santa clara",
    "pepperdine": "pepperdine",
    "pacific": "pacific",
    "seattle": "seattle u",
    "grand canyon": "grand canyon",
    "california baptist": "california baptist",
    "abilene christian": "abilene christian",
    "incarnate word": "incarnate word",
    "houston christian": "houston christian",
    "lamar": "lamar",
    "new orleans": "new orleans",
    "oral roberts": "oral roberts",
    "south dakota": "south dakota",
    "north dakota": "north dakota",
    "st. francis ny": "st. francis brooklyn",
    "army": "army",
    "navy": "navy",
    "air force": "air force",
    "the citadel": "the citadel",
    "vmi": "vmi",
    "penn": "pennsylvania",
    "pittsburgh": "pittsburgh",
    "cincinnati": "cincinnati",
    "houston": "houston",
    "memphis": "memphis",
    "tulane": "tulane",
    "tulsa": "tulsa",
    "temple": "temple",
    "rice": "rice",
    "charlotte": "charlotte",
    "utah": "utah",
    "colorado": "colorado",
    "arizona": "arizona",
    "oregon": "oregon",
    "washington": "washington",
    "stanford": "stanford",
    "california": "california",
    "miami": "miami",
    "virginia": "virginia",
    "north carolina": "north carolina",
    "duke": "duke",
    "louisville": "louisville",
    "syracuse": "syracuse",
    "clemson": "clemson",
    "florida": "florida",
    "georgia": "georgia",
    "kentucky": "kentucky",
    "tennessee": "tennessee",
    "alabama": "alabama",
    "auburn": "auburn",
    "arkansas": "arkansas",
    "missouri": "missouri",
    "south carolina": "south carolina",
    "vanderbilt": "vanderbilt",
    "texas": "texas",
    "texas a&m": "texas a&m",
    "oklahoma": "oklahoma",
    "kansas": "kansas",
    "baylor": "baylor",
    "indiana": "indiana",
    "illinois": "illinois",
    "iowa": "iowa",
    "maryland": "maryland",
    "michigan": "michigan",
    "minnesota": "minnesota",
    "nebraska": "nebraska",
    "northwestern": "northwestern",
    "purdue": "purdue",
    "rutgers": "rutgers",
    "wisconsin": "wisconsin",
    "creighton": "creighton",
    "marquette": "marquette",
    "providence": "providence",
    "villanova": "villanova",
    "xavier": "xavier",
    "butler": "butler",
    "depaul": "depaul",
    "georgetown": "georgetown",
    "gonzaga": "gonzaga",
    "dayton": "dayton",
    "davidson": "davidson",
    "richmond": "richmond",
    "rhode island": "rhode island",
    "george mason": "george mason",
    "george washington": "george washington",
    "duquesne": "duquesne",
    "fordham": "fordham",
    "la salle": "la salle",
    "st. joseph's": "saint joseph's",
    "st. louis": "saint louis",
    "saint peter's": "saint peter's",
    "queens": "queens university",
    "new haven": "new haven",
}


def _clip_p(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_p(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -30.0, 30.0)))


def _ll_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip_p(p)
    yf = np.asarray(y, dtype=float)
    return -(yf * np.log(pc) + (1.0 - yf) * np.log(1.0 - pc))


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((_clip_p(p) - np.asarray(y, dtype=float)) ** 2))


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    pc = _clip_p(p)
    yf = np.asarray(y, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_v = 0.0
    n = len(yf)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (pc >= lo) & (pc <= hi if i == n_bins - 1 else pc < hi)
        c = int(np.sum(m))
        if c > 0:
            ece_v += (c / n) * abs(float(np.mean(pc[m])) - float(np.mean(yf[m])))
    return float(ece_v)


def _iso_week_labels(dates: np.ndarray) -> np.ndarray:
    return np.array(
        [f"{dt.isocalendar()[0]}-W{dt.isocalendar()[1]:02d}" for dt in (datetime.strptime(str(d)[:10], "%Y-%m-%d") for d in dates)],
        dtype=object,
    )


def _paired_cluster_bootstrap(
    diffs: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int = 3000,
    seed: int = 20261222,
) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=float)
    cl = np.asarray(cluster_ids, dtype=object)
    v = np.isfinite(arr)
    arr, cl = arr[v], cl[v]
    if len(arr) == 0:
        return {"n": 0, "n_clusters": 0, "mean": None, "ci_lo": None, "ci_hi": None, "p_two_sided": None}
    uniq, inv = np.unique(cl, return_inverse=True)
    k = len(uniq)
    csum = np.bincount(inv, weights=arr, minlength=k)
    ccnt = np.bincount(inv, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    bmeans = csum[idx].sum(axis=1) / np.maximum(ccnt[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    p2 = float(min(1.0, 2.0 * min(np.mean(bmeans <= 0.0), np.mean(bmeans >= 0.0))))
    return {
        "n": int(len(arr)),
        "n_clusters": int(k),
        "mean": round(float(np.mean(arr)), 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "p_two_sided": round(p2, 4),
    }


def _kp_project(h_row: dict[str, Any], a_row: dict[str, Any], lg_eff: float, lg_t: float, neutral: bool, hca: float = 3.55) -> tuple[float, float, float]:
    """Pure KenPom tempo-free matchup projection -> (p_home, pred_margin, pred_total)."""
    ht = float(h_row["AdjTempo"])
    at = float(a_row["AdjTempo"])
    exp_t = max(55.0, min(82.0, ht + at - lg_t))
    h_eff = float(h_row["AdjOE"]) + float(a_row["AdjDE"]) - lg_eff
    a_eff = float(a_row["AdjOE"]) + float(h_row["AdjDE"]) - lg_eff
    eff_hca = 0.0 if neutral else hca
    exp_h = max(42.0, h_eff * (exp_t / 100.0) + 0.5 * eff_hca)
    exp_a = max(42.0, a_eff * (exp_t / 100.0) - 0.5 * eff_hca)
    margin = exp_h - exp_a
    total = exp_h + exp_a
    p_home = 0.5 * (1.0 + math.erf(margin / (11.0 * math.sqrt(2.0))))
    return float(np.clip(p_home, 0.005, 0.995)), float(margin), float(total)


def _build_kp_to_canon_map(kp_names: list[str], known_teams: list[str]) -> dict[str, str]:
    matcher = build_team_matcher(known_teams)
    known_lower = {t.lower(): t for t in known_teams}
    out: dict[str, str] = {}
    for kn in kp_names:
        kl = kn.strip().lower()
        if kl in KENPOM_EXTRA_ALIASES:
            cand = KENPOM_EXTRA_ALIASES[kl]
            if cand in known_lower:
                out[kn] = known_lower[cand]
                continue
            r = resolve_ncaab_team(cand, matcher, allow_prefix=False)
            if r:
                out[kn] = r
                continue
        r = resolve_ncaab_team(kn, matcher, allow_prefix=False)
        if not r:
            # Handle common "St." -> "State" substitution cleanly
            alt = kn.replace(" St.", " State").replace("St. ", "Saint ")
            r = resolve_ncaab_team(alt, matcher, allow_prefix=False)
        if r:
            out[kn] = r
    return out


def _fit_oof_logistic_combo(
    dates: np.ndarray,
    y: np.ndarray,
    feature_dict: dict[str, np.ndarray],
    *,
    warmup_date: str,
    retrain_every: int = 5,
    l2: float = 10.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Strictly chronological OOF logistic combination of logit features (trained ONLY on dates < cur_date)."""
    names = list(feature_dict.keys())
    order = np.argsort(dates, kind="mergesort")
    d_s = dates[order]
    y_s = y[order]
    X = np.column_stack([np.ones(len(y_s))] + [feature_dict[k][order] for k in names])
    uniq = np.unique(d_s)
    p_oof = np.full(len(y_s), np.nan)
    beta = np.zeros(len(names) + 1)
    beta[1] = 1.0  # anchor to first feature
    last_i = -999
    for i, cd in enumerate(uniq):
        if str(cd) < warmup_date:
            continue
        tr = d_s < cd
        te = d_s == cd
        if int(np.sum(tr)) < 150:
            continue
        if (i - last_i) >= retrain_every:
            last_i = i
            Xtr, ytr = X[tr], y_s[tr]
            ntr = float(len(ytr))
            prior = np.zeros(len(beta))
            prior[1] = 1.0

            def _obj(b: np.ndarray) -> float:
                ll = float(np.mean(_ll_vec(ytr, _sigmoid(Xtr @ b))))
                return ll + 0.5 * (l2 / ntr) * float(np.sum((b - prior) ** 2))

            res = minimize(_obj, beta, method="BFGS")
            if res.success and np.all(np.isfinite(res.x)):
                beta = res.x
        p_oof[te] = _sigmoid(X[te] @ beta)
    inv = np.argsort(order)
    weights = {"_intercept": round(float(beta[0]), 4)}
    for j, nm in enumerate(names):
        weights[nm] = round(float(beta[j + 1]), 4)
    return p_oof[inv], weights


def _fit_oof_ridge_linear(
    dates: np.ndarray,
    y: np.ndarray,
    feature_dict: dict[str, np.ndarray],
    *,
    warmup_date: str,
    retrain_every: int = 5,
    alpha: float = 25.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Strictly chronological OOF Ridge linear blend for spreads / totals."""
    names = list(feature_dict.keys())
    order = np.argsort(dates, kind="mergesort")
    d_s = dates[order]
    y_s = y[order]
    X = np.column_stack([np.ones(len(y_s))] + [feature_dict[k][order] for k in names])
    uniq = np.unique(d_s)
    pred_oof = np.full(len(y_s), np.nan)
    beta = np.zeros(len(names) + 1)
    beta[1] = 1.0
    last_i = -999
    p_dim = X.shape[1]
    reg = alpha * np.eye(p_dim)
    reg[0, 0] = 0.0
    for i, cd in enumerate(uniq):
        if str(cd) < warmup_date:
            continue
        tr = (d_s < cd) & np.isfinite(y_s) & np.all(np.isfinite(X), axis=1)
        te = d_s == cd
        if int(np.sum(tr)) < 150:
            continue
        if (i - last_i) >= retrain_every:
            last_i = i
            Xtr, ytr = X[tr], y_s[tr]
            beta = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ ytr)
        pred_oof[te] = X[te] @ beta
    inv = np.argsort(order)
    weights = {"_intercept": round(float(beta[0]), 4)}
    for j, nm in enumerate(names):
        weights[nm] = round(float(beta[j + 1]), 4)
    return pred_oof[inv], weights


def run_evaluation(
    kenpom_dir: Path,
    audit_dir: Path,
    codex_dir: Path,
    out_json: Path,
    out_md: Path,
) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    store = PointInTimeKenPomStore(kenpom_dir / "archive_pit", allow_same_day=False)
    assert len(store.available_dates) >= 150, f"Expected >=150 PIT archive dates, got {len(store.available_dates)}"

    # Load frozen predictions on exact game_id intersection
    df_ag = pd.read_csv(audit_dir / "predictions" / "ncaab_prod_antigravity.csv")
    df_cf = pd.read_csv(codex_dir / "predictions" / "ncaab_codex_full.csv")
    df_ci = pd.read_csv(codex_dir / "predictions" / "ncaab_codex_informed.csv")
    df_cr = pd.read_csv(codex_dir / "predictions" / "ncaab_codex_residual_open.csv")
    df_sq = pd.read_csv(codex_dir / "benchmarks" / "ncaab_codex_sequential_kalman.csv")

    for d in (df_ag, df_cf, df_ci, df_cr, df_sq):
        d["game_id"] = d["game_id"].astype(str)

    # Master panel on exact matched game_id intersection of AG + Codex + Sequential Kalman + Open/Close markets
    m = df_ag[[
        "game_id", "game_date", "season", "home_team", "away_team", "neutral_site",
        "home_score", "away_score", "actual_margin", "actual_total", "home_win",
        "p_home", "pred_margin", "pred_total",
        "open_p_home", "open_spread_home", "open_total",
        "close_p_home", "close_spread_home", "close_total",
    ]].rename(columns={"p_home": "p_ag", "pred_margin": "m_ag", "pred_total": "t_ag"})
    m = m.merge(
        df_cf[["game_id", "p_home", "pred_margin", "pred_total"]].rename(
            columns={"p_home": "p_codex_full", "pred_margin": "m_codex_full", "pred_total": "t_codex_full"}
        ),
        on="game_id", how="inner",
    )
    m = m.merge(
        df_ci[["game_id", "p_home", "pred_margin", "pred_total"]].rename(
            columns={"p_home": "p_codex_informed", "pred_margin": "m_codex_informed", "pred_total": "t_codex_informed"}
        ),
        on="game_id", how="left",
    )
    m = m.merge(
        df_cr[["game_id", "p_home", "pred_margin", "pred_total"]].rename(
            columns={"p_home": "p_codex_residual", "pred_margin": "m_codex_residual", "pred_total": "t_codex_residual"}
        ),
        on="game_id", how="left",
    )
    m = m.merge(df_sq.rename(columns={"sequential": "p_seq_kalman"}), on="game_id", how="inner")
    m = m.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    # Build canonical team mapping from all KenPom archive names -> ESPN canonical names in dataset
    known_teams = sorted(set(m["home_team"].astype(str)).union(set(m["away_team"].astype(str))))
    all_kp_names: set[str] = set()
    for y in (2026, 2027):
        all_kp_names.update(store.load_preseason(y).keys())
    if store.available_dates:
        _, snap0, _, _ = store.get_snapshot_for_game_date("2026-12-21")
        all_kp_names.update(snap0.keys())
    kp_to_canon = _build_kp_to_canon_map(sorted(all_kp_names), known_teams)

    # Attach strictly prior-day PIT KenPom & preseason KenPom features per game
    # Also track conference, power-conference, and PIT archive_date gap!
    pre_by_season: dict[int, dict[str, dict[str, Any]]] = {}
    pre_lg: dict[int, tuple[float, float]] = {}
    for y in (2026, 2027):
        raw_pre = store.load_preseason(y)
        canon_pre = {}
        oes, ts = [], []
        for kn, row in raw_pre.items():
            cn = kp_to_canon.get(kn)
            if cn and cn not in canon_pre:
                canon_pre[cn] = row
            oes.append(float(row["AdjOE"]))
            ts.append(float(row["AdjTempo"]))
        pre_by_season[y] = canon_pre
        pre_lg[y] = (sum(oes) / len(oes), sum(ts) / len(ts)) if oes else (107.0, 68.0)

    snap_canon_cache: dict[str, tuple[dict[str, dict[str, Any]], float, float]] = {}

    kp_rows: list[dict[str, Any]] = []
    unmatched_teams: set[str] = set()
    for row in m.itertuples(index=False):
        gd = str(row.game_date)[:10]
        season = int(row.season)
        ht, at = str(row.home_team), str(row.away_team)
        neutral = bool(int(row.neutral_site) == 1)

        arch_d, raw_snap, lg_eff, lg_t = store.get_snapshot_for_game_date(gd, max_staleness_days=7)
        if arch_d is None:
            kp_rows.append({"kp_matched": False})
            continue
        # Strict assertion: archive_date < game_date ALWAYS
        assert arch_d < gd, f"PIT violation: {arch_d} >= {gd}"

        if arch_d not in snap_canon_cache:
            c_map: dict[str, dict[str, Any]] = {}
            for kn, krow in raw_snap.items():
                cn = kp_to_canon.get(kn)
                if cn and cn not in c_map:
                    c_map[cn] = krow
            snap_canon_cache[arch_d] = (c_map, lg_eff, lg_t)
        c_snap, lg_e, lg_tm = snap_canon_cache[arch_d]
        hk = c_snap.get(ht)
        ak = c_snap.get(at)
        if not hk or not ak:
            if not hk:
                unmatched_teams.add(ht)
            if not ak:
                unmatched_teams.add(at)
            kp_rows.append({"kp_matched": False})
            continue

        p_kp, m_kp, t_kp = _kp_project(hk, ak, lg_e, lg_tm, neutral=neutral)

        # Preseason prior projection
        pre_map = pre_by_season.get(season, {})
        h_pre, a_pre = pre_map.get(ht), pre_map.get(at)
        if h_pre and a_pre:
            pe, pt = pre_lg[season]
            p_pre, m_pre, t_pre = _kp_project(h_pre, a_pre, pe, pt, neutral=neutral)
        else:
            p_pre, m_pre, t_pre = np.nan, np.nan, np.nan

        hc = str(hk.get("ConfShort") or "")
        ac = str(ak.get("ConfShort") or "")
        kp_rows.append({
            "kp_matched": True,
            "kp_archive_date": arch_d,
            "p_kp_pit": p_kp,
            "m_kp_pit": m_kp,
            "t_kp_pit": t_kp,
            "p_kp_pre": p_pre,
            "m_kp_pre": m_pre,
            "t_kp_pre": t_pre,
            "home_conf": hc,
            "away_conf": ac,
            "is_conf_game": bool(hc and hc == ac),
            "is_power_game": bool((hc in POWER_CONFS) or (ac in POWER_CONFS)),
        })

    kp_df = pd.DataFrame(kp_rows)
    full = pd.concat([m, kp_df], axis=1)
    matched_all = full[full["kp_matched"] == True].copy().reset_index(drop=True)  # noqa: E712
    matched_open = matched_all[
        matched_all["open_p_home"].notna()
        & (matched_all["open_p_home"] > 0)
        & (matched_all["open_p_home"] < 1)
        & matched_all["close_p_home"].notna()
        & (matched_all["close_p_home"] > 0)
        & (matched_all["close_p_home"] < 1)
        & matched_all["p_codex_informed"].notna()
        & matched_all["p_kp_pre"].notna()
    ].copy().reset_index(drop=True)

    # Strictly chronological post-warmup OOF window (first 30% dates warmup -> strictly out-of-fold evaluation)
    dates_o = matched_open["game_date"].astype(str).str[:10].to_numpy()
    uniq_d = np.unique(dates_o)
    w_idx = max(1, int(len(uniq_d) * 0.30))
    while w_idx < len(uniq_d) - 5 and int(np.sum(dates_o < uniq_d[w_idx])) < 500:
        w_idx += 1
    warmup_date = str(uniq_d[w_idx])
    om = dates_o >= warmup_date

    y = matched_open["home_win"].astype(float).to_numpy()
    wk = _iso_week_labels(dates_o)
    act_m = matched_open["actual_margin"].astype(float).to_numpy()
    act_t = matched_open["actual_total"].astype(float).to_numpy()

    z_open = _logit(matched_open["open_p_home"].to_numpy())
    z_close = _logit(matched_open["close_p_home"].to_numpy())
    z_kp = _logit(matched_open["p_kp_pit"].to_numpy())
    z_pre = _logit(matched_open["p_kp_pre"].to_numpy())
    z_ag = _logit(matched_open["p_ag"].to_numpy())
    z_seq = _logit(matched_open["p_seq_kalman"].to_numpy())
    z_cf = _logit(matched_open["p_codex_full"].to_numpy())

    # ---- Strictly Chronological OOF Moneyline Models ----
    oof_ml_specs: dict[str, dict[str, np.ndarray]] = {
        "kenpom_pit_calibrated": {"kp_pit": z_kp},
        "kenpom_pre_plus_pit": {"kp_pit": z_kp, "kp_pre": z_pre},
        "ag_plus_kenpom_pre": {"ag": z_ag, "kp_pre": z_pre},
        "ag_plus_kenpom_pit": {"ag": z_ag, "kp_pit": z_kp},
        "seq_kalman_plus_kenpom_pit": {"seq_kalman": z_seq, "kp_pit": z_kp},
        "codex_full_plus_kenpom_pit": {"codex_full": z_cf, "kp_pit": z_kp},
        "oof_open_plus_kenpom_pit": {"open_mkt": z_open, "kp_pit": z_kp},
        "oof_open_plus_kenpom_pre": {"open_mkt": z_open, "kp_pre": z_pre},
        "oof_open_plus_ag": {"open_mkt": z_open, "ag": z_ag},
        "oof_open_plus_ag_plus_kp": {"open_mkt": z_open, "ag": z_ag, "kp_pit": z_kp},
        "oof_open_plus_ag_codex_kp": {"open_mkt": z_open, "ag": z_ag, "codex_full": z_cf, "kp_pit": z_kp},
        "oof_fund_ag_seq_codex_kp": {"ag": z_ag, "seq_kalman": z_seq, "codex_full": z_cf, "kp_pit": z_kp},
    }
    oof_ml_preds: dict[str, np.ndarray] = {}
    oof_ml_weights: dict[str, dict[str, float]] = {}
    for name, fdict in oof_ml_specs.items():
        p_hat, w_hat = _fit_oof_logistic_combo(dates_o, y, fdict, warmup_date=warmup_date)
        oof_ml_preds[name] = p_hat
        oof_ml_weights[name] = w_hat

    # Also build fixed 80% open / 20% KenPom diagnostic blend
    p_open_80_kp_20 = _sigmoid(0.80 * z_open + 0.20 * z_kp)

    # Full-cohort standalone ML comparison table (all matched_open games)
    standalone_ml_map = {
        "open_market": matched_open["open_p_home"].to_numpy(),
        "close_market": matched_open["close_p_home"].to_numpy(),
        "kenpom_pit_only": matched_open["p_kp_pit"].to_numpy(),
        "kenpom_preseason_only": matched_open["p_kp_pre"].to_numpy(),
        "prod_antigravity": matched_open["p_ag"].to_numpy(),
        "codex_seq_kalman": matched_open["p_seq_kalman"].to_numpy(),
        "codex_full": matched_open["p_codex_full"].to_numpy(),
        "codex_informed": matched_open["p_codex_informed"].to_numpy(),
        "codex_residual_open": matched_open["p_codex_residual"].to_numpy(),
        "fixed_80_open_20_kenpom": p_open_80_kp_20,
    }
    ll_open_all = _ll_vec(y, standalone_ml_map["open_market"])
    ll_close_all = _ll_vec(y, standalone_ml_map["close_market"])
    ll_ag_all = _ll_vec(y, standalone_ml_map["prod_antigravity"])
    ml_full_table: dict[str, Any] = {}
    for mk, pv in standalone_ml_map.items():
        llm = _ll_vec(y, pv)
        ml_full_table[mk] = {
            "n_games": int(len(y)),
            "log_loss": round(float(np.mean(llm)), 6),
            "brier": round(_brier(y, pv), 6),
            "ece": round(_ece(y, pv), 6),
            "accuracy": round(float(np.mean((_clip_p(pv) >= 0.5) == (y == 1.0))), 6),
            "diff_vs_open": round(float(np.mean(llm - ll_open_all)), 6),
            "ci_week_vs_open": _paired_cluster_bootstrap(llm - ll_open_all, wk) if mk != "open_market" else None,
            "diff_vs_close": round(float(np.mean(llm - ll_close_all)), 6),
            "diff_vs_prod_ag": round(float(np.mean(llm - ll_ag_all)), 6),
            "ci_week_vs_prod_ag": _paired_cluster_bootstrap(llm - ll_ag_all, wk) if mk != "prod_antigravity" else None,
        }

    # Exact same post-warmup OOF ML table (standalone + KenPom-enhanced + OOF combos on exact same N_oof!)
    y_o, wk_o = y[om], wk[om]
    ll_open_o = _ll_vec(y_o, standalone_ml_map["open_market"][om])
    ll_close_o = _ll_vec(y_o, standalone_ml_map["close_market"][om])
    ll_ag_o = _ll_vec(y_o, standalone_ml_map["prod_antigravity"][om])
    ll_seq_o = _ll_vec(y_o, standalone_ml_map["codex_seq_kalman"][om])
    ll_cf_o = _ll_vec(y_o, standalone_ml_map["codex_full"][om])

    ml_oof_table: dict[str, Any] = {}
    all_oof_compare = {k: v[om] for k, v in standalone_ml_map.items()}
    for k, v in oof_ml_preds.items():
        all_oof_compare[k] = v[om]
    for mk, pv in all_oof_compare.items():
        llm = _ll_vec(y_o, pv)
        rec: dict[str, Any] = {
            "n_oof": int(len(y_o)),
            "log_loss": round(float(np.mean(llm)), 6),
            "brier": round(_brier(y_o, pv), 6),
            "ece": round(_ece(y_o, pv), 6),
            "diff_vs_open": round(float(np.mean(llm - ll_open_o)), 6),
            "ci_week_vs_open": _paired_cluster_bootstrap(llm - ll_open_o, wk_o) if mk != "open_market" else None,
            "diff_vs_close": round(float(np.mean(llm - ll_close_o)), 6),
            "diff_vs_prod_ag": round(float(np.mean(llm - ll_ag_o)), 6),
            "ci_week_vs_prod_ag": _paired_cluster_bootstrap(llm - ll_ag_o, wk_o) if mk != "prod_antigravity" else None,
        }
        if mk in oof_ml_weights:
            rec["final_oof_weights"] = oof_ml_weights[mk]
        if mk == "seq_kalman_plus_kenpom_pit":
            rec["diff_vs_base_seq_kalman"] = round(float(np.mean(llm - ll_seq_o)), 6)
            rec["ci_week_vs_base_seq_kalman"] = _paired_cluster_bootstrap(llm - ll_seq_o, wk_o)
        if mk == "codex_full_plus_kenpom_pit":
            rec["diff_vs_base_codex_full"] = round(float(np.mean(llm - ll_cf_o)), 6)
            rec["ci_week_vs_base_codex_full"] = _paired_cluster_bootstrap(llm - ll_cf_o, wk_o)
        ml_oof_table[mk] = rec

    # ---- Spreads & Totals Evaluation (Pushes INCLUDED in MAE; Pushes excluded cleanly from ATS/OU W-L!) ----
    # Convention: open_spread_home is negative when home is favored (e.g. -4.5 -> market expected home margin = +4.5)
    v_sp = matched_open["open_spread_home"].notna() & matched_open["close_spread_home"].notna()
    v_tot = matched_open["open_total"].notna() & matched_open["close_total"].notna()

    # Spreads
    sp_open_pred = -matched_open["open_spread_home"].astype(float).to_numpy()
    sp_close_pred = -matched_open["close_spread_home"].astype(float).to_numpy()
    m_kp_arr = matched_open["m_kp_pit"].astype(float).to_numpy()
    m_pre_arr = matched_open["m_kp_pre"].astype(float).to_numpy()
    m_ag_arr = matched_open["m_ag"].astype(float).to_numpy()
    m_cf_arr = matched_open["m_codex_full"].astype(float).to_numpy()
    m_ci_arr = matched_open["m_codex_informed"].astype(float).to_numpy()

    m_ag_kp_oof, w_m_ag_kp = _fit_oof_ridge_linear(dates_o, act_m, {"ag": m_ag_arr, "kp_pit": m_kp_arr}, warmup_date=warmup_date)
    m_cf_kp_oof, w_m_cf_kp = _fit_oof_ridge_linear(dates_o, act_m, {"codex_full": m_cf_arr, "kp_pit": m_kp_arr}, warmup_date=warmup_date)
    m_op_kp_oof, w_m_op_kp = _fit_oof_ridge_linear(dates_o, act_m, {"open_spread": sp_open_pred, "kp_pit": m_kp_arr}, warmup_date=warmup_date)
    m_op_ag_kp_oof, w_m_op_ag_kp = _fit_oof_ridge_linear(dates_o, act_m, {"open_spread": sp_open_pred, "ag": m_ag_arr, "kp_pit": m_kp_arr}, warmup_date=warmup_date)

    spread_oof_mask = om & v_sp.to_numpy()
    spread_models = {
        "open_spread": sp_open_pred,
        "close_spread": sp_close_pred,
        "kenpom_pit_only": m_kp_arr,
        "kenpom_preseason_only": m_pre_arr,
        "prod_antigravity": m_ag_arr,
        "codex_full": m_cf_arr,
        "codex_informed": m_ci_arr,
        "ag_plus_kenpom_pit_oof": m_ag_kp_oof,
        "codex_full_plus_kenpom_pit_oof": m_cf_kp_oof,
        "open_plus_kenpom_pit_oof": m_op_kp_oof,
        "open_plus_ag_plus_kp_oof": m_op_ag_kp_oof,
    }
    spread_results: dict[str, Any] = {}
    err_sp_open = np.abs(sp_open_pred[spread_oof_mask] - act_m[spread_oof_mask])
    err_sp_close = np.abs(sp_close_pred[spread_oof_mask] - act_m[spread_oof_mask])
    err_sp_ag = np.abs(m_ag_arr[spread_oof_mask] - act_m[spread_oof_mask])
    sp_line_open = matched_open.loc[spread_oof_mask, "open_spread_home"].astype(float).to_numpy()
    act_m_so = act_m[spread_oof_mask]
    wk_so = wk[spread_oof_mask]
    # Exact ATS push flag vs open spread: actual_margin + open_spread_home == 0
    ats_margin_vs_open = act_m_so + sp_line_open
    non_push_sp = ats_margin_vs_open != 0.0
    for sk, sv in spread_models.items():
        sv_o = sv[spread_oof_mask]
        err = np.abs(sv_o - act_m_so)
        # ATS accuracy vs open spread (home bet if pred_margin > -open_spread_home)
        pick_home = sv_o > (-sp_line_open)
        home_covered = ats_margin_vs_open > 0.0
        ats_valid = non_push_sp & (sv_o != (-sp_line_open))
        ats_acc = float(np.mean(pick_home[ats_valid] == home_covered[ats_valid])) if int(np.sum(ats_valid)) > 0 else None
        spread_results[sk] = {
            "n_oof_incl_pushes": int(len(act_m_so)),
            "n_pushes_vs_open": int(np.sum(~non_push_sp)),
            "margin_mae": round(float(np.mean(err)), 6),
            "margin_rmse": round(float(np.sqrt(np.mean((sv_o - act_m_so) ** 2))), 6),
            "diff_mae_vs_open": round(float(np.mean(err - err_sp_open)), 6),
            "ci_week_mae_vs_open": _paired_cluster_bootstrap(err - err_sp_open, wk_so) if sk != "open_spread" else None,
            "diff_mae_vs_close": round(float(np.mean(err - err_sp_close)), 6),
            "diff_mae_vs_prod_ag": round(float(np.mean(err - err_sp_ag)), 6),
            "ats_acc_vs_open_nonpush": round(ats_acc, 4) if ats_acc is not None else None,
            "ats_n_nonpush": int(np.sum(ats_valid)),
        }
    spread_weights = {
        "ag_plus_kenpom_pit_oof": w_m_ag_kp,
        "codex_full_plus_kenpom_pit_oof": w_m_cf_kp,
        "open_plus_kenpom_pit_oof": w_m_op_kp,
        "open_plus_ag_plus_kp_oof": w_m_op_ag_kp,
    }

    # Totals
    tot_open_pred = matched_open["open_total"].astype(float).to_numpy()
    tot_close_pred = matched_open["close_total"].astype(float).to_numpy()
    t_kp_arr = matched_open["t_kp_pit"].astype(float).to_numpy()
    t_pre_arr = matched_open["t_kp_pre"].astype(float).to_numpy()
    t_ag_arr = matched_open["t_ag"].astype(float).to_numpy()
    t_cf_arr = matched_open["t_codex_full"].astype(float).to_numpy()
    t_ci_arr = matched_open["t_codex_informed"].astype(float).to_numpy()

    t_ag_kp_oof, w_t_ag_kp = _fit_oof_ridge_linear(dates_o, act_t, {"ag": t_ag_arr, "kp_pit": t_kp_arr}, warmup_date=warmup_date)
    t_cf_kp_oof, w_t_cf_kp = _fit_oof_ridge_linear(dates_o, act_t, {"codex_full": t_cf_arr, "kp_pit": t_kp_arr}, warmup_date=warmup_date)
    t_op_kp_oof, w_t_op_kp = _fit_oof_ridge_linear(dates_o, act_t, {"open_total": tot_open_pred, "kp_pit": t_kp_arr}, warmup_date=warmup_date)
    t_op_ag_kp_oof, w_t_op_ag_kp = _fit_oof_ridge_linear(dates_o, act_t, {"open_total": tot_open_pred, "ag": t_ag_arr, "kp_pit": t_kp_arr}, warmup_date=warmup_date)

    tot_oof_mask = om & v_tot.to_numpy()
    total_models = {
        "open_total": tot_open_pred,
        "close_total": tot_close_pred,
        "kenpom_pit_only": t_kp_arr,
        "kenpom_preseason_only": t_pre_arr,
        "prod_antigravity": t_ag_arr,
        "codex_full": t_cf_arr,
        "codex_informed": t_ci_arr,
        "ag_plus_kenpom_pit_oof": t_ag_kp_oof,
        "codex_full_plus_kenpom_pit_oof": t_cf_kp_oof,
        "open_plus_kenpom_pit_oof": t_op_kp_oof,
        "open_plus_ag_plus_kp_oof": t_op_ag_kp_oof,
    }
    total_results: dict[str, Any] = {}
    err_t_open = np.abs(tot_open_pred[tot_oof_mask] - act_t[tot_oof_mask])
    err_t_close = np.abs(tot_close_pred[tot_oof_mask] - act_t[tot_oof_mask])
    err_t_ag = np.abs(t_ag_arr[tot_oof_mask] - act_t[tot_oof_mask])
    t_line_open = tot_open_pred[tot_oof_mask]
    act_t_to = act_t[tot_oof_mask]
    wk_to = wk[tot_oof_mask]
    ou_diff = act_t_to - t_line_open
    non_push_tot = ou_diff != 0.0
    for tk, tv in total_models.items():
        tv_o = tv[tot_oof_mask]
        err = np.abs(tv_o - act_t_to)
        pick_over = tv_o > t_line_open
        went_over = ou_diff > 0.0
        ou_valid = non_push_tot & (tv_o != t_line_open)
        ou_acc = float(np.mean(pick_over[ou_valid] == went_over[ou_valid])) if int(np.sum(ou_valid)) > 0 else None
        total_results[tk] = {
            "n_oof_incl_pushes": int(len(act_t_to)),
            "n_pushes_vs_open": int(np.sum(~non_push_tot)),
            "total_mae": round(float(np.mean(err)), 6),
            "total_rmse": round(float(np.sqrt(np.mean((tv_o - act_t_to) ** 2))), 6),
            "diff_mae_vs_open": round(float(np.mean(err - err_t_open)), 6),
            "ci_week_mae_vs_open": _paired_cluster_bootstrap(err - err_t_open, wk_to) if tk != "open_total" else None,
            "diff_mae_vs_close": round(float(np.mean(err - err_t_close)), 6),
            "diff_mae_vs_prod_ag": round(float(np.mean(err - err_t_ag)), 6),
            "ou_acc_vs_open_nonpush": round(ou_acc, 4) if ou_acc is not None else None,
            "ou_n_nonpush": int(np.sum(ou_valid)),
        }
    total_weights = {
        "ag_plus_kenpom_pit_oof": w_t_ag_kp,
        "codex_full_plus_kenpom_pit_oof": w_t_cf_kp,
        "open_plus_kenpom_pit_oof": w_t_op_kp,
        "open_plus_ag_plus_kp_oof": w_t_op_ag_kp,
    }

    # ---- Pairwise Correlations & Market-Relative Correlations ----
    corr_map = {
        "kenpom_pit_only": matched_open["p_kp_pit"].to_numpy(),
        "kenpom_preseason_only": matched_open["p_kp_pre"].to_numpy(),
        "prod_antigravity": matched_open["p_ag"].to_numpy(),
        "codex_seq_kalman": matched_open["p_seq_kalman"].to_numpy(),
        "codex_full": matched_open["p_codex_full"].to_numpy(),
    }
    po_ref = _clip_p(matched_open["open_p_home"].to_numpy())
    zo_ref = _logit(po_ref)
    correlations: dict[str, Any] = {}
    cnames = list(corr_map.keys())
    for i_c, ca in enumerate(cnames):
        for cb in cnames[i_c + 1 :]:
            pa, pb = _clip_p(corr_map[ca]), _clip_p(corr_map[cb])
            za, zb = _logit(pa), _logit(pb)
            correlations[f"{ca}__vs__{cb}"] = {
                "prob_corr": round(float(np.corrcoef(pa, pb)[0, 1]), 4),
                "logit_corr": round(float(np.corrcoef(za, zb)[0, 1]), 4),
                "mkt_rel_logit_corr": round(float(np.corrcoef(za - zo_ref, zb - zo_ref)[0, 1]), 4),
                "err_corr": round(float(np.corrcoef(pa - y, pb - y)[0, 1]), 4),
                "mean_abs_prob_diff": round(float(np.mean(np.abs(pa - pb))), 4),
                "opp_side_rate": round(float(np.mean((pa >= 0.5) != (pb >= 0.5))), 4),
            }

    # ---- Deep Segmentation Analysis (on Full Matched Cohort so Nov/Dec early-season isn't dropped!) ----
    # Evaluate: open_market, close_market, kenpom_pit_only, kenpom_preseason_only, prod_antigravity, codex_seq_kalman, codex_full, fixed_80_open_20_kenpom
    seg_df = matched_open.copy()
    seg_df["month"] = seg_df["game_date"].astype(str).str.slice(5, 7)
    seg_df["mmdd"] = seg_df["game_date"].astype(str).str.slice(5, 10)
    seg_df["p_open_80_kp_20"] = p_open_80_kp_20

    def _season_phase(mmdd: str) -> str:
        if mmdd >= "11-01" and mmdd <= "12-05":
            return "early_season_nov01_dec05"
        if mmdd >= "12-06" or mmdd <= "01-31":
            return "mid_season_dec06_jan31"
        return "late_season_feb01_plus"

    def _fav_band(p_op: float) -> str:
        if p_op >= 0.75:
            return "heavy_home_fav_75plus"
        if p_op >= 0.55:
            return "mod_home_fav_55_75"
        if p_op >= 0.45:
            return "tossup_45_55"
        if p_op >= 0.25:
            return "mod_away_fav_25_45"
        return "heavy_away_fav_lt25"

    seg_df["season_phase"] = seg_df["mmdd"].map(_season_phase)
    seg_df["fav_band"] = seg_df["open_p_home"].astype(float).map(_fav_band)
    seg_df["is_march_tourney"] = (seg_df["mmdd"] >= "03-10") & (seg_df["mmdd"] <= "04-10")

    def _summarize_slice(sub: pd.DataFrame) -> dict[str, Any]:
        ys = sub["home_win"].astype(float).to_numpy()
        wks = _iso_week_labels(sub["game_date"].astype(str).str[:10].to_numpy())
        ll_op = _ll_vec(ys, sub["open_p_home"].to_numpy())
        ll_cl = _ll_vec(ys, sub["close_p_home"].to_numpy())
        ll_kp = _ll_vec(ys, sub["p_kp_pit"].to_numpy())
        ll_pr = _ll_vec(ys, sub["p_kp_pre"].to_numpy())
        ll_ag = _ll_vec(ys, sub["p_ag"].to_numpy())
        ll_sq = _ll_vec(ys, sub["p_seq_kalman"].to_numpy())
        ll_cf = _ll_vec(ys, sub["p_codex_full"].to_numpy())
        ll_80 = _ll_vec(ys, sub["p_open_80_kp_20"].to_numpy())
        return {
            "n": int(len(sub)),
            "open_ll": round(float(np.mean(ll_op)), 5),
            "close_ll": round(float(np.mean(ll_cl)), 5),
            "kp_pit_ll": round(float(np.mean(ll_kp)), 5),
            "kp_pre_ll": round(float(np.mean(ll_pr)), 5),
            "prod_ag_ll": round(float(np.mean(ll_ag)), 5),
            "seq_kalman_ll": round(float(np.mean(ll_sq)), 5),
            "codex_full_ll": round(float(np.mean(ll_cf)), 5),
            "blend_80op_20kp_ll": round(float(np.mean(ll_80)), 5),
            "kp_minus_ag": round(float(np.mean(ll_kp - ll_ag)), 5),
            "kp_minus_open": round(float(np.mean(ll_kp - ll_op)), 5),
            "blend80_minus_open": round(float(np.mean(ll_80 - ll_op)), 5),
            "ci_week_kp_minus_ag": _paired_cluster_bootstrap(ll_kp - ll_ag, wks, n_boot=1500),
            "ci_week_blend80_minus_open": _paired_cluster_bootstrap(ll_80 - ll_op, wks, n_boot=1500),
        }

    segmentation: dict[str, dict[str, Any]] = {
        "by_month": {},
        "by_season_phase": {},
        "by_conference_status": {},
        "by_conference_tier": {},
        "by_venue_and_tournament": {},
        "by_favorite_band": {},
    }
    for mcode, grp in seg_df.groupby("month"):
        segmentation["by_month"][str(mcode)] = _summarize_slice(grp)
    for ph in ("early_season_nov01_dec05", "mid_season_dec06_jan31", "late_season_feb01_plus"):
        grp = seg_df[seg_df["season_phase"] == ph]
        if len(grp) > 0:
            segmentation["by_season_phase"][ph] = _summarize_slice(grp)
    is_conf_b = seg_df["is_conf_game"].fillna(False).astype(bool)
    is_pwr_b = seg_df["is_power_game"].fillna(False).astype(bool)
    for lbl, mask in [("conference_game", is_conf_b), ("non_conference_game", ~is_conf_b)]:
        if int(mask.sum()) > 0:
            segmentation["by_conference_status"][lbl] = _summarize_slice(seg_df[mask])
    for lbl, mask in [("power5_involved", is_pwr_b), ("mid_low_major_only", ~is_pwr_b)]:
        if int(mask.sum()) > 0:
            segmentation["by_conference_tier"][lbl] = _summarize_slice(seg_df[mask])
    for lbl, mask in [
        ("home_away_campus", seg_df["neutral_site"] == 0),
        ("neutral_site", seg_df["neutral_site"] == 1),
        ("march_tournament_window", seg_df["is_march_tourney"]),
    ]:
        if int(mask.sum()) > 0:
            segmentation["by_venue_and_tournament"][lbl] = _summarize_slice(seg_df[mask])
    for fb in ("heavy_home_fav_75plus", "mod_home_fav_55_75", "tossup_45_55", "mod_away_fav_25_45", "heavy_away_fav_lt25"):
        grp = seg_df[seg_df["fav_band"] == fb]
        if len(grp) > 0:
            segmentation["by_favorite_band"][fb] = _summarize_slice(grp)

    results = {
        "evaluated_utc": now_utc,
        "provenance": PROVENANCE_OFFICIAL_KENPOM_API,
        "verification_tier": "HISTORICALLY_RECONSTRUCTED",
        "execution_tier": "NO_EXECUTION",
        "pit_rule": "CONSERVATIVE_PRIOR_DAY (archive_date <= game_date - 1 day; all 13 retrospective fields stripped)",
        "claude_ncaab_status": "UNAVAILABLE (Claude Code currently developing NHL v3.0)",
        "coverage": {
            "available_pit_archive_dates": len(store.available_dates),
            "archive_date_span": [store.available_dates[0], store.available_dates[-1]],
            "total_intersection_games": int(len(m)),
            "kenpom_pit_matched_games": int(len(matched_all)),
            "kenpom_match_rate": round(len(matched_all) / max(1, len(m)), 4),
            "open_close_matched_games": int(len(matched_open)),
            "open_close_date_span": [str(matched_open["game_date"].min())[:10], str(matched_open["game_date"].max())[:10]],
            "oof_warmup_date": warmup_date,
            "oof_eval_games": int(np.sum(om)),
            "unmatched_teams_sample": sorted(unmatched_teams)[:20],
        },
        "moneylines_full_matched": ml_full_table,
        "moneylines_strict_oof": ml_oof_table,
        "spreads_strict_oof": spread_results,
        "spreads_oof_weights": spread_weights,
        "totals_strict_oof": total_results,
        "totals_oof_weights": total_weights,
        "pairwise_correlations": correlations,
        "segmentation": segmentation,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Render concise Markdown report (aggregate metrics ONLY, zero raw KenPom rows)
    cov = results["coverage"]
    md = [
        "# Independent Point-in-Time Official KenPom NCAAB Evaluation",
        "",
        f"- **Evaluated UTC:** `{now_utc}`",
        f"- **Provenance:** `{PROVENANCE_OFFICIAL_KENPOM_API}` (distinct from internal KenPom-equivalent / CBBD / ESPN BPI)",
        f"- **Point-in-Time Rule:** Conservative prior-day (`archive_date <= game_date - 1 day`); all 13 retrospective/final fields stripped and hard-asserted absent.",
        f"- **Coverage:** `{cov['kenpom_pit_matched_games']}/{cov['total_intersection_games']}` games matched (`{cov['kenpom_match_rate']*100:.2f}%`), `{cov['open_close_matched_games']}` open+close matched (`{cov['open_close_date_span'][0]}..{cov['open_close_date_span'][1]}`), `{cov['oof_eval_games']}` strictly post-warmup OOF games (`>= {cov['oof_warmup_date']}`).",
        f"- **Claude NCAAB Model:** `UNAVAILABLE` (Claude Code is currently developing NHL v3.0).",
        "",
        "## 1. Moneylines — Full Open/Close Matched Cohort (`N = " + str(cov["open_close_matched_games"]) + "`)",
        "",
        "| Model | Log Loss | Brier | ECE | Diff vs Open [95% Wk CI] | Diff vs Close | Diff vs `prod_ag` [95% Wk CI] |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for mk, v in ml_full_table.items():
        do = f"{v['diff_vs_open']:+.6f}" + (f" [{v['ci_week_vs_open']['ci_lo']:+.6f}, {v['ci_week_vs_open']['ci_hi']:+.6f}]" if v["ci_week_vs_open"] else "")
        da = f"{v['diff_vs_prod_ag']:+.6f}" + (f" [{v['ci_week_vs_prod_ag']['ci_lo']:+.6f}, {v['ci_week_vs_prod_ag']['ci_hi']:+.6f}]" if v["ci_week_vs_prod_ag"] else "")
        md.append(f"| `{mk}` | {v['log_loss']:.6f} | {v['brier']:.6f} | {v['ece']:.6f} | {do} | {v['diff_vs_close']:+.6f} | {da} |")

    md += [
        "",
        f"## 2. Moneylines — Strictly Chronological Post-Warmup OOF (`N_oof = {cov['oof_eval_games']}`, `>= {cov['oof_warmup_date']}`)",
        "",
        "| Model | Log Loss | Brier | ECE | Diff vs Open [95% Wk CI] | Diff vs `prod_ag` [95% Wk CI] | Final OOF Weights |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for mk, v in ml_oof_table.items():
        do = f"{v['diff_vs_open']:+.6f}" + (f" [{v['ci_week_vs_open']['ci_lo']:+.6f}, {v['ci_week_vs_open']['ci_hi']:+.6f}]" if v["ci_week_vs_open"] else "")
        da = f"{v['diff_vs_prod_ag']:+.6f}" + (f" [{v['ci_week_vs_prod_ag']['ci_lo']:+.6f}, {v['ci_week_vs_prod_ag']['ci_hi']:+.6f}]" if v["ci_week_vs_prod_ag"] else "")
        wstr = json.dumps(v.get("final_oof_weights")) if v.get("final_oof_weights") else "—"
        md.append(f"| `{mk}` | {v['log_loss']:.6f} | {v['brier']:.6f} | {v['ece']:.6f} | {do} | {da} | `{wstr}` |")

    md += [
        "",
        "## 3. Spreads — Strictly Chronological OOF (Pushes INCLUDED in MAE)",
        "",
        "| Model | N (incl. pushes) | Margin MAE | Margin RMSE | ΔMAE vs Open [95% Wk CI] | ΔMAE vs Close | ATS Acc vs Open (non-push) |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for sk, v in spread_results.items():
        do = f"{v['diff_mae_vs_open']:+.4f}" + (f" [{v['ci_week_mae_vs_open']['ci_lo']:+.4f}, {v['ci_week_mae_vs_open']['ci_hi']:+.4f}]" if v["ci_week_mae_vs_open"] else "")
        ats = f"{v['ats_acc_vs_open_nonpush']*100:.2f}% ({v['ats_n_nonpush']})" if v["ats_acc_vs_open_nonpush"] is not None else "—"
        md.append(f"| `{sk}` | {v['n_oof_incl_pushes']} | {v['margin_mae']:.4f} | {v['margin_rmse']:.4f} | {do} | {v['diff_mae_vs_close']:+.4f} | {ats} |")

    md += [
        "",
        "## 4. Totals — Strictly Chronological OOF (Pushes INCLUDED in MAE)",
        "",
        "| Model | N (incl. pushes) | Total MAE | Total RMSE | ΔMAE vs Open [95% Wk CI] | ΔMAE vs Close | O/U Acc vs Open (non-push) |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for tk, v in total_results.items():
        do = f"{v['diff_mae_vs_open']:+.4f}" + (f" [{v['ci_week_mae_vs_open']['ci_lo']:+.4f}, {v['ci_week_mae_vs_open']['ci_hi']:+.4f}]" if v["ci_week_mae_vs_open"] else "")
        ou = f"{v['ou_acc_vs_open_nonpush']*100:.2f}% ({v['ou_n_nonpush']})" if v["ou_acc_vs_open_nonpush"] is not None else "—"
        md.append(f"| `{tk}` | {v['n_oof_incl_pushes']} | {v['total_mae']:.4f} | {v['total_rmse']:.4f} | {do} | {v['diff_mae_vs_close']:+.4f} | {ou} |")

    md += [
        "",
        "## 5. Pairwise & Market-Relative Correlations",
        "",
        "| Pair | Prob Corr | Logit Corr | Mkt-Rel Logit Corr | Error Corr | Mean |Δp| | Opp-Side Rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pk, pv in correlations.items():
        md.append(f"| `{pk}` | {pv['prob_corr']:.4f} | {pv['logit_corr']:.4f} | {pv['mkt_rel_logit_corr']:.4f} | {pv['err_corr']:.4f} | {pv['mean_abs_prob_diff']:.4f} | {pv['opp_side_rate']:.4f} |")

    md += ["", "## 6. Segmentation Analysis (Log Loss by Slice)", ""]
    for group_name, slices in segmentation.items():
        md.append(f"### `{group_name}`")
        md.append("| Slice | N | Open LL | Close LL | KP PIT LL | KP Pre LL | `prod_ag` LL | `seq_kalman` LL | 80/20 Open+KP LL | KP−AG | 80/20−Open |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for sname, sv in slices.items():
            md.append(
                f"| `{sname}` | {sv['n']} | {sv['open_ll']:.5f} | {sv['close_ll']:.5f} | {sv['kp_pit_ll']:.5f} | {sv['kp_pre_ll']:.5f} | "
                f"{sv['prod_ag_ll']:.5f} | {sv['seq_kalman_ll']:.5f} | {sv['blend_80op_20kp_ll']:.5f} | "
                f"{sv['kp_minus_ag']:+.5f} | {sv['blend80_minus_open']:+.5f} |"
            )
        md.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent PIT official KenPom NCAAB evaluation")
    ap.add_argument("--kenpom-dir", type=Path, default=Path("/opt/quant-lab-v2/data/kenpom_official"))
    ap.add_argument("--audit-dir", type=Path, default=Path("/opt/quant-v2-independent-audit/quant-v2-independent-audit"))
    ap.add_argument("--codex-dir", type=Path, default=Path("/opt/quant-lab-v2/eval_submissions/codex_v3_1"))
    ap.add_argument("--out-json", type=Path, default=Path("/opt/quant-lab-v2/eval_submissions/kenpom_pit_ncaab/kenpom_ncaab_evaluation.json"))
    ap.add_argument("--out-md", type=Path, default=Path("/opt/quant-lab-v2/eval_submissions/kenpom_pit_ncaab/INDEPENDENT_KENPOM_NCAAB_EVALUATION.md"))
    args = ap.parse_args()
    res = run_evaluation(args.kenpom_dir, args.audit_dir, args.codex_dir, args.out_json, args.out_md)
    print(json.dumps({
        "evaluated_utc": res["evaluated_utc"],
        "coverage": res["coverage"],
        "out_json": str(args.out_json),
        "out_md": str(args.out_md),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
