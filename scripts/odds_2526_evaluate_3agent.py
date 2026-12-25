#!/usr/bin/env python3
"""ODDS-2526-01 Matched Three-Agent 2025 & 2026 Exact-Line Evaluation Engine.

Evaluates Antigravity, Claude Code, and Codex independently and head-to-head
across all 5 sports (NFL, NBA, NHL, NCAAB, NCAAF), 3 markets (ML/h2h, SPREAD,
TOTAL), and 4 pregame decision horizons (24h, 6h, 60m, 5m) against the
immutable read-only Odds API v4 Parquet release (`MANIFEST.json`).

Strict governance guarantees:
  - Refuses execution if `POLYMARKET_LIVE_TRADING == "1"`.
  - Verifies SHA-256 checksums of all Parquet release files against `MANIFEST.json`.
  - Excludes protected dates (`scheduled_start_utc >= 2026-12-22T00:00:00Z`).
  - Requires `bookmaker_update_time_utc <= snapshot_time_utc <= requested_time_utc < scheduled_start_utc`.
  - Keeps sportsbook consensus strictly separated from exchanges (`kalshi`, `polymarket_us`).
  - Never substitutes one agent's code/predictions for a missing peer export.
  - Never fabricates spread/total distributions when an agent omitted them.
  - Computes 1u and flat $100 P&L, ROI, +1%/+2% slippage stress, max drawdown,
    valid CLV (missing T-5m -> None, never 0), calibration, Brier, Log-Loss,
    date-clustered 95% bootstrap CIs, market-relative residual correlations,
    pick overlap, and chronological held-out incremental ensemble Log-Loss.
  - Emits sanitized aggregate reports ONLY (zero raw vendor rows or secrets).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
for cand in (THIS_DIR, THIS_DIR.parent / "src", Path("/opt/quant-lab-v2/odds_collector")):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from betting_analyst.odds_api_warehouse import (  # noqa: E402
    AUTHORIZED_EXCHANGES,
    AUTHORIZED_SPORTSBOOKS,
    parse_utc,
)

PROTECTED_CUTOFF_UTC = datetime(2026, 12, 21, 23, 59, 59, tzinfo=timezone.utc)
SPORTS_ALL = ("NFL", "NBA", "NHL", "NCAAB", "NCAAF")
MARKETS_ALL = ("ML", "SPREAD", "TOTAL")
HORIZONS_ALL = ("24h", "6h", "60m", "5m")
EDGE_THRESHOLDS = (0.01, 0.02, 0.03, 0.05)

DEFAULT_RELEASE_ACTIVE = Path(
    "/opt/quant-lab-v2/data/approved_price_exports/odds_api_v4_releases/ACTIVE_RELEASE.json"
)
DEFAULT_AG_V6_ROOT = Path("/opt/quant-lab-v2/workspaces/antigravity/rebuild_2526/v6_out")
DEFAULT_CLAUDE_ROOT = Path("/opt/quant-lab-v2/workspaces/claude/independent-v3/data_private/rebuild_2526")
DEFAULT_CODEX_ROOT = Path("/opt/quant-lab-v2/data/artifacts/rebuild-2526-cx/out")

# Complete canonical abbreviation -> normalized full team name maps for pro leagues
_PRO_TEAM_ALIASES: dict[str, dict[str, str]] = {
    "NFL": {
        "ari": "arizona cardinals", "atl": "atlanta falcons", "bal": "baltimore ravens",
        "buf": "buffalo bills", "car": "carolina panthers", "chi": "chicago bears",
        "cin": "cincinnati bengals", "cle": "cleveland browns", "dal": "dallas cowboys",
        "den": "denver broncos", "det": "detroit lions", "gb": "green bay packers",
        "gnb": "green bay packers", "hou": "houston texans", "ind": "indianapolis colts",
        "jac": "jacksonville jaguars", "jax": "jacksonville jaguars", "kc": "kansas city chiefs",
        "kcc": "kansas city chiefs", "la": "los angeles rams", "lar": "los angeles rams",
        "lac": "los angeles chargers", "lv": "las vegas raiders", "lvr": "las vegas raiders",
        "oak": "las vegas raiders", "mia": "miami dolphins", "min": "minnesota vikings",
        "ne": "new england patriots", "nwe": "new england patriots", "no": "new orleans saints",
        "nor": "new orleans saints", "nyg": "new york giants", "nyj": "new york jets",
        "phi": "philadelphia eagles", "pit": "pittsburgh steelers", "sea": "seattle seahawks",
        "sf": "san francisco 49ers", "sfo": "san francisco 49ers", "tb": "tampa bay buccaneers",
        "tam": "tampa bay buccaneers", "ten": "tennessee titans", "was": "washington commanders",
        "wsh": "washington commanders",
    },
    "NBA": {
        "atl": "atlanta hawks", "bos": "boston celtics", "bkn": "brooklyn nets",
        "brk": "brooklyn nets", "cha": "charlotte hornets", "cho": "charlotte hornets",
        "chi": "chicago bulls", "cle": "cleveland cavaliers", "dal": "dallas mavericks",
        "den": "denver nuggets", "det": "detroit pistons", "gs": "golden state warriors",
        "gsw": "golden state warriors", "hou": "houston rockets", "ind": "indiana pacers",
        "lac": "los angeles clippers", "lal": "los angeles lakers", "mem": "memphis grizzlies",
        "mia": "miami heat", "mil": "milwaukee bucks", "min": "minnesota timberwolves",
        "no": "new orleans pelicans", "nop": "new orleans pelicans", "ny": "new york knicks",
        "nyk": "new york knicks", "okc": "oklahoma city thunder", "orl": "orlando magic",
        "phi": "philadelphia 76ers", "pho": "phoenix suns", "phx": "phoenix suns",
        "por": "portland trail blazers", "sa": "san antonio spurs", "sas": "san antonio spurs",
        "sac": "sacramento kings", "tor": "toronto raptors", "uta": "utah jazz",
        "utah": "utah jazz", "was": "washington wizards", "wsh": "washington wizards",
    },
    "NHL": {
        "ana": "anaheim ducks", "ari": "utah hockey club", "bos": "boston bruins",
        "buf": "buffalo sabres", "car": "carolina hurricanes", "cbj": "columbus blue jackets",
        "cgy": "calgary flames", "chi": "chicago blackhawks", "col": "colorado avalanche",
        "dal": "dallas stars", "det": "detroit red wings", "edm": "edmonton oilers",
        "fla": "florida panthers", "la": "los angeles kings", "lak": "los angeles kings",
        "min": "minnesota wild", "mtl": "montreal canadiens", "nj": "new jersey devils",
        "njd": "new jersey devils", "nsh": "nashville predators", "nyi": "new york islanders",
        "nyr": "new york rangers", "ott": "ottawa senators", "phi": "philadelphia flyers",
        "pit": "pittsburgh penguins", "sea": "seattle kraken", "sj": "san jose sharks",
        "sjs": "san jose sharks", "stl": "st louis blues", "tb": "tampa bay lightning",
        "tbl": "tampa bay lightning", "tor": "toronto maple leafs", "uta": "utah hockey club",
        "utah": "utah hockey club", "van": "vancouver canucks", "vgk": "vegas golden knights",
        "veg": "vegas golden knights", "wpg": "winnipeg jets", "wsh": "washington capitals",
        "was": "washington capitals",
    },
}

_TEAM_STOPWORDS = {
    "university", "college", "state", "st", "the", "of", "at", "fc", "sc",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_team(name: Any, sport: str | None = None) -> str:
    """Normalize team name/abbreviation to lowercase alphanumeric ASCII key."""
    import unicodedata

    raw = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    s = raw.strip().lower()
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if sport:
        aliases = _PRO_TEAM_ALIASES.get(sport.upper())
        if aliases and s in aliases:
            return aliases[s]
        if sport.upper() == "NHL" and s in ("utah mammoth", "utah hc", "utah hockey club"):
            return "utah hockey club"
    return s


def team_tokens(name: Any, sport: str | None = None) -> set[str]:
    ns = norm_team(name, sport)
    toks = {t for t in ns.split() if len(t) >= 2 and t not in _TEAM_STOPWORDS}
    return toks or ({ns} if ns else set())


def teams_match(a: Any, b: Any, sport: str | None = None) -> bool:
    na, nb = norm_team(a, sport), norm_team(b, sport)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    ta, tb = team_tokens(na, sport), team_tokens(nb, sport)
    if not ta or not tb:
        return False
    inter = ta & tb
    return bool(inter) and (len(inter) >= min(len(ta), len(tb)))


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def clip_prob(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray | float:
    if isinstance(p, np.ndarray):
        return np.clip(p.astype(float), eps, 1.0 - eps)
    return float(min(max(float(p), eps), 1.0 - eps))


def logit(p: np.ndarray) -> np.ndarray:
    pc = clip_prob(p)
    return np.log(pc / (1.0 - pc))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def classify_horizon(requested_utc: str, start_utc: str) -> str | None:
    """Assign a strictly pregame snapshot to one of 4 decision horizons (24h, 6h, 60m, 5m)."""
    req = parse_utc(requested_utc)
    st = parse_utc(start_utc)
    if req is None or st is None or req >= st:
        return None
    lead_min = (st - req).total_seconds() / 60.0
    if 0.0 < lead_min <= 20.0:
        return "5m"
    if 25.0 <= lead_min <= 120.0:
        return "60m"
    if 180.0 <= lead_min <= 600.0:
        return "6h"
    if 1080.0 <= lead_min <= 1800.0:
        return "24h"
    return None


def market_code(market_key: str) -> str | None:
    mk = str(market_key or "").strip().lower()
    if mk in ("h2h", "ml", "moneyline"):
        return "ML"
    if mk in ("spreads", "spread"):
        return "SPREAD"
    if mk in ("totals", "total"):
        return "TOTAL"
    return None


def settle_bet(
    *,
    market: str,
    side: str,
    line: float | None,
    home_win: float | None,
    actual_margin: float | None,
    actual_total: float | None,
) -> str | None:
    """Return 'WON', 'LOST', 'PUSH', or None if outcome unavailable.

    Conventions:
      - ML: side in ('HOME', 'AWAY') -> HOME wins iff home_win == 1
      - SPREAD: line is HOME spread (e.g. -3.5 means home favored by 3.5);
        HOME covers iff (actual_margin + line) > 0, push if == 0
      - TOTAL: side in ('OVER', 'UNDER') -> OVER wins iff actual_total > line, push if == line
    """
    mkt = market.upper()
    sd = side.upper()
    if mkt == "ML":
        if home_win is None or not np.isfinite(home_win):
            return None
        if abs(home_win - 0.5) < 1e-9:
            return "PUSH"
        h_won = home_win > 0.5
        return "WON" if ((sd == "HOME" and h_won) or (sd == "AWAY" and not h_won)) else "LOST"
    if mkt == "SPREAD":
        if line is None or actual_margin is None or not (np.isfinite(line) and np.isfinite(actual_margin)):
            return None
        diff = float(actual_margin) + float(line)
        if abs(diff) < 1e-9:
            return "PUSH"
        h_cov = diff > 0.0
        return "WON" if ((sd == "HOME" and h_cov) or (sd == "AWAY" and not h_cov)) else "LOST"
    if mkt == "TOTAL":
        if line is None or actual_total is None or not (np.isfinite(line) and np.isfinite(actual_total)):
            return None
        diff = float(actual_total) - float(line)
        if abs(diff) < 1e-9:
            return "PUSH"
        over_hit = diff > 0.0
        return "WON" if ((sd == "OVER" and over_hit) or (sd == "UNDER" and not over_hit)) else "LOST"
    return None


def payout_units(result: str, decimal_odds: float, slippage_prob: float = 0.0) -> float:
    """Compute net 1-unit profit under executable decimal odds with optional probability slippage.

    Slippage shifts implied probability upward by `slippage_prob` (e.g. +0.01 = +1c adverse price),
    capped below 0.995 so payout stays well-defined. Never double-subtracts vig.
    """
    if result == "PUSH":
        return 0.0
    if result == "LOST":
        return -1.0
    if result != "WON":
        return 0.0
    if decimal_odds <= 1.0 or not np.isfinite(decimal_odds):
        return 0.0
    imp = 1.0 / float(decimal_odds)
    eff_imp = min(imp + max(0.0, float(slippage_prob)), 0.995)
    eff_dec = 1.0 / eff_imp
    return float(eff_dec - 1.0)


def compute_calibration_metrics(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict[str, float | None]:
    """Compute Brier, Log-Loss, ECE, and logistic calibration intercept/slope."""
    mask = np.isfinite(probs) & np.isfinite(y)
    if mask.sum() == 0:
        return {"n": 0, "brier": None, "log_loss": None, "ece": None, "cal_intercept": None, "cal_slope": None}
    p = clip_prob(probs[mask])
    yt = y[mask].astype(float)
    brier = float(np.mean((p - yt) ** 2))
    ll = float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))

    # Expected Calibration Error (10 equal-width bins)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_tot = len(p)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / n_tot) * abs(float(p[in_bin].mean()) - float(yt[in_bin].mean()))

    # Simple 2-parameter calibration intercept & slope via Newton-Raphson on logit(p)
    cal_int, cal_slope = None, None
    if len(p) >= 20 and 0.0 < float(yt.mean()) < 1.0 and float(np.std(p)) > 1e-5:
        x = logit(p)
        X = np.column_stack([np.ones_like(x), x])
        beta = np.array([0.0, 1.0], dtype=float)
        for _ in range(15):
            mu = sigmoid(X @ beta)
            w = np.clip(mu * (1.0 - mu), 1e-6, 0.25)
            grad = X.T @ (yt - mu) - 1e-4 * (beta - np.array([0.0, 1.0]))
            H = (X.T * w) @ X + np.diag([1e-4, 1e-4])
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                break
            beta += step
            if float(np.max(np.abs(step))) < 1e-6:
                break
        cal_int = round(float(beta[0]), 5)
        cal_slope = round(float(beta[1]), 5)

    return {
        "n": int(n_tot),
        "brier": round(brier, 6),
        "log_loss": round(ll, 6),
        "ece": round(float(ece), 6),
        "cal_intercept": cal_int,
        "cal_slope": cal_slope,
    }


def date_clustered_bootstrap_ci(
    dates: Sequence[str],
    values: np.ndarray,
    *,
    denominators: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 20252026,
) -> tuple[float | None, float | None]:
    """Compute 95% CI via date-clustered block bootstrap (accounts for same-day correlation)."""
    if len(values) == 0:
        return None, None
    by_date: dict[str, tuple[float, float]] = defaultdict(lambda: (0.0, 0.0))
    den = denominators if denominators is not None else np.ones(len(values), dtype=float)
    for dt, v, d in zip(dates, values, den):
        if np.isfinite(v) and np.isfinite(d):
            pv, pd_ = by_date[str(dt)]
            by_date[str(dt)] = (pv + float(v), pd_ + float(d))
    if len(by_date) < 3:
        return None, None
    arr = np.array(list(by_date.values()), dtype=float)
    nums = arr[:, 0]
    dens = arr[:, 1]
    k = len(nums)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    b_num = nums[idx].sum(axis=1)
    b_den = dens[idx].sum(axis=1)
    valid = b_den > 0
    if valid.sum() < 20:
        return None, None
    ratios = b_num[valid] / b_den[valid]
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return round(float(lo), 6), round(float(hi), 6)


def max_drawdown(pnl_series: Sequence[float]) -> float:
    """Compute peak-to-trough maximum drawdown (positive magnitude)."""
    peak = 0.0
    cum = 0.0
    mdd = 0.0
    for x in pnl_series:
        cum += float(x)
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > mdd:
            mdd = dd
    return round(float(mdd), 4)


def verify_release_checksums(active_manifest_path: Path) -> dict[str, Any]:
    """Verify SHA-256 checksums for all 4 required Parquet files in an immutable release."""
    if not active_manifest_path.exists():
        raise FileNotFoundError(f"Release manifest not found: {active_manifest_path}")
    manifest = json.loads(active_manifest_path.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts") or {}
    expected_files = (
        "odds_v4_quotes_2025.parquet",
        "odds_v4_quotes_2026.parquet",
        "odds_v4_consensus_2025.parquet",
        "odds_v4_consensus_2026.parquet",
    )
    for fname in expected_files:
        info = artifacts.get(fname)
        if not info:
            raise ValueError(f"Missing required artifact in MANIFEST.json: {fname}")
        p = Path(info["path"])
        if not p.exists():
            raise FileNotFoundError(f"Artifact file missing on disk: {p}")
        actual_sha = sha256_file(p)
        if actual_sha != info["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {fname}: expected {info['sha256']}, got {actual_sha}")
    return manifest


def verify_and_load_release(
    active_manifest_path: Path,
    *,
    sport_filter: str | None = None,
    verify_sha: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Verify SHA-256 hashes, clock ordering, and sportsbook/exchange separation on immutable release."""
    manifest = (
        verify_release_checksums(active_manifest_path)
        if verify_sha
        else json.loads(active_manifest_path.read_text(encoding="utf-8"))
    )
    artifacts = manifest.get("artifacts") or {}
    expected_files = (
        "odds_v4_quotes_2025.parquet",
        "odds_v4_quotes_2026.parquet",
        "odds_v4_consensus_2025.parquet",
        "odds_v4_consensus_2026.parquet",
    )
    pq_filters = [("sport", "==", sport_filter.upper())] if sport_filter else None
    quote_cols = [
        "sport", "event_id", "home_team", "away_team", "scheduled_start_utc",
        "requested_time_utc", "snapshot_time_utc", "bookmaker_update_time_utc",
        "bookmaker_key", "market", "line", "side_a_label", "side_b_label",
        "side_a_decimal", "side_b_decimal", "is_pregame_valid", "is_stale",
    ]
    cons_cols = [
        "sport", "event_id", "scheduled_start_utc", "requested_time_utc",
        "market", "line", "sportsbook_n_books", "sportsbook_books", "exchange_books",
        "sportsbook_consensus_side_a_novig_prob", "sportsbook_consensus_side_b_novig_prob",
    ]
    loaded: dict[str, pd.DataFrame] = {}
    for fname in expected_files:
        p = Path(artifacts[fname]["path"])
        cols = quote_cols if "quotes" in fname else cons_cols
        try:
            loaded[fname] = pd.read_parquet(p, columns=cols, filters=pq_filters)
        except Exception:
            loaded[fname] = pd.read_parquet(p, filters=pq_filters)

    quotes_df = pd.concat(
        [loaded["odds_v4_quotes_2025.parquet"], loaded["odds_v4_quotes_2026.parquet"]],
        ignore_index=True,
    )
    cons_df = pd.concat(
        [loaded["odds_v4_consensus_2025.parquet"], loaded["odds_v4_consensus_2026.parquet"]],
        ignore_index=True,
    )

    # Strict data-driven integrity checks
    exch = set(AUTHORIZED_EXCHANGES)
    books = set(AUTHORIZED_SPORTSBOOKS)
    if not quotes_df.empty:
        st_parsed = pd.to_datetime(quotes_df["scheduled_start_utc"], utc=True, errors="coerce")
        if (st_parsed > pd.Timestamp(PROTECTED_CUTOFF_UTC)).any():
            raise ValueError("Protected holdout date (>= 2026-12-22) detected in quotes release!")
        pre = quotes_df["is_pregame_valid"] == True  # noqa: E712
        if pre.any():
            u = pd.to_datetime(quotes_df.loc[pre, "bookmaker_update_time_utc"], utc=True, errors="coerce")
            s = pd.to_datetime(quotes_df.loc[pre, "snapshot_time_utc"], utc=True, errors="coerce")
            q = pd.to_datetime(quotes_df.loc[pre, "requested_time_utc"], utc=True, errors="coerce")
            st = st_parsed.loc[pre]
            if not ((u <= s) & (s <= q) & (q < st)).all():
                raise ValueError("Clock ordering violation (upd <= snap <= req < start) in pregame-valid quotes!")

    if not cons_df.empty and "sportsbook_books" in cons_df.columns:
        for sb_list in cons_df["sportsbook_books"].dropna():
            if any(b in exch for b in list(sb_list)):
                raise ValueError("Exchange venue leaked into sportsbook consensus!")
    if not cons_df.empty and "exchange_books" in cons_df.columns:
        for ex_list in cons_df["exchange_books"].dropna():
            if any(b in books for b in list(ex_list)):
                raise ValueError("Sportsbook venue leaked into exchange consensus!")

    return manifest, quotes_df, cons_df


def build_best_sportsbook_surface(quotes_df: pd.DataFrame, cons_df: pd.DataFrame) -> pd.DataFrame:
    """Build exact-line pregame pricing surface per (sport, event_id, market, line, horizon).

    Computes:
      - Best executable sportsbook decimal odds for Side A (`best_dec_a`) and Side B (`best_dec_b`)
        strictly across `AUTHORIZED_SPORTSBOOKS` (excluding exchanges & stale/invalid quotes).
      - Sportsbook no-vig consensus probabilities (`novig_a`, `novig_b`) from `cons_df`.
      - Closing T-5m sportsbook no-vig consensus (`close_5m_novig_a`, `close_5m_novig_b`) for valid CLV.
    """
    if quotes_df.empty:
        return pd.DataFrame()
    sb_set = set(AUTHORIZED_SPORTSBOOKS)
    q = quotes_df.copy()
    q["mkt"] = q["market"].map(market_code)
    q["horizon"] = [
        classify_horizon(str(rq), str(st))
        for rq, st in zip(q["requested_time_utc"], q["scheduled_start_utc"])
    ]
    stale_flag = q["is_stale"].fillna(False).astype(bool) if "is_stale" in q.columns else pd.Series(False, index=q.index)
    valid_mask = (
        (q["is_pregame_valid"] == True)  # noqa: E712
        & (~stale_flag)
        & q["bookmaker_key"].isin(sb_set)
        & q["mkt"].notna()
        & q["horizon"].notna()
        & pd.to_numeric(q["side_a_decimal"], errors="coerce").gt(1.0)
        & pd.to_numeric(q["side_b_decimal"], errors="coerce").gt(1.0)
    )
    qv = q.loc[valid_mask].copy()
    if qv.empty:
        return pd.DataFrame()
    qv["line_key"] = qv["line"].apply(lambda x: None if pd.isna(x) else round(float(x), 3))

    # Aggregate best available sportsbook decimal odds at each (sport, event_id, mkt, line_key, horizon)
    grp_cols = ["sport", "event_id", "home_team", "away_team", "scheduled_start_utc", "mkt", "line_key", "horizon"]
    agg = (
        qv.groupby(grp_cols, dropna=False)
        .agg(
            best_dec_a=("side_a_decimal", "max"),
            best_dec_b=("side_b_decimal", "max"),
            n_sportsbooks=("bookmaker_key", "nunique"),
            requested_time_utc=("requested_time_utc", "max"),
            snapshot_time_utc=("snapshot_time_utc", "max"),
            side_a_label=("side_a_label", "first"),
            side_b_label=("side_b_label", "first"),
        )
        .reset_index()
    )

    # Merge sportsbook-only no-vig consensus
    if not cons_df.empty:
        c = cons_df.copy()
        c["mkt"] = c["market"].map(market_code)
        c["horizon"] = [
            classify_horizon(str(rq), str(st))
            for rq, st in zip(c["requested_time_utc"], c["scheduled_start_utc"])
        ]
        c["line_key"] = c["line"].apply(lambda x: None if pd.isna(x) else round(float(x), 3))
        c = c.loc[
            c["mkt"].notna()
            & c["horizon"].notna()
            & (pd.to_numeric(c["sportsbook_n_books"], errors="coerce").fillna(0) > 0)
        ]
        c_agg = (
            c.groupby(["sport", "event_id", "mkt", "line_key", "horizon"], dropna=False)
            .agg(
                novig_a=("sportsbook_consensus_side_a_novig_prob", "mean"),
                novig_b=("sportsbook_consensus_side_b_novig_prob", "mean"),
            )
            .reset_index()
        )
        agg = agg.merge(c_agg, on=["sport", "event_id", "mkt", "line_key", "horizon"], how="left")
    else:
        agg["novig_a"] = np.nan
        agg["novig_b"] = np.nan

    # Attach T-5m closing sportsbook no-vig consensus for valid CLV (never substitute missing as 0!)
    c5 = agg.loc[agg["horizon"] == "5m", ["sport", "event_id", "mkt", "line_key", "novig_a", "novig_b"]].rename(
        columns={"novig_a": "close_5m_novig_a", "novig_b": "close_5m_novig_b"}
    )
    agg = agg.merge(c5, on=["sport", "event_id", "mkt", "line_key"], how="left")
    agg["eval_year"] = pd.to_datetime(agg["scheduled_start_utc"], utc=True).dt.year
    agg["game_date"] = pd.to_datetime(agg["scheduled_start_utc"], utc=True).dt.strftime("%Y-%m-%d")
    return agg


def build_surface_from_consensus(cons_df: pd.DataFrame) -> pd.DataFrame:
    """Fast, low-RAM primary-line sportsbook surface directly from pre-verified consensus Parquet.

    Selects strictly sportsbook-only rows (`sportsbook_n_books > 0`, zero exchange mixing) and keeps
    the single primary consensus line (highest `sportsbook_n_books`, latest pregame snapshot) per
    `(sport, event_id, market, horizon)` so alternate lines never inflate independent bet counts.
    """
    if cons_df.empty:
        return pd.DataFrame()
    c = cons_df.copy()
    c["mkt"] = c["market"].map(market_code)
    st_ts = pd.to_datetime(c["scheduled_start_utc"], utc=True, errors="coerce")
    rq_ts = pd.to_datetime(c["requested_time_utc"], utc=True, errors="coerce")
    lead_min = (st_ts - rq_ts).dt.total_seconds() / 60.0
    hz = pd.Series(pd.NA, index=c.index, dtype="object")
    hz.loc[(lead_min > 0.0) & (lead_min <= 20.0)] = "5m"
    hz.loc[(lead_min >= 25.0) & (lead_min <= 120.0)] = "60m"
    hz.loc[(lead_min >= 180.0) & (lead_min <= 600.0)] = "6h"
    hz.loc[(lead_min >= 1080.0) & (lead_min <= 1800.0)] = "24h"
    c["horizon"] = hz

    valid = (
        c["mkt"].notna()
        & c["horizon"].notna()
        & (pd.to_numeric(c["sportsbook_n_books"], errors="coerce").fillna(0) > 0)
        & pd.to_numeric(c["best_side_a_decimal"], errors="coerce").gt(1.0)
        & pd.to_numeric(c["best_side_b_decimal"], errors="coerce").gt(1.0)
        & pd.to_numeric(c["sportsbook_consensus_side_a_novig_prob"], errors="coerce").notna()
    )
    cv = c.loc[valid].copy()
    if cv.empty:
        return pd.DataFrame()
    cv["line_key"] = cv["line"].apply(lambda x: None if pd.isna(x) else round(float(x), 3))
    cv["novig_a"] = pd.to_numeric(cv["sportsbook_consensus_side_a_novig_prob"], errors="coerce")
    cv["novig_b"] = pd.to_numeric(cv["sportsbook_consensus_side_b_novig_prob"], errors="coerce")
    cv["best_dec_a"] = pd.to_numeric(cv["best_side_a_decimal"], errors="coerce")
    cv["best_dec_b"] = pd.to_numeric(cv["best_side_b_decimal"], errors="coerce")
    cv["n_sportsbooks"] = pd.to_numeric(cv["sportsbook_n_books"], errors="coerce").astype(int)

    # Select single primary line per (sport, event_id, mkt, horizon): most sportsbooks, then closest to 50/50, then latest snapshot
    cv["_bal"] = (cv["novig_a"] - 0.5).abs()
    cv = cv.sort_values(
        ["sport", "event_id", "mkt", "horizon", "n_sportsbooks", "_bal", "requested_time_utc"],
        ascending=[True, True, True, True, False, True, False],
    )
    prim = cv.drop_duplicates(subset=["sport", "event_id", "mkt", "horizon"], keep="first").copy()

    # Exact-line T-5m closing sportsbook no-vig consensus for valid CLV (join on exact line_key!)
    c5 = (
        cv.loc[cv["horizon"] == "5m"]
        .drop_duplicates(subset=["sport", "event_id", "mkt", "line_key"], keep="first")[
            ["sport", "event_id", "mkt", "line_key", "novig_a", "novig_b"]
        ]
        .rename(columns={"novig_a": "close_5m_novig_a", "novig_b": "close_5m_novig_b"})
    )
    prim = prim.merge(c5, on=["sport", "event_id", "mkt", "line_key"], how="left")
    prim["eval_year"] = pd.to_datetime(prim["scheduled_start_utc"], utc=True).dt.year
    prim["game_date"] = pd.to_datetime(prim["scheduled_start_utc"], utc=True).dt.strftime("%Y-%m-%d")
    return prim[
        [
            "sport", "event_id", "home_team", "away_team", "scheduled_start_utc",
            "mkt", "line_key", "horizon", "best_dec_a", "best_dec_b", "n_sportsbooks",
            "requested_time_utc", "novig_a", "novig_b", "close_5m_novig_a", "close_5m_novig_b",
            "eval_year", "game_date",
        ]
    ]


def evaluate_predictions_on_surface(
    preds_df: pd.DataFrame,
    surface_df: pd.DataFrame,
    *,
    edge_min: float = 0.02,
    n_boot: int = 1000,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Match forecast rows to exact-line pregame pricing surface and compute complete metrics.

    `preds_df` expected columns:
      - `agent`, `model_version`, `cohort` (e.g. `2025_WF`, `2026_WF`, `2026_FIXED_END2025`),
      - `sport`, `game_id`, `game_date`, `home_team`, `away_team`,
      - `home_win`, `actual_margin`, `actual_total`,
      - `p_home`, optional `pred_margin`, `sigma_margin`, `pred_total`, `sigma_total`.
    """
    if preds_df.empty or surface_df.empty:
        return [], pd.DataFrame()

    # Index surface by (sport, game_date) -> list of (home_team, away_team, event_rows) for O(1)-per-event matching
    ev_bucket: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in surface_df.to_dict(orient="records"):
        ev_bucket[(str(rec["sport"]).upper(), str(rec["game_date"]), str(rec["event_id"]))].append(rec)
    surf_by_sp_dt: dict[tuple[str, str], list[tuple[str, str, list[dict[str, Any]]]]] = defaultdict(list)
    for (sp_k, dt_k, _ev_k), recs in ev_bucket.items():
        surf_by_sp_dt[(sp_k, dt_k)].append((str(recs[0]["home_team"]), str(recs[0]["away_team"]), recs))

    matched_rows: list[dict[str, Any]] = []
    for pr in preds_df.to_dict(orient="records"):
        sp = str(pr["sport"]).upper()
        gd = str(pr["game_date"])[:10]
        dt_obj = pd.Timestamp(gd)
        cand_dates = [
            gd,
            (dt_obj + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            (dt_obj - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        ]
        # Match event by normalized home/away team names
        event_rows: list[dict[str, Any]] = []
        for cd in cand_dates:
            for sh, sa, recs in surf_by_sp_dt.get((sp, cd), []):
                if teams_match(pr["home_team"], sh, sp) and teams_match(pr["away_team"], sa, sp):
                    event_rows.extend(recs)
                    break
            if event_rows:
                break
        if not event_rows:
            continue

        p_home = float(pr["p_home"]) if pd.notna(pr.get("p_home")) else None
        pm = float(pr["pred_margin"]) if pd.notna(pr.get("pred_margin")) else None
        sm = float(pr["sigma_margin"]) if pd.notna(pr.get("sigma_margin")) else None
        pt = float(pr["pred_total"]) if pd.notna(pr.get("pred_total")) else None
        st = float(pr["sigma_total"]) if pd.notna(pr.get("sigma_total")) else None

        for sr in event_rows:
            mkt = str(sr["mkt"])
            line = sr["line_key"]
            prob_a: float | None = None
            prob_b: float | None = None
            side_a = "HOME"
            side_b = "AWAY"
            y_a: float | None = None

            if mkt == "ML":
                if p_home is None or not (0.0 < p_home < 1.0):
                    continue
                prob_a = p_home
                prob_b = 1.0 - p_home
                res_a = settle_bet(
                    market="ML", side="HOME", line=None,
                    home_win=pr.get("home_win"), actual_margin=pr.get("actual_margin"), actual_total=pr.get("actual_total"),
                )
            elif mkt == "SPREAD":
                if pm is None or sm is None or sm <= 0.25 or line is None:
                    continue
                prob_a = float(clip_prob(norm_cdf((pm + float(line)) / sm)))
                prob_b = 1.0 - prob_a
                res_a = settle_bet(
                    market="SPREAD", side="HOME", line=float(line),
                    home_win=pr.get("home_win"), actual_margin=pr.get("actual_margin"), actual_total=pr.get("actual_total"),
                )
            elif mkt == "TOTAL":
                if pt is None or st is None or st <= 0.25 or line is None:
                    continue
                side_a, side_b = "OVER", "UNDER"
                prob_a = float(clip_prob(norm_cdf((pt - float(line)) / st)))
                prob_b = 1.0 - prob_a
                res_a = settle_bet(
                    market="TOTAL", side="OVER", line=float(line),
                    home_win=pr.get("home_win"), actual_margin=pr.get("actual_margin"), actual_total=pr.get("actual_total"),
                )
            else:
                continue

            if res_a == "WON":
                y_a = 1.0
            elif res_a == "LOST":
                y_a = 0.0
            else:
                y_a = np.nan

            # Evaluate EV on both sides against best executable sportsbook odds
            dec_a = float(sr["best_dec_a"])
            dec_b = float(sr["best_dec_b"])
            ev_a = prob_a * dec_a - 1.0
            ev_b = prob_b * dec_b - 1.0

            pick_side = None
            pick_prob = None
            pick_dec = None
            pick_ev = None
            pick_novig = None
            pick_close5m = None
            pick_res = None

            if ev_a >= edge_min and ev_a >= ev_b:
                pick_side, pick_prob, pick_dec, pick_ev = side_a, prob_a, dec_a, ev_a
                pick_novig = sr.get("novig_a")
                pick_close5m = sr.get("close_5m_novig_a")
                pick_res = res_a
            elif ev_b >= edge_min and ev_b > ev_a:
                pick_side, pick_prob, pick_dec, pick_ev = side_b, prob_b, dec_b, ev_b
                pick_novig = sr.get("novig_b")
                pick_close5m = sr.get("close_5m_novig_b")
                pick_res = "LOST" if res_a == "WON" else ("WON" if res_a == "LOST" else res_a)

            clv_cents = None
            if (
                pick_side is not None
                and sr["horizon"] != "5m"
                and pd.notna(pick_novig)
                and pd.notna(pick_close5m)
            ):
                clv_cents = round((float(pick_close5m) - float(pick_novig)) * 100.0, 4)

            pnl_0 = payout_units(pick_res, pick_dec, 0.0) if (pick_side and pick_res and pick_dec) else np.nan
            pnl_s1 = payout_units(pick_res, pick_dec, 0.01) if (pick_side and pick_res and pick_dec) else np.nan
            pnl_s2 = payout_units(pick_res, pick_dec, 0.02) if (pick_side and pick_res and pick_dec) else np.nan

            ev_yr = int(sr["eval_year"])
            coh = str(pr["cohort"])
            if coh.endswith("_WF"):
                coh = f"{ev_yr}_WF"
            elif coh == "2026_FIXED_END2025" and ev_yr != 2026:
                continue

            matched_rows.append(
                {
                    "agent": pr["agent"],
                    "model_version": pr["model_version"],
                    "cohort": coh,
                    "sport": sp,
                    "eval_year": ev_yr,
                    "market": mkt,
                    "horizon": sr["horizon"],
                    "game_id": str(pr["game_id"]),
                    "event_id": str(sr["event_id"]),
                    "game_date": gd,
                    "line": line,
                    "prob_a": prob_a,
                    "novig_a": float(sr["novig_a"]) if pd.notna(sr.get("novig_a")) else np.nan,
                    "y_a": y_a,
                    "qualified": bool(pick_side is not None),
                    "pick_side": pick_side,
                    "pick_prob": pick_prob,
                    "pick_dec": pick_dec,
                    "pick_ev": pick_ev,
                    "pick_result": pick_res,
                    "pnl_1u": pnl_0,
                    "pnl_1u_slip1": pnl_s1,
                    "pnl_1u_slip2": pnl_s2,
                    "clv_cents": clv_cents,
                }
            )

    mdf = pd.DataFrame(matched_rows)
    if mdf.empty:
        return [], mdf

    # Summarize per (agent, model_version, cohort, sport, eval_year, market, horizon)
    summaries: list[dict[str, Any]] = []
    gcols = ["agent", "model_version", "cohort", "sport", "eval_year", "market", "horizon"]
    for keys, grp in mdf.groupby(gcols, sort=True):
        agent_v, mv, cohort, sp, yr, mkt, hz = keys
        grp = grp.sort_values(["game_date", "game_id"])
        acc = compute_calibration_metrics(grp["prob_a"].to_numpy(), grp["y_a"].to_numpy())
        mkt_acc = compute_calibration_metrics(grp["novig_a"].to_numpy(), grp["y_a"].to_numpy())

        # Paired delta log-loss where both model & market no-vig are finite
        both = grp["prob_a"].notna() & grp["novig_a"].notna() & grp["y_a"].notna()
        dll_mean, dll_lo, dll_hi = None, None, None
        if both.sum() > 0:
            pm_b = clip_prob(grp.loc[both, "prob_a"].to_numpy())
            mk_b = clip_prob(grp.loc[both, "novig_a"].to_numpy())
            y_b = grp.loc[both, "y_a"].to_numpy()
            ll_m = -(y_b * np.log(pm_b) + (1.0 - y_b) * np.log(1.0 - pm_b))
            ll_k = -(y_b * np.log(mk_b) + (1.0 - y_b) * np.log(1.0 - mk_b))
            diff_ll = ll_m - ll_k
            dll_mean = round(float(np.mean(diff_ll)), 6)
            dll_lo, dll_hi = date_clustered_bootstrap_ci(
                grp.loc[both, "game_date"].tolist(), diff_ll, n_boot=n_boot
            )

        q = grp.loc[grp["qualified"]].copy()
        wins = int((q["pick_result"] == "WON").sum())
        losses = int((q["pick_result"] == "LOST").sum())
        pushes = int((q["pick_result"] == "PUSH").sum())
        decided = wins + losses
        n_plays = int(len(q))
        uniq_exp = int(q[["event_id", "market", "line", "pick_side"]].drop_duplicates().shape[0]) if n_plays else 0

        u_pnl = float(q["pnl_1u"].dropna().sum()) if n_plays else 0.0
        u_s1 = float(q["pnl_1u_slip1"].dropna().sum()) if n_plays else 0.0
        u_s2 = float(q["pnl_1u_slip2"].dropna().sum()) if n_plays else 0.0
        roi = (u_pnl / decided * 100.0) if decided > 0 else None
        roi_s1 = (u_s1 / decided * 100.0) if decided > 0 else None
        roi_s2 = (u_s2 / decided * 100.0) if decided > 0 else None
        mdd_u = max_drawdown(q["pnl_1u"].dropna().tolist()) if n_plays else 0.0

        roi_lo, roi_hi = (None, None)
        if decided > 0:
            q_dec = q.loc[q["pick_result"].isin(["WON", "LOST"])]
            lo_r, hi_r = date_clustered_bootstrap_ci(
                q_dec["game_date"].tolist(),
                q_dec["pnl_1u"].to_numpy(dtype=float),
                denominators=np.ones(len(q_dec), dtype=float),
                n_boot=n_boot,
            )
            if lo_r is not None and hi_r is not None:
                roi_lo, roi_hi = round(lo_r * 100.0, 2), round(hi_r * 100.0, 2)

        clv_vals = q["clv_cents"].dropna()
        avg_clv = round(float(clv_vals.mean()), 4) if len(clv_vals) > 0 else None

        if decided == 0:
            verdict = "NO_QUALIFYING_PLAYS"
        elif roi_s1 is not None and roi_s1 > 0.0 and roi_lo is not None and roi_lo > 0.0:
            verdict = "SURVIVES_COSTS_CI_POS"
        elif roi_s1 is not None and roi_s1 > 0.0:
            verdict = "POSITIVE_POINT_CI_SPANS_ZERO"
        else:
            verdict = "FAILS_COSTS"

        summaries.append(
            {
                "agent": agent_v,
                "model_version": mv,
                "cohort": cohort,
                "sport": sp,
                "eval_year": int(yr),
                "market": mkt,
                "horizon": hz,
                "n_priced_lines": int(len(grp)),
                "n_unique_events": int(grp["event_id"].nunique()),
                "brier": acc["brier"],
                "log_loss": acc["log_loss"],
                "ece": acc["ece"],
                "cal_intercept": acc["cal_intercept"],
                "cal_slope": acc["cal_slope"],
                "market_brier": mkt_acc["brier"],
                "market_log_loss": mkt_acc["log_loss"],
                "delta_log_loss_vs_market": dll_mean,
                "delta_ll_ci95_lo": dll_lo,
                "delta_ll_ci95_hi": dll_hi,
                "n_plays": n_plays,
                "unique_exposures": uniq_exp,
                "wins": wins,
                "losses": losses,
                "pushes": pushes,
                "units_pnl": round(u_pnl, 4),
                "usd100_pnl": round(u_pnl * 100.0, 2),
                "roi_pct": round(roi, 2) if roi is not None else None,
                "roi_ci95_lo_pct": roi_lo,
                "roi_ci95_hi_pct": roi_hi,
                "roi_slip1_pct": round(roi_s1, 2) if roi_s1 is not None else None,
                "roi_slip2_pct": round(roi_s2, 2) if roi_s2 is not None else None,
                "max_drawdown_u": mdd_u,
                "max_drawdown_usd100": round(mdd_u * 100.0, 2),
                "avg_clv_cents": avg_clv,
                "clv_n": int(len(clv_vals)),
                "strategy_verdict": verdict,
            }
        )

    return summaries, mdf


def compute_three_agent_independence(mdf: pd.DataFrame) -> dict[str, Any]:
    """Compute pairwise raw/residual/error correlations, pick overlap, and held-out incremental LL."""
    if mdf.empty:
        return {"pairs": {}, "heldout_incremental_ll": {}}

    # Deduplicate to one primary row per (agent, sport, event_id, market, line, horizon)
    key_cols = ["sport", "event_id", "market", "line", "horizon"]
    by_agent: dict[str, pd.DataFrame] = {}
    for ag, grp in mdf.groupby("agent"):
        by_agent[str(ag)] = grp.drop_duplicates(subset=key_cols, keep="first").set_index(key_cols)

    agents = sorted(by_agent.keys())
    pairs: dict[str, Any] = {}
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            a1, a2 = agents[i], agents[j]
            joined = by_agent[a1][["prob_a", "novig_a", "y_a", "qualified", "pick_side"]].join(
                by_agent[a2][["prob_a", "qualified", "pick_side"]],
                how="inner",
                lsuffix="_1",
                rsuffix="_2",
            )
            n_m = int(len(joined))
            if n_m < 10:
                pairs[f"{a1}_vs_{a2}"] = {"n_matched": n_m, "insufficient_sample": True}
                continue
            p1 = joined["prob_a_1"].to_numpy(dtype=float)
            p2 = joined["prob_a_2"].to_numpy(dtype=float)
            mk = joined["novig_a"].to_numpy(dtype=float)
            yt = joined["y_a"].to_numpy(dtype=float)

            raw_r = float(np.corrcoef(p1, p2)[0, 1]) if (np.std(p1) > 1e-9 and np.std(p2) > 1e-9) else None
            mk_ok = np.isfinite(mk)
            res_r = None
            if mk_ok.sum() >= 10:
                r1, r2 = p1[mk_ok] - mk[mk_ok], p2[mk_ok] - mk[mk_ok]
                if np.std(r1) > 1e-9 and np.std(r2) > 1e-9:
                    res_r = float(np.corrcoef(r1, r2)[0, 1])
            y_ok = np.isfinite(yt)
            err_r = None
            if y_ok.sum() >= 10:
                e1, e2 = p1[y_ok] - yt[y_ok], p2[y_ok] - yt[y_ok]
                if np.std(e1) > 1e-9 and np.std(e2) > 1e-9:
                    err_r = float(np.corrcoef(e1, e2)[0, 1])

            either_q = joined["qualified_1"] | joined["qualified_2"]
            both_same = joined["qualified_1"] & joined["qualified_2"] & (joined["pick_side_1"] == joined["pick_side_2"])
            overlap_pct = (float(both_same.sum()) / float(either_q.sum()) * 100.0) if either_q.sum() > 0 else None

            pairs[f"{a1}_vs_{a2}"] = {
                "n_matched": n_m,
                "raw_prob_corr": round(raw_r, 4) if raw_r is not None else None,
                "market_residual_corr": round(res_r, 4) if res_r is not None else None,
                "forecast_error_corr": round(err_r, 4) if err_r is not None else None,
                "pick_overlap_pct": round(overlap_pct, 2) if overlap_pct is not None else None,
                "within_1pp_pct": round(float(np.mean(np.abs(p1 - p2) <= 0.01) * 100.0), 2),
            }

    # Chronological held-out incremental LL: market-only vs market + each agent vs market + all agents
    heldout: dict[str, Any] = {}
    if len(agents) >= 1:
        common = by_agent[agents[0]][["game_date", "novig_a", "y_a", "prob_a"]].rename(
            columns={"prob_a": f"p_{agents[0]}"}
        )
        for ag in agents[1:]:
            common = common.join(by_agent[ag][["prob_a"]].rename(columns={"prob_a": f"p_{ag}"}), how="inner")
        common = common.dropna(subset=["novig_a", "y_a"] + [f"p_{ag}" for ag in agents]).sort_values("game_date")
        n_c = len(common)
        if n_c >= 60:
            split = n_c // 2
            tr = common.iloc[:split]
            te = common.iloc[split:]
            y_tr = tr["y_a"].to_numpy(dtype=float)
            y_te = te["y_a"].to_numpy(dtype=float)
            mk_te = clip_prob(te["novig_a"].to_numpy(dtype=float))
            mk_ll = float(-np.mean(y_te * np.log(mk_te) + (1.0 - y_te) * np.log(1.0 - mk_te)))
            heldout["n_common_train"] = int(split)
            heldout["n_common_test"] = int(n_c - split)
            heldout["market_only_test_ll"] = round(mk_ll, 6)

            def _fit_eval_cols(cols: list[str]) -> float:
                X_tr = np.column_stack([np.ones(len(tr))] + [logit(tr[c].to_numpy(dtype=float)) for c in cols])
                X_te = np.column_stack([np.ones(len(te))] + [logit(te[c].to_numpy(dtype=float)) for c in cols])
                beta = np.zeros(X_tr.shape[1], dtype=float)
                beta[1] = 1.0  # start at market anchor
                for _ in range(25):
                    mu = sigmoid(X_tr @ beta)
                    w = np.clip(mu * (1.0 - mu), 1e-6, 0.25)
                    grad = X_tr.T @ (y_tr - mu) - 1.0 * beta
                    H = (X_tr.T * w) @ X_tr + np.eye(len(beta))
                    try:
                        step = np.linalg.solve(H, grad)
                    except np.linalg.LinAlgError:
                        break
                    beta += step
                    if float(np.max(np.abs(step))) < 1e-6:
                        break
                p_te = clip_prob(sigmoid(X_te @ beta))
                return round(float(-np.mean(y_te * np.log(p_te) + (1.0 - y_te) * np.log(1.0 - p_te))), 6)

            for ag in agents:
                ll_ag = _fit_eval_cols(["novig_a", f"p_{ag}"])
                heldout[f"market_plus_{ag}_ll"] = ll_ag
                heldout[f"delta_ll_{ag}"] = round(ll_ag - mk_ll, 6)
            if len(agents) >= 2:
                ll_all = _fit_eval_cols(["novig_a"] + [f"p_{ag}" for ag in agents])
                heldout["market_plus_all_agents_ll"] = ll_all
                heldout["delta_ll_all_agents"] = round(ll_all - mk_ll, 6)

    return {"pairs": pairs, "heldout_incremental_ll": heldout}


def load_antigravity_v6_exports(v6_root: Path, nhl_schedule_path: Path | None = None) -> pd.DataFrame:
    """Load Antigravity V6 walk-forward (2025/2026) and fixed-end-2025 (2026) predictions."""
    frames: list[pd.DataFrame] = []
    default_sm = {"NFL": 13.5, "NBA": 12.0, "NHL": 2.4, "NCAAB": 11.5, "NCAAF": 15.0}
    default_st = {"NFL": 13.5, "NBA": 18.0, "NHL": 2.5, "NCAAB": 16.5, "NCAAF": 16.0}
    nhl_day_map: dict[str, str] = {}
    if nhl_schedule_path is not None and nhl_schedule_path.exists():
        nh = pd.read_parquet(nhl_schedule_path, columns=["game_id", "day"])
        nhl_day_map = dict(zip(nh["game_id"].astype(str), nh["day"].astype(str).str.slice(0, 10)))

    for sp in SPORTS_ALL:
        p = v6_root / sp.lower() / f"v6_predictions_{sp.lower()}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        if sp == "NHL" and nhl_day_map:
            # Resolve documented V6 NHL MoneyPuck synthetic date offset via exact NHL game_id (YYYY_20xxx -> YYYY020xxx)
            def _true_nhl_date(gid: Any, fallback_dt: Any) -> str:
                s = str(gid)
                canon = f"{s.split('_')[0]}0{s.split('_')[1]}" if "_" in s else s
                return nhl_day_map.get(canon, str(fallback_dt)[:10])
            df["game_date"] = [_true_nhl_date(g, d) for g, d in zip(df["game_id"], df["game_date"])]
        df = df.loc[(df["game_date"] >= "2025-01-01") & (df["game_date"] <= "2026-12-21")].copy()
        if df.empty:
            continue
        base_cols = {
            "sport": sp,
            "game_id": df["game_id"].astype(str),
            "game_date": df["game_date"].astype(str).str.slice(0, 10),
            "home_team": df["home_team"],
            "away_team": df["away_team"],
            "home_win": pd.to_numeric(df["home_win"], errors="coerce"),
            "actual_margin": pd.to_numeric(df["margin"], errors="coerce"),
            "actual_total": pd.to_numeric(df["total"], errors="coerce"),
        }
        # Fundamental WF (2025 & 2026)
        f_wf = pd.DataFrame(base_cols)
        f_wf["agent"] = "antigravity"
        f_wf["model_version"] = "ag_v6_fundamental_v6.0"
        f_wf["cohort"] = f_wf["game_date"].str.slice(0, 4) + "_WF"
        f_wf["p_home"] = pd.to_numeric(df["v6_fund_p_home"], errors="coerce")
        f_wf["pred_margin"] = pd.to_numeric(df.get("v6_fund_margin"), errors="coerce")
        f_wf["sigma_margin"] = default_sm[sp]
        f_wf["pred_total"] = pd.to_numeric(df.get("v6_fund_total"), errors="coerce")
        f_wf["sigma_total"] = default_st[sp]
        frames.append(f_wf)

        # Fixed end-2025 frozen weights on 2026
        if "v6_fixed26_p_home" in df.columns:
            m26 = df["game_date"] >= "2026-01-01"
            if m26.any():
                f_fix = f_wf.loc[m26].copy()
                f_fix["model_version"] = "ag_v6_fundamental_fixed_end2025"
                f_fix["cohort"] = "2026_FIXED_END2025"
                f_fix["p_home"] = pd.to_numeric(df.loc[m26, "v6_fixed26_p_home"], errors="coerce")
                frames.append(f_fix)

        # Enhanced (Official KenPom PIT) for NCAAB
        if "v6_enh_p_home" in df.columns:
            f_enh = f_wf.copy()
            f_enh["model_version"] = "ag_v6_enhanced_v6.0"
            f_enh["p_home"] = pd.to_numeric(df["v6_enh_p_home"], errors="coerce")
            if "v6_enh_margin" in df.columns:
                f_enh["pred_margin"] = pd.to_numeric(df["v6_enh_margin"], errors="coerce")
            frames.append(f_enh)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_claude_rebuild_exports(claude_root: Path) -> tuple[pd.DataFrame, list[str]]:
    """Read-only loader for Claude Code's own 2025-2026 rebuild_2526 stage1 & KenPom pickles.

    Zero Antigravity substitution. Strictly enforces pre-2026-12-22 cutoff and computes
    margin/total residual sigmas strictly on pre-2025 games (never peeking at 2025-2026).
    """
    frames: list[pd.DataFrame] = []
    missing_notes: list[str] = []
    default_sm = {"NFL": 13.5, "NBA": 12.0, "NHL": 2.4, "NCAAB": 11.5, "NCAAF": 15.0}
    default_st = {"NFL": 13.5, "NBA": 18.0, "NHL": 2.5, "NCAAB": 16.5, "NCAAF": 16.0}
    specs = (
        ("NFL", "nfl_stage1.pkl", "claude_nfl_v3.2_wf", "claude_nfl_v3.2_fixed_end2025", True),
        ("NBA", "nba_stage1.pkl", "claude_nba_v3.2_wf", "claude_nba_v3.2_fixed_end2025", True),
        ("NHL", "nhl_players_stage1.pkl", "claude_nhl_players_v3.2_wf", "claude_nhl_players_v3.2_fixed_end2025", True),
        ("NHL", "nhl_team_stage1.pkl", "claude_nhl_team_v3.2_wf", "claude_nhl_team_v3.2_fixed_end2025", False),
        ("NCAAB", "ncaab_stage1.pkl", "claude_ncaab_v3.2_wf", "claude_ncaab_v3.2_fixed_end2025", True),
        ("NCAAF", "ncaaf_stage1.pkl", "claude_ncaaf_v3.2_wf", "claude_ncaaf_v3.2_fixed_end2025", True),
    )
    ncaab_meta_by_id: dict[str, dict[str, Any]] = {}
    ncaab_sm_pre25 = default_sm["NCAAB"]

    for sp, fname, mv_wf, mv_fix, is_primary in specs:
        p = claude_root / fname
        if not p.exists():
            missing_notes.append(f"claude:{sp}:{fname}:MISSING_PEER_EXPORT")
            continue
        obj = pickle.loads(p.read_bytes())
        m = obj.get("model") if isinstance(obj, dict) and isinstance(obj.get("model"), dict) else obj
        if not isinstance(m, dict) or "ids" not in m or "meta" not in m:
            missing_notes.append(f"claude:{sp}:{fname}:INVALID_SCHEMA")
            continue

        ids = [str(x) for x in m["ids"]]
        dates = [str(x)[:10] for x in m["dates"]]
        meta = m["meta"]
        p_exp = np.asarray(m.get("p_exp"), dtype=float)
        p_fix = np.asarray(m.get("p_fixed"), dtype=float) if m.get("p_fixed") is not None else np.full(len(ids), np.nan)
        m_exp = np.asarray(m.get("m_exp"), dtype=float) if m.get("m_exp") is not None else np.full(len(ids), np.nan)
        t_exp = np.asarray(m.get("t_exp"), dtype=float) if m.get("t_exp") is not None else np.full(len(ids), np.nan)

        hs = np.array([float(x["hs"]) if x.get("hs") is not None else np.nan for x in meta], dtype=float)
        as_ = np.array([float(x["as"]) if x.get("as") is not None else np.nan for x in meta], dtype=float)
        act_m = hs - as_
        act_t = hs + as_
        hw = np.where(np.isfinite(act_m), np.where(act_m > 0, 1.0, np.where(act_m < 0, 0.0, 0.5)), np.nan)

        # Strict pre-2025 residual std for margin/total normal CDF (zero lookahead)
        pre25 = np.array([d < "2025-01-01" for d in dates], dtype=bool)
        ok_m = pre25 & np.isfinite(m_exp) & np.isfinite(act_m)
        ok_t = pre25 & np.isfinite(t_exp) & np.isfinite(act_t)
        sm = float(np.std(act_m[ok_m] - m_exp[ok_m], ddof=1)) if ok_m.sum() >= 50 else default_sm[sp]
        st = float(np.std(act_t[ok_t] - t_exp[ok_t], ddof=1)) if ok_t.sum() >= 50 else default_st[sp]
        if sp == "NCAAB":
            ncaab_sm_pre25 = sm

        h_names = [str(x.get("home_name") or x.get("home") or "") for x in meta]
        a_names = [str(x.get("away_name") or x.get("away") or "") for x in meta]
        starts = [str(x.get("start_utc") or "") for x in meta]

        rows_wf: list[dict[str, Any]] = []
        rows_fix: list[dict[str, Any]] = []
        for idx in range(len(ids)):
            gd = dates[idx]
            st_u = starts[idx]
            if st_u:
                dt_st = parse_utc(st_u)
                if dt_st is not None and dt_st > PROTECTED_CUTOFF_UTC:
                    continue
            if gd < "2025-01-01" or gd > "2026-12-21":
                continue
            base = {
                "agent": "claude",
                "sport": sp,
                "game_id": ids[idx],
                "game_date": gd,
                "home_team": h_names[idx],
                "away_team": a_names[idx],
                "home_win": float(hw[idx]) if np.isfinite(hw[idx]) else np.nan,
                "actual_margin": float(act_m[idx]) if np.isfinite(act_m[idx]) else np.nan,
                "actual_total": float(act_t[idx]) if np.isfinite(act_t[idx]) else np.nan,
                "is_primary_agent_model": is_primary,
            }
            if sp == "NCAAB":
                ncaab_meta_by_id[ids[idx]] = base
            if np.isfinite(p_exp[idx]):
                r1 = dict(base)
                r1["model_version"] = mv_wf
                r1["cohort"] = f"{gd[:4]}_WF"
                r1["p_home"] = float(p_exp[idx])
                r1["pred_margin"] = float(m_exp[idx]) if np.isfinite(m_exp[idx]) else np.nan
                r1["sigma_margin"] = sm if np.isfinite(m_exp[idx]) else np.nan
                r1["pred_total"] = float(t_exp[idx]) if np.isfinite(t_exp[idx]) else np.nan
                r1["sigma_total"] = st if np.isfinite(t_exp[idx]) else np.nan
                rows_wf.append(r1)
            if gd >= "2026-01-01" and np.isfinite(p_fix[idx]):
                r2 = dict(base)
                r2["model_version"] = mv_fix
                r2["cohort"] = "2026_FIXED_END2025"
                r2["is_primary_agent_model"] = False
                r2["p_home"] = float(p_fix[idx])
                r2["pred_margin"] = np.nan
                r2["sigma_margin"] = np.nan
                r2["pred_total"] = np.nan
                r2["sigma_total"] = np.nan
                rows_fix.append(r2)

        if rows_wf:
            frames.append(pd.DataFrame(rows_wf))
        if rows_fix:
            frames.append(pd.DataFrame(rows_fix))

    # Claude NCAAB Official KenPom PIT Enhanced (`ncaab_kenpom.pkl` -> `kp_em_prior`)
    kp_path = claude_root / "ncaab_kenpom.pkl"
    if kp_path.exists() and ncaab_meta_by_id:
        kp = pickle.loads(kp_path.read_bytes())
        kp_ids = [str(x) for x in kp.get("ids") or []]
        kp_p = np.asarray(kp.get("kp_em_prior"), dtype=float)
        kp_m = np.asarray(kp.get("kp_em_prior_margin"), dtype=float) if kp.get("kp_em_prior_margin") is not None else np.full(len(kp_ids), np.nan)
        rows_kp: list[dict[str, Any]] = []
        for idx, gid in enumerate(kp_ids):
            base = ncaab_meta_by_id.get(gid)
            if not base or not np.isfinite(kp_p[idx]):
                continue
            r = dict(base)
            r["model_version"] = "claude_ncaab_kenpom_v3.2_wf"
            r["cohort"] = f"{base['game_date'][:4]}_WF"
            r["is_primary_agent_model"] = False
            r["p_home"] = float(kp_p[idx])
            r["pred_margin"] = float(kp_m[idx]) if np.isfinite(kp_m[idx]) else np.nan
            r["sigma_margin"] = ncaab_sm_pre25 if np.isfinite(kp_m[idx]) else np.nan
            r["pred_total"] = np.nan
            r["sigma_total"] = np.nan
            rows_kp.append(r)
        if rows_kp:
            frames.append(pd.DataFrame(rows_kp))

    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), missing_notes


def load_codex_rebuild_exports(codex_root: Path) -> tuple[pd.DataFrame, list[str]]:
    """Read-only loader for Codex's own 2025-2026 rebuild-2526-cx Parquet exports.

    Reads `<SPORT>/v1/predictions.parquet` (`lead == 0`, strict `cutoff < day`) joined to
    `<SPORT>/history.parquet` for team names and final outcomes. Zero Antigravity substitution.
    """
    frames: list[pd.DataFrame] = []
    missing_notes: list[str] = []
    for sp in SPORTS_ALL:
        pp = codex_root / sp / "v1" / "predictions.parquet"
        hp = codex_root / sp / "history.parquet"
        if not pp.exists() or not hp.exists():
            missing_notes.append(f"codex:{sp}:MISSING_PEER_EXPORT")
            continue
        pdf = pd.read_parquet(pp)
        hdf = pd.read_parquet(hp)
        if pdf.empty or hdf.empty:
            missing_notes.append(f"codex:{sp}:EMPTY_EXPORT")
            continue
        if "lead" in pdf.columns:
            pdf = pdf.loc[pdf["lead"] == 0].copy()
        pdf["game_id"] = pdf["game_id"].astype(str)
        pdf["day"] = pdf["day"].astype(str).str.slice(0, 10)
        pdf = pdf.loc[(pdf["day"] >= "2025-01-01") & (pdf["day"] <= "2026-12-21")].copy()
        if "cutoff" in pdf.columns:
            # Strict temporal cutoff verification
            pdf = pdf.loc[pdf["cutoff"].astype(str).str.slice(0, 10) < pdf["day"]].copy()

        hdf = hdf.copy()
        hdf["game_id"] = hdf["game_id"].astype(str)
        hdf = hdf.drop_duplicates(subset=["game_id"], keep="last")
        h_name_col = "hn" if "hn" in hdf.columns else "h"
        a_name_col = "an" if "an" in hdf.columns else "a"
        h_join = hdf[["game_id", h_name_col, a_name_col, "home_score", "away_score"]].rename(
            columns={h_name_col: "home_team", a_name_col: "away_team"}
        )
        m = pdf.merge(h_join, on="game_id", how="inner")
        if m.empty:
            missing_notes.append(f"codex:{sp}:ZERO_HISTORY_JOIN")
            continue

        hs = pd.to_numeric(m["home_score"], errors="coerce")
        as_ = pd.to_numeric(m["away_score"], errors="coerce")
        act_m = hs - as_
        act_t = hs + as_
        hw = np.where(np.isfinite(act_m), np.where(act_m > 0, 1.0, np.where(act_m < 0, 0.0, 0.5)), np.nan)

        # Primary fundamental track: `rotation` (falling back to `event` only if `rotation` absent)
        variant_specs = [("rotation", "codex_v1_rotation", True)]
        if "kenpom" in m.columns:
            variant_specs.append(("kenpom", "codex_v1_kenpom", False))

        for col_pref, mv_base, is_primary in variant_specs:
            if col_pref not in m.columns:
                continue
            for method_val, cohort_fn, mv_suffix, prim_flag in (
                ("expanding", lambda s: s.str.slice(0, 4) + "_WF", "_wf", is_primary),
                ("fixed", lambda s: pd.Series("2026_FIXED_END2025", index=s.index), "_fixed_end2025", False),
            ):
                sub = m.loc[m["method"] == method_val].copy()
                if method_val == "fixed":
                    sub = sub.loc[sub["day"] >= "2026-01-01"].copy()
                if sub.empty:
                    continue
                idx = sub.index
                df_out = pd.DataFrame(
                    {
                        "agent": "codex",
                        "model_version": f"{mv_base}{mv_suffix}",
                        "cohort": cohort_fn(sub["day"]).values,
                        "sport": sp,
                        "game_id": sub["game_id"].values,
                        "game_date": sub["day"].values,
                        "home_team": sub["home_team"].values,
                        "away_team": sub["away_team"].values,
                        "home_win": hw[m.index.get_indexer(idx)],
                        "actual_margin": act_m.loc[idx].values,
                        "actual_total": act_t.loc[idx].values,
                        "p_home": pd.to_numeric(sub[col_pref], errors="coerce").values,
                        "pred_margin": pd.to_numeric(sub.get(f"{col_pref}M"), errors="coerce").values,
                        "sigma_margin": pd.to_numeric(sub.get(f"{col_pref}Msd"), errors="coerce").values,
                        "pred_total": pd.to_numeric(sub.get(f"{col_pref}T"), errors="coerce").values,
                        "sigma_total": pd.to_numeric(sub.get(f"{col_pref}Tsd"), errors="coerce").values,
                        "is_primary_agent_model": prim_flag,
                    }
                )
                df_out = df_out.loc[df_out["p_home"].notna()].copy()
                if not df_out.empty:
                    frames.append(df_out)

    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), missing_notes


def append_experiment_registry(
    registry_path: Path,
    cells: list[dict[str, Any]],
    *,
    release_id: str,
    report_rel_path: str,
    evaluated_utc: str,
    edge_min: float,
) -> int:
    """Append all evaluated cells (including ALL failures) to control/EXPERIMENT_REGISTRY.jsonl.

    Idempotent on `experiment_id`: skips IDs already present in `registry_path` and never deletes
    or modifies prior records.
    """
    existing_ids: set[str] = set()
    if registry_path.exists():
        for line in registry_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                existing_ids.add(str(json.loads(line).get("experiment_id") or ""))
            except Exception:
                continue

    to_write: list[dict[str, Any]] = []
    for c in cells:
        exp_id = (
            f"odds2526_{c['agent']}_{c['model_version']}_{c['cohort']}_"
            f"{c['sport'].lower()}_{c['market'].lower()}_{c['horizon']}"
        )
        if exp_id in existing_ids:
            continue
        rec = {
            "experiment_id": exp_id,
            "assignment_id": "ODDS-2526-01",
            "decision_id": "DEC-031",
            "developer": c["agent"],
            "provider": c["agent"],
            "model_version": c["model_version"],
            "cohort": c["cohort"],
            "sport": c["sport"],
            "eval_year": c["eval_year"],
            "market": c["market"],
            "horizon": c["horizon"],
            "ev_min": edge_min,
            "release_id": release_id,
            "evaluated_utc": evaluated_utc,
            "verification_tier": "HISTORICAL_DEVELOPMENT_EVIDENCE_ONLY",
            "quote_timing_provenance": "ODDS_API_V4_HISTORICAL_PREGAME_STRICT",
            "n_priced_lines": c["n_priced_lines"],
            "n_plays": c["n_plays"],
            "wins": c["wins"],
            "losses": c["losses"],
            "pushes": c["pushes"],
            "units_pnl": c["units_pnl"],
            "usd100_pnl": c["usd100_pnl"],
            "roi_pct": c["roi_pct"],
            "roi_ci95_lo_pct": c["roi_ci95_lo_pct"],
            "roi_ci95_hi_pct": c["roi_ci95_hi_pct"],
            "roi_slip1_pct": c["roi_slip1_pct"],
            "roi_slip2_pct": c["roi_slip2_pct"],
            "max_drawdown_usd100": c["max_drawdown_usd100"],
            "avg_clv_cents": c["avg_clv_cents"],
            "clv_n": c["clv_n"],
            "brier": c["brier"],
            "log_loss": c["log_loss"],
            "market_log_loss": c["market_log_loss"],
            "delta_log_loss_vs_market": c["delta_log_loss_vs_market"],
            "status": c["strategy_verdict"],
            "report_path": report_rel_path,
        }
        to_write.append(rec)
        existing_ids.add(exp_id)

    if to_write:
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        with registry_path.open("a", encoding="utf-8") as fh:
            for rec in to_write:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return len(to_write)


def render_sanitized_markdown(report: dict[str, Any]) -> str:
    """Render strictly sanitized aggregate Markdown report (zero raw rows or secrets)."""
    sc = report["survival_counts"]
    lines = [
        "# ODDS-2526-01 — Matched Three-Agent 2025 & 2026 Exact-Line Evaluation Report",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **Immutable Release ID:** `{report['release_id']}` (`price_only=true`, cutoff `<= 2026-12-21T23:59:59Z`)",
        "- **Safety:** `POLYMARKET_LIVE_TRADING=0`, zero automated trading, zero additional purchases, existing graded plays untouched.",
        "- **Status Label:** `HISTORICAL_DEVELOPMENT_EVIDENCE_ONLY` (both 2025 and completed 2026 through `2026-12-21`; not a newly untouched holdout).",
        f"- **Edge Threshold:** `EV >= {report['edge_min'] * 100:.1f}%` against best executable authorized sportsbook odds (`AUTHORIZED_SPORTSBOOKS`, exchanges strictly separated).",
        "",
        "## 1. Strategy Survival Summary (All Agents × Sports × Markets × Horizons)",
        "",
        f"- **Survives Realistic Costs (+1% Slippage > 0 & 95% Date-Clustered CI > 0):** `{sc['SURVIVES_COSTS_CI_POS']}` cells",
        f"- **Positive Point Estimate (+1% Slippage > 0, 95% CI Spans Zero):** `{sc['POSITIVE_POINT_CI_SPANS_ZERO']}` cells",
        f"- **Fails Realistic Costs:** `{sc['FAILS_COSTS']}` cells",
        f"- **No Qualifying Plays:** `{sc['NO_QUALIFYING_PLAYS']}` cells",
        "",
    ]

    # Section 2: Strategies surviving realistic costs (or explicitly none)
    survivors = [c for c in (report.get("cells") or []) if c["strategy_verdict"] == "SURVIVES_COSTS_CI_POS"]
    lines.append("## 2. Strategies Surviving Realistic Costs (`+1%` Slippage > 0 & 95% Date-Clustered CI > 0)")
    lines.append("")
    if not survivors:
        lines.append("**NONE.** Zero strategies survived `+1%` slippage with a strictly positive 95% date-clustered confidence interval.")
    else:
        lines.append("| Agent | Model | Cohort | Sport | Mkt | Hz | Plays | W-L-P | 1u P&L | $100 P&L | ROI% (95% CI) | +1% Slip | +2% Slip | MaxDD ($100) | CLV (N) | ΔLL vs Mkt |")
        lines.append("|---|---|---|---|---|---|---:|---|---:|---:|---|---:|---:|---:|---|---:|")
        for s in sorted(survivors, key=lambda x: -(x.get("roi_slip1_pct") or -999.0)):
            ci = f"[{s['roi_ci95_lo_pct']}%, {s['roi_ci95_hi_pct']}%]"
            clv = f"{s['avg_clv_cents']:+.2f}c ({s['clv_n']})" if s["avg_clv_cents"] is not None else "— (0)"
            dll = f"{s['delta_log_loss_vs_market']:+.5f}" if s["delta_log_loss_vs_market"] is not None else "—"
            lines.append(
                f"| {s['agent']} | `{s['model_version']}` | {s['cohort']} | {s['sport']} | {s['market']} | {s['horizon']} "
                f"| {s['n_plays']} | {s['wins']}-{s['losses']}-{s['pushes']}P | {s['units_pnl']:+.2f}u | ${s['usd100_pnl']:+.0f} "
                f"| {s['roi_pct']:+.2f}% {ci} | {s['roi_slip1_pct']:+.2f}% | {s['roi_slip2_pct']:+.2f}% | ${s['max_drawdown_usd100']:.0f} "
                f"| {clv} | {dll} |"
            )
    lines.append("")

    # Section 3: Model Independence & Held-Out Incremental Value
    indep = report.get("independence") or {}
    pairs = indep.get("pairs") or {}
    heldout = indep.get("heldout_incremental_ll") or {}
    lines.append("## 3. Three-Agent Independence & Chronological Held-Out Incremental Log-Loss")
    lines.append("")
    if pairs:
        lines.append("| Agent Pair | Matched Lines | Raw Prob Corr | Market Residual Corr | Forecast Error Corr | Pick Overlap % | Within 1pp % |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for k, v in sorted(pairs.items()):
            if v.get("insufficient_sample"):
                lines.append(f"| `{k}` | {v.get('n_matched', 0)} | — | — | — | — | — |")
            else:
                lines.append(
                    f"| `{k}` | {v['n_matched']} | {v['raw_prob_corr']} | {v['market_residual_corr']} "
                    f"| {v['forecast_error_corr']} | {v['pick_overlap_pct']}% | {v['within_1pp_pct']}% |"
                )
        lines.append("")
    if heldout:
        lines.append(
            f"- **Chronological Common Panel:** train=`{heldout.get('n_common_train')}`, test=`{heldout.get('n_common_test')}`, "
            f"market-only test Log-Loss=`{heldout.get('market_only_test_ll')}`"
        )
        for k, v in sorted(heldout.items()):
            if k.startswith("delta_ll_"):
                lines.append(f"  - `{k}`: `{v:+.6f}` (negative = improves on sportsbook no-vig consensus)")
        lines.append("")

    # Section 4: Complete Cell Ledger (All Agents, All Cohorts, Including Failures)
    lines.extend([
        "## 4. Complete Evaluated Cell Ledger (2025 WF, 2026 WF, and 2026 Frozen End-2025 — All Failures Retained)",
        "",
        "| Agent | Model | Cohort | Sport | Mkt | Hz | Priced | Plays | W-L-P | 1u P&L | $100 P&L | ROI% (95% CI) | +1% Slip | MaxDD ($100) | CLV (N) | Brier | ECE | ΔLL vs Mkt | Verdict |",
        "|---|---|---|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|---:|---:|---:|---|",
    ])
    for s in report.get("cells") or []:
        ci = f"[{s['roi_ci95_lo_pct']}%, {s['roi_ci95_hi_pct']}%]" if s["roi_ci95_lo_pct"] is not None else "—"
        clv = f"{s['avg_clv_cents']:+.2f}c ({s['clv_n']})" if s["avg_clv_cents"] is not None else "— (0)"
        roi = f"{s['roi_pct']:+.2f}% {ci}" if s["roi_pct"] is not None else "—"
        rs1 = f"{s['roi_slip1_pct']:+.2f}%" if s["roi_slip1_pct"] is not None else "—"
        dll = f"{s['delta_log_loss_vs_market']:+.5f}" if s["delta_log_loss_vs_market"] is not None else "—"
        br = f"{s['brier']:.4f}" if s["brier"] is not None else "—"
        ece = f"{s['ece']:.4f}" if s["ece"] is not None else "—"
        lines.append(
            f"| {s['agent']} | `{s['model_version']}` | {s['cohort']} | {s['sport']} | {s['market']} | {s['horizon']} "
            f"| {s['n_priced_lines']} | {s['n_plays']} | {s['wins']}-{s['losses']}-{s['pushes']}P "
            f"| {s['units_pnl']:+.2f}u | ${s['usd100_pnl']:+.0f} | {roi} | {rs1} | ${s['max_drawdown_usd100']:.0f} "
            f"| {clv} | {br} | {ece} | {dll} | `{s['strategy_verdict']}` |"
        )

    missing = report.get("missing_peer_exports") or []
    if missing:
        lines.append("")
        lines.append("## 5. Missing Peer Exports (Zero Substitution Applied)")
        lines.append("")
        for note in missing:
            lines.append(f"- `{note}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    if os.environ.get("POLYMARKET_LIVE_TRADING", "").strip() == "1":
        raise RuntimeError("REFUSED: odds_2526_evaluate_3agent cannot run with POLYMARKET_LIVE_TRADING=1")
    parser = argparse.ArgumentParser(description="ODDS-2526-01 Matched 3-Agent Exact-Line Evaluator")
    parser.add_argument("--release-manifest", type=Path, default=DEFAULT_RELEASE_ACTIVE)
    parser.add_argument("--ag-v6-root", type=Path, default=DEFAULT_AG_V6_ROOT)
    parser.add_argument("--claude-root", type=Path, default=DEFAULT_CLAUDE_ROOT)
    parser.add_argument("--codex-root", type=Path, default=DEFAULT_CODEX_ROOT)
    parser.add_argument("--edge-min", type=float, default=0.02)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--append-registry", type=Path, default=None)
    parser.add_argument(
        "--report-rel-path",
        type=str,
        default="control/evaluations/ODDS_2526_01_THREE_AGENT_EVALUATION_REPORT.md",
    )
    args = parser.parse_args()

    manifest = verify_release_checksums(args.release_manifest)

    ag_preds = load_antigravity_v6_exports(
        args.ag_v6_root, nhl_schedule_path=args.codex_root / "NHL" / "history.parquet"
    )
    if not ag_preds.empty:
        ag_preds["is_primary_agent_model"] = ag_preds["model_version"] == "ag_v6_fundamental_v6.0"
    cc_preds, cc_missing = load_claude_rebuild_exports(args.claude_root)
    cx_preds, cx_missing = load_codex_rebuild_exports(args.codex_root)

    all_preds_parts = [df for df in (ag_preds, cc_preds, cx_preds) if not df.empty]
    all_preds = pd.concat(all_preds_parts, ignore_index=True) if all_preds_parts else pd.DataFrame()

    primary_versions = {
        "ag_v6_fundamental_v6.0",
        "claude_nfl_v3.2_wf",
        "claude_nba_v3.2_wf",
        "claude_nhl_players_v3.2_wf",
        "claude_ncaab_v3.2_wf",
        "claude_ncaaf_v3.2_wf",
        "codex_v1_rotation_wf",
    }

    cells: list[dict[str, Any]] = []
    prim_parts: list[pd.DataFrame] = []
    indep_by_sport: dict[str, Any] = {}
    cons_cols = [
        "sport", "event_id", "home_team", "away_team", "scheduled_start_utc",
        "requested_time_utc", "market", "line", "sportsbook_n_books",
        "sportsbook_books", "exchange_books", "best_side_a_decimal", "best_side_b_decimal",
        "sportsbook_consensus_side_a_novig_prob", "sportsbook_consensus_side_b_novig_prob",
    ]
    exch_set = set(AUTHORIZED_EXCHANGES)
    books_set = set(AUTHORIZED_SPORTSBOOKS)
    arts = manifest.get("artifacts") or {}
    c25_p = Path(arts["odds_v4_consensus_2025.parquet"]["path"])
    c26_p = Path(arts["odds_v4_consensus_2026.parquet"]["path"])

    for sp in SPORTS_ALL:
        flt = [("sport", "==", sp)]
        c_sp = pd.concat(
            [
                pd.read_parquet(c25_p, columns=cons_cols, filters=flt),
                pd.read_parquet(c26_p, columns=cons_cols, filters=flt),
            ],
            ignore_index=True,
        )
        if not c_sp.empty:
            st_parsed = pd.to_datetime(c_sp["scheduled_start_utc"], utc=True, errors="coerce")
            if (st_parsed > pd.Timestamp(PROTECTED_CUTOFF_UTC)).any():
                raise ValueError(f"Protected holdout date (>= 2026-12-22) detected in {sp} consensus!")
            for sb_list in c_sp["sportsbook_books"].dropna():
                if any(b in exch_set for b in list(sb_list)):
                    raise ValueError(f"Exchange venue leaked into {sp} sportsbook consensus!")
            for ex_list in c_sp["exchange_books"].dropna():
                if any(b in books_set for b in list(ex_list)):
                    raise ValueError(f"Sportsbook venue leaked into {sp} exchange consensus!")

        surf_sp = build_surface_from_consensus(c_sp)
        del c_sp
        preds_sp = all_preds.loc[all_preds["sport"] == sp] if not all_preds.empty else pd.DataFrame()
        sp_cells, mdf_sp = evaluate_predictions_on_surface(
            preds_sp, surf_sp, edge_min=args.edge_min, n_boot=args.bootstrap
        )
        del surf_sp
        cells.extend(sp_cells)
        if not mdf_sp.empty:
            sp_prim = mdf_sp.loc[mdf_sp["model_version"].isin(primary_versions)][
                ["agent", "sport", "event_id", "market", "line", "horizon", "game_date", "prob_a", "novig_a", "y_a", "qualified", "pick_side"]
            ].copy()
            if not sp_prim.empty:
                indep_by_sport[sp] = compute_three_agent_independence(sp_prim)
                prim_parts.append(sp_prim)
        print(f"[EVAL] {sp:5s}: cells={len(sp_cells):3d} | matched_rows={len(mdf_sp):7d}", flush=True)
        del mdf_sp

    mdf_prim = pd.concat(prim_parts, ignore_index=True) if prim_parts else pd.DataFrame()
    indep = compute_three_agent_independence(mdf_prim)

    counts = {
        "SURVIVES_COSTS_CI_POS": sum(1 for c in cells if c["strategy_verdict"] == "SURVIVES_COSTS_CI_POS"),
        "POSITIVE_POINT_CI_SPANS_ZERO": sum(1 for c in cells if c["strategy_verdict"] == "POSITIVE_POINT_CI_SPANS_ZERO"),
        "FAILS_COSTS": sum(1 for c in cells if c["strategy_verdict"] == "FAILS_COSTS"),
        "NO_QUALIFYING_PLAYS": sum(1 for c in cells if c["strategy_verdict"] == "NO_QUALIFYING_PLAYS"),
    }
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report = {
        "schema_version": "1.1",
        "assignment_id": "ODDS-2526-01",
        "generated_utc": now_utc,
        "release_id": manifest.get("release_id"),
        "release_summary": manifest.get("summary"),
        "edge_min": args.edge_min,
        "agents_loaded": {
            "antigravity_rows": int(len(ag_preds)),
            "claude_rows": int(len(cc_preds)),
            "codex_rows": int(len(cx_preds)),
        },
        "missing_peer_exports": cc_missing + cx_missing,
        "survival_counts": counts,
        "independence": indep,
        "independence_by_sport": indep_by_sport,
        "cells": cells,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_sanitized_markdown(report), encoding="utf-8")

    reg_added = 0
    if args.append_registry is not None:
        reg_added = append_experiment_registry(
            args.append_registry,
            cells,
            release_id=str(manifest.get("release_id") or ""),
            report_rel_path=args.report_rel_path,
            evaluated_utc=now_utc,
            edge_min=args.edge_min,
        )

    print(
        json.dumps(
            {
                "ok": True,
                "release_id": manifest.get("release_id"),
                "agents_loaded": report["agents_loaded"],
                "cells": len(cells),
                "survival_counts": counts,
                "registry_appended": reg_added,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
