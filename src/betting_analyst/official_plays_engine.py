"""Unified Official Plays, 1-Agent-1-Vote Consensus, Independence Diagnostics & Honest Pricing Engine.

Single source of truth for the primary `Plays` tab (`GET /api/official-plays`).
Consumes ONLY `PRIMARY_ACTIVE` models declared in `configs/model_registry_v2.json`
via `model_registry_v2.py` + immutable pregame forecasts (`forecasts.jsonl`) +
live Polymarket US BBO quotes + immutable official ledger (`issued_plays.jsonl`).

Hard guarantees:
  1. ZERO silent fallback to legacy models (`nfl_v6`, `nba_v8`, `openai_*_v2`, `claude_v1/v2`).
     Missing models return explicit `{"status": "UNAVAILABLE", "reason": ..., "last_inference_utc": ...}`.
  2. Strict 1-agent-1-vote per `(event, market, exact_line, side, horizon)`.
     Secondary variants never inflate vote counts.
  3. Primary Net EV uses immediate executable `bestAsk` (or `1 - bestBid` for NO)
     and FULL GROSS official API taker fees (`ceil(6.95*p*(1-p))/100`), NEVER
     assuming the expiring Dec 31, 2026 70% promotional rebate and NEVER presenting
     an unfilled resting bid as an immediately executable price.
  4. Strictly read-only; zero trading credentials, zero order placement.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from betting_analyst.model_registry_v2 import (
    AGENTS,
    DEFAULT_DISCOVERY_MANIFEST,
    DEFAULT_KENPOM_PIT_DIR,
    DEFAULT_PAPER_DIR,
    DEFAULT_REGISTRY_PATH,
    DEFAULT_WAREHOUSE_MANIFEST,
    load_enriched_model_registry,
)

DEFAULT_COMPARISON_LATEST = pathlib.Path("/var/lib/edge-comparison/latest.json")
DEFAULT_COMPARISON_HISTORY = pathlib.Path("/var/lib/edge-comparison/history.json")

# Sport-specific normal standard deviations for mapping (pred_margin, pred_total)
# to spread/total probabilities when a PRIMARY_ACTIVE model exports mean margin/total.
MARGIN_SIGMA = {
    "NFL": 13.45,
    "NBA": 11.80,
    "NHL": 2.05,
    "NCAAB": 11.00,
    "NCAAF": 16.00,
}
TOTAL_SIGMA = {
    "NFL": 13.80,
    "NBA": 16.50,
    "NHL": 1.95,
    "NCAAB": 15.20,
    "NCAAF": 17.50,
}

# Canonical abbreviation / mascot normalization across ESPN, Polymarket US, Claude, Codex
TEAM_ALIASES: Dict[str, str] = {
    # NFL
    "ari": "ari", "arizona": "ari", "cardinals": "ari", "aricardinals": "ari",
    "atl": "atl", "atlanta": "atl", "falcons": "atl",
    "bal": "bal", "baltimore": "bal", "ravens": "bal",
    "buf": "buf", "buffalo": "buf", "bills": "buf",
    "car": "car", "carolina": "car", "panthers": "car",
    "chi": "chi", "chicago": "chi", "bears": "chi",
    "cin": "cin", "cincinnati": "cin", "bengals": "cin",
    "cle": "cle", "cleveland": "cle", "browns": "cle",
    "dal": "dal", "dallas": "dal", "cowboys": "dal",
    "den": "den", "denver": "den", "broncos": "den",
    "det": "det", "detroit": "det", "lions": "det",
    "gb": "gb", "gnb": "gb", "greenbay": "gb", "packers": "gb", "gbpackers": "gb",
    "hou": "hou", "houston": "hou", "texans": "hou", "houtexans": "hou",
    "ind": "ind", "indianapolis": "ind", "colts": "ind",
    "jax": "jax", "jac": "jax", "jacksonville": "jax", "jaguars": "jax",
    "kc": "kc", "kan": "kc", "kansascity": "kc", "chiefs": "kc",
    "lv": "lv", "lvr": "lv", "lasvegas": "lv", "raiders": "lv",
    "lac": "lac", "lachargers": "lac", "chargers": "lac",
    "lar": "lar", "la": "lar", "larams": "lar", "rams": "lar",
    "mia": "mia", "miami": "mia", "dolphins": "mia",
    "min": "min", "minnesota": "min", "vikings": "min",
    "ne": "ne", "nwe": "ne", "newengland": "ne", "patriots": "ne",
    "no": "no", "nor": "no", "neworleans": "no", "saints": "no",
    "nyg": "nyg", "nygiants": "nyg", "giants": "nyg",
    "nyj": "nyj", "nyjets": "nyj", "jets": "nyj",
    "phi": "phi", "philadelphia": "phi", "eagles": "phi", "phieagles": "phi",
    "pit": "pit", "pittsburgh": "pit", "steelers": "pit",
    "sf": "sf", "sfo": "sf", "sanfrancisco": "sf", "49ers": "sf",
    "sea": "sea", "seattle": "sea", "seahawks": "sea",
    "tb": "tb", "tam": "tb", "tampabay": "tb", "buccaneers": "tb",
    "ten": "ten", "tennessee": "ten", "titans": "ten",
    "was": "was", "wsh": "was", "washington": "was", "commanders": "was",
    # NBA
    "gs": "gsw", "gsw": "gsw", "goldenstate": "gsw", "warriors": "gsw", "gswarriors": "gsw",
    "ny": "nyk", "nyk": "nyk", "knicks": "nyk", "nyknicks": "nyk",
    "bkn": "bkn", "brk": "bkn", "brooklyn": "bkn", "nets": "bkn",
    "sa": "sas", "sas": "sas", "sanantonio": "sas", "spurs": "sas",
    "utah": "uta", "uta": "uta", "jazz": "uta",
    "phx": "phx", "pho": "phx", "phoenix": "phx", "suns": "phx",
    "nop": "nop", "pelicans": "nop",
    "okc": "okc", "thunder": "okc",
    "lal": "lal", "lakers": "lal", "lalakers": "lal",
    "laclippers": "lac", "clippers": "lac",
    "bos": "bos", "boston": "bos", "celtics": "bos",
    "tor": "tor", "toronto": "tor", "raptors": "tor",
    "mil": "mil", "milwaukee": "mil", "bucks": "mil",
    "orl": "orl", "orlando": "orl", "magic": "orl",
    "cha": "cha", "cho": "cha", "charlotte": "cha", "hornets": "cha",
    "mem": "mem", "memphis": "mem", "grizzlies": "mem",
    "sac": "sac", "sacramento": "sac", "kings": "sac",
    "por": "por", "portland": "por", "blazers": "por", "trailblazers": "por",
    # NHL
    "nj": "njd", "njd": "njd", "devils": "njd",
    "sj": "sjs", "sjs": "sjs", "sharks": "sjs",
    "tbl": "tb", "lightning": "tb",
    "vgk": "vgk", "vegas": "vgk", "goldenknights": "vgk",
    "nyi": "nyi", "islanders": "nyi",
    "nyr": "nyr", "rangers": "nyr",
    "cbj": "cbj", "bluejackets": "cbj",
    "wpg": "wpg", "winnipeg": "wpg",
    "edm": "edm", "edmonton": "edm", "oilers": "edm",
    "cgy": "cgy", "calgary": "cgy", "flames": "cgy",
    "van": "van", "vancouver": "van", "canucks": "van",
    "mtl": "mtl", "montreal": "mtl", "canadiens": "mtl",
    "ott": "ott", "ottawa": "ott", "senators": "ott",
    "fla": "fla", "florida": "fla",
    "col": "col", "colorado": "col", "avalanche": "col",
    "ana": "ana", "anaheim": "ana", "ducks": "ana",
    "stl": "stl", "stlouis": "stl", "blues": "stl",
    "nsh": "nsh", "nashville": "nsh", "predators": "nsh",
}

PROMO_REBATE_EXPIRES_UTC = "2026-12-31T23:59:59Z"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: Optional[datetime] = None) -> str:
    return (dt or _utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(val: Any) -> Optional[datetime]:
    if not val:
        return None
    s = str(val).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _clamp_prob(p: float, eps: float = 0.005) -> float:
    return max(eps, min(1.0 - eps, float(p)))


def _logit(p: float) -> float:
    q = _clamp_prob(p, 1e-4)
    return math.log(q / (1.0 - q))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def official_gross_api_fee(price: float) -> float:
    """Official Polymarket US gross API taker fee per contract (rounded up per cent)."""
    p = max(0.0, min(1.0, float(price)))
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return math.ceil(6.95 * p * (1.0 - p) - 1e-10) / 100.0


def mobile_app_taker_fee(price: float) -> float:
    """Polymarket US small-account mobile app fee schedule (~11% * p * (1-p))."""
    p = max(0.0, min(1.0, float(price)))
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return math.ceil(11.0 * p * (1.0 - p) - 1e-10) / 100.0


def compute_contract_pricing(
    prob: float,
    executable_best_ask: float,
    resting_bid: Optional[float] = None,
    slippage_cents: float = 1.0,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Compute honest contract edge & EV separating executable ask, gross fees, slippage & resting bid."""
    ask = max(0.01, min(0.99, float(executable_best_ask)))
    gross_fee = official_gross_api_fee(ask)
    all_in_cost = ask + gross_fee
    gross_edge = prob - ask
    net_ev_gross = prob - all_in_cost
    net_roi_pct = (net_ev_gross / all_in_cost) * 100.0 if all_in_cost > 0 else 0.0

    # Slippage-adjusted (+1c worst-case ask fill)
    slip_ask = min(0.99, ask + (slippage_cents / 100.0))
    slip_fee = official_gross_api_fee(slip_ask)
    slip_cost = slip_ask + slip_fee
    slip_ev = prob - slip_cost
    slip_roi_pct = (slip_ev / slip_cost) * 100.0 if slip_cost > 0 else 0.0

    # Mobile app small-account cost (informational comparison)
    mob_fee = mobile_app_taker_fee(ask)
    mob_ev = prob - (ask + mob_fee)

    # Unfilled resting bid opportunity (explicitly NOT executable)
    bid_px = max(0.01, min(0.99, float(resting_bid))) if resting_bid is not None else None
    bid_edge = (prob - bid_px) if bid_px is not None else None
    bid_roi_pct = ((bid_edge / bid_px) * 100.0) if (bid_px and bid_edge is not None) else None

    # Informational-only 70% API promo rebate (NEVER used in default Net EV)
    now_dt = now_utc or _utc_now()
    promo_exp = _parse_utc(PROMO_REBATE_EXPIRES_UTC)
    promo_active = bool(promo_exp and now_dt <= promo_exp)
    promo_net_fee = round(gross_fee * 0.30, 5)
    promo_ev = prob - (ask + promo_net_fee)

    return {
        "executable_best_ask": round(ask, 4),
        "resting_bid_price": round(bid_px, 4) if bid_px is not None else None,
        "resting_bid_status": "UNFILLED_NOT_EXECUTABLE" if bid_px is not None else "UNAVAILABLE",
        "gross_api_fee": round(gross_fee, 4),
        "all_in_executable_cost": round(all_in_cost, 4),
        "gross_theoretical_edge": round(gross_edge, 5),
        "net_ev_after_gross_fees": round(net_ev_gross, 5),
        "net_ev_roi_pct": round(net_roi_pct, 2),
        "slippage_stress_cents": slippage_cents,
        "slippage_adjusted_ev": round(slip_ev, 5),
        "slippage_adjusted_roi_pct": round(slip_roi_pct, 2),
        "mobile_app_fee": round(mob_fee, 4),
        "mobile_app_net_ev": round(mob_ev, 5),
        "resting_bid_theoretical_edge": round(bid_edge, 5) if bid_edge is not None else None,
        "resting_bid_theoretical_roi_pct": round(bid_roi_pct, 2) if bid_roi_pct is not None else None,
        "promo_rebate_70pct_info": {
            "included_in_primary_ev": False,
            "active_now": promo_active,
            "expires_utc": PROMO_REBATE_EXPIRES_UTC,
            "eligibility": "API taker fills only (NOT mobile app, NOT maker bids)",
            "discounted_fee": promo_net_fee,
            "hypothetical_rebated_ev": round(promo_ev, 5),
        },
    }


def _norm_team_key(sport: str, raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if not s:
        return ""
    tokens = re.findall(r"[a-z0-9]+", s)
    joined = "".join(tokens)
    if sport in ("NFL", "NBA", "NHL"):
        if joined in TEAM_ALIASES:
            return TEAM_ALIASES[joined]
        if tokens and tokens[0] in TEAM_ALIASES:
            return TEAM_ALIASES[tokens[0]]
        if tokens and tokens[-1] in TEAM_ALIASES:
            return TEAM_ALIASES[tokens[-1]]
        return tokens[0] if tokens else joined
    # College teams (NCAAB / NCAAF): strip common suffixes & punctuation
    stop = {"state": "st", "university": "", "college": "", "the": ""}
    norm_toks = [stop.get(t, t) for t in tokens if stop.get(t, t)]
    # Drop mascot if full display name like "Iowa State Cyclones" vs "Iowa State"
    return " ".join(norm_toks)


def _teams_match(sport: str, a: Any, b: Any) -> bool:
    ka = _norm_team_key(sport, a)
    kb = _norm_team_key(sport, b)
    if not ka or not kb:
        return False
    if ka == kb:
        return True
    if sport in ("NCAAB", "NCAAF"):
        # Prefix/substring match for "iowa st" vs "iowa st cyclones" or "san diego st" vs "sdsu"
        ta = ka.split()
        tb = kb.split()
        if len(ta) >= 1 and len(tb) >= 1:
            if ka.startswith(kb) or kb.startswith(ka):
                return True
            if ta[0] == tb[0] and len(ta[0]) >= 5:
                return True
            # Abbreviation match e.g. "unlv", "lsu", "sdsu", "byu"
            if ka.replace(" ", "") == kb.replace(" ", ""):
                return True
            init_a = "".join(t[0] for t in ta)
            init_b = "".join(t[0] for t in tb)
            if len(ka) <= 5 and ka == init_b:
                return True
            if len(kb) <= 5 and kb == init_a:
                return True
    return False


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 3 or n != len(ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def _brier(probs: Sequence[float], outcomes: Sequence[float]) -> Optional[float]:
    if not probs:
        return None
    return sum((p - y) ** 2 for p, y in zip(probs, outcomes)) / len(probs)


def _logloss(probs: Sequence[float], outcomes: Sequence[float]) -> Optional[float]:
    if not probs:
        return None
    tot = 0.0
    for p, y in zip(probs, outcomes):
        q = _clamp_prob(p, 1e-6)
        tot += -(y * math.log(q) + (1.0 - y) * math.log(1.0 - q))
    return tot / len(probs)


def combine_agent_votes(
    agent_probs: Dict[str, float],
    oos_brier_by_agent: Optional[Dict[str, Tuple[float, int]]] = None,
    residual_corr_matrix: Optional[Dict[Tuple[str, str], float]] = None,
) -> Dict[str, Any]:
    """Combine strictly 1-agent-1-vote probabilities using 4 auditable methods.

    Args:
        agent_probs: Mapping `{agent: p_yes}` with AT MOST 1 entry per agent.
        oos_brier_by_agent: Earlier out-of-sample `(brier, n_settled)` per agent.
        residual_corr_matrix: Pairwise earlier OOS market-relative residual correlation.
    """
    clean = {ag: _clamp_prob(p) for ag, p in agent_probs.items() if ag in AGENTS and p is not None}
    n = len(clean)
    if n == 0:
        return {
            "vote_count": 0,
            "voters": [],
            "primary_consensus_prob": None,
            "primary_method": "UNAVAILABLE",
            "equal_arithmetic_prob": None,
            "equal_log_odds_prob": None,
            "performance_weighted_prob": None,
            "correlation_adjusted_prob": None,
            "disagreement_pp": None,
            "weights_used": {},
            "calibration_note": "No eligible PRIMARY_ACTIVE agent forecasts available.",
        }

    vals = list(clean.values())
    eq_arith = sum(vals) / n
    eq_logodds = _sigmoid(sum(_logit(p) for p in vals) / n)
    disagreement_pp = round((max(vals) - min(vals)) * 100.0, 2) if n >= 2 else 0.0

    # Performance-weighted (inverse earlier OOS Brier, shrunk toward equal weight with prior n0=30)
    prior_brier = 0.25
    prior_n = 30.0
    perf_raw_w: Dict[str, float] = {}
    has_enough_oos = True
    for ag in clean:
        b_info = (oos_brier_by_agent or {}).get(ag)
        if b_info and b_info[1] >= 15 and b_info[0] > 0.01:
            b_shrunk = (b_info[0] * b_info[1] + prior_brier * prior_n) / (b_info[1] + prior_n)
            perf_raw_w[ag] = 1.0 / max(0.05, b_shrunk)
        else:
            has_enough_oos = False
            perf_raw_w[ag] = 1.0 / prior_brier
    w_sum = sum(perf_raw_w.values()) or 1.0
    perf_w = {ag: w / w_sum for ag, w in perf_raw_w.items()}
    perf_prob = _sigmoid(sum(perf_w[ag] * _logit(clean[ag]) for ag in clean))

    # Correlation-adjusted weighting: downweight redundant pairs using 1 / (1 + sum_{j!=i} max(0, r_ij))
    corr_raw_w: Dict[str, float] = {}
    for ag in clean:
        redundancy = 1.0
        for other in clean:
            if other == ag:
                continue
            r = (residual_corr_matrix or {}).get((ag, other))
            if r is None:
                r = (residual_corr_matrix or {}).get((other, ag))
            if r is not None and r > 0.0:
                redundancy += min(0.95, r)
        corr_raw_w[ag] = perf_w[ag] / redundancy
    cw_sum = sum(corr_raw_w.values()) or 1.0
    corr_w = {ag: w / cw_sum for ag, w in corr_raw_w.items()}
    corr_prob = _sigmoid(sum(corr_w[ag] * _logit(clean[ag]) for ag in clean))

    # Select calibrated primary combiner honestly: only activate correlation+perf weighting
    # once earlier OOS settled sample supports it (>= 15 settled per participating agent).
    if n == 1:
        only_ag = next(iter(clean))
        primary_prob = clean[only_ag]
        primary_method = "SINGLE_AGENT_ONLY"
        weights_used = {only_ag: 1.0}
        note = f"Only 1 eligible primary agent ({only_ag}) available — single-model forecast, not multi-agent consensus."
    elif has_enough_oos:
        primary_prob = corr_prob
        primary_method = "OOS_CORR_PERF_LOG_ODDS"
        weights_used = {ag: round(w, 4) for ag, w in corr_w.items()}
        note = "Earlier-OOS Brier + residual-correlation adjusted log-odds combiner (equal weighting preserved as baseline)."
    else:
        primary_prob = eq_logodds
        primary_method = "EQUAL_LOG_ODDS_BASELINE"
        weights_used = {ag: round(1.0 / n, 4) for ag in clean}
        note = "Equal log-odds baseline active (awaiting >=15 earlier OOS settled primary plays per agent before adaptive weights activate)."

    return {
        "vote_count": n,
        "voters": sorted(clean.keys()),
        "primary_consensus_prob": round(primary_prob, 5),
        "primary_method": primary_method,
        "equal_arithmetic_prob": round(eq_arith, 5),
        "equal_log_odds_prob": round(eq_logodds, 5),
        "performance_weighted_prob": round(perf_prob, 5),
        "correlation_adjusted_prob": round(corr_prob, 5),
        "disagreement_pp": disagreement_pp,
        "weights_used": weights_used,
        "calibration_note": note,
    }


def _compute_legacy_clone_diagnostics(
    comparison_history_path: pathlib.Path = DEFAULT_COMPARISON_HISTORY,
    comparison_latest_path: pathlib.Path = DEFAULT_COMPARISON_LATEST,
) -> Dict[str, Any]:
    """Quantify the legacy /api/comparison clone overlap (Antigravity vs Codex vs Claude)."""
    out: Dict[str, Any] = {"source": str(comparison_history_path), "pairs": {}, "current_snapshot_overlap": {}}

    # Historical settled comparison rows
    if comparison_history_path.exists():
        try:
            hist = json.loads(comparison_history_path.read_text(encoding="utf-8"))
        except Exception:
            hist = []
        if isinstance(hist, list):
            for p1, p2, lbl in [
                ("original", "codex", "antigravity_legacy_vs_codex_legacy"),
                ("original", "claude", "antigravity_legacy_vs_claude_legacy"),
                ("codex", "claude", "codex_legacy_vs_claude_legacy"),
            ]:
                xs, ys, rx, ry, ex, ey = [], [], [], [], [], []
                within1 = 0
                same_side = 0
                for row in hist:
                    pr = row.get("probabilities") or {}
                    a = pr.get(p1)
                    b = pr.get(p2)
                    if a is None or b is None:
                        continue
                    a, b = float(a), float(b)
                    xs.append(a)
                    ys.append(b)
                    if abs(a - b) <= 0.01:
                        within1 += 1
                    mkt = row.get("ask") or row.get("market_prob") or row.get("bid")
                    if mkt is not None:
                        m = float(mkt)
                        rx.append(a - m)
                        ry.append(b - m)
                        if (a > m) == (b > m):
                            same_side += 1
                    y_out = row.get("outcome")
                    if y_out in (0, 1, 0.0, 1.0):
                        ex.append(a - float(y_out))
                        ey.append(b - float(y_out))
                n = len(xs)
                out["pairs"][lbl] = {
                    "n_matched": n,
                    "raw_prob_corr": round(_pearson(xs, ys), 4) if _pearson(xs, ys) is not None else None,
                    "market_relative_residual_corr": round(_pearson(rx, ry), 4) if _pearson(rx, ry) is not None else None,
                    "forecast_error_corr": round(_pearson(ex, ey), 4) if _pearson(ex, ey) is not None else None,
                    "within_1pp_count": within1,
                    "within_1pp_pct": round(100.0 * within1 / n, 1) if n else None,
                    "identical_selection_pct": round(100.0 * same_side / len(rx), 1) if rx else None,
                    "shared_dependency": (
                        "BOTH execute betting_analyst.pm_us_paper.ConfigurableEnsemble on identical ESPN cache CSVs"
                        if lbl == "antigravity_legacy_vs_codex_legacy"
                        else "Legacy /api/comparison archive (deprecated)"
                    ),
                }

    # Current snapshot overlap
    if comparison_latest_path.exists():
        try:
            snap = json.loads(comparison_latest_path.read_text(encoding="utf-8"))
        except Exception:
            snap = {}
        xs, ys = [], []
        within1 = 0
        for g in snap.get("games") or []:
            for m in g.get("markets") or []:
                pr = m.get("probabilities") or {}
                if pr.get("original") is not None and pr.get("codex") is not None:
                    a, b = float(pr["original"]), float(pr["codex"])
                    xs.append(a)
                    ys.append(b)
                    if abs(a - b) <= 0.01:
                        within1 += 1
        n = len(xs)
        out["current_snapshot_overlap"] = {
            "n_markets": n,
            "within_1pp_count": within1,
            "within_1pp_pct": round(100.0 * within1 / n, 1) if n else None,
            "raw_prob_corr": round(_pearson(xs, ys), 4) if _pearson(xs, ys) is not None else None,
        }
    return out


def compute_primary_independence_and_oos_weights(
    primary_map: Dict[Tuple[str, str], Dict[str, Any]],
    forecasts_path: pathlib.Path,
    settled_plays: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute true pairwise independence & strictly earlier OOS Brier/combiner benchmarks for PRIMARY_ACTIVE models."""
    primary_versions = {
        (ag, sp): m["model_version"] for (ag, sp), m in primary_map.items()
    }

    # 1. Pairwise forecast correlation across PRIMARY_ACTIVE forecasts matched by game_id or (sport, +-1d, teams)
    fc_records: List[Dict[str, Any]] = []
    if forecasts_path.exists():
        try:
            with forecasts_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    ag = str(r.get("provider") or "").lower()
                    sp = str(r.get("sport") or "").upper()
                    mv = str(r.get("model_version") or "")
                    if primary_versions.get((ag, sp)) != mv:
                        continue
                    p_home = r.get("p_home")
                    if p_home is None:
                        continue
                    gdate = str(r.get("game_date") or str(r.get("scheduled_start_utc") or "")[:10])
                    aw = _norm_team_key(sp, r.get("away_team"))
                    hm = _norm_team_key(sp, r.get("home_team"))
                    gid = str(r.get("game_id") or "")
                    if not gdate or not aw or not hm:
                        continue
                    fc_records.append(
                        {
                            "ag": ag,
                            "sp": sp,
                            "gdate": gdate,
                            "aw": aw,
                            "hm": hm,
                            "gid": gid if gid.isdigit() else "",
                            "p_home": float(p_home),
                        }
                    )
        except OSError:
            pass

    fc_by_game: List[Dict[str, Any]] = []
    gid_index: Dict[Tuple[str, str], int] = {}
    for rec in fc_records:
        sp, gdate, aw, hm, gid, ag, ph = rec["sp"], rec["gdate"], rec["aw"], rec["hm"], rec["gid"], rec["ag"], rec["p_home"]
        idx: Optional[int] = gid_index.get((sp, gid)) if gid else None
        flipped = False
        if idx is None:
            for i, g in enumerate(fc_by_game):
                if g["sp"] != sp:
                    continue
                # Allow +-1 day for UTC vs ET midnight rollover
                try:
                    d1 = datetime.strptime(g["gdate"][:10], "%Y-%m-%d")
                    d2 = datetime.strptime(gdate[:10], "%Y-%m-%d")
                    if abs((d1 - d2).days) > 1:
                        continue
                except ValueError:
                    if g["gdate"] != gdate:
                        continue
                if _teams_match(sp, g["aw"], aw) and _teams_match(sp, g["hm"], hm):
                    idx = i
                    break
                if _teams_match(sp, g["aw"], hm) and _teams_match(sp, g["hm"], aw):
                    idx = i
                    flipped = True
                    break
        if idx is None:
            idx = len(fc_by_game)
            fc_by_game.append({"sp": sp, "gdate": gdate, "aw": aw, "hm": hm, "probs": {}})
        if gid:
            gid_index[(sp, gid)] = idx
        fc_by_game[idx]["probs"][ag] = (1.0 - ph) if flipped else ph

    # 2. Earlier OOS settled PRIMARY_ACTIVE plays for Brier, error corr, market-relative corr, and combiner benchmark
    oos_brier_pairs: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    settled_by_mkt: Dict[Tuple[str, str, str, Any], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in settled_plays:
        st = str(r.get("current_status") or "").upper()
        if st not in ("WON", "LOST"):
            continue
        ag = str(r.get("provider") or "").lower()
        sp = str(r.get("sport") or "").upper()
        mv = str(r.get("model_version") or "")
        if primary_versions.get((ag, sp)) != mv:
            continue
        prob = r.get("probability")
        if prob is None:
            continue
        outcome = 1.0 if st == "WON" else 0.0
        oos_brier_pairs[ag].append((float(prob), outcome))

        # Canonicalize onto YES orientation for cross-agent matching on the exact same market & line
        side = str(r.get("side") or "YES").upper()
        p_yes = float(prob) if side == "YES" else (1.0 - float(prob))
        y_yes = outcome if side == "YES" else (1.0 - outcome)
        ask_yes = float(r.get("best_ask") or r.get("displayed_price") or 0.5)
        if side == "NO":
            ask_yes = 1.0 - float(r.get("best_bid") or r.get("displayed_price") or 0.5)
        mkt_key = (sp, str(r.get("market_slug") or ""), str(r.get("market") or ""), r.get("line"))
        if mkt_key[1]:
            settled_by_mkt[mkt_key][ag] = {
                "p_yes": _clamp_prob(p_yes),
                "y_yes": y_yes,
                "mkt_yes": _clamp_prob(ask_yes),
                "side": side,
                "issue_utc": str(r.get("issue_utc") or ""),
            }

    oos_brier_by_agent: Dict[str, Tuple[float, int]] = {}
    for ag, pairs in oos_brier_pairs.items():
        b = _brier([p for p, _ in pairs], [y for _, y in pairs])
        if b is not None:
            oos_brier_by_agent[ag] = (round(b, 5), len(pairs))

    # Pairwise correlations on PRIMARY_ACTIVE models
    pairs_report: Dict[str, Any] = {}
    residual_corr_matrix: Dict[Tuple[str, str], float] = {}
    for a1, a2 in [("antigravity", "codex"), ("antigravity", "claude"), ("codex", "claude")]:
        xs, ys = [], []
        within1 = 0
        for g_obj in fc_by_game:
            g_probs = g_obj["probs"]
            if a1 in g_probs and a2 in g_probs:
                p1, p2 = g_probs[a1], g_probs[a2]
                xs.append(p1)
                ys.append(p2)
                if abs(p1 - p2) <= 0.01:
                    within1 += 1

        rx, ry, ex, ey = [], [], [], []
        same_sel = 0
        for m_votes in settled_by_mkt.values():
            if a1 in m_votes and a2 in m_votes:
                v1, v2 = m_votes[a1], m_votes[a2]
                rx.append(v1["p_yes"] - v1["mkt_yes"])
                ry.append(v2["p_yes"] - v2["mkt_yes"])
                ex.append(v1["p_yes"] - v1["y_yes"])
                ey.append(v2["p_yes"] - v2["y_yes"])
                if v1["side"] == v2["side"]:
                    same_sel += 1

        rc = _pearson(rx, ry)
        if rc is not None:
            residual_corr_matrix[(a1, a2)] = rc
            residual_corr_matrix[(a2, a1)] = rc

        n_fc = len(xs)
        n_set = len(rx)
        pairs_report[f"{a1}_vs_{a2}"] = {
            "n_matched_forecasts": n_fc,
            "raw_prob_corr": round(_pearson(xs, ys), 4) if _pearson(xs, ys) is not None else None,
            "within_1pp_count": within1,
            "within_1pp_pct": round(100.0 * within1 / n_fc, 1) if n_fc else None,
            "n_matched_settled_markets": n_set,
            "market_relative_residual_corr": round(rc, 4) if rc is not None else None,
            "forecast_error_corr": round(_pearson(ex, ey), 4) if _pearson(ex, ey) is not None else None,
            "identical_selection_pct": round(100.0 * same_sel / n_set, 1) if n_set else None,
            "shared_dependencies": "Shared raw sports warehouse & Polymarket US market quotes ONLY; independent feature pipelines & model architectures.",
        }

    # Chronological walk-forward combiner benchmark on settled multi-agent markets (>= 2 primary agents)
    multi_settled = sorted(
        [(k, v) for k, v in settled_by_mkt.items() if len(v) >= 2],
        key=lambda kv: min(x["issue_utc"] for x in kv[1].values()),
    )
    comb_eval: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    running_brier: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for _, votes in multi_settled:
        # Train weights STRICTLY on earlier settled games before scoring current game!
        prior_b = {
            ag: (_brier([p for p, _ in pts], [y for _, y in pts]) or 0.25, len(pts))
            for ag, pts in running_brier.items()
            if pts
        }
        ap = {ag: v["p_yes"] for ag, v in votes.items()}
        y_true = next(iter(votes.values()))["y_yes"]
        mkt_p = next(iter(votes.values()))["mkt_yes"]
        c_res = combine_agent_votes(ap, oos_brier_by_agent=prior_b, residual_corr_matrix=None)
        comb_eval["equal_arithmetic"].append((c_res["equal_arithmetic_prob"], y_true))
        comb_eval["equal_log_odds"].append((c_res["equal_log_odds_prob"], y_true))
        comb_eval["performance_weighted_oos"].append((c_res["performance_weighted_prob"], y_true))
        comb_eval["correlation_adjusted_oos"].append((c_res["correlation_adjusted_prob"], y_true))
        comb_eval["market_ask_baseline"].append((mkt_p, y_true))
        for ag, v in votes.items():
            running_brier[ag].append((v["p_yes"], v["y_yes"]))

    combiner_benchmark: Dict[str, Any] = {
        "n_multi_agent_settled_markets": len(multi_settled),
        "strictly_earlier_oos_weights": True,
        "methods": {},
        "note": (
            "Walk-forward evaluation where adaptive weights use strictly earlier settled games only. "
            "Consensus profitability is NOT assumed."
        ),
    }
    for m_name, pts in comb_eval.items():
        ps = [p for p, _ in pts]
        ys = [y for _, y in pts]
        combiner_benchmark["methods"][m_name] = {
            "n": len(pts),
            "brier": round(_brier(ps, ys), 5) if pts else None,
            "log_loss": round(_logloss(ps, ys), 5) if pts else None,
        }

    return {
        "oos_brier_by_agent": {
            ag: {"brier": v[0], "n_settled": v[1]} for ag, v in oos_brier_by_agent.items()
        },
        "residual_corr_matrix": residual_corr_matrix,
        "pairs": pairs_report,
        "combiner_benchmark": combiner_benchmark,
    }


def _load_latest_primary_forecasts(
    primary_map: Dict[Tuple[str, str], Dict[str, Any]],
    forecasts_path: pathlib.Path,
) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """Load latest strictly-pregame forecast per `(agent, sport, game_id)` for PRIMARY_ACTIVE models only."""
    primary_versions = {(ag, sp): m["model_version"] for (ag, sp), m in primary_map.items()}
    latest_by_game: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    if not forecasts_path.exists():
        return {}
    try:
        with forecasts_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                ag = str(r.get("provider") or "").lower()
                sp = str(r.get("sport") or "").upper()
                mv = str(r.get("model_version") or "")
                if primary_versions.get((ag, sp)) != mv:
                    continue
                # Enforce strict pregame timing on forecasts
                f_dt = _parse_utc(r.get("forecast_utc"))
                s_dt = _parse_utc(r.get("scheduled_start_utc"))
                if f_dt and s_dt and f_dt >= s_dt:
                    continue
                gid = str(r.get("game_id") or f"{r.get('away_team')}@{r.get('home_team')}:{r.get('game_date')}")
                k = (ag, sp, gid)
                prev = latest_by_game.get(k)
                cur_ts = str(r.get("forecast_utc") or r.get("durable_write_utc") or "")
                prev_ts = str(prev.get("forecast_utc") or prev.get("durable_write_utc") or "") if prev else ""
                if prev is None or cur_ts >= prev_ts:
                    latest_by_game[k] = r
    except OSError:
        return {}

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for (ag, sp, _), row in latest_by_game.items():
        grouped[(ag, sp)].append(row)
    return grouped


def _match_forecast_to_game(
    sport: str,
    game_away: str,
    game_home: str,
    game_start_dt: Optional[datetime],
    candidates: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    best: Optional[Dict[str, Any]] = None
    best_ts = ""
    for fc in candidates:
        if not (_teams_match(sport, game_away, fc.get("away_team")) and _teams_match(sport, game_home, fc.get("home_team"))):
            continue
        fc_start = _parse_utc(fc.get("scheduled_start_utc"))
        if game_start_dt and fc_start:
            if abs((game_start_dt - fc_start).total_seconds()) > 36 * 3600:
                continue
        ts = str(fc.get("forecast_utc") or "")
        if best is None or ts > best_ts:
            best = fc
            best_ts = ts
    return best


def _derive_market_prob_yes(
    sport: str,
    market_type: str,
    line: Optional[float],
    fc: Dict[str, Any],
    issued_exact_prob_yes: Optional[float] = None,
) -> Tuple[Optional[float], Optional[str]]:
    """Derive YES-side probability (`away ML`, `away +line`, `Over line`) from a PRIMARY_ACTIVE forecast."""
    if issued_exact_prob_yes is not None:
        return _clamp_prob(issued_exact_prob_yes), None

    mt = market_type.upper()
    if mt == "ML":
        p_home = fc.get("p_home")
        if p_home is None:
            return None, "Forecast missing p_home"
        return _clamp_prob(1.0 - float(p_home)), None

    if mt == "SPREAD":
        if line is None:
            return None, "Market missing spread line"
        pm = fc.get("pred_margin")
        if pm is None:
            return None, "Model exports moneyline only (no spread/margin distribution)"
        sigma = MARGIN_SIGMA.get(sport, 12.0)
        # YES = Away covers `line`: (away - home) + line > 0 <=> (home - away) < line
        p_yes = _norm_cdf((float(line) - float(pm)) / sigma)
        return _clamp_prob(p_yes), None

    if mt == "TOTAL":
        if line is None:
            return None, "Market missing total line"
        pt = fc.get("pred_total")
        if pt is None:
            return None, "Model exports moneyline only (no total distribution)"
        sigma = TOTAL_SIGMA.get(sport, 14.0)
        # YES = Over `line`
        p_yes = _norm_cdf((float(pt) - float(line)) / sigma)
        return _clamp_prob(p_yes), None

    return None, f"Unsupported market type: {mt}"


def build_official_plays_payload(
    registry_path: pathlib.Path = DEFAULT_REGISTRY_PATH,
    paper_dir: pathlib.Path = DEFAULT_PAPER_DIR,
    comparison_latest_path: pathlib.Path = DEFAULT_COMPARISON_LATEST,
    comparison_history_path: pathlib.Path = DEFAULT_COMPARISON_HISTORY,
    warehouse_manifest: pathlib.Path = DEFAULT_WAREHOUSE_MANIFEST,
    discovery_manifest: pathlib.Path = DEFAULT_DISCOVERY_MANIFEST,
    kenpom_pit_dir: pathlib.Path = DEFAULT_KENPOM_PIT_DIR,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Build complete `/api/official-plays` payload from single-source registry & live BBOs."""
    now_dt = now_utc or _utc_now()
    now_iso = _utc_iso(now_dt)

    # Load scoreboard + immutable issued plays for original issued price, CLV, and historical records
    sb_path = paper_dir / "scoreboard_latest.json"
    scoreboard: Dict[str, Any] = {}
    if sb_path.exists():
        try:
            scoreboard = json.loads(sb_path.read_text(encoding="utf-8"))
        except Exception:
            scoreboard = {}

    registry = load_enriched_model_registry(
        registry_path=registry_path,
        paper_dir=paper_dir,
        warehouse_manifest=warehouse_manifest,
        discovery_manifest=discovery_manifest,
        kenpom_pit_dir=kenpom_pit_dir,
        scoreboard=scoreboard,
    )
    primary_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for m in registry["models"]:
        if m["model_role"] == "PRIMARY_ACTIVE":
            primary_map[(m["agent"], m["sport"])] = m

    # Index issued plays (all-time) by (agent, model_version, market_slug) AND collect settled plays
    all_issued_rows: List[Dict[str, Any]] = []
    # Prefer enriched plays in scoreboard if available, else raw issued_plays.jsonl
    sb_plays_by_id = {
        str(p.get("issuance_id")): p
        for p in (scoreboard.get("plays") or []) + (scoreboard.get("codex_ledger") or [])
        if p.get("issuance_id")
    }
    ip_path = paper_dir / "issued_plays.jsonl"
    if ip_path.exists():
        try:
            with ip_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    iid = str(r.get("issuance_id") or "")
                    if iid in sb_plays_by_id:
                        all_issued_rows.append(sb_plays_by_id[iid])
                    else:
                        all_issued_rows.append(r)
        except OSError:
            pass

    issued_index: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for r in all_issued_rows:
        ag = str(r.get("provider") or "").lower()
        mv = str(r.get("model_version") or "")
        mslug = str(r.get("market_slug") or "")
        if ag and mv and mslug:
            prev = issued_index.get((ag, mv, mslug))
            if prev is None or str(r.get("issue_utc") or "") >= str(prev.get("issue_utc") or ""):
                issued_index[(ag, mv, mslug)] = r

    # Compute independence diagnostics & strictly earlier OOS combiner weights
    primary_ind = compute_primary_independence_and_oos_weights(
        primary_map=primary_map,
        forecasts_path=paper_dir / "forecasts.jsonl",
        settled_plays=all_issued_rows,
    )
    legacy_ind = _compute_legacy_clone_diagnostics(comparison_history_path, comparison_latest_path)

    oos_brier_tuple = {
        ag: (info["brier"], info["n_settled"])
        for ag, info in primary_ind["oos_brier_by_agent"].items()
    }

    # Historical record lookup from scoreboard all_time
    at_win = (scoreboard.get("windows") or {}).get("all_time") or {}
    by_mv_perf = at_win.get("by_model_version") or {}
    by_mkt_perf = at_win.get("by_market") or {}
    by_ag_sp_perf = at_win.get("by_agent_sport") or {}

    # Load latest live Polymarket US BBOs from current_quotes_latest.json
    quotes_map: Dict[str, Dict[str, Any]] = {}
    q_path = paper_dir / "current_quotes_latest.json"
    if q_path.exists():
        try:
            q_raw = json.loads(q_path.read_text(encoding="utf-8"))
            if isinstance(q_raw, dict):
                quotes_map = q_raw
        except Exception:
            pass

    # Load live Polymarket US game/market universe from comparison snapshot (QUOTES/LINES ONLY — NEVER legacy probs!)
    live_games: List[Dict[str, Any]] = []
    if comparison_latest_path.exists():
        try:
            cmp_raw = json.loads(comparison_latest_path.read_text(encoding="utf-8"))
            if isinstance(cmp_raw, dict) and isinstance(cmp_raw.get("games"), list):
                live_games = cmp_raw["games"]
        except Exception:
            pass

    primary_forecasts = _load_latest_primary_forecasts(primary_map, paper_dir / "forecasts.jsonl")

    plays_out: List[Dict[str, Any]] = []
    for g in live_games:
        sport = str(g.get("sport") or "").upper()
        if not sport:
            continue
        start_str = str(g.get("start") or "")
        start_dt = _parse_utc(start_str)
        # Strict pregame guard: exclude already-started games from upcoming official plays
        if start_dt is not None and start_dt <= now_dt:
            continue

        away = str(g.get("away") or "")
        home = str(g.get("home") or "")
        event_slug = str(g.get("slug") or "")
        game_date = str(g.get("date") or start_str[:10])
        snap_checked = str(g.get("checked") or "")

        # Match each agent's PRIMARY_ACTIVE pregame forecast (ZERO legacy fallback!)
        matched_fc: Dict[str, Optional[Dict[str, Any]]] = {}
        for ag in AGENTS:
            cands = primary_forecasts.get((ag, sport), [])
            matched_fc[ag] = _match_forecast_to_game(sport, away, home, start_dt, cands)

        # Evaluate main lines (ML, SPREAD, TOTAL)
        markets = g.get("markets") or []
        main_markets = [m for m in markets if m.get("main") and str(m.get("market_type") or "").upper() in ("ML", "SPREAD", "TOTAL")]
        if not main_markets:
            # Pick first ML/SPREAD/TOTAL if feed lacked main marker
            seen_mt = set()
            for m in markets:
                mt = str(m.get("market_type") or "").upper()
                if mt in ("ML", "SPREAD", "TOTAL") and mt not in seen_mt:
                    main_markets.append(m)
                    seen_mt.add(mt)

        for m in main_markets:
            mt = str(m.get("market_type") or "").upper()
            mslug = str(m.get("slug") or "")
            line = float(m["line"]) if m.get("line") is not None else None

            # Overlay freshest quote if current_quotes_latest.json is newer
            ask_y = float(m["ask"]) if m.get("ask") is not None else None
            bid_y = float(m["bid"]) if m.get("bid") is not None else None
            quote_utc = snap_checked
            q_live = quotes_map.get(mslug)
            if isinstance(q_live, dict) and q_live.get("yes_ask") is not None:
                q_ts = str(q_live.get("quote_utc") or "")
                if not quote_utc or q_ts >= quote_utc:
                    ask_y = float(q_live["yes_ask"])
                    bid_y = float(q_live["yes_bid"]) if q_live.get("yes_bid") is not None else bid_y
                    quote_utc = q_ts

            if ask_y is None or bid_y is None or not (0.01 <= ask_y <= 0.99) or not (0.01 <= bid_y <= 0.99):
                continue
            if (ask_y - bid_y) < -1e-6 or (ask_y - bid_y) > 0.15:
                continue

            ask_n = round(1.0 - bid_y, 4)
            bid_n = round(1.0 - ask_y, 4)

            # Collect strictly 1 vote per agent from PRIMARY_ACTIVE only
            agent_cells: Dict[str, Dict[str, Any]] = {}
            yes_votes: Dict[str, float] = {}
            issued_refs: List[Dict[str, Any]] = []
            forecast_ages_sec: List[float] = []

            for ag in AGENTS:
                reg_entry = primary_map.get((ag, sport))
                if not reg_entry:
                    agent_cells[ag] = {
                        "status": "UNAVAILABLE",
                        "model_version": None,
                        "prob_yes": None,
                        "reason": f"No PRIMARY_ACTIVE {sport} model registered for {ag}",
                        "last_inference_utc": None,
                        "validation_status": "UNAVAILABLE",
                    }
                    continue

                mv = reg_entry["model_version"]
                last_inf = reg_entry.get("last_successful_inference_utc")
                val_status = reg_entry.get("validation_status") or "EXPERIMENTAL"
                fc = matched_fc.get(ag)
                ip_row = issued_index.get((ag, mv, mslug))
                if ip_row:
                    issued_refs.append(ip_row)

                issued_p_yes: Optional[float] = None
                if ip_row and ip_row.get("probability") is not None:
                    ip_side = str(ip_row.get("side") or "YES").upper()
                    issued_p_yes = float(ip_row["probability"]) if ip_side == "YES" else (1.0 - float(ip_row["probability"]))

                if fc is None and issued_p_yes is None:
                    reason = reg_entry.get("unavailable_reason") or f"No pregame {mv} forecast published for this event"
                    agent_cells[ag] = {
                        "status": "UNAVAILABLE",
                        "model_version": mv,
                        "artifact_hash": reg_entry.get("artifact_hash"),
                        "prob_yes": None,
                        "reason": reason,
                        "last_inference_utc": last_inf,
                        "validation_status": val_status,
                        "historical_record": reg_entry.get("all_time_record"),
                    }
                    continue

                p_yes, err_reason = _derive_market_prob_yes(sport, mt, line, fc or {}, issued_exact_prob_yes=issued_p_yes)
                if p_yes is None:
                    agent_cells[ag] = {
                        "status": "UNAVAILABLE",
                        "model_version": mv,
                        "artifact_hash": reg_entry.get("artifact_hash"),
                        "prob_yes": None,
                        "reason": err_reason or "Market not supported by model",
                        "last_inference_utc": last_inf,
                        "validation_status": val_status,
                        "historical_record": reg_entry.get("all_time_record"),
                    }
                    continue

                f_ts = str((fc or {}).get("forecast_utc") or (ip_row or {}).get("issue_utc") or last_inf or "")
                f_dt = _parse_utc(f_ts)
                if f_dt:
                    forecast_ages_sec.append(max(0.0, (now_dt - f_dt).total_seconds()))

                yes_votes[ag] = p_yes
                agent_cells[ag] = {
                    "status": "ACTIVE",
                    "model_version": mv,
                    "artifact_hash": reg_entry.get("artifact_hash"),
                    "prob_yes": round(p_yes, 5),
                    "forecast_utc": f_ts or None,
                    "last_inference_utc": last_inf,
                    "validation_status": val_status,
                    "official_play_issued": bool(ip_row),
                    "issued_side": ip_row.get("side") if ip_row else None,
                    "issued_price": ip_row.get("displayed_price") if ip_row else None,
                    "clv_cents": ip_row.get("clv_cents") if ip_row else None,
                    "historical_record": by_mv_perf.get(f"{ag} | {mv}") or reg_entry.get("all_time_record"),
                }

            # Combine strictly 1-agent-1-vote consensus
            cons = combine_agent_votes(
                yes_votes,
                oos_brier_by_agent=oos_brier_tuple,
                residual_corr_matrix=primary_ind["residual_corr_matrix"],
            )
            cons_p_yes = cons["primary_consensus_prob"]
            if cons_p_yes is None:
                # Still include row with UNAVAILABLE status if zero primary models cover it?
                # Better: emit row with explicit UNAVAILABLE consensus so transparency is 100%!
                sel_side = "YES"
                sel_prob = None
                pricing = compute_contract_pricing(0.5, ask_y, bid_y, now_utc=now_dt)
                pricing["gross_theoretical_edge"] = None
                pricing["net_ev_after_gross_fees"] = None
                pricing["net_ev_roi_pct"] = None
                pricing["slippage_adjusted_ev"] = None
                pricing["slippage_adjusted_roi_pct"] = None
                pricing["resting_bid_theoretical_edge"] = None
            else:
                p_yes_pricing = compute_contract_pricing(cons_p_yes, ask_y, bid_y, now_utc=now_dt)
                p_no_pricing = compute_contract_pricing(1.0 - cons_p_yes, ask_n, bid_n, now_utc=now_dt)
                if p_yes_pricing["net_ev_after_gross_fees"] >= p_no_pricing["net_ev_after_gross_fees"]:
                    sel_side = "YES"
                    sel_prob = cons_p_yes
                    pricing = p_yes_pricing
                else:
                    sel_side = "NO"
                    sel_prob = round(1.0 - cons_p_yes, 5)
                    pricing = p_no_pricing

            # Selection label & per-agent selected-side probabilities
            if mt == "ML":
                selection = f"{away if sel_side == 'YES' else home} ML"
            elif mt == "TOTAL":
                selection = f"{'Over' if sel_side == 'YES' else 'Under'} {line:.1f}" if line is not None else sel_side
            else:
                team = away if sel_side == "YES" else home
                s_ln = (line if sel_side == "YES" else -line) if line is not None else None
                selection = f"{team} {s_ln:+.1f}" if s_ln is not None else team

            for ag in AGENTS:
                cell = agent_cells[ag]
                if cell.get("prob_yes") is not None:
                    p_sel = cell["prob_yes"] if sel_side == "YES" else round(1.0 - cell["prob_yes"], 5)
                    cell["prob_selection"] = p_sel
                    cell["pricing_selection"] = compute_contract_pricing(
                        p_sel,
                        pricing["executable_best_ask"],
                        pricing["resting_bid_price"],
                        now_utc=now_dt,
                    )
                else:
                    cell["prob_selection"] = None
                    cell["pricing_selection"] = None

            # Official play status & original issued price / CLV
            matching_issued = [r for r in issued_refs if str(r.get("side") or "").upper() == sel_side] or issued_refs
            if matching_issued:
                ref = matching_issued[0]
                st_raw = str(ref.get("current_status") or "OPEN").upper()
                official_status = f"OFFICIAL_PLAY_{st_raw}"
                orig_issued_px = ref.get("displayed_price")
                clv_cents = ref.get("clv_cents")
            else:
                official_status = "FORECAST_ONLY" if cons["vote_count"] > 0 else "UNAVAILABLE"
                orig_issued_px = None
                clv_cents = None

            q_dt = _parse_utc(quote_utc)
            q_age_sec = round(max(0.0, (now_dt - q_dt).total_seconds()), 1) if q_dt else None
            freshness = {
                "quote_utc": quote_utc or None,
                "quote_age_seconds": q_age_sec,
                "quote_stale": bool(q_age_sec is not None and q_age_sec > 900),
                "max_forecast_age_hours": round(max(forecast_ages_sec) / 3600.0, 2) if forecast_ages_sec else None,
            }

            # Validation tier for filtering (`EXPERIMENTAL` vs `VALIDATED` vs `UNAVAILABLE`)
            active_val_statuses = {
                agent_cells[ag]["validation_status"]
                for ag in AGENTS
                if agent_cells[ag]["status"] == "ACTIVE"
            }
            if not active_val_statuses:
                row_val_status = "UNAVAILABLE"
            elif active_val_statuses == {"VALIDATED"}:
                row_val_status = "VALIDATED"
            else:
                row_val_status = "EXPERIMENTAL"

            plays_out.append(
                {
                    "sport": sport,
                    "event_slug": event_slug,
                    "market_slug": mslug,
                    "game_date": game_date,
                    "scheduled_start_utc": start_str,
                    "matchup": f"{away} @ {home}",
                    "away_team": away,
                    "home_team": home,
                    "market": mt,
                    "line": line,
                    "side": sel_side,
                    "selection": selection,
                    "agents": agent_cells,
                    "consensus": {
                        **cons,
                        "prob_selection": sel_prob,
                    },
                    "pricing": {
                        **pricing,
                        "original_issued_price": orig_issued_px,
                        "clv_cents": clv_cents,
                        "clv_status": "AVAILABLE" if clv_cents is not None else "UNAVAILABLE",
                    },
                    "model_disagreement_pp": cons["disagreement_pp"],
                    "data_freshness": freshness,
                    "official_play_status": official_status,
                    "validation_status": row_val_status,
                    "historical_market_record": by_mkt_perf.get(mt),
                    "historical_agent_sport_records": {
                        ag: by_ag_sp_perf.get(f"{ag} | {sport}") for ag in AGENTS
                    },
                }
            )

    # Sort by highest Net EV after gross official fees (placing UNAVAILABLE rows last)
    plays_out.sort(
        key=lambda r: (
            1 if r["pricing"]["net_ev_after_gross_fees"] is not None else 0,
            r["pricing"]["net_ev_after_gross_fees"] if r["pricing"]["net_ev_after_gross_fees"] is not None else -999.0,
        ),
        reverse=True,
    )

    return {
        "schema_version": "2.0",
        "generated_utc": now_iso,
        "automated_trading_enabled": False,
        "manual_execution_only": True,
        "legacy_fallback_allowed": False,
        "default_pricing_basis": "EXECUTABLE_BEST_ASK_PLUS_GROSS_OFFICIAL_API_FEE",
        "fee_schedule": registry["fee_schedule"],
        "tracking_start_utc": registry["tracking_start_utc"],
        "tracking_start_label": registry["tracking_start_label"],
        "counts": {
            "total_markets_evaluated": len(plays_out),
            "positive_net_ev_count": sum(
                1 for r in plays_out if (r["pricing"]["net_ev_after_gross_fees"] or -1.0) > 0.0
            ),
            "multi_agent_consensus_count": sum(1 for r in plays_out if r["consensus"]["vote_count"] >= 2),
            "single_agent_only_count": sum(1 for r in plays_out if r["consensus"]["vote_count"] == 1),
            "all_unavailable_count": sum(1 for r in plays_out if r["consensus"]["vote_count"] == 0),
        },
        "independence_diagnostics": {
            "primary_registered_models": {
                "pairs": primary_ind["pairs"],
                "oos_brier_by_agent": primary_ind["oos_brier_by_agent"],
            },
            "legacy_comparison_archive": legacy_ind,
            "combiner_benchmark": primary_ind["combiner_benchmark"],
        },
        "primary_registry_matrix": registry["primary_matrix"],
        "plays": plays_out,
    }
