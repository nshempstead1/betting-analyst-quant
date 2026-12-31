"""Strict Observed 24-Hour Movement Horizon Contract for Prospective Challengers (`*_6yr_strict_move`).

Shared Historical + Prospective Contract (`STRICT_24H_HORIZON_CONTRACT`):
  - Identical quote-selection rules, timestamp requirements, market definitions, and
    allowable observation windows are enforced in BOTH:
      1. Historical 6-year evaluation (`scripts/audit/reproduce_6yr_and_codex_validation.py`)
      2. Live prospective challenger tracking (`src/betting_analyst/paper_tracking.py`)
  - Early ("24h") reference quote MUST satisfy:
      `18.0h <= (scheduled_start_utc - early_quote_utc) <= 30.0h`
    (matching the empirical 2021-2026 historical 24h snapshot window across NBA/NCAAB/NFL:
    min 18.00h, median 24.00h-24.17h, max 29.50h).
    A quote observed 7 hours before game start CANNOT qualify as a 24h reference.
  - Current ("6h" execution) quote MUST satisfy:
      `0.0h < (scheduled_start_utc - now_quote_utc) <= 8.0h`
    (matching the empirical 2021-2026 historical 6h snapshot window: min 4.00h, median 6.00h,
    max 8.00h; live prospective ticks execute inside <= 6.0h).
  - Elapsed observation gap MUST satisfy:
      `(now_quote_utc - early_quote_utc) >= 10.0h`
  - Quote selection when multiple quotes exist in `[18.0h, 30.0h]`:
      Select the observation whose lead time `(scheduled_start_utc - quote_utc)` is closest
      to `24.0h` (breaking exact ties by earliest timestamp).
  - Missing, invalid, or out-of-window quotes NEVER silently default to `0.0` movement.
  - Preserves the frozen 6-year control models (`nba_6yr`, `ncaab_6yr`, `nfl_6yr`) completely
    untouched; strict-movement challengers (`*_6yr_strict_move`) run in parallel.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Iterable, Optional, Tuple

from betting_analyst.forecast_integrity import _num_or_none, parse_utc


@dataclass(frozen=True)
class Strict24hHorizonContract:
    """Single authoritative 24h->6h horizon contract shared by backtest and live runners."""

    contract_version: str = "strict_24h_horizon_v2"
    early_target_lead_hours: float = 24.0
    early_min_lead_hours: float = 18.0
    early_max_lead_hours: float = 30.0
    current_min_lead_hours: float = 0.0
    current_max_lead_hours: float = 8.0
    min_elapsed_hours: float = 10.0
    early_selection_rule: str = "closest_to_24h_target_within_18h_to_30h_window_tie_earliest"
    spread_line_prob_slope: float = 0.025
    total_line_prob_slope: float = 0.022

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


STRICT_24H_HORIZON_CONTRACT = Strict24hHorizonContract()

STRICT_MOVEMENT_CHALLENGER_MAP: Dict[str, str] = {
    "nba_6yr": "nba_6yr_strict_move",
    "ncaab_6yr": "ncaab_6yr_strict_move",
    "nfl_6yr": "nfl_6yr_strict_move",
}

STRICT_MOVEMENT_THRESHOLDS: Dict[Tuple[str, str], float] = {
    ("NBA", "ML"): 0.005,
    ("NBA", "SPREAD"): 0.005,
    ("NBA", "TOTAL"): 0.0,
    ("NCAAB", "SPREAD"): 0.0,
    ("NCAAB", "ML"): 0.0,
    ("NFL", "SPREAD"): 0.005,
}


def validate_24h_horizon_timestamps(
    *,
    early_quote_utc: Optional[str],
    now_quote_utc: Optional[str],
    scheduled_start_utc: Optional[str],
    contract: Strict24hHorizonContract = STRICT_24H_HORIZON_CONTRACT,
) -> Tuple[bool, str, Dict[str, Optional[float]]]:
    """Validate that early and current quote timestamps obey `Strict24hHorizonContract`."""
    t_early = parse_utc(early_quote_utc)
    t_now = parse_utc(now_quote_utc)
    t_start = parse_utc(scheduled_start_utc)

    meta: Dict[str, Optional[float]] = {
        "early_lead_hours": None,
        "current_lead_hours": None,
        "elapsed_hours": None,
    }
    if t_early is None:
        return (False, "MISSING_EARLY_24H_QUOTE_UTC", meta)
    if t_now is None:
        return (False, "MISSING_CURRENT_QUOTE_UTC", meta)
    if t_start is None:
        return (False, "MISSING_SCHEDULED_START_UTC", meta)

    early_lead_h = (t_start - t_early).total_seconds() / 3600.0
    now_lead_h = (t_start - t_now).total_seconds() / 3600.0
    elapsed_h = (t_now - t_early).total_seconds() / 3600.0
    meta["early_lead_hours"] = round(early_lead_h, 4)
    meta["current_lead_hours"] = round(now_lead_h, 4)
    meta["elapsed_hours"] = round(elapsed_h, 4)

    if now_lead_h <= contract.current_min_lead_hours:
        return (False, "CURRENT_QUOTE_POST_START", meta)
    if now_lead_h > contract.current_max_lead_hours:
        return (
            False,
            f"CURRENT_QUOTE_OUTSIDE_EXECUTION_WINDOW({now_lead_h:.2f}h>{contract.current_max_lead_hours:.1f}h)",
            meta,
        )
    if early_lead_h < contract.early_min_lead_hours or early_lead_h > contract.early_max_lead_hours:
        return (
            False,
            f"EARLY_QUOTE_OUTSIDE_24H_HORIZON({early_lead_h:.2f}h_not_in_[{contract.early_min_lead_hours:.1f},{contract.early_max_lead_hours:.1f}]h)",
            meta,
        )
    if t_early >= t_now:
        return (False, "EARLY_QUOTE_NOT_STRICTLY_PRIOR", meta)
    if elapsed_h < contract.min_elapsed_hours:
        return (
            False,
            f"INSUFFICIENT_OBSERVATION_GAP({elapsed_h:.2f}h<{contract.min_elapsed_hours:.1f}h)",
            meta,
        )
    return (True, "VALID_24H_HORIZON_PAIR", meta)


def select_24h_reference_quote(
    observations: Iterable[Dict[str, Any]],
    *,
    scheduled_start_utc: Optional[str],
    contract: Strict24hHorizonContract = STRICT_24H_HORIZON_CONTRACT,
) -> Optional[Dict[str, Any]]:
    """Select the single canonical 24h reference quote using identical historical/live rules.

    Each observation dict must carry `quote_utc` (or `first_seen_utc` / `ref_24h_utc`).
    Filters strictly to `[early_min_lead_hours, early_max_lead_hours]` before `scheduled_start_utc`
    and picks the observation closest to `early_target_lead_hours` (24.0h), breaking ties by
    earliest `quote_utc`. Returns `None` if no observation falls inside the 24h horizon window.
    """
    t_start = parse_utc(scheduled_start_utc)
    if t_start is None:
        return None
    best: Optional[Tuple[float, float, Dict[str, Any]]] = None
    for obs in observations:
        if not isinstance(obs, dict):
            continue
        ts_raw = obs.get("quote_utc") or obs.get("ref_24h_utc") or obs.get("first_seen_utc")
        t_obs = parse_utc(ts_raw)
        if t_obs is None:
            continue
        lead_h = (t_start - t_obs).total_seconds() / 3600.0
        if lead_h < contract.early_min_lead_hours or lead_h > contract.early_max_lead_hours:
            continue
        key = (abs(lead_h - contract.early_target_lead_hours), t_obs.timestamp())
        if best is None or key < (best[0], best[1]):
            best = (key[0], key[1], obs)
    return best[2] if best is not None else None


def compute_strict_observed_movement(
    *,
    market: str,
    side_is_a: bool,
    early_prob_a: Optional[float],
    now_prob_a: Optional[float],
    early_quote_utc: Optional[str],
    now_quote_utc: Optional[str],
    scheduled_start_utc: Optional[str],
    early_line: Optional[float] = None,
    now_line: Optional[float] = None,
    contract: Strict24hHorizonContract = STRICT_24H_HORIZON_CONTRACT,
) -> Tuple[Optional[float], bool, str]:
    """Compute strictly observed 24h->6h movement toward the chosen side under `contract`.

    Returns `(movement, valid_observation, reason)`:
      - `movement` is `None` whenever the early quote is missing, outside the `[18h, 30h]`
        24h horizon window, current quote is outside `(0h, 8h]`, elapsed gap `< 10h`, or
        prices/lines are non-finite.
      - NEVER returns `0.0` for a missing or out-of-window 24h quote.
    """
    mkt = str(market or "").strip().upper()
    ts_ok, ts_reason, _ts_meta = validate_24h_horizon_timestamps(
        early_quote_utc=early_quote_utc,
        now_quote_utc=now_quote_utc,
        scheduled_start_utc=scheduled_start_utc,
        contract=contract,
    )
    if not ts_ok:
        return (None, False, ts_reason)

    p_early = _num_or_none(early_prob_a)
    p_now = _num_or_none(now_prob_a)
    if p_early is None or p_now is None or not (0.0 < p_early < 1.0) or not (0.0 < p_now < 1.0):
        return (None, False, "INVALID_OR_MISSING_QUOTE_PROBABILITY")

    if mkt == "ML":
        stm_a = p_now - p_early
    elif mkt in ("SPREAD", "TOTAL"):
        l_early = _num_or_none(early_line)
        l_now = _num_or_none(now_line)
        if l_early is None or l_now is None or not (math.isfinite(l_early) and math.isfinite(l_now)):
            return (None, False, "MISSING_EARLY_OR_CURRENT_LINE")
        same_line = abs(l_now - l_early) < 1e-6
        prob_move = (p_now - p_early) if same_line else 0.0
        if mkt == "SPREAD":
            stm_a = contract.spread_line_prob_slope * (l_early - l_now) + prob_move
        else:
            stm_a = contract.total_line_prob_slope * (l_now - l_early) + prob_move
    else:
        return (None, False, f"UNSUPPORTED_MARKET_{mkt}")

    if not math.isfinite(stm_a):
        return (None, False, "NON_FINITE_MOVEMENT")

    stm_side = float(stm_a) if side_is_a else float(-stm_a)
    return (round(stm_side, 6), True, "OBSERVED_24H_HORIZON_MOVEMENT")


def evaluate_strict_movement_challenger_play(
    control_play: Dict[str, Any],
    *,
    early_prob_a: Optional[float],
    now_prob_a: Optional[float],
    early_quote_utc: Optional[str],
    now_quote_utc: Optional[str],
    early_line: Optional[float] = None,
    now_line: Optional[float] = None,
    contract: Strict24hHorizonContract = STRICT_24H_HORIZON_CONTRACT,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Derive a separately versioned `*_6yr_strict_move` prospective challenger play from a frozen control play.

    Does NOT modify `control_play`. Returns `(challenger_play_or_None, reason)`.
    """
    ctrl_mv = str(control_play.get("model_version") or "").strip().lower()
    chal_mv = STRICT_MOVEMENT_CHALLENGER_MAP.get(ctrl_mv)
    if not chal_mv:
        return (None, "NO_STRICT_MOVE_CHALLENGER_CONFIGURED")

    sport = str(control_play.get("sport") or "").strip().upper()
    mkt = str(control_play.get("market") or "").strip().upper()
    thr = STRICT_MOVEMENT_THRESHOLDS.get((sport, mkt))
    if thr is None:
        return (None, "UNSUPPORTED_SPORT_MARKET")

    # Polymarket US convention: YES = Away (ML/SPREAD) or Over (TOTAL), NO = Home or Under.
    # Callers pass early_prob_a / now_prob_a = P(YES) = 1 - p_mkt_no, with away spread / total line.
    side_is_a = str(control_play.get("side") or "").strip().upper() in ("YES", "OVER", "A")
    ts_ok, ts_reason, ts_meta = validate_24h_horizon_timestamps(
        early_quote_utc=early_quote_utc,
        now_quote_utc=now_quote_utc,
        scheduled_start_utc=control_play.get("scheduled_start_utc"),
        contract=contract,
    )
    if not ts_ok:
        return (None, ts_reason)

    stm_side, valid_obs, reason = compute_strict_observed_movement(
        market=mkt,
        side_is_a=side_is_a,
        early_prob_a=early_prob_a,
        now_prob_a=now_prob_a,
        early_quote_utc=early_quote_utc,
        now_quote_utc=now_quote_utc,
        scheduled_start_utc=control_play.get("scheduled_start_utc"),
        early_line=early_line,
        now_line=now_line,
        contract=contract,
    )
    if not valid_obs or stm_side is None:
        return (None, reason)
    if stm_side < thr:
        return (None, f"STRICT_MOVEMENT_BELOW_THRESHOLD({stm_side:+.4f}<{thr:+.4f})")

    chal = dict(control_play)
    chal["model_version"] = chal_mv
    chal["control_model_version"] = ctrl_mv
    chal["strict_observed_movement"] = stm_side
    chal["strict_movement_threshold"] = thr
    chal["strict_movement_early_quote_utc"] = early_quote_utc
    chal["strict_movement_early_lead_hours"] = ts_meta["early_lead_hours"]
    chal["strict_movement_current_lead_hours"] = ts_meta["current_lead_hours"]
    chal["strict_movement_elapsed_hours"] = ts_meta["elapsed_hours"]
    chal["strict_movement_horizon_contract"] = contract.contract_version
    chal["qualification_tier"] = "PROSPECTIVE_CHALLENGER_STRICT_MOVEMENT"
    if control_play.get("issuance_id"):
        chal["issuance_id"] = f"{control_play['issuance_id']}__strict_move"
    return (chal, "QUALIFIED_STRICT_MOVEMENT_CHALLENGER")
