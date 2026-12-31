"""Strict Observed 24-Hour Movement Gate for Prospective Challengers (`*_6yr_strict_move`).

Guarantees:
  - Missing or invalid pre-window (24h) quotes NEVER silently default to 0.0 movement.
  - Requires a genuinely observed prior quote strictly earlier than the current quote
    and strictly before game start (`t_early < t_now < t_start`), with finite probabilities
    strictly inside `(0, 1)` (and finite lines for SPREAD/TOTAL).
  - Returns `(movement_in_side_direction, is_valid_observation, reason)`.
  - Preserves the frozen 6-year control models (`nba_6yr`, `ncaab_6yr`, `nfl_6yr`)
    completely untouched; strict-movement challengers (`nba_6yr_strict_move`,
    `ncaab_6yr_strict_move`, `nfl_6yr_strict_move`) run in parallel as separately
    versioned experimental challengers.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

from betting_analyst.forecast_integrity import _num_or_none, parse_utc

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
    min_lead_seconds: float = 1800.0,
) -> Tuple[Optional[float], bool, str]:
    """Compute strictly observed pre-window movement toward the chosen side.

    Returns `(movement, valid_observation, reason)`:
      - `movement` is `None` whenever the early quote is missing, unparseable,
        not strictly prior to `now_quote_utc`, post-start, or missing finite prices/lines.
      - NEVER returns `0.0` for a missing pre-window quote!
    """
    mkt = str(market or "").strip().upper()
    t_early = parse_utc(early_quote_utc)
    t_now = parse_utc(now_quote_utc)
    t_start = parse_utc(scheduled_start_utc)

    if t_early is None:
        return (None, False, "MISSING_EARLY_24H_QUOTE_UTC")
    if t_now is None:
        return (None, False, "MISSING_CURRENT_QUOTE_UTC")
    if t_start is None:
        return (None, False, "MISSING_SCHEDULED_START_UTC")
    if t_now >= t_start:
        return (None, False, "CURRENT_QUOTE_POST_START")
    if t_early >= t_now:
        return (None, False, "EARLY_QUOTE_NOT_STRICTLY_PRIOR")
    if (t_now - t_early).total_seconds() < float(min_lead_seconds):
        return (None, False, "INSUFFICIENT_OBSERVATION_GAP")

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
            stm_a = 0.025 * (l_early - l_now) + prob_move
        else:
            stm_a = 0.022 * (l_now - l_early) + prob_move
    else:
        return (None, False, f"UNSUPPORTED_MARKET_{mkt}")

    if not math.isfinite(stm_a):
        return (None, False, "NON_FINITE_MOVEMENT")

    stm_side = float(stm_a) if side_is_a else float(-stm_a)
    return (round(stm_side, 6), True, "OBSERVED_PREWINDOW_MOVEMENT")


def evaluate_strict_movement_challenger_play(
    control_play: Dict[str, Any],
    *,
    early_prob_a: Optional[float],
    now_prob_a: Optional[float],
    early_quote_utc: Optional[str],
    now_quote_utc: Optional[str],
    early_line: Optional[float] = None,
    now_line: Optional[float] = None,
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
    chal["qualification_tier"] = "PROSPECTIVE_CHALLENGER_STRICT_MOVEMENT"
    # Drop control issuance_id so record_durable_issues computes canonical stable ID for chal_mv
    if control_play.get("issuance_id"):
        chal["issuance_id"] = f"{control_play['issuance_id']}__strict_move"
    return (chal, "QUALIFIED_STRICT_MOVEMENT_CHALLENGER")
