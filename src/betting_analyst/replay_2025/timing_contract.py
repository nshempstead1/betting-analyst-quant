"""Auditable Decision-Time & Pricing-Time Integrity Contract (`REPLAY-2025-02`).

Every historical replay row (game x model x horizon) MUST pass through this contract
so that quote timing, feature availability, training cutoffs, staleness limits,
same-day ordering, data revisions, and closing-input contamination are explicitly
recorded and enforced.

Timing Classifications:
- `VERIFIED_DECISION_TIME`: quote publication <= observation <= decision < scheduled start,
  quote age within horizon staleness limit, train_label_cutoff_utc < decision_timestamp_utc,
  max_feature_availability_utc <= decision_timestamp_utc, no post-decision revision,
  no closing-input contamination, no same-day ordering violation. Eligible for validated metrics.
- `VERIFIED_PREGAME_CLOSE_SIM`: A dated closing benchmark with the same timing tests.
  Neither verified classification establishes that a fill was available.
- `UNVERIFIED_CLOSE_TIMING`, `UNVERIFIED_QUOTE_TIMING`, `UNVERIFIED_SCHEDULE_TIMING`:
  missing evidence. These rows cannot count toward validated profitability.
- `UNVERIFIED_OPEN_TIMING`: Historical sportsbook opening quote lacks an observed publication timestamp
  (`quote_timestamp_utc is None`). Retained ONLY for descriptive simulation; strictly EXCLUDED
  from validated profitability claims.
- `UNVERIFIED_FEATURE_TIMING`: Feature source lacks verified pre-decision publication timestamp
  (e.g., 2025 `nflverse_injuries` where `date_modified` is 100% null, or unverified historical
  projections). Retained ONLY for descriptive/exploratory audit; EXCLUDED from validated claims.
- `STALE_QUOTE_EXCLUDED`: Last known quote tick before decision_timestamp_utc exceeds the horizon's
  maximum allowed quote age (last-known tick != proof of continued execution availability).
- `FEATURE_AFTER_DECISION_REJECTED`: max_feature_availability_utc > decision_timestamp_utc.
- `LATER_TRAINED_WEIGHTS_REJECTED`: train_label_cutoff_utc >= decision_timestamp_utc (e.g., 2026-trained weights on 2025 games).
- `SAME_DAY_ORDERING_VIOLATION`: Feature depends on same-day games whose completion timestamp is not proven < decision_timestamp_utc.
- `REVISED_DATA_UNVERIFIED`: Dataset row was revised after decision_timestamp_utc without an immutable as-of snapshot.
- `CLOSING_INPUT_CONTAMINATION_REJECTED`: Model consuming closing odds evaluated at an earlier (pre-close) horizon.
- `POST_START_QUOTE_REJECTED`: quote_timestamp_utc >= scheduled_start_utc (in-game / post-start quote).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

# Maximum permitted quote age (minutes between quote_ts_utc and decision_ts_utc) per fixed horizon.
# Quotes older than these limits are last-known ticks, NOT proof of execution availability at decision time.
HORIZON_MAX_STALENESS_MINUTES: Dict[str, float] = {
    "CONSENSUS_DLAB_T24H": 1440.0,   # <= 24h old at T-24h decision time
    "CONSENSUS_DLAB_T6H": 360.0,     # <= 6h old at T-6h decision time
    "CONSENSUS_DLAB_T60M": 180.0,    # <= 3h old at T-60m decision time
    "CONSENSUS_DLAB_T15M": 60.0,     # <= 1h old at T-15m decision time
    "CONSENSUS_DLAB_T5M": 60.0,      # <= 1h old at T-5m decision time
    "CONSENSUS_DLAB_PREGAME": 60.0,  # <= 1h old before scheduled start
    "SPORTSBOOK_CLOSE_SIM": 60.0,    # Closing snapshot at tipoff/kickoff
    "SPORTSBOOK_OPEN_SIM": 10080.0,  # Only applies if exact open quote_ts exists (otherwise UNVERIFIED_OPEN_TIMING)
}

HORIZON_LEAD_MINUTES: Dict[str, float] = {
    "CONSENSUS_DLAB_T24H": 1440.0,
    "CONSENSUS_DLAB_T6H": 360.0,
    "CONSENSUS_DLAB_T60M": 60.0,
    "CONSENSUS_DLAB_T15M": 15.0,
    "CONSENSUS_DLAB_T5M": 5.0,
    "CONSENSUS_DLAB_PREGAME": 0.0,
    "SPORTSBOOK_CLOSE_SIM": 0.0,
}


# Never silently assume a zone for a date or a wall-clock time. Reject sub-microsecond
# text unless its extra digits are zero, since datetime.fromisoformat truncates them.
_DATED_TIME = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6}0*)?)?"
    r"(?:Z|[+-](?:[01]\d|2[0-3]):?[0-5]\d)"
)


def parse_utc(ts: Any) -> Optional[datetime]:
    """Accept timezone-aware instants only, normalizing explicit offsets to UTC."""
    try:
        if isinstance(ts, datetime):
            dt = ts
        elif isinstance(ts, str) and _DATED_TIME.fullmatch(ts.strip()):
            dt = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
        else:
            return None
        if dt.tzinfo is None or dt.utcoffset() is None:
            return None
        return dt.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


def iso_utc(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class DecisionTimeRecord:
    sport: str
    game_id: str
    model_version: str
    price_regime: str
    quote_source: str
    quote_timestamp_utc: Optional[str]
    observation_timestamp_utc: Optional[str]
    revision_tag: str
    scheduled_start_utc: Optional[str]
    decision_timestamp_utc: Optional[str]
    train_label_cutoff_utc: Optional[str]
    max_feature_availability_utc: Optional[str]
    calibration_cutoff_utc: Optional[str]
    data_release_id: str
    quote_age_minutes: Optional[float]
    minutes_before_start: Optional[float]
    timing_classification: str
    validated_for_profitability: bool
    rejection_reason: Optional[str] = None
    opening_input_timestamp_utc: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_decision_timestamp(
    *,
    price_regime: str,
    scheduled_start_utc: Optional[datetime],
    quote_timestamp_utc: Optional[datetime],
) -> Optional[datetime]:
    """Use actual snapshot times. Only a named fixed horizon derives from kickoff."""
    if price_regime in ("SPORTSBOOK_OPEN_SIM", "SPORTSBOOK_CLOSE_SIM", "CONSENSUS_DLAB_PREGAME"):
        return quote_timestamp_utc
    if scheduled_start_utc is None or price_regime not in HORIZON_LEAD_MINUTES:
        return None
    try:
        return scheduled_start_utc - timedelta(minutes=HORIZON_LEAD_MINUTES[price_regime])
    except OverflowError:
        return None


def classify_quote_timing(
    *,
    price_regime: str,
    scheduled_start_utc: Any,
    quote_timestamp_utc: Any,
    observation_timestamp_utc: Any,
    max_quote_age_minutes: Optional[float] = None,
    decision_timestamp_override_utc: Any = None,
) -> str:
    """Check a quote independently of model evidence. QUOTE_TIMING_OK is not a model validation."""
    sched = parse_utc(scheduled_start_utc)
    quote = parse_utc(quote_timestamp_utc)
    observed = parse_utc(observation_timestamp_utc)
    if price_regime not in HORIZON_MAX_STALENESS_MINUTES:
        return "UNKNOWN_HORIZON_REJECTED"
    if sched is None:
        return "UNVERIFIED_SCHEDULE_TIMING"
    if quote is not None and quote >= sched:
        return "POST_START_QUOTE_REJECTED"
    if observed is not None and observed >= sched:
        return "LATE_OBSERVATION_REJECTED"
    missing = {
        "SPORTSBOOK_OPEN_SIM": "UNVERIFIED_OPEN_TIMING",
        "SPORTSBOOK_CLOSE_SIM": "UNVERIFIED_CLOSE_TIMING",
    }.get(price_regime, "UNVERIFIED_QUOTE_TIMING")
    if quote is None:
        return missing
    decision = compute_decision_timestamp(
        price_regime=price_regime, scheduled_start_utc=sched, quote_timestamp_utc=quote,
    )
    if decision is None or decision >= sched:
        return "INVALID_DECISION_REJECTED"
    if decision_timestamp_override_utc is not None and parse_utc(decision_timestamp_override_utc) != decision:
        return "INVALID_DECISION_REJECTED"
    if quote > decision:
        return "POST_DECISION_QUOTE_REJECTED"
    if observed is not None:
        if observed < quote:
            return "INVALID_OBSERVATION_REJECTED"
        if observed > decision:
            return "LATE_OBSERVATION_REJECTED"
    # Snapshot decisions occur at the quote, but pregame/close benchmark quotes
    # still have to be fresh relative to game start. Never round before comparing.
    reference = sched if price_regime in ("SPORTSBOOK_CLOSE_SIM", "CONSENSUS_DLAB_PREGAME") else decision
    limit = HORIZON_MAX_STALENESS_MINUTES[price_regime]
    if max_quote_age_minutes is not None:
        try:
            custom_limit = float(max_quote_age_minutes)
        except (ValueError, TypeError, OverflowError):
            return "INVALID_STALENESS_LIMIT_REJECTED"
        if not math.isfinite(custom_limit) or custom_limit < 0:
            return "INVALID_STALENESS_LIMIT_REJECTED"
        limit = min(custom_limit, limit)
    if reference - quote > timedelta(minutes=limit):
        return "STALE_QUOTE_EXCLUDED"
    return "QUOTE_TIMING_OK" if observed is not None else missing


def validate_decision_time(
    *,
    sport: str,
    game_id: str,
    model_version: str,
    price_regime: str,
    quote_source: str,
    scheduled_start_utc: Any,
    quote_timestamp_utc: Any,
    observation_timestamp_utc: Any = None,
    revision_tag: str = "",
    train_label_cutoff_utc: Any = None,
    max_feature_availability_utc: Any = None,
    calibration_cutoff_utc: Any = None,
    data_release_id: str = "",
    uses_closing_odds_input: bool = False,
    uses_opening_odds_input: bool = False,
    opening_input_timestamp_utc: Any = None,
    same_day_feature_unverified: bool = False,
    feature_timing_unverified_reason: Optional[str] = None,
    data_revised_after_decision: bool = False,
    max_quote_age_minutes: Optional[float] = None,
    decision_timestamp_override_utc: Any = None,
) -> DecisionTimeRecord:
    """Check independent quote and model timestamps. A missing field cannot certify another."""
    sched_dt = parse_utc(scheduled_start_utc)
    quote_dt = parse_utc(quote_timestamp_utc)
    obs_dt = parse_utc(observation_timestamp_utc)
    train_dt = parse_utc(train_label_cutoff_utc)
    feat_dt = parse_utc(max_feature_availability_utc)
    cal_dt = parse_utc(calibration_cutoff_utc)
    opening_dt = parse_utc(opening_input_timestamp_utc)

    dec_dt = compute_decision_timestamp(
        price_regime=price_regime,
        scheduled_start_utc=sched_dt,
        quote_timestamp_utc=quote_dt,
    )
    quote_status = classify_quote_timing(
        price_regime=price_regime, scheduled_start_utc=sched_dt, quote_timestamp_utc=quote_dt,
        observation_timestamp_utc=obs_dt, max_quote_age_minutes=max_quote_age_minutes,
        decision_timestamp_override_utc=decision_timestamp_override_utc,
    )

    mbs: Optional[float] = None
    if sched_dt is not None and quote_dt is not None:
        mbs = round((sched_dt - quote_dt).total_seconds() / 60.0, 2)

    q_age: Optional[float] = None
    if dec_dt is not None and quote_dt is not None:
        q_age = round((dec_dt - quote_dt).total_seconds() / 60.0, 2)

    def _rec(cls: str, valid: bool, reason: Optional[str] = None) -> DecisionTimeRecord:
        return DecisionTimeRecord(
            sport=sport,
            game_id=str(game_id),
            model_version=model_version,
            price_regime=price_regime,
            quote_source=quote_source,
            quote_timestamp_utc=iso_utc(quote_dt),
            observation_timestamp_utc=iso_utc(obs_dt),
            revision_tag=revision_tag,
            scheduled_start_utc=iso_utc(sched_dt),
            decision_timestamp_utc=iso_utc(dec_dt),
            train_label_cutoff_utc=iso_utc(train_dt),
            max_feature_availability_utc=iso_utc(feat_dt),
            calibration_cutoff_utc=iso_utc(cal_dt),
            data_release_id=data_release_id,
            quote_age_minutes=q_age,
            minutes_before_start=mbs,
            timing_classification=cls,
            validated_for_profitability=valid,
            rejection_reason=reason,
            opening_input_timestamp_utc=iso_utc(opening_dt),
        )

    # An earlier consensus snapshot cannot establish that the closing line was known.
    if uses_closing_odds_input and price_regime != "SPORTSBOOK_CLOSE_SIM":
        return _rec(
            "CLOSING_INPUT_CONTAMINATION_REJECTED",
            False,
            f"Model {model_version} consumes closing market input; forbidden at earlier horizon {price_regime}",
        )

    if quote_status != "QUOTE_TIMING_OK" and not quote_status.startswith("UNVERIFIED_"):
        return _rec(quote_status, False, f"{quote_status} for {price_regime}")

    # Always reject known future information, even in a descriptive benchmark.
    # Kickoff is only an upper bound when a snapshot timestamp is unavailable.
    upper = dec_dt or sched_dt
    if upper is not None:
        for name, cutoff in (("training", train_dt), ("calibration", cal_dt)):
            if cutoff is not None and cutoff >= upper:
                return _rec(
                    "LATER_TRAINED_WEIGHTS_REJECTED", False,
                    f"{name} cutoff ({iso_utc(cutoff)}) must precede {iso_utc(upper)}",
                )
        for name, available in (("feature", feat_dt), ("opening input", opening_dt)):
            if available is not None and (available > upper or available == sched_dt):
                return _rec(
                    "FEATURE_AFTER_DECISION_REJECTED", False,
                    f"{name} ({iso_utc(available)}) outside pregame limit {iso_utc(upper)}",
                )

    if same_day_feature_unverified:
        return _rec(
            "SAME_DAY_ORDERING_VIOLATION",
            False,
            "Feature relies on same-day games without verified completion timestamp < decision_timestamp_utc",
        )

    if data_revised_after_decision:
        return _rec(
            "REVISED_DATA_UNVERIFIED",
            False,
            f"Input dataset ({revision_tag}) was revised after decision_timestamp_utc without immutable as-of snapshot",
        )

    if quote_status != "QUOTE_TIMING_OK":
        return _rec(quote_status, False, "Missing or invalid quote, observation or schedule timestamp")

    if feature_timing_unverified_reason:
        return _rec(
            "UNVERIFIED_FEATURE_TIMING",
            False,
            feature_timing_unverified_reason,
        )

    if uses_opening_odds_input and opening_dt is None:
        return _rec(
            "UNVERIFIED_FEATURE_TIMING",
            False,
            f"Model {model_version} consumes undated opening odds; cannot prove opening odds existed by {price_regime}",
        )

    missing = [name for name, dt in (
        ("train_label_cutoff_utc", train_dt),
        ("max_feature_availability_utc", feat_dt),
        ("calibration_cutoff_utc", cal_dt),
    ) if dt is None]
    if missing:
        return _rec("UNVERIFIED_FEATURE_TIMING", False, "Missing or invalid " + ", ".join(missing))

    if price_regime == "SPORTSBOOK_CLOSE_SIM":
        return _rec("VERIFIED_PREGAME_CLOSE_SIM", True, None)

    return _rec("VERIFIED_DECISION_TIME", True, None)
