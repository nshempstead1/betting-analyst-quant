"""Auditable Decision-Time & Pricing-Time Integrity Contract (`REPLAY-2025-02`).

Every historical replay row (game x model x horizon) MUST pass through this contract
so that quote timing, feature availability, training cutoffs, staleness limits,
same-day ordering, data revisions, and closing-input contamination are explicitly
recorded and enforced.

Timing Classifications:
- `VERIFIED_DECISION_TIME`: Exact quote timestamp <= decision_timestamp_utc <= scheduled_start_utc,
  quote age within horizon staleness limit, train_label_cutoff_utc < decision_timestamp_utc,
  max_feature_availability_utc <= decision_timestamp_utc, no post-decision revision,
  no closing-input contamination, no same-day ordering violation. Eligible for validated metrics.
- `VERIFIED_PREGAME_CLOSE_SIM`: Closing sportsbook benchmark where decision_timestamp_utc == scheduled_start_utc
  (or quote_ts <= scheduled_start_utc) and all features/weights strictly pre-date tipoff/kickoff.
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


def parse_utc(ts: Any) -> Optional[datetime]:
    """Parse ISO-8601 string or datetime to UTC-aware datetime; return None if missing/invalid."""
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts.astimezone(timezone.utc) if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    s = str(ts).strip()
    if not s or s.lower() in ("none", "nan", "nat", "null"):
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def iso_utc(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_decision_timestamp(
    *,
    price_regime: str,
    scheduled_start_utc: Optional[datetime],
    quote_timestamp_utc: Optional[datetime],
) -> Optional[datetime]:
    """Derive canonical UTC decision timestamp for a horizon."""
    if scheduled_start_utc is None:
        return quote_timestamp_utc
    if price_regime in HORIZON_LEAD_MINUTES:
        lead = HORIZON_LEAD_MINUTES[price_regime]
        if lead > 0:
            return scheduled_start_utc - timedelta(minutes=lead)
        return scheduled_start_utc
    # Opening horizon: decision happens at exact opening quote timestamp if observed, else unknown (None)
    if price_regime == "SPORTSBOOK_OPEN_SIM":
        return quote_timestamp_utc
    return quote_timestamp_utc or scheduled_start_utc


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
    revision_tag: str = "immutable_as_of",
    train_label_cutoff_utc: Any = None,
    max_feature_availability_utc: Any = None,
    calibration_cutoff_utc: Any = None,
    data_release_id: str = "raw_v2_20261223T123039Z_814111",
    uses_closing_odds_input: bool = False,
    uses_opening_odds_input: bool = False,
    same_day_feature_unverified: bool = False,
    feature_timing_unverified_reason: Optional[str] = None,
    data_revised_after_decision: bool = False,
    max_quote_age_minutes: Optional[float] = None,
    decision_timestamp_override_utc: Any = None,
) -> DecisionTimeRecord:
    """Validate and classify a single (game, model, horizon) evaluation point.

    Enforces all 7 REPLAY-2025-02 integrity checks in strict priority order.
    """
    sched_dt = parse_utc(scheduled_start_utc)
    quote_dt = parse_utc(quote_timestamp_utc)
    obs_dt = parse_utc(observation_timestamp_utc) or quote_dt
    train_dt = parse_utc(train_label_cutoff_utc)
    feat_dt = parse_utc(max_feature_availability_utc)
    cal_dt = parse_utc(calibration_cutoff_utc) or train_dt

    dec_dt = parse_utc(decision_timestamp_override_utc) or compute_decision_timestamp(
        price_regime=price_regime,
        scheduled_start_utc=sched_dt,
        quote_timestamp_utc=quote_dt,
    )

    mbs: Optional[float] = None
    if sched_dt is not None and quote_dt is not None:
        mbs = round((sched_dt - quote_dt).total_seconds() / 60.0, 2)

    q_age: Optional[float] = None
    if dec_dt is not None and quote_dt is not None:
        q_age = round((dec_dt - quote_dt).total_seconds() / 60.0, 2)

    staleness_limit = (
        float(max_quote_age_minutes)
        if max_quote_age_minutes is not None
        else HORIZON_MAX_STALENESS_MINUTES.get(price_regime, 60.0)
    )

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
        )

    # 1. Closing-input contamination: model using closing odds CANNOT be evaluated on any earlier horizon.
    is_close_regime = price_regime in ("SPORTSBOOK_CLOSE_SIM", "CONSENSUS_DLAB_PREGAME")
    if uses_closing_odds_input and not is_close_regime:
        return _rec(
            "CLOSING_INPUT_CONTAMINATION_REJECTED",
            False,
            f"Model {model_version} consumes closing market input; forbidden at earlier horizon {price_regime}",
        )

    # 2. Post-start quote check (quote must strictly precede scheduled start for pregame horizons).
    if sched_dt is not None and quote_dt is not None and price_regime != "SPORTSBOOK_CLOSE_SIM":
        if quote_dt >= sched_dt:
            return _rec(
                "POST_START_QUOTE_REJECTED",
                False,
                f"quote_timestamp_utc ({iso_utc(quote_dt)}) >= scheduled_start_utc ({iso_utc(sched_dt)})",
            )

    # 3. Missing opening quote timestamp -> UNVERIFIED_OPEN_TIMING (descriptive only, NEVER validated profitability).
    if price_regime == "SPORTSBOOK_OPEN_SIM" and quote_dt is None:
        # Still check fatal weight/closing leakage before classifying as descriptive UNVERIFIED_OPEN_TIMING
        ref_dt = sched_dt
        if train_dt is not None and ref_dt is not None and train_dt >= ref_dt:
            return _rec(
                "LATER_TRAINED_WEIGHTS_REJECTED",
                False,
                f"train_label_cutoff_utc ({iso_utc(train_dt)}) >= scheduled_start_utc ({iso_utc(ref_dt)})",
            )
        return _rec(
            "UNVERIFIED_OPEN_TIMING",
            False,
            "Historical sportsbook open quote lacks observed publication timestamp; descriptive simulation only (excluded from validated profitability)",
        )

    # 4. Later-trained weights or post-decision calibration cutoff -> REJECTED.
    if dec_dt is not None:
        if train_dt is not None and train_dt >= dec_dt:
            return _rec(
                "LATER_TRAINED_WEIGHTS_REJECTED",
                False,
                f"train_label_cutoff_utc ({iso_utc(train_dt)}) >= decision_timestamp_utc ({iso_utc(dec_dt)})",
            )
        if cal_dt is not None and cal_dt >= dec_dt:
            return _rec(
                "LATER_TRAINED_WEIGHTS_REJECTED",
                False,
                f"calibration_cutoff_utc ({iso_utc(cal_dt)}) >= decision_timestamp_utc ({iso_utc(dec_dt)})",
            )

    # 5. Later features -> REJECTED.
    if dec_dt is not None and feat_dt is not None and feat_dt > dec_dt:
        return _rec(
            "FEATURE_AFTER_DECISION_REJECTED",
            False,
            f"max_feature_availability_utc ({iso_utc(feat_dt)}) > decision_timestamp_utc ({iso_utc(dec_dt)})",
        )

    # 6. Same-day ordering violation -> REJECTED.
    if same_day_feature_unverified:
        return _rec(
            "SAME_DAY_ORDERING_VIOLATION",
            False,
            "Feature relies on same-day games without verified completion timestamp < decision_timestamp_utc",
        )

    # 7. Data revised after decision time -> UNVERIFIED.
    if data_revised_after_decision:
        return _rec(
            "REVISED_DATA_UNVERIFIED",
            False,
            f"Input dataset ({revision_tag}) was revised after decision_timestamp_utc without immutable as-of snapshot",
        )

    # 8. Unverified feature publication timestamp (e.g., 2025 nflverse_injuries date_modified=NULL, or opening-odds input at earlier horizon).
    if feature_timing_unverified_reason:
        return _rec(
            "UNVERIFIED_FEATURE_TIMING",
            False,
            feature_timing_unverified_reason,
        )

    # If model consumes opening-odds input whose publication timestamp isn't verified before decision_ts at an early horizon
    if uses_opening_odds_input and price_regime in ("CONSENSUS_DLAB_T24H", "CONSENSUS_DLAB_T6H"):
        return _rec(
            "UNVERIFIED_FEATURE_TIMING",
            False,
            f"Model {model_version} consumes undated opening odds; cannot prove opening odds existed by {price_regime}",
        )

    # 9. Stale quote check on fixed timestamped horizons (quote must be <= dec_dt and within staleness_limit).
    if price_regime != "SPORTSBOOK_CLOSE_SIM" and q_age is not None:
        if q_age < -1e-6:
            return _rec(
                "POST_DECISION_QUOTE_REJECTED",
                False,
                f"quote_timestamp_utc ({iso_utc(quote_dt)}) is after decision_timestamp_utc ({iso_utc(dec_dt)})",
            )
        if q_age > staleness_limit:
            return _rec(
                "STALE_QUOTE_EXCLUDED",
                False,
                f"Quote age {q_age:.1f}m exceeds horizon limit {staleness_limit:.1f}m (last-known tick != executable quote)",
            )

    if price_regime == "SPORTSBOOK_CLOSE_SIM":
        return _rec("VERIFIED_PREGAME_CLOSE_SIM", True, None)

    return _rec("VERIFIED_DECISION_TIME", True, None)
