"""Shared offline research metadata and binary forecast evaluation.

No outcome generation, order logic, external services, or production imports.
"""
from dataclasses import dataclass
from datetime import datetime
from math import isfinite, log

PROVIDERS = ("openai", "claude", "gemini")
SPORTS = ("NFL", "NCAAF", "NCAAB", "NBA", "NHL")
FAMILIES = tuple((p, s) for p in PROVIDERS for s in SPORTS)


def _utc_aware(value):
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("timezone-aware timestamp required")
    return value


@dataclass(frozen=True)
class Experiment:
    provider: str
    sport: str
    version: str
    code_hash: str
    data_hash: str
    config_hash: str
    split_id: str
    hypothesis: str

    def __post_init__(self):
        if (self.provider, self.sport) not in FAMILIES:
            raise ValueError("unknown provider/sport")
        for field in ("version", "code_hash", "data_hash", "config_hash",
                      "split_id", "hypothesis"):
            if not isinstance(getattr(self, field), str) or not getattr(self, field).strip():
                raise ValueError("missing " + field)


@dataclass(frozen=True)
class Forecast:
    event_id: str
    cutoff: datetime
    available_at: datetime
    probability: float

    def __post_init__(self):
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ValueError("event ID required")
        if _utc_aware(self.available_at) > _utc_aware(self.cutoff):
            raise ValueError("future information")
        if not isfinite(self.probability) or not 0 <= self.probability <= 1:
            raise ValueError("invalid probability")


def evaluate_binary(forecasts, outcomes):
    """Evaluate a supplied offline binary cohort; reject incomplete joins.

    Outcomes are externally validated labels keyed by (event_id, cutoff).
    Void/push handling and protected holdout access are future integrations.
    """
    forecasts = tuple(forecasts)
    keys = [(f.event_id, f.cutoff) for f in forecasts]
    if not keys or len(set(keys)) != len(keys) or set(keys) != set(outcomes):
        raise ValueError("empty, duplicate or mismatched cohort")
    if any(type(outcomes[k]) is not int or outcomes[k] not in (0, 1) for k in keys):
        raise ValueError("binary integer labels required")
    brier = loss = 0.0
    for f, k in zip(forecasts, keys):
        y = outcomes[k]
        p = min(1 - 1e-15, max(1e-15, f.probability))
        brier += (f.probability - y) ** 2
        loss -= y * log(p) + (1 - y) * log(1 - p)
    return {"count": len(keys), "brier": brier / len(keys), "log_loss": loss / len(keys)}
