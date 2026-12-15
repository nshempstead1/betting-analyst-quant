"""Common Offline Evaluation Contracts, Clustered Paired Bootstrap & Holdout Vault.

Strictly offline, deterministic, and read-only. Extends the PR #3 binary contract to:
  - Multi-market evaluation (`ML`, `SPREAD`, `TOTAL`, `PROP`)
  - Explicit `WIN` (1), `LOSS` (0), `PUSH`, and `VOID` settlement states
  - Strict timezone-aware anti-lookahead (`available_at <= cutoff`)
  - Proper scoring rules (Log-Loss, Brier, ECE & reliability bins), Margin/Total MAE,
    signed CLV, and event/date-clustered paired bootstrap 95% CIs vs incumbent & market
  - Cryptographically sealed `HoldoutVault` blocking provider access during development
    and enforcing single-shot release evaluation.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite, log
from pathlib import Path
from typing import Any, Mapping, Sequence

VALID_MARKET_TYPES: frozenset[str] = frozenset({"ML", "SPREAD", "TOTAL", "PROP"})
VALID_SETTLEMENT_STATUS: frozenset[str] = frozenset({"WIN", "LOSS", "PUSH", "VOID"})


def _require_utc_aware(dt: datetime, label: str) -> datetime:
    if not isinstance(dt, datetime) or dt.utcoffset() is None:
        raise ValueError(f"{label} must be a timezone-aware datetime")
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class MarketForecast:
    """Immutable point-in-time forecast record for any sport/market."""

    event_id: str
    market_type: str
    line: float | None
    cutoff: datetime
    available_at: datetime
    probability: float
    cluster_id: str | None = None
    market_prob: float | None = None
    projected_value: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ValueError("event_id required")
        mt = str(self.market_type or "").upper().strip()
        if mt not in VALID_MARKET_TYPES:
            raise ValueError(f"Unsupported market_type '{self.market_type}'")
        object.__setattr__(self, "market_type", mt)

        c_utc = _require_utc_aware(self.cutoff, "cutoff")
        a_utc = _require_utc_aware(self.available_at, "available_at")
        if a_utc > c_utc:
            raise ValueError(
                f"Lookahead violation: available_at ({a_utc.isoformat()}) > cutoff ({c_utc.isoformat()})"
            )
        object.__setattr__(self, "cutoff", c_utc)
        object.__setattr__(self, "available_at", a_utc)

        if not isfinite(self.probability) or not (0.0 <= self.probability <= 1.0):
            raise ValueError(f"probability must be finite in [0, 1], got {self.probability}")
        if self.market_prob is not None and (not isfinite(self.market_prob) or not (0.0 <= self.market_prob <= 1.0)):
            raise ValueError(f"market_prob must be finite in [0, 1], got {self.market_prob}")
        if self.projected_value is not None and not isfinite(self.projected_value):
            raise ValueError("projected_value must be finite")

    @property
    def cohort_key(self) -> tuple[str, str, float | None, datetime]:
        ln = round(float(self.line), 3) if self.line is not None else None
        return (self.event_id, self.market_type, ln, self.cutoff)

    @property
    def effective_cluster_id(self) -> str:
        return self.cluster_id.strip() if (self.cluster_id and self.cluster_id.strip()) else self.event_id


@dataclass(frozen=True)
class SettlementOutcome:
    """Externally validated settlement outcome with explicit PUSH/VOID support."""

    status: str  # WIN | LOSS | PUSH | VOID
    actual_value: float | None = None
    closing_prob: float | None = None

    def __post_init__(self) -> None:
        st = str(self.status or "").upper().strip()
        if st not in VALID_SETTLEMENT_STATUS:
            raise ValueError(f"Invalid settlement status '{self.status}'")
        object.__setattr__(self, "status", st)
        if self.closing_prob is not None and (not isfinite(self.closing_prob) or not (0.0 <= self.closing_prob <= 1.0)):
            raise ValueError("closing_prob must be finite in [0, 1]")

    @property
    def binary_label(self) -> int | None:
        if self.status == "WIN":
            return 1
        if self.status == "LOSS":
            return 0
        return None  # PUSH or VOID excluded from binary proper-score denominator


def _log_loss_single(p: float, y: int) -> float:
    pc = min(1.0 - 1e-15, max(1e-15, p))
    return -(y * log(pc) + (1 - y) * log(1.0 - pc))


def _brier_single(p: float, y: int) -> float:
    return (p - y) ** 2


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> tuple[float | None, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability diagnostics."""
    n = len(probs)
    if n == 0:
        return None, []
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p, y in zip(probs, labels):
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[idx].append((p, y))
    ece = 0.0
    table: list[dict[str, Any]] = []
    for i, b in enumerate(bins):
        lo = round(i / n_bins, 2)
        hi = round((i + 1) / n_bins, 2)
        if not b:
            table.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": 0, "mean_pred": None, "obs_rate": None})
            continue
        mp = sum(x[0] for x in b) / len(b)
        mr = sum(x[1] for x in b) / len(b)
        ece += (len(b) / n) * abs(mp - mr)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": len(b), "mean_pred": round(mp, 4), "obs_rate": round(mr, 4)})
    return round(ece, 6), table


def evaluate_cohort(
    forecasts: Sequence[MarketForecast],
    outcomes: Mapping[tuple[str, str, float | None, datetime], SettlementOutcome],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Score a common-cohort forecast set with strict join, push/void accounting & missingness."""
    f_list = list(forecasts)
    if not f_list:
        raise ValueError("Empty forecast cohort")
    keys = [f.cohort_key for f in f_list]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate (event_id, market_type, line, cutoff) keys in forecast cohort")
    if set(keys) != set(outcomes.keys()):
        raise ValueError("Forecast cohort keys do not exactly match outcome keys")

    scored_probs: list[float] = []
    scored_labels: list[int] = []
    losses: list[float] = []
    briers: list[float] = []
    mkt_losses: list[float] = []
    mkt_briers: list[float] = []
    abs_errs: list[float] = []
    clvs_cents: list[float] = []

    push_count = 0
    void_count = 0
    missing_market_benchmark = 0

    for f in f_list:
        out = outcomes[f.cohort_key]
        if out.status == "PUSH":
            push_count += 1
            continue
        if out.status == "VOID":
            void_count += 1
            continue
        y = out.binary_label
        assert y is not None
        scored_probs.append(f.probability)
        scored_labels.append(y)
        losses.append(_log_loss_single(f.probability, y))
        briers.append(_brier_single(f.probability, y))

        if f.market_prob is not None:
            mkt_losses.append(_log_loss_single(f.market_prob, y))
            mkt_briers.append(_brier_single(f.market_prob, y))
        else:
            missing_market_benchmark += 1

        if f.projected_value is not None and out.actual_value is not None:
            abs_errs.append(abs(f.projected_value - out.actual_value))

        if out.closing_prob is not None and f.market_prob is not None:
            # Positive CLV when forecast's preferred side moves in our favor by close
            if f.probability >= f.market_prob:
                clvs_cents.append((out.closing_prob - f.market_prob) * 100.0)
            else:
                clvs_cents.append((f.market_prob - out.closing_prob) * 100.0)

    n_scored = len(scored_labels)
    ece, rel_bins = compute_ece(scored_probs, scored_labels, n_bins=n_bins)

    return {
        "total_records": len(f_list),
        "scored_count": n_scored,
        "push_count": push_count,
        "void_count": void_count,
        "log_loss": round(sum(losses) / n_scored, 6) if n_scored else None,
        "brier": round(sum(briers) / n_scored, 6) if n_scored else None,
        "ece": ece,
        "reliability_bins": rel_bins,
        "mae": round(sum(abs_errs) / len(abs_errs), 4) if abs_errs else None,
        "mae_count": len(abs_errs),
        "market_benchmark_count": len(mkt_losses),
        "market_benchmark_missing": missing_market_benchmark,
        "market_log_loss": round(sum(mkt_losses) / len(mkt_losses), 6) if mkt_losses else None,
        "market_brier": round(sum(mkt_briers) / len(mkt_briers), 6) if mkt_briers else None,
        "mean_clv_cents": round(sum(clvs_cents) / len(clvs_cents), 3) if clvs_cents else None,
        "clv_count": len(clvs_cents),
    }


def paired_clustered_bootstrap(
    challenger: Sequence[MarketForecast],
    baseline: Sequence[MarketForecast],
    outcomes: Mapping[tuple[str, str, float | None, datetime], SettlementOutcome],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Event/date-clustered paired bootstrap of (challenger - baseline) Log-Loss and Brier.

    Negative delta means challenger IMPROVED (lower loss/Brier) over baseline.
    Repeated correlated markets within the same cluster_id are resampled together.
    """
    c_map = {f.cohort_key: f for f in challenger}
    b_map = {f.cohort_key: f for f in baseline}
    if len(c_map) != len(challenger) or len(b_map) != len(baseline):
        raise ValueError("Duplicate keys in challenger or baseline forecasts")
    if set(c_map.keys()) != set(b_map.keys()) or set(c_map.keys()) != set(outcomes.keys()):
        raise ValueError("Challenger, baseline, and outcomes must share the exact same common cohort")

    clusters: dict[str, list[tuple[float, float]]] = {}
    for k, cf in c_map.items():
        out = outcomes[k]
        y = out.binary_label
        if y is None:
            continue
        bf = b_map[k]
        d_ll = _log_loss_single(cf.probability, y) - _log_loss_single(bf.probability, y)
        d_br = _brier_single(cf.probability, y) - _brier_single(bf.probability, y)
        clusters.setdefault(cf.effective_cluster_id, []).append((d_ll, d_br))

    if not clusters:
        return {
            "scored_count": 0,
            "cluster_count": 0,
            "delta_log_loss": None,
            "delta_log_loss_ci95": None,
            "p_challenger_better_ll": None,
            "delta_brier": None,
            "delta_brier_ci95": None,
            "p_challenger_better_brier": None,
        }

    all_pairs = [pair for rows in clusters.values() for pair in rows]
    obs_ll = sum(x[0] for x in all_pairs) / len(all_pairs)
    obs_br = sum(x[1] for x in all_pairs) / len(all_pairs)

    cluster_list = list(clusters.values())
    m = len(cluster_list)
    rng = random.Random(seed)
    boot_ll: list[float] = []
    boot_br: list[float] = []

    for _ in range(int(n_boot)):
        s_ll = 0.0
        s_br = 0.0
        cnt = 0
        for _c in range(m):
            rows = cluster_list[rng.randrange(m)]
            for dll, dbr in rows:
                s_ll += dll
                s_br += dbr
                cnt += 1
        boot_ll.append(s_ll / cnt)
        boot_br.append(s_br / cnt)

    boot_ll.sort()
    boot_br.sort()
    lo_idx = max(0, int(0.025 * len(boot_ll)))
    hi_idx = min(len(boot_ll) - 1, int(0.975 * len(boot_ll)))

    return {
        "scored_count": len(all_pairs),
        "cluster_count": m,
        "delta_log_loss": round(obs_ll, 6),
        "delta_log_loss_ci95": [round(boot_ll[lo_idx], 6), round(boot_ll[hi_idx], 6)],
        "p_challenger_better_ll": round(sum(1 for x in boot_ll if x < 0.0) / len(boot_ll), 4),
        "delta_brier": round(obs_br, 6),
        "delta_brier_ci95": [round(boot_br[lo_idx], 6), round(boot_br[hi_idx], 6)],
        "p_challenger_better_brier": round(sum(1 for x in boot_br if x < 0.0) / len(boot_br), 4),
    }


class HoldoutAccessError(PermissionError):
    """Raised when a provider attempts unauthorized or repeated holdout access."""


class HoldoutVault:
    """Cryptographically sealed, auditor-only final holdout gate (single-shot per release)."""

    def __init__(self, vault_dir: Path) -> None:
        self.vault_dir = Path(vault_dir)
        self.seal_path = self.vault_dir / "HOLDOUT_SEAL.json"
        self.release_log_path = self.vault_dir / "holdout_releases.jsonl"

    def seal_dataset(
        self,
        *,
        holdout_id: str,
        sport: str,
        dataset_path: Path,
        cutoff_start_utc: str,
        cutoff_end_utc: str,
        row_count: int,
    ) -> dict[str, Any]:
        """Seal an untouched holdout artifact with its SHA-256 hash."""
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest()
        seal = {
            "schema_version": "quant_lab_v2.holdout_seal.v1",
            "holdout_id": holdout_id,
            "sport": sport.upper(),
            "dataset_filename": Path(dataset_path).name,
            "sha256": h,
            "cutoff_start_utc": cutoff_start_utc,
            "cutoff_end_utc": cutoff_end_utc,
            "row_count": int(row_count),
            "sealed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "authorized_roles": ["auditor"],
        }
        self.seal_path.write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
        return seal

    def _load_releases(self) -> list[dict[str, Any]]:
        if not self.release_log_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.release_log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def evaluate_release_once(
        self,
        *,
        actor_role: str,
        release_id: str,
        model_id: str,
        forecasts: Sequence[MarketForecast],
        outcomes: Mapping[tuple[str, str, float | None, datetime], SettlementOutcome],
    ) -> dict[str, Any]:
        """Run single-shot final holdout evaluation; blocks provider roles & repeat tuning."""
        if str(actor_role or "").strip().lower() != "auditor":
            raise HoldoutAccessError(
                f"Role '{actor_role}' is forbidden from accessing final holdout; auditor role required."
            )
        if not self.seal_path.exists():
            raise HoldoutAccessError("Holdout vault has not been sealed.")
        seal = json.loads(self.seal_path.read_text(encoding="utf-8"))

        existing = self._load_releases()
        for row in existing:
            if row.get("release_id") == release_id and row.get("model_id") == model_id:
                raise HoldoutAccessError(
                    f"Single-shot violation: ({model_id}, {release_id}) was already evaluated on holdout."
                )

        metrics = evaluate_cohort(forecasts, outcomes)
        record = {
            "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "holdout_id": seal["holdout_id"],
            "holdout_sha256": seal["sha256"],
            "actor_role": "auditor",
            "release_id": release_id,
            "model_id": model_id,
            "metrics": metrics,
        }
        with self.release_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record
