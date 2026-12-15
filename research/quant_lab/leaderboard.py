"""Common-Cohort Multi-Provider Leaderboard & Dev-Fold Meta-Ensemble Scorer (Offline).

Compares Gemini, Claude, and OpenAI models fairly across NFL, NCAAB, NBA, and NHL
only on identical `(event_id, market_type, line, cutoff)` cohorts. Computes:
  - Per-sport ranking by dev Log-Loss, Brier, ECE, and paired delta vs incumbent/market
  - Strictly dev-fold-fitted stacked probability ensemble (log-odds linear pool) with
    explicit inter-provider disagreement standard deviation; NEVER fits on final holdout.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from research.quant_lab.evaluator import MarketForecast, SettlementOutcome, evaluate_cohort
from research.quant_lab.registry import ExperimentRegistry
from research.quant_lab.workspace_guard import PROVIDERS, SPORTS


def build_leaderboard_from_registry(
    registry: ExperimentRegistry,
    *,
    split_id: str | None = None,
) -> dict[str, Any]:
    """Build deterministic common-cohort leaderboard grouped by sport & split_id."""
    latest = registry.latest_by_id()
    by_sport: dict[str, list[dict[str, Any]]] = {sp: [] for sp in SPORTS}

    for exp in latest.values():
        if split_id and exp.get("split_id") != split_id:
            continue
        dm = exp.get("dev_metrics")
        if not isinstance(dm, dict) or dm.get("log_loss") is None:
            continue
        sp = exp["sport"]
        p_inc = exp.get("paired_vs_incumbent") or {}
        p_mkt = exp.get("paired_vs_market") or {}
        by_sport.setdefault(sp, []).append(
            {
                "experiment_id": exp["experiment_id"],
                "provider": exp["provider"],
                "sport": sp,
                "version": exp["version"],
                "split_id": exp["split_id"],
                "status": exp["status"],
                "scored_count": dm.get("scored_count"),
                "log_loss": dm.get("log_loss"),
                "brier": dm.get("brier"),
                "ece": dm.get("ece"),
                "mae": dm.get("mae"),
                "mean_clv_cents": dm.get("mean_clv_cents"),
                "delta_ll_vs_incumbent": p_inc.get("delta_log_loss"),
                "p_better_incumbent": p_inc.get("p_challenger_better_ll"),
                "delta_ll_vs_market": p_mkt.get("delta_log_loss"),
                "p_better_market": p_mkt.get("p_challenger_better_ll"),
                "reviewer": (exp.get("review") or {}).get("reviewer"),
                "code_hash": exp.get("code_hash"),
                "data_hash": exp.get("data_hash"),
                "config_hash": exp.get("config_hash"),
            }
        )

    for sp, rows in by_sport.items():
        rows.sort(key=lambda r: (r["log_loss"], r["brier"] if r["brier"] is not None else 9.9))
        for i, row in enumerate(rows, start=1):
            row["rank"] = i

    coverage_matrix = {
        f"{p}:{s}": sum(1 for r in by_sport.get(s, []) if r["provider"] == p)
        for p in PROVIDERS
        for s in SPORTS
    }

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split_filter": split_id,
        "coverage_matrix": coverage_matrix,
        "by_sport": by_sport,
    }


def _logit(p: float) -> float:
    pc = min(1.0 - 1e-6, max(1e-6, p))
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def combine_provider_ensemble(
    provider_forecasts: Mapping[str, Sequence[MarketForecast]],
    outcomes: Mapping[tuple[str, str, float | None, datetime], SettlementOutcome],
    *,
    weights: Mapping[str, float] | None = None,
    cohort_phase: str = "dev",
) -> dict[str, Any]:
    """Combine multiple provider forecasts on an identical cohort into a log-odds ensemble.

    Reports ensemble proper scores PLUS inter-provider disagreement statistics.
    Refuses weight optimization when `cohort_phase == 'holdout'` (weights must be fixed from dev).
    """
    provs = sorted(provider_forecasts.keys())
    if len(provs) < 2:
        raise ValueError("Ensemble requires at least 2 providers")
    if cohort_phase.lower() == "holdout" and weights is None:
        raise PermissionError("Cannot fit/infer ensemble weights on holdout; pass fixed dev weights")

    by_prov_map: dict[str, dict[tuple[str, str, float | None, datetime], MarketForecast]] = {}
    common_keys: set[tuple[str, str, float | None, datetime]] | None = None
    for p in provs:
        mp = {f.cohort_key: f for f in provider_forecasts[p]}
        if len(mp) != len(provider_forecasts[p]):
            raise ValueError(f"Duplicate keys in provider '{p}' forecasts")
        by_prov_map[p] = mp
        common_keys = set(mp.keys()) if common_keys is None else (common_keys & set(mp.keys()))

    assert common_keys is not None
    if not common_keys or common_keys != set(outcomes.keys()):
        raise ValueError("All providers and outcomes must share the exact same common cohort")

    if weights is None:
        eff_w = {p: 1.0 / len(provs) for p in provs}
    else:
        w_sum = sum(float(weights.get(p, 0.0)) for p in provs)
        if w_sum <= 0.0:
            raise ValueError("Ensemble weights must sum to > 0")
        eff_w = {p: float(weights.get(p, 0.0)) / w_sum for p in provs}

    ens_forecasts: list[MarketForecast] = []
    disagreements: list[float] = []
    for k in sorted(common_keys):
        probs = [by_prov_map[p][k].probability for p in provs]
        mean_p = sum(probs) / len(probs)
        sd_p = math.sqrt(sum((x - mean_p) ** 2 for x in probs) / len(probs))
        disagreements.append(sd_p)

        lo_mix = sum(eff_w[p] * _logit(by_prov_map[p][k].probability) for p in provs)
        p_ens = _sigmoid(lo_mix)
        ref = by_prov_map[provs[0]][k]
        max_avail = max(by_prov_map[p][k].available_at for p in provs)
        ens_forecasts.append(
            MarketForecast(
                event_id=ref.event_id,
                market_type=ref.market_type,
                line=ref.line,
                cutoff=ref.cutoff,
                available_at=max_avail,
                probability=round(p_ens, 6),
                cluster_id=ref.cluster_id,
                market_prob=ref.market_prob,
            )
        )

    metrics = evaluate_cohort(ens_forecasts, outcomes)
    return {
        "providers": provs,
        "weights": {p: round(w, 4) for p, w in eff_w.items()},
        "cohort_phase": cohort_phase,
        "mean_provider_disagreement_sd": round(sum(disagreements) / len(disagreements), 5),
        "max_provider_disagreement_sd": round(max(disagreements), 5),
        "metrics": metrics,
        "ensemble_forecasts": ens_forecasts,
    }
