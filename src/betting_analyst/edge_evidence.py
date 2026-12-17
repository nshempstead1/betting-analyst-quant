"""Edge evidence: how sure can we be that a model has a long-term edge? (pure, read-only)

An edge is not "the picks looked good". It is a statement that survives sampling error. For each model this reports:

  * gross CLV  = closing mid - ENTRY PRICE (cents, before fees): did the price move toward us after we entered?
                 Only closes captured strictly before the start, recently, from a sane quote count (clv_quality).
  * net CLV    = the ledger's clv_cents (measured against price + taker fee; carries about -(fee+half-spread) with no edge)
  * beat-close = share of valid closes with gross CLV > 0 (Wilson 95% interval)
  * calibration z-score of realised wins vs the model's own probabilities
  * taker ROI with a bootstrap 95% interval
  * how many MORE valid bets would be needed to resolve the observed CLV from zero

The verdict is deliberately conservative: POSITIVE needs the gross-CLV interval entirely above zero with >= 100 valid
closes; NEGATIVE needs it entirely below zero; with fewer than 30 valid closes the edge is NOT MEASURABLE.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from betting_analyst.clv_quality import close_status, gross_clv_cents

MIN_VALID_FOR_ANY_VERDICT = 30
MIN_VALID_FOR_POSITIVE = 100
Z95 = 1.96


def _boot_ci(x: np.ndarray, n_boot: int, rng: np.random.Generator) -> list[float]:
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    b = x[idx].mean(axis=1)
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def wilson(k: int, n: int) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    d = 1 + Z95**2 / n
    c = (p + Z95**2 / (2 * n)) / d
    h = Z95 * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n**2)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def _f(x: Any) -> float | None:
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def _cal_z(rows: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    pr = [(r["status"] == "WON", _f(r.get(key))) for r in rows if _f(r.get(key)) is not None]
    if len(pr) < 20:
        return None
    wins = sum(1 for w, _ in pr if w)
    exp = sum(p for _, p in pr)
    var = sum(p * (1 - p) for _, p in pr)
    z = (wins - exp) / math.sqrt(var) if var > 0 else 0.0
    return {"n": len(pr), "wins": wins, "expected_wins": round(exp, 1), "z": round(z, 2)}


def group_evidence(rows: list[dict[str, Any]], *, n_boot: int = 3000, seed: int = 5) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    settled = [r for r in rows if r.get("status") in ("WON", "LOST")]
    with_clv = [r for r in settled if r.get("clv_cents") is not None]
    valid = [r for r in with_clv if close_status(r)["valid"]]
    gross = np.array([g for g in (gross_clv_cents(r) for r in valid) if g is not None], dtype=float)
    net = np.array([float(r["clv_cents"]) for r in valid], dtype=float)
    out: dict[str, Any] = {
        "settled": len(settled), "with_clv_field": len(with_clv), "valid_closes": int(len(gross)),
        "valid_share_pct": round(100.0 * len(gross) / len(with_clv), 1) if with_clv else None,
    }
    if len(gross) >= 2:
        ci = _boot_ci(gross, n_boot, rng)
        sd = float(gross.std(ddof=1))
        mean = float(gross.mean())
        beat = int((gross > 0).sum())
        out.update({
            "gross_clv_cents": round(mean, 3), "gross_clv_ci95": ci, "gross_clv_sd": round(sd, 3), "gross_clv_median": round(float(np.median(gross)), 3),
            "net_clv_cents": round(float(net.mean()), 3), "net_clv_ci95": _boot_ci(net, n_boot, rng),
            "beat_close_pct": round(100.0 * beat / len(gross), 1), "beat_close_ci95": wilson(beat, len(gross)),
        })
        need = None
        if mean > 0 and sd > 0:
            need = int(math.ceil((Z95 * sd / mean) ** 2))
        out["valid_bets_needed_to_resolve"] = need
        out["more_valid_bets_needed"] = None if need is None else max(0, need - len(gross))
    else:
        ci = None
    # verdict
    n_v = len(gross)
    if n_v < MIN_VALID_FOR_ANY_VERDICT:
        code, text = "NOT_MEASURABLE", f"Not measurable yet: {n_v} valid pre-start closes (need {MIN_VALID_FOR_ANY_VERDICT}+)"
    elif ci[0] > 0 and n_v >= MIN_VALID_FOR_POSITIVE:
        code, text = "POSITIVE", f"Price edge detected: gross CLV {out['gross_clv_cents']:+.2f}c, 95% CI entirely above 0"
    elif ci[1] < 0:
        code, text = "NEGATIVE", f"Entries moved against us: gross CLV {out['gross_clv_cents']:+.2f}c, 95% CI entirely below 0"
    else:
        code, text = "INCONCLUSIVE", f"No detectable price edge: gross CLV {out['gross_clv_cents']:+.2f}c, 95% CI spans 0"
    out["verdict_code"], out["verdict_text"] = code, text
    # realised results vs the model's own probabilities, and ROI
    out["calibration_blended"] = _cal_z(settled, "blended_prob")
    out["calibration_raw_model"] = _cal_z(settled, "raw_model_prob")
    stakes = np.array([_f(r.get("paper_stake_usd")) or 0.0 for r in settled], dtype=float)
    pnl = np.array([_f(r.get("paper_pnl_usd")) or 0.0 for r in settled], dtype=float)
    if stakes.sum() > 0 and len(settled) >= 20:
        roi = 100.0 * pnl.sum() / stakes.sum()
        idx = rng.integers(0, len(settled), size=(n_boot, len(settled)))
        bs = 100.0 * pnl[idx].sum(axis=1) / np.maximum(1e-9, stakes[idx].sum(axis=1))
        out["taker_roi_pct"] = round(float(roi), 2)
        out["taker_roi_ci95"] = [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]
        out["p_roi_positive"] = round(float((bs > 0).mean()), 3)
    return out


def edge_evidence(rows: list[dict[str, Any]], *, group_key: str = "model_version", n_boot: int = 3000) -> dict[str, Any]:
    settled = [r for r in rows if r.get("status") in ("WON", "LOST")]
    reasons: dict[str, int] = {}
    for r in settled:
        if r.get("clv_cents") is not None:
            k = close_status(r)["reason"]
            reasons[k] = reasons.get(k, 0) + 1
    by: dict[str, list[dict[str, Any]]] = {}
    for r in settled:
        by.setdefault(str(r.get(group_key) or "UNKNOWN"), []).append(r)
    return {
        "overall": group_evidence(rows, n_boot=n_boot),
        "by_model": {k: group_evidence(v, n_boot=n_boot) for k, v in sorted(by.items())},
        "data_quality": {"settled": len(settled), "with_clv_field": sum(reasons.values()), "close_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1]))},
        "thresholds": {"min_valid_any_verdict": MIN_VALID_FOR_ANY_VERDICT, "min_valid_positive": MIN_VALID_FOR_POSITIVE, "ci": "95%"},
        "read_only": True,
    }
