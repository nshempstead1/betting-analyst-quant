"""Trade Gate: screen every candidate play with independent checks, score it 0-100, and say why it passes or is skipped.

Read-only and advisory: it never places, previews or modifies an order. It exists to filter out the plays our own
research says to distrust, and to make the funnel visible (screened -> passed -> skipped, with reasons).

Design anchored to the evidence in research/r2 (closing-line benchmark): the live NBA/NCAAB models add no demonstrated
information beyond the closing line, so a model's own "EV" is NOT what earns a pass. The heaviest check is whether the
price beats the SHARP (Pinnacle) fair price after fees. Model/sharp disagreement, thin books and wide spreads are penalised.

Components (weights sum to 100):
  sharp_edge       35  Polymarket price vs the sharp fair price, after net fee            (hard block if not better)
  model_agreement  15  model vs sharp within a few points; big gaps usually mean stale inputs / injuries
  liquidity        15  size at the best ask (thin books move against you)                (hard block under $10)
  spread           10  tight two-sided market
  timing           10  inside the window where a valid closing line will exist           (hard block < 30 min to start)
  cost             10  net fee + half-spread
  consensus         5  3-LLM Model Arena agreement
Hard blocks: price not better than sharp fair, ask size < $10, starts in < 30 min / already started, market already
held, open order already working. A play that cannot be VERIFIED cannot pass (score capped at 59): no sharp reference price, or
no visible depth at the ask. An edge we cannot check against a sharp price, or an order we cannot show will fill, is not trusted.

STATUS: v1, UNVALIDATED. Weights and the pass threshold are reasoned from the research, not fitted to outcomes.
`gate_validation` tests the gate retrospectively on settled paper bets and stays "UNVALIDATED" until the passed group
beats the rest with a confidence interval above zero on enough bets.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import numpy as np

from betting_analyst.clv_quality import close_status, gross_clv_cents, parse_utc

GATE_VERSION = "v1-unvalidated"
PASS_SCORE = 60.0
UNVERIFIED_CAP = 59.0
NO_SHARP_CAP = UNVERIFIED_CAP  # backwards-compatible alias
WEIGHTS = {"sharp_edge": 35.0, "model_agreement": 15.0, "liquidity": 15.0, "spread": 10.0, "timing": 10.0, "cost": 10.0, "consensus": 5.0}
LABELS = {
    "sharp_edge": "Price vs sharp fair (after net fee)", "model_agreement": "Model agrees with sharp", "liquidity": "Size at best ask",
    "spread": "Spread", "timing": "Time to start", "cost": "Execution cost", "consensus": "3-LLM consensus",
}
MIN_ASK_USD = 10.0
MIN_MINUTES_TO_START = 30.0
API_REBATE = 0.70


def _f(x: Any) -> float | None:
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def _lin(x: float, lo: float, hi: float) -> float:
    return 0.0 if hi == lo else max(0.0, min(1.0, (x - lo) / (hi - lo)))


def _status(score: float | None) -> str:
    if score is None:
        return "n/a"
    return "ok" if score >= 0.7 else ("weak" if score >= 0.35 else "bad")


def gate_play(p: dict[str, Any], *, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    price = _f(p.get("price_paid"))
    net_cost = _f(p.get("net_effective_cost"))
    if net_cost is None:
        eff = _f(p.get("effective_cost"))
        fee = _f(p.get("fee_per_contract"))
        net_cost = eff if eff is not None else (price + fee * (1 - API_REBATE) if price is not None and fee is not None else price)
    sharp = _f(p.get("pinnacle_prob"))
    if sharp is None:
        sharp = _f(p.get("sharp_prob"))
    model = _f(p.get("raw_model_prob"))
    if model is None:
        model = _f(p.get("model_prob"))
    spread = _f(p.get("spread_cents"))

    checks: dict[str, dict[str, Any]] = {}
    blocks: list[str] = []
    caps: list[str] = []

    # 1. price vs sharp fair
    if sharp is not None and net_cost is not None:
        edge_c = (sharp - net_cost) * 100.0
        s = _lin(edge_c, -1.0, 3.0)
        checks["sharp_edge"] = {"score": s, "detail": f"{edge_c:+.1f}c vs sharp fair {sharp:.1%} (net cost {net_cost:.3f})"}
        if edge_c <= 0:
            blocks.append("price not better than the sharp fair price after fees")
    else:
        checks["sharp_edge"] = {"score": 0.0, "detail": "no sharp reference price"}
        caps.append("no sharp reference price: cannot be verified, capped below the pass score")

    # 2. model vs sharp
    if model is not None and sharp is not None:
        gap = abs(model - sharp) * 100.0
        checks["model_agreement"] = {"score": 1.0 - _lin(gap, 3.0, 10.0), "detail": f"model {model:.1%} vs sharp {sharp:.1%} (gap {gap:.1f} pts)"}
    else:
        checks["model_agreement"] = {"score": None, "detail": "n/a (no model or no sharp probability)"}

    # 3. liquidity
    ask_usd = _f(p.get("top_ask_usd"))
    depth3 = _f(p.get("top3_book_depth_usd"))
    liq = ask_usd if (ask_usd is not None and ask_usd > 0) else (depth3 / 3.0 if (depth3 is not None and depth3 > 0) else None)
    if liq is None:
        checks["liquidity"] = {"score": 0.0, "detail": "no visible depth at the ask"}
        caps.append("no visible depth: cannot verify the order can fill")
    else:
        s = 1.0 if liq >= 300 else (0.6 + 0.4 * _lin(liq, 100, 300) if liq >= 100 else (0.2 + 0.4 * _lin(liq, 25, 100) if liq >= 25 else 0.2 * _lin(liq, 0, 25)))
        checks["liquidity"] = {"score": s, "detail": f"${liq:,.0f} at the best ask"}
        if ask_usd is not None and 0 < ask_usd < MIN_ASK_USD:
            blocks.append(f"only ${ask_usd:,.2f} offered at the best ask")

    # 4. spread
    if spread is None:
        checks["spread"] = {"score": None, "detail": "n/a"}
    else:
        s = 1.0 if spread <= 1 else (0.75 if spread <= 2 else (0.5 if spread <= 3 else (0.2 if spread <= 5 else 0.0)))
        checks["spread"] = {"score": s, "detail": f"{spread:.1f}c spread"}

    # 5. timing
    start = parse_utc(p.get("start_time"))
    if start is None:
        checks["timing"] = {"score": None, "detail": "n/a (no start time)"}
    else:
        mins = (start - now).total_seconds() / 60.0
        hrs = mins / 60.0
        if mins < MIN_MINUTES_TO_START:
            blocks.append("starts in under 30 minutes or already started")
        s = 1.0 if hrs <= 12 else (0.7 if hrs <= 30 else (0.4 if hrs <= 72 else 0.2))
        checks["timing"] = {"score": 0.0 if mins < MIN_MINUTES_TO_START else s, "detail": f"{hrs:.1f}h to start"}

    # 6. cost
    if net_cost is not None and price is not None:
        cost_c = max(0.0, (net_cost - price) * 100.0) + (spread or 0.0) / 2.0
        checks["cost"] = {"score": 1.0 - _lin(cost_c, 1.0, 3.0), "detail": f"{cost_c:.1f}c (net fee + half-spread)"}
    else:
        checks["cost"] = {"score": None, "detail": "n/a"}

    # 7. consensus
    ac = p.get("arena_consensus")
    if isinstance(ac, dict) and _f(ac.get("total_llms")):
        ratio = (_f(ac.get("agree_count")) or 0.0) / float(ac["total_llms"])
        checks["consensus"] = {"score": 1.0 if ratio >= 1.0 else (0.6 if ratio >= 0.66 else 0.3), "detail": str(ac.get("consensus_tag") or f"{ac.get('agree_count')}/{ac.get('total_llms')}")}
    else:
        checks["consensus"] = {"score": None, "detail": "n/a"}

    # exposure blocks
    if p.get("held_position"):
        blocks.append("already holding this market")
    if p.get("has_open_order"):
        blocks.append("an open order is already working on this market")

    total = 0.0
    rows = []
    for cid, w in WEIGHTS.items():
        c = checks[cid]
        sc = c["score"]
        pts = w * (0.5 if sc is None else sc)  # unknown inputs are neutral, never a bonus
        total += pts
        rows.append({"id": cid, "label": LABELS[cid], "weight": w, "score": None if sc is None else round(sc, 3), "points": round(pts, 1), "status": _status(sc), "detail": c["detail"]})
    if caps:
        total = min(total, UNVERIFIED_CAP)
    total = round(total, 1)
    passed = total >= PASS_SCORE and not blocks
    return {"version": GATE_VERSION, "score": total, "threshold": PASS_SCORE, "passed": bool(passed), "blocks": blocks, "caps": caps, "checks": rows,
            "unvalidated": True}


def fill_ask_size_from_book(p: dict[str, Any], ws_book: dict[str, Any] | None) -> bool:
    """If a play has no ask size, derive it from the live order-book stream (side-specific). Returns True if filled.

    Stream fields (YES book): `top_ask_usd` = value at the best YES ask; `top_bid_qty` / `yes_bid` = size and price of the best
    YES bid. Buying NO lifts the YES bid, so the NO-side size in USD is top_bid_qty * (1 - yes_bid).
    Pinnacle-edge records carry no depth, so without this every such play on the live stream would be 'unverified'.
    """
    if (_f(p.get("top_ask_usd")) or 0.0) > 0 or not isinstance(ws_book, dict):
        return False
    if str(p.get("side") or "YES").upper() == "YES":
        v = _f(ws_book.get("top_ask_usd"))
    else:
        qty, bid = _f(ws_book.get("top_bid_qty")), _f(ws_book.get("yes_bid"))
        v = qty * (1.0 - bid) if qty is not None and bid is not None else None
    if v is None or v <= 0:
        return False
    p["top_ask_usd"] = round(v, 2)
    p["top_ask_source"] = "live_book"
    return True


def weakest_reasons(g: dict[str, Any], n: int = 2) -> list[str]:
    """Short human reasons a play was skipped (blocks first, then its weakest weighted checks)."""
    out = list(g.get("blocks") or []) + list(g.get("caps") or [])
    if out:
        return out[:n]
    weak = sorted((c for c in g.get("checks", []) if c["score"] is not None and c["score"] < 0.5), key=lambda c: c["weight"] * (1 - c["score"]), reverse=True)
    return [f"{c['label']}: {c['detail']}" for c in weak[:n]] or ["score below threshold"]


def summarize_gate(groups: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Funnel per source: screened / passed / blocked / below threshold plus the most common skip reasons."""
    funnel: dict[str, Any] = {}
    reasons_all: dict[str, int] = {}
    for name, plays in groups.items():
        gs = [p["gate"] for p in plays if isinstance(p.get("gate"), dict)]
        reasons: dict[str, int] = {}
        for g in gs:
            if not g["passed"]:
                for r in weakest_reasons(g, 1):
                    key = r.split(":")[0] if r.startswith(tuple(LABELS.values())) else r
                    reasons[key] = reasons.get(key, 0) + 1
                    reasons_all[key] = reasons_all.get(key, 0) + 1
        funnel[name] = {
            "screened": len(gs), "passed": sum(1 for g in gs if g["passed"]),
            "blocked": sum(1 for g in gs if g["blocks"]), "unverified": sum(1 for g in gs if g["caps"]),
            "below_threshold": sum(1 for g in gs if not g["passed"] and not g["blocks"]),
            "top_skip_reasons": sorted(reasons.items(), key=lambda kv: -kv[1])[:4],
        }
    tot_s = sum(v["screened"] for v in funnel.values())
    tot_p = sum(v["passed"] for v in funnel.values())
    return {"version": GATE_VERSION, "unvalidated": True, "threshold": PASS_SCORE, "screened": tot_s, "passed": tot_p,
            "pass_rate_pct": round(100.0 * tot_p / tot_s, 1) if tot_s else None, "by_source": funnel,
            "top_skip_reasons": sorted(reasons_all.items(), key=lambda kv: -kv[1])[:5], "advisory_only": True}


# ----------------------------------------------------------------------------- retrospective validation
def ledger_row_to_play(r: dict[str, Any]) -> dict[str, Any]:
    price, fee = _f(r.get("price_paid")), _f(r.get("fee_per_contract"))
    return {
        "price_paid": price, "net_effective_cost": (price + fee * (1 - API_REBATE)) if price is not None and fee is not None else None,
        "effective_cost": r.get("effective_cost"), "sharp_prob": r.get("sharp_prob"), "raw_model_prob": r.get("raw_model_prob"),
        "top_ask_usd": r.get("top_ask_usd"), "top3_book_depth_usd": r.get("top3_book_depth_usd"), "spread_cents": r.get("spread_cents"),
        "start_time": r.get("start_time"),
    }


def _roi_ci(rows: list[dict[str, Any]], rng: np.random.Generator, n_boot: int = 3000) -> dict[str, Any] | None:
    st = np.array([_f(r.get("paper_stake_usd")) or 0.0 for r in rows])
    pl = np.array([_f(r.get("paper_pnl_usd")) or 0.0 for r in rows])
    if len(rows) < 10 or st.sum() <= 0:
        return None
    idx = rng.integers(0, len(rows), size=(n_boot, len(rows)))
    b = 100.0 * pl[idx].sum(axis=1) / np.maximum(1e-9, st[idx].sum(axis=1))
    return {"n": len(rows), "roi_pct": round(100.0 * pl.sum() / st.sum(), 2), "ci95": [round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2)], "_boot": b}


def gate_validation(settled_rows: list[dict[str, Any]], *, n_boot: int = 3000, seed: int = 9) -> dict[str, Any]:
    """Would the gate have separated good bets from bad ones? Scored at each bet's own snapshot time (no hindsight)."""
    rng = np.random.default_rng(seed)
    passed, failed, no_sharp = [], [], []
    for r in settled_rows:
        if r.get("status") not in ("WON", "LOST"):
            continue
        snap = parse_utc(r.get("snapshot_utc"))
        g = gate_play(ledger_row_to_play(r), now=snap)
        (no_sharp if g["caps"] else (passed if g["passed"] else failed)).append(r)
    out: dict[str, Any] = {"version": GATE_VERSION, "groups": {}}
    boots = {}
    for name, rows in (("passed", passed), ("skipped_verified", failed), ("unverified", no_sharp)):
        roi = _roi_ci(rows, rng, n_boot)
        wins = sum(1 for r in rows if r["status"] == "WON")
        valid = [gross_clv_cents(r) for r in rows if close_status(r)["valid"]]
        valid = [v for v in valid if v is not None]
        out["groups"][name] = {"n": len(rows), "wins": wins, "win_rate_pct": round(100.0 * wins / len(rows), 1) if rows else None,
                               "taker_roi_pct": None if roi is None else roi["roi_pct"], "taker_roi_ci95": None if roi is None else roi["ci95"],
                               "valid_closes": len(valid), "gross_clv_cents": round(float(np.mean(valid)), 3) if valid else None}
        if roi is not None:
            boots[name] = roi["_boot"]
    verdict, text = "UNVALIDATED", f"Unvalidated: only {len(passed)} settled bets would have passed (need 100+ and a clear ROI gap)."
    if "passed" in boots and "skipped_verified" in boots and len(passed) >= 100:
        k = min(len(boots["passed"]), len(boots["skipped_verified"]))
        diff = boots["passed"][:k] - boots["skipped_verified"][:k]
        lo, hi = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
        out["roi_gap_passed_minus_skipped_ci95"] = [round(lo, 2), round(hi, 2)]
        if lo > 0:
            verdict, text = "SUPPORTED", "Passed bets out-earned skipped bets with the 95% interval above 0 (still retrospective; confirm forward)."
        else:
            verdict, text = "UNVALIDATED", "No detectable ROI gap between passed and skipped bets yet."
    out["verdict_code"], out["verdict_text"] = verdict, text
    return out
