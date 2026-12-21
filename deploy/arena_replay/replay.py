"""Score the frozen matched-side cohort with the Arena's original edge test."""

import csv
import json
from collections import defaultdict
from datetime import datetime
from decimal import ROUND_HALF_EVEN
from decimal import Decimal as D
from pathlib import Path

NAMES = {"openai": "Codex", "gemini": "Antigravity (Gemini)", "claude": "Claude"}
SPORTS = ["NFL", "NBA", "NHL", "NCAAB", "NCAAF"]
CENT = D(".01")


def money(v):
    return v.quantize(CENT, rounding=ROUND_HALF_EVEN)


def fee(q, p):
    return money(D(".0695") * q * p * (1 - p))


def buy(p, won, available=None, rebate=False):
    p = D(str(p))
    if not 0 < p < 1:
        return None
    n = int(D(25) / p)
    if available is not None:
        n = min(n, int(D(str(available))))
    while n > 0 and n * p + fee(n, p) > 25:
        n -= 1
    if not n:
        return None
    f = fee(n, p)
    refund = money(f * D(".70")) if rebate else D(0)
    cost = n * p + f
    return {"quantity": n, "fee": f, "spent": cost, "net": n * int(won) - cost + refund}


def eligible(r, t):
    # Preserve Arena's binary-float boundary exactly for reproducibility.
    p = min(0.995, max(0.005, float(r["model_prob"] or 0.5)))
    return 0.01 <= r["price_paid"] <= 0.99 and p - r["price_paid"] >= t / 100


def matched(rows):
    grouped = defaultdict(dict)
    for r in rows:
        if r["status"] in ("WON", "LOST"):
            grouped[r["market_slug"], r["side"]][r["provider"]] = r
    for g in grouped.values():
        if not set(NAMES).union({"incumbent", "ensemble_3llm"}) <= g.keys():
            continue
        assert (
            len(
                {
                    (r["price_paid"], r["snapshot_utc"], r["start_time"], r["status"])
                    for r in g.values()
                }
            )
            == 1
        )
        for k in NAMES:
            yield g[k]


def followup(r):
    if not r["snapshot_utc"] < r.get("closing_captured_utc", "") < r["start_time"]:
        return None
    a, b = r.get("closing_yes_ask"), r.get("closing_yes_bid")
    if not a or not b or not 0 < b < a < 1:
        return None
    return D(str(a)) if r["side"] == "YES" else 1 - D(str(b))


def summarize(rows):
    result = []
    for sport in ["All", *SPORTS]:
        for prov, name in NAMES.items():
            subset = [
                r
                for r in rows
                if (sport == "All" or r["sport"] == sport) and r["provider"] == prov
            ]
            for threshold in (2, 5):
                picks = [r for r in subset if eligible(r, threshold)]
                rec = {
                    "sport": sport,
                    "model": name,
                    "edge": threshold,
                    "lines": len(subset),
                    "picks": len(picks),
                    "wins": sum(r["status"] == "WON" for r in picks),
                }
                for mode in ["offer", "plus1", "plus3", "rebate"]:
                    fills = [
                        buy(
                            D(str(r["price_paid"]))
                            + {"plus1": CENT, "plus3": 3 * CENT}.get(mode, 0),
                            r["status"] == "WON",
                            rebate=mode == "rebate",
                        )
                        for r in picks
                    ]
                    paid = sum(f["spent"] for f in fills)
                    net = sum(f["net"] for f in fills)
                    rec[mode] = round(float(net / paid), 7) if paid else None
                    if mode == "offer":
                        rec.update(
                            spent=float(paid),
                            net=float(net),
                            fees=float(sum(f["fee"] for f in fills)),
                        )
                available = [(r, followup(r)) for r in picks if followup(r) is not None]
                orders = [
                    buy(price, r["status"] == "WON")
                    for r, price in available
                    if price <= D(str(r["price_paid"])) + CENT
                ]
                rec.update(
                    checked=len(available),
                    within=len(orders),
                    delayed=round(
                        float(
                            sum(f["net"] for f in orders)
                            / sum(f["spent"] for f in orders)
                        ),
                        7,
                    )
                    if orders
                    else None,
                )
                result.append(rec)
    return result


def main():
    rows = list(matched(map(json.loads, Path("ledger").read_text().splitlines())))
    assert len(rows) == 733 * 3
    picks = [r for r in rows if r["provider"] == "openai" and eligible(r, 5)]
    assert len(picks) == 158 and sum(r["status"] == "WON" for r in picks) == 85
    out = []
    for r in picks:
        f = buy(r["price_paid"], r["status"] == "WON")
        out.append(
            {
                **{
                    k: r[k]
                    for k in (
                        "arena_id",
                        "sport",
                        "market_type",
                        "selection",
                        "snapshot_utc",
                        "start_time",
                        "side",
                        "model_prob",
                        "price_paid",
                        "status",
                    )
                },
                "later_offer": followup(r),
                "later_utc": r["closing_captured_utc"] if followup(r) else None,
                "pregame": r["snapshot_utc"] < r["start_time"],
                **f,
            }
        )
    with open("codex158.csv", "w") as file:
        w = csv.DictWriter(file, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    summary = {}
    for scope in ("exact", "pregame"):
        v = [
            r
            for r in rows
            if scope == "exact"
            or datetime.fromisoformat(r["snapshot_utc"])
            < datetime.fromisoformat(r["start_time"])
        ]
        summary[scope] = summarize(v)
        for r in summary[scope]:
            if r["sport"] == "All" or (r["model"] == "Codex" and r["edge"] == 5):
                print(
                    scope,
                    *[
                        r[k]
                        for k in [
                            "sport",
                            "model",
                            "edge",
                            "picks",
                            "wins",
                            "net",
                            "offer",
                            "plus1",
                            "plus3",
                            "rebate",
                        ]
                    ],
                )
    Path("summary.json").write_text(json.dumps(summary, allow_nan=False))
    with open("comparison.csv", "w") as file:
        w = csv.DictWriter(file, fieldnames=["scope", *summary["exact"][0]])
        w.writeheader()
        for scope, t in summary.items():
            for r in t:
                w.writerow(dict(scope=scope, **r))


if __name__ == "__main__":
    main()
