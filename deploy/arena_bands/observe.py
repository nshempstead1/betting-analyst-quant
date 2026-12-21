"""Freeze pregame Arena forecasts before two independent public book observations."""

import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pricing import D, buy
from reference import latest, match

providers = {"openai": "Codex", "claude": "Claude", "gemini": "Antigravity (Gemini)"}
bands = ["0–<2", "2–<5", "5–<10", "10–<15", "15+", "10+"]


def now():
    return datetime.now(UTC)


def ts(s):
    return datetime.fromisoformat(s)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    os.replace(tmp, path)


def quote(slug):
    if not re.fullmatch(r"(asc|aec|tsc)-[a-z0-9-]+", slug):
        raise ValueError
    raw = subprocess.check_output(
        [
            "/usr/bin/curl",
            "-q",
            "-fsS",
            "--max-time",
            "4",
            "https://gateway.polymarket.us/v1/markets/" + slug + "/book",
        ]
    )
    b = json.loads(raw)["marketData"]
    stamp = now()
    if b["marketSlug"] != slug or b["state"] != "MARKET_STATE_OPEN":
        raise ValueError

    def top(side, choose):
        return choose(
            (float(l["px"]["value"]), float(l["qty"]))
            for l in b[side]
            if float(l["qty"]) > 0
        )

    bid, bq = top("bids", max)
    ask, aq = top("offers", min)
    if not 0 < bid < ask < 1:
        raise ValueError
    return {
        "bid": bid,
        "ask": ask,
        "bq": bq,
        "aq": aq,
        "observed": stamp.isoformat(),
        "exchange": b.get("transactTime"),
    }


def gather(slugs):
    out = {}
    for slug in sorted(slugs):
        try:
            out[slug] = quote(slug)
        except (KeyError, ValueError, TypeError, subprocess.CalledProcessError):
            pass
        time.sleep(0.21)
    return out


def eligible(q):
    return (
        q.get("exchange")
        and 0 <= (ts(q["observed"]) - ts(q["exchange"])).total_seconds() <= 120
    )


def report(data, grades):
    stats = defaultdict(lambda: [0, 0, D(0), D(0), set()])
    live = valid = settled = 0
    for key, r in data.items():
        a, b = r.get("first"), r.get("second")
        if not a or not b:
            continue
        if not ts(r["stamp"]) <= ts(a["observed"]) < ts(b["observed"]) < ts(r["start"]):
            continue
        live += 1
        if not eligible(a) or not eligible(b) or a["ask"] - a["bid"] > 0.080001:
            continue
        if not 4 <= (ts(b["observed"]) - ts(a["observed"])).total_seconds() <= 90:
            continue
        valid += 1
        outcomes = grades.get(key, set())
        if len(outcomes) != 1:
            continue
        settled += 1
        yes = r["side"] == "YES"

        def price(q, yes=yes):
            return D(str(q["ask"])) if yes else 1 - D(str(q["bid"]))

        entry = price(a)
        if not D(".12") <= entry <= D(".88"):
            continue
        size = min(x["aq" if yes else "bq"] for x in (a, b))
        result = (
            buy(price(b), "WON" in outcomes, size)
            if price(b) <= entry + D(".01")
            else None
        )
        for provider, p in r["prob"].items():
            edge = (D(str(p)) - entry) * 100
            if edge < 0:
                continue
            band = bands[sum(edge >= n for n in [2, 5, 10, 15])]
            for label in [band, "10+"] if edge >= 10 else [band]:
                for sp in ["All", r["sport"]]:
                    row = stats[providers.get(provider, "Reference blend"), sp, label]
                    row[0] += 1
                    if result:
                        row[1] += 1
                        row[2] += result["net"]
                        row[3] += result["spent"]
                        row[4].add(r["event"])
    rows = [
        {
            "model": k,
            "sport": s,
            "band": b,
            "signals": n,
            "priced": m,
            "roi": float(net / cost) if cost else None,
            "games": len(g),
        }
        for (k, s, b), (n, m, net, cost, g) in stats.items()
    ]
    return {
        "asof": now().isoformat(),
        "pairs": live,
        "references": sum("reference" in r for r in data.values()),
        "valid": valid,
        "settled": settled,
        "rows": rows,
    }


def main():
    ledger = Path(
        "/opt/betting-analyst-quant/data/paper_trades/model_arena_ledger.jsonl"
    )
    file = Path("pairs.json")
    data = json.loads(file.read_text()) if file.exists() else {}
    earlier = set()
    waiting = defaultdict(dict)
    grades = defaultdict(set)
    start = now()
    for line in ledger.read_text().splitlines():
        r = json.loads(line)
        if r["provider"] not in providers:
            continue
        key = r["market_slug"] + "|" + r["side"]
        if r["status"] in ("WON", "LOST"):
            grades[key].add(r["status"])
        elif (
            r["status"] == "PENDING"
            and key not in data
            and ts(r["snapshot_utc"]) <= start
            and 600 < (ts(r["start_time"]) - start).total_seconds() <= 3600
        ):
            waiting[key][r["provider"]] = r
        elif r["status"] == "PENDING" and key not in data:
            minutes = (ts(r["start_time"]) - start).total_seconds() / 60
            if any(t - 5 < minutes <= t for t in (180, 120, 90, 75, 65)):
                earlier.add(r["market_slug"])
    pending = {}
    caches = {}
    for key, t in waiting.items():
        if (
            set(t) != set(providers)
            or len({(r["start_time"], r["snapshot_utc"]) for r in t.values()}) != 1
        ):
            continue
        r = t["openai"]
        pending[key] = {
            "sport": r["sport"],
            "event": r["event_slug"],
            "slug": r["market_slug"],
            "side": r["side"],
            "start": r["start_time"],
            "stamp": r["snapshot_utc"],
            "prob": {k: v["model_prob"] for k, v in t.items()},
            "versions": {k: v["model_version"] for k, v in t.items()},
        }
        sport = r["sport"]
        if sport not in caches:
            try:
                caches[sport] = latest(sport, start)
            except (ValueError, KeyError, OSError, TypeError):
                caches[sport] = {}
        ref = match(caches[sport], r)
        if ref:
            pending[key]["reference"] = ref
            pending[key]["prob"]["blend"] = 0.8 * ref["prob"] + 0.2 * r["model_prob"]
    if pending:
        first = gather({r["slug"] for r in pending.values()})
        time.sleep(5)
        second = gather(first)
        for k, v in pending.items():
            data[k] = dict(v, first=first.get(v["slug"]), second=second.get(v["slug"]))
        save(file, data)
    summary = report(data, grades)
    save(Path("summary.json"), summary)
    # Lower-priority input collection follows the paired decision snapshots.
    if earlier:
        with Path(start.date().isoformat() + "-history.jsonl").open("a") as tape:
            tape.writelines(
                json.dumps(dict(slug=slug, **q)) + "\n"
                for slug, q in gather(earlier).items()
            )
    print(
        "New sides",
        len(pending),
        "paired",
        summary["pairs"],
        "fresh",
        summary["valid"],
        "settled",
        summary["settled"],
    )


if __name__ == "__main__":
    main()
