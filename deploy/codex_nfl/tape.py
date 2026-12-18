"""Record public NFL displayed quotes and sizes. No authenticated endpoints."""

import json
import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path


def get(url):
    return json.loads(
        subprocess.check_output(["/usr/bin/curl", "-q", "-fsS", "--max-time", "6", url])
    )


def utc():
    return datetime.now(UTC)


def snapshot(g, m):
    slug = m["slug"]
    if not re.fullmatch("aec-nfl-[a-z0-9-]+", slug) or slug != "aec-" + g["slug"]:
        return None
    book = get("https://gateway.polymarket.us/v1/markets/" + slug + "/book")[
        "marketData"
    ]
    now = utc()
    if book["marketSlug"] != slug or book["state"] != "MARKET_STATE_OPEN":
        return None

    def top(side, choose):
        levels = [
            (float(b["px"]["value"]), float(b["qty"]))
            for b in book[side]
            if float(b["qty"]) > 0
        ]
        return choose(levels)

    bid, bq = top("bids", max)
    ask, aq = top("offers", min)
    if not 0 < bid < ask < 1:
        return None
    return {
        "slug": slug,
        "start": g["start"],
        "observed": now.isoformat(),
        "exchange": book.get("transactTime"),
        "bestBid": bid,
        "bidSize": bq,
        "bestAsk": ask,
        "askSize": aq,
        "codex": m.get("probabilities", {}).get("codex"),
        "version": g["versions"].get("codex"),
        "modelTime": g["checked"],
    }


def main():
    root = Path(os.environ.get("STATE_DIRECTORY", "."))
    games = get("http://127.0.0.1:8787/api/comparison")["games"]
    rows = []
    forms = (
        json.loads((root / "form.json").read_text())
        if (root / "form.json").exists()
        and time.time() - (root / "form.json").stat().st_mtime < 36 * 3600
        else {}
    )
    for g in games:
        if g["sport"] != "NFL":
            continue
        lead = (datetime.fromisoformat(g["start"]) - utc()).total_seconds()
        if not 0 < lead < 8 * 86400:
            continue
        if (
            lead > 7200
            and utc().minute % 30 != 0
            and (root / (utc().date().isoformat() + ".jsonl")).exists()
        ):
            continue
        for m in g["markets"]:
            if m["market_type"] != "ML":
                continue
            try:
                row = snapshot(g, m)
                if row:
                    rows.append(dict(row, form=forms.get(row["slug"])))
            except (
                ValueError,
                KeyError,
                OSError,
                TypeError,
                subprocess.CalledProcessError,
            ) as exc:
                print(m["slug"], type(exc).__name__)
            time.sleep(0.15)
    if rows:
        with (root / (utc().date().isoformat() + ".jsonl")).open("a") as f:
            for r in rows:
                f.write(json.dumps(r, allow_nan=False) + "\n")
    print("books", len(rows))


if __name__ == "__main__":
    main()
