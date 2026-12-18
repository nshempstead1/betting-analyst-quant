import json
from pathlib import Path

from public import fetch

rows = []
cur = ""
for page in range(12):
    r = fetch(
        "historical/markets",
        series_ticker="KXNBAGAME",
        limit=1000,
        **({"cursor": cur} if cur else {}),
    )
    batch = r["markets"]
    rows.extend(
        [
            {k: i[k] for k in ["ticker", "result", "created_time", "close_time"]}
            for i in batch
        ]
    )
    cur = r.get("cursor")
    print(len(rows), rows[-1], flush=True)
    if not cur or rows[-1]["close_time"] < "2024-10-01":
        break
Path("extended.json").write_text(json.dumps(rows))
