from quotes import *
import sys

s, day = sys.argv[1:]
if not list((store / f"{s}-{day}").glob("*.receipt")):
    print("refresh")
else:
    rows = latest(s, day)
    remaining = [
        (utc(x["scheduled_start_utc"]) - utc(now())).total_seconds() for x in rows
    ]
    age = (utc(now()) - utc(rows[0]["prediction_utc"])).total_seconds()
    print(
        "refresh"
        if age >= 3600 or age >= 900 and any(120 < t <= 3600 for t in remaining)
        else "scan"
        if max(remaining) > 0
        else "done"
    )
