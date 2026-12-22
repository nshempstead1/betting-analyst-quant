from plays import *


def due(s, day):
    b = STORE / (s + "-" + day)
    if not list(b.glob("*.receipt")):
        return "refresh"
    rows = validate(s, day)
    age = (utc(now()) - utc(rows[0]["forecast_saved_utc"])).total_seconds()
    times = [(utc(r["scheduled_start_utc"]) - utc(now())).total_seconds() for r in rows]
    future = [t for t in times if t > 180]
    if not future:
        return "refresh" if age >= 3600 else "done"
    return "refresh" if age >= (900 if min(future) < 3600 else 3300) else "scan"


if __name__ == "__main__":
    print(due(*sys.argv[1:]))
