"""Private read-only dashboard export. Keep publication separate from issuance."""

from scan import *


def feed(day):
    forecasts = []
    plays = []
    runs = []
    for s in sports:
        if not list((store / f"{s}-{day}").glob("*.receipt")):
            continue
        forecasts.extend(
            {k: v for k, v in x.items() if k not in ("margin", "total")}
            for x in latest(s, day)
        )
        runs.extend(
            [
                verified(p)
                for p in sorted((store / "scans").glob("*.json"))
                if read(p)["day"] == day and read(p)["sport"] == s
            ][-1:]
        )
    for path in sorted((store / "issues").glob("*.json")):
        x = verified(path)
        if x["game_date"] != day:
            continue
        changes = [
            verified(p) for p in sorted((store / "changes" / path.stem).glob("*.json"))
        ]
        result = store / "grades" / path.name
        state = changes[-1]["state"] if changes else "ACTIVE"
        current = next(
            (
                z
                for scan in runs
                for z in scan["evaluations"]
                if identity(z) == path.stem
            ),
            None,
        )
        if state == "ACTIVE":
            if (
                current is None
                or not eligible(current)
                or (utc(now()) - utc(current["quote_utc"])).total_seconds() >= 1800
            ):
                state = "STALE"
        if utc(now()) >= utc(x["scheduled_start_utc"]):
            state = "CLOSED"
        ok = utc(x["recorded_utc"]) < utc(x["scheduled_start_utc"])
        plays.append(
            dict(
                original=x,
                current=current,
                revisions=changes,
                state=state,
                grade=verified(result) if result.exists() else None,
                verified_pregame=ok,
            )
        )
    return dict(
        paper_only=True,
        asof_utc=now(),
        forecasts=forecasts,
        plays=plays,
        scans=runs,
        issued=len(plays),
        unique_games=len(set(p["original"]["game_id"] for p in plays)),
    )


if __name__ == "__main__":
    day = sys.argv[1]
    batch("NBA", day)
    f = feed(day)
    folder = store / "feed"
    folder.mkdir(exist_ok=True)
    target = folder / (day + ".json")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as fp:
        fp.write(encode(f).encode())
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(fp.name, target)
    print(day, len(f["forecasts"]), f["issued"], f["unique_games"])
