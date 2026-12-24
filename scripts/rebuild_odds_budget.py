"""Offline credit budget for The Odds API featured markets. Reads schedule CSV only.

Each distinct sport and UTC decision instant gets a single sport-wide call.
No empty responses, retries, discovery or other account usage are assumed.
See https://the-odds-api.com/liveapi/guides/v4/ for the pricing formulas.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import json
import re

HORIZONS = (1440, 360, 60, 5)
MARKETS = ("h2h", "spreads", "totals")
SPORTS = {
    "nfl": "americanfootball_nfl", "nba": "basketball_nba",
    "nhl": "icehockey_nhl", "ncaab": "basketball_ncaab",
    "ncaaf": "americanfootball_ncaaf",
}


def utc(value):
    """Require an ISO timestamp with time of day and an explicit offset."""
    value = (value or "").strip()
    if not re.fullmatch(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d{1,6})?)?(?:Z|[+-]\d\d:\d\d)", value):
        raise ValueError("missing or invalid ISO timestamp with explicit UTC offset")
    if not value.endswith("Z") and int(value[-2:]) >= 60:
        raise ValueError("invalid UTC offset minutes")
    return datetime.fromisoformat(value).astimezone(timezone.utc)


def keys(names):
    values = {s.strip().lower() for s in names}
    if not values or any(not re.fullmatch("[a-z0-9_]+", s) for s in values):
        raise ValueError("expected nonempty bookmaker, region or market IDs")
    return sorted(values)


def estimate(rows, *, horizons=HORIZONS, markets=MARKETS, regions=None,
             bookmakers=None, through_utc=None):
    """Estimate historical and prospective alternatives from one iterable of dicts."""
    if regions is not None and bookmakers is not None:
        raise ValueError("choose regions or named bookmakers")
    if bookmakers is not None:
        books, areas = keys(bookmakers), []
        groups = (len(books) + 9) // 10
    else:
        books, areas = [], keys(("us",) if regions is None else regions)
        groups = len(areas)
    markets = keys(markets)
    if not set(markets).issubset(MARKETS):
        raise ValueError("use featured markets h2h, spreads or totals")
    mins = set(horizons)
    if not mins or any(type(m) is not int or m <= 0 for m in mins):
        raise ValueError("use positive integer pregame minutes")
    through = utc(through_utc) if through_utc is not None else None
    calls = set()
    eligible = count = 0
    for count, row in enumerate(rows, 1):
        sport = (row.get("sport") or "").strip().lower()
        sport = SPORTS.get(sport, sport)
        if sport not in SPORTS.values():
            raise ValueError(f"row {count} missing or unsupported sport")
        try:
            start = utc(row.get("scheduled_start_utc"))
            for minute in mins:
                decision = start - timedelta(minutes=minute)
                if through is None or decision <= through:
                    eligible += 1
                    calls.add((sport, decision))
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"row {count} invalid scheduled_start_utc") from exc
    if not count:
        raise ValueError("empty schedule")
    unit = groups * len(markets)

    def cost(n):
        return dict(pulls=n, historical_credits=10 * n * unit, current_credits=n * unit)

    by_sport = Counter(sport for sport, _ in calls)
    by_month = Counter(ts.strftime("%Y-%m") for _, ts in calls)
    return dict(schedule_rows=count, horizons_minutes=sorted(mins, reverse=True),
                markets=markets, regions=areas, bookmakers=books, billable_regions=groups,
                through_utc=through.isoformat() if through else None,
                skipped_future=count * len(mins) - eligible, unbatched_pulls=eligible,
                shared_pulls_saved=eligible-len(calls), total=cost(len(calls)),
                by_sport={s: cost(n) for s, n in sorted(by_sport.items())},
                by_decision_month_utc={k: cost(n) for k, n in sorted(by_month.items())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", help="CSV with sport and scheduled_start_utc")
    parser.add_argument("--horizons-minutes", default=",".join(map(str, HORIZONS)))
    parser.add_argument("--markets", default=",".join(MARKETS))
    parser.add_argument("--through-utc", help="Only include decisions through this ISO timestamp")
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--regions", help="Comma-separated region keys, default us")
    opts.add_argument("--bookmakers", help="Comma-separated bookmaker keys")
    args = parser.parse_args()
    try:
        with open(args.schedule, encoding="utf-8-sig", newline="") as f:
            result = estimate(csv.DictReader(f),
                              horizons=[int(h) for h in args.horizons_minutes.split(",")],
                              markets=args.markets.split(","),
                              regions=args.regions.split(",") if args.regions is not None else None,
                              bookmakers=args.bookmakers.split(",") if args.bookmakers is not None else None,
                              through_utc=args.through_utc)
    except (OSError, ValueError, csv.Error, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
