"""Paper-only public outcome verification for split resolutions."""

from plays import *


def final_scores(s):
    # U02's external schedule identifiers differ from historical cache join IDs.
    pending = defaultdict(dict)
    for p in (STORE / "issues").glob("*.json"):
        r = scan.verified(p)
        if (
            r["sport"] == s
            and utc(r["scheduled_start_utc"]) < utc(now())
            and not (STORE / "grades" / p.name).exists()
        ):
            pending[r["game_date"]][r["game_id"]] = r
    for day, group in pending.items():
        if s == "NHL":
            games = next(
                (
                    z["games"]
                    for z in get("https://api-web.nhle.com/v1/schedule/" + day)[
                        "gameWeek"
                    ]
                    if z["date"] == day
                ),
                [],
            )
            for e in games:
                k = str(e["id"])
                if k not in group or e["gameState"] not in ("OFF", "FINAL"):
                    continue
                x = group[k]
                if (e["homeTeam"]["abbrev"], e["awayTeam"]["abbrev"]) == (
                    x["home_team"],
                    x["away_team"],
                ):
                    yield (
                        k,
                        dict(
                            x,
                            home_score=e["homeTeam"]["score"],
                            away_score=e["awayTeam"]["score"],
                        ),
                    )
        else:
            url = (
                "https://site.api.espn.com/apis/site/v2/sports/"
                + sports[s]
                + "/scoreboard?dates="
                + day.replace("-", "")
                + "&limit=500"
                + {"NCAAF": "&groups=80", "NCAAB": "&groups=50"}.get(s, "")
            )
            for e in get(url)["events"]:
                k = str(e["id"])
                if k not in group or not e["status"]["type"]["completed"]:
                    continue
                teams = {x["homeAway"]: x for x in e["competitions"][0]["competitors"]}
                x = group[k]
                if s != "NFL" and any(
                    str(teams[t]["team"]["id"]) != x[t[0]] for t in ("home", "away")
                ):
                    continue
                yield (
                    k,
                    dict(
                        x,
                        home_score=teams["home"]["score"],
                        away_score=teams["away"]["score"],
                    ),
                )


def test():
    tests()
    previous = (grade.store, grade.get, grade.results)
    try:
        with TemporaryDirectory(dir=O) as folder:
            grade.store = Path(folder)
            grade.results = lambda s: [
                (
                    "g",
                    dict(
                        home_team="h",
                        away_team="a",
                        game_date="test",
                        home_score=3,
                        away_score=2,
                    ),
                )
            ]
            markets = []
            for i, (p, status) in enumerate(
                [
                    ([1, 0], "RESOLVED"),
                    ([0, 1], "RESOLVED"),
                    ([0.5, 0.5], "RESOLVED"),
                    ([], "VOIDED"),
                ]
            ):
                x = dict(
                    game_id="g",
                    home_team="h",
                    away_team="a",
                    sport="NBA",
                    game_date="test",
                    event_id=1,
                    event_slug="fixture",
                    market_slug=str(i),
                    market="TOTAL",
                    side="YES",
                    line=5,
                    price=0.4,
                    fee=0.02,
                    scheduled_start_utc="2000-01-01T00:00:00Z",
                )
                scan.persist(grade.store / "issues" / (str(i) + ".json"), x)
                markets.append(
                    dict(
                        slug=str(i),
                        status="MARKET_STATUS_" + status,
                        outcomePrices=json.dumps(p),
                    )
                )
            grade.get = lambda url: dict(event=dict(id=1, markets=markets))
            grade.grade_all()
            grade.grade_all()
            assert [
                scan.verified(grade.store / "grades" / (str(i) + ".json"))["grade"]
                for i in range(4)
            ] == ["WIN", "LOSS", "PUSH", "VOID"]
    finally:
        grade.store, grade.get, grade.results = previous


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        test()
    else:
        grade.results = final_scores
        grade.grade_all()
