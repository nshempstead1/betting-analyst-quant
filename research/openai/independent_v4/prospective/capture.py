"""Optional public schedule adapter. No scores, current lines or closes retained."""

from common import *
import sys, urllib.request, csv
from zoneinfo import ZoneInfo


def get(url):
    with urllib.request.urlopen(
        urllib.request.Request(
            url, headers={"User-Agent": "QuantResearchSchedule/1.0"}
        ),
        timeout=20,
    ) as f:
        return json.load(f)


def prob(v):
    v = float(v)
    if abs(v) < 100:
        raise ValueError()
    return 100 / (100 + v) if v > 0 else -v / (100 - v)


def opening(c):
    o = next((a for a in c.get("odds", []) if str(a["provider"]["id"]) == "100"), {})
    try:
        h, a = [prob(o["moneyline"][k]["open"]["odds"]) for k in ["home", "away"]]
        q = h / (h + a) if 0.98 <= h + a <= 1.2 else None
    except (KeyError, TypeError, ValueError):
        q = None

    def line(m, k):
        try:
            return float(o[m][k]["open"]["line"].lstrip("ou"))
        except (KeyError, TypeError, ValueError, AttributeError):
            return None

    return dict(
        open_p_home=q,
        open_spread_home=line("pointSpread", "home"),
        open_total=line("total", "over"),
    )


def main(s, day):
    b = batch(s, day)
    with open(T / "dev" / s / "data.csv") as f:
        teams = {
            r[k + "_team"]
            for r in csv.DictReader(f)
            for k in ["home", "away"]
            if r["game_date"] >= "2026-09-01"
        }
    aliases = {
        "NBA": dict(
            WSH="WAS", NY="NYK", GS="GSW", NO="NOP", SA="SAS", UTAH="UTA", PHO="PHX"
        ),
        "NHL": dict(TB="TBL", NJ="NJD", SJ="SJS", LA="LAK", WSH="WSH", VEG="VGK"),
        "NCAAB": {
            "Ole Miss": "Mississippi",
            "Southern Miss": "Southern Miss.",
            "Pennsylvania": "Penn",
            "Long Island University": "LIU",
            "American University": "American",
        },
    }[s]

    def resolve(t):
        x = t["location" if s == "NCAAB" else "abbreviation"]
        if x in teams:
            return x
        return aliases.get(
            x, x.removesuffix(" State") + " St." if x.endswith(" State") else x
        )

    nh = {}
    if s == "NHL":
        for d in get("https://api-web.nhle.com/v1/schedule/" + day)["gameWeek"]:
            if d["date"] == day:
                for g in d["games"]:
                    if g["gameState"] in ["FUT", "PRE"]:
                        nh[
                            g["homeTeam"]["abbrev"],
                            g["awayTeam"]["abbrev"],
                            utc(g["startTimeUTC"]),
                        ] = str(g["id"])
    url = (
        "https://site.api.espn.com/apis/site/v2/sports/"
        + sports[s]
        + "/scoreboard?dates="
        + day.replace("-", "")
        + "&limit=500"
        + ("&groups=50" if s == "NCAAB" else "")
    )
    events = get(url)["events"]
    seen = now()
    rows = []
    n = 0
    for e in events:
        dt = utc(e["date"])
        if (
            e["status"]["type"]["state"] != "pre"
            or dt <= utc(seen)
            or dt.astimezone(ZoneInfo("America/New_York")).date().isoformat() != day
        ):
            continue
        n += 1
        c = e["competitions"][0]
        t = {i["homeAway"]: resolve(i["team"]) for i in c["competitors"]}
        h, a = t["home"], t["away"]
        if not {h, a} <= teams or "neutralSite" not in c:
            continue
        season = int(day[:4]) + (
            int(day[5:7]) >= 7 if s == "NCAAB" else -(int(day[5:7]) < 7)
        )
        gid = {
            "NHL": nh.get((h, a, dt)),
            "NBA": e["id"],
            "NCAAB": f"{season}_espn_{e['id']}",
        }[s]
        if gid:
            rows.append(
                dict(
                    game_id=gid,
                    game_date=day,
                    season=season,
                    home_team=h,
                    away_team=a,
                    neutral_site=int(c["neutralSite"]),
                    scheduled_start_utc=dt.isoformat(),
                    observed_utc=seen,
                    **opening(c),
                )
            )
    print(s, n, len(rows), sum(x["open_p_home"] is not None for x in rows), seen)
    if rows:
        save(b / "slate.json", encode(rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
