"""Pregame only. First observation is a conservative lower bound on information latency."""

from base import *
import re, io, html, urllib.request as ur, urllib.error
from zoneinfo import ZoneInfo
from pypdf import PdfReader

ET = ZoneInfo("America/New_York")
UTC = datetime.timezone.utc


def get(url):
    stop()
    with ur.urlopen(
        ur.Request(url, headers={"User-Agent": "OpenAI-Quant-Research/4.0"}), timeout=14
    ) as r:
        return r.read()


def stash(src, body, pub, rows):
    seen = now()
    h = hashlib.sha256(body).hexdigest()
    path = O / "observed-v2" / src
    path.mkdir(exist_ok=True, parents=True)
    dest = path / (h + ".json")
    if datetime.datetime.fromisoformat(pub) > datetime.datetime.fromisoformat(seen):
        raise ValueError("future publication")
    rows = [
        x
        for x in rows
        if datetime.datetime.fromisoformat(x["start"])
        > datetime.datetime.fromisoformat(seen)
    ]
    if rows and not dest.exists():
        write(dest, dict(source=src, sha=h, published=pub, first_seen=seen, rows=rows))
    print(seen, src, len(rows), h[:10])


def nhl(dt):
    day = dt.date().isoformat()
    games = json.loads(get("https://api-web.nhle.com/v1/schedule/" + day))["gameWeek"][
        0
    ]
    assert games["date"] == day
    from roster import collect

    collect(games["games"], get, dt)
    schedule = {
        g[k]["commonName"]["default"]: (g["id"], g["startTimeUTC"])
        for g in games["games"]
        if g["gameState"] in ("FUT", "PRE")
        for k in ["homeTeam", "awayTeam"]
    }
    body = get("https://www.nhl.com/news/nhl-lineup-projections-2026-27-season")
    s = body.decode()
    stamp = re.search('"dateModified":"([^"]+)"', s)[1]
    if datetime.datetime.fromisoformat(stamp).astimezone(ET).date() != dt.date():
        raise ValueError("different lineup date")
    lines = [
        " ".join(html.unescape(re.sub("<[^>]*>", "", p)).split())
        for p in re.findall(r"<p\b[^>]*>(.*?)</p>", s, re.S)
    ]
    rows = []
    for i, t in enumerate(lines):
        name = t.removesuffix(" projected lineup")
        if name not in schedule or name == t:
            continue
        block = []
        for v in lines[i + 1 : i + 16]:
            if "projected lineup" in v or "status report" in v.lower():
                break
            block.append(v)
        pairs = [
            v.split(" -- ")
            for v in block
            if v.count(" -- ") == 1 and ":" not in v and len(v) < 70
        ]
        goalies = [
            v
            for v in block
            if re.fullmatch(r"[\w'. -]{4,40}", v)
            and " -- " not in v
            and 2 <= len(v.split()) <= 4
        ][:2]
        if len(goalies) != 2 or len(pairs) != 3:
            continue
        # Require a unique goalie surname on the slate and an explicit start statement.
        notes = " ".join(lines[i + 1 : i + 34])
        stated = [
            v
            for v in goalies
            if sum(
                x.split()[-1] == v.split()[-1]
                for x in lines
                if x and " -- " not in x and len(x.split()) <= 4
            )
            == 1
            and re.search(
                r"\b" + re.escape(v.split()[-1]) + r" will (?:return and )?start\b",
                notes,
            )
        ]
        rows.append(
            dict(
                team=name,
                game=schedule[name][0],
                start=schedule[name][1],
                projected_goalies=goalies,
                reported_starter=stated[0] if len(stated) == 1 else None,
                confirmed_starter=None,
                projected_pairs=pairs,
                availability=[
                    v for v in block if v.lower().startswith(("scratched:", "injured:"))
                ],
            )
        )
    stash("NHL", body, stamp, rows)


def nba(dt):
    dt = dt.replace(minute=dt.minute // 15 * 15, second=0, microsecond=0)
    for i in range(4):
        t = dt - datetime.timedelta(minutes=15 * i)
        try:
            body = get(
                f"https://ak-static.cms.nba.com/referee/injury/Injury-Report_{t:%Y-%m-%d_%I_%M%p}.pdf"
            )
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                continue
            raise
        if not body.startswith(b"%PDF"):
            continue
        raw = " ".join(
            " ".join(page.extract_text().split())
            for page in PdfReader(io.BytesIO(body)).pages
        )
        if f"{t:%m/%d/%y %I:%M %p}" not in raw:
            continue
        rows = []
        dates = re.split(r"(\d\d/\d\d/20\d\d)", raw)
        for day, chunk in zip(dates[1::2], dates[2::2]):
            cut = re.split(r"([A-Z]{2,3}@[A-Z]{2,3})", chunk)
            for teams, data in zip(cut[1::2], cut[2::2]):
                rows.append(dict(date=day, teams=teams, report=data))
        valid = []
        for day in sorted(set(x["date"] for x in rows)):
            date = datetime.datetime.strptime(day, "%m/%d/%Y").date()
            if date < dt.date():
                continue
            events = json.loads(
                get(
                    f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date:%Y%m%d}"
                )
            )["events"]
            for e in events:
                if e["status"]["type"]["state"] != "pre":
                    continue
                sides = {
                    x["homeAway"]: x["team"]["abbreviation"]
                    for x in e["competitions"][0]["competitors"]
                }
                aliases = {
                    "WSH": "WAS",
                    "GS": "GSW",
                    "NO": "NOP",
                    "SA": "SAS",
                    "NY": "NYK",
                    "UTAH": "UTA",
                }
                sides = {k: aliases.get(v, v) for k, v in sides.items()}
                for x in rows:
                    if (
                        x["date"] == day
                        and x["teams"] == sides["away"] + "@" + sides["home"]
                    ):
                        valid.append(dict(**x, start=e["date"], game=e["id"]))
        stash("NBA", body, t.astimezone(UTC).isoformat(), valid)
        return
    raise ValueError("no current report")


if __name__ == "__main__":
    for f in [nhl, nba]:
        try:
            f(datetime.datetime.now(ET))
        except Exception as e:
            print(now(), f.__name__, type(e).__name__, str(e)[:100])
