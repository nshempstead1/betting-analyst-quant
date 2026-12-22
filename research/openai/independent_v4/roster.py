"""NHL official starting unit only, never assign an eventual starter retroactively."""

from base import *
import re, html, urllib.error


def starters(body):
    s = body.decode("latin1")
    if "Starting Lineup in Bold" not in s:
        return []
    field = r'<td[^>]*class="bold[^"]*"[^>]*>([^<>]+)</td>\s*'
    entries = re.findall(field * 3, s)
    if len(entries) != 12:
        return []
    result = []
    for unit in [entries[:6], entries[6:]]:
        goalies = [html.unescape(v) for _, p, v in unit if p == "G"]
        defenders = [html.unescape(v) for _, p, v in unit if p == "D"]
        if len(goalies) != 1 or len(defenders) != 2:
            return []
        result.append(dict(confirmed_starter=goalies[0], starting_defenders=defenders))
    return result


def collect(games, get, dt):
    ts = datetime.datetime.fromisoformat
    path = O / "official-rosters"
    path.mkdir(exist_ok=True)
    for g in games:
        stop()
        if (
            g["gameState"] not in ("FUT", "PRE")
            or not 0 < (ts(g["startTimeUTC"]) - dt).total_seconds() <= 5400
        ):
            continue
        gid = str(g["id"])
        season = int(gid[:4])
        url = f"https://www.nhl.com/scores/htmlreports/{season}{season + 1}/RO{gid[4:]}.HTM"
        try:
            time.sleep(0.45)
            raw = get(url)
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 429):
                break
            continue
        stamp = now()
        if ts(stamp) >= ts(g["startTimeUTC"]):
            continue
        names = starters(raw)
        if not names:
            continue
        record = dict(
            game=gid,
            source=url,
            start=g["startTimeUTC"],
            first_seen=stamp,
            publication_utc=None,
            away=names[0],
            home=names[1],
            sha=hashlib.sha256(raw).hexdigest(),
        )
        dest = path / (gid + "-" + record["sha"] + ".json")
        if not dest.exists():
            write(dest, record)
