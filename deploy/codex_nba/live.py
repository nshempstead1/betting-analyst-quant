"""Public NBA rotation forecasts. No account integration."""

import io
import json
import re
import time
import unicodedata
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from model import TEAM, forecast
from pypdf import PdfReader

ET = ZoneInfo("America/New_York")
ALIASES = {
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "PHO": "PHX",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
}


def get(url):
    with urllib.request.urlopen(url, timeout=18) as res:
        b = res.read(16000001)
    if len(b) > 16000000:
        raise ValueError("unexpected document size")
    return b


def table(k, season):
    f = Path(f"{k}-{season}.parquet")
    if not f.exists() or time.time() - f.stat().st_mtime > 14400:
        b = get(
            f"https://basketball-data.billmill.org/nba/stats/{k}/season={season}/data.parquet"
        )
        d = pd.read_parquet(io.BytesIO(b))
        f.write_bytes(b)
        return d
    return pd.read_parquet(f)


def identity(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub("[^a-z]", "", s)


def report(now):
    for n in range(5):
        ts = now.floor("15min") - pd.Timedelta(minutes=15 * n)
        try:
            doc = PdfReader(
                io.BytesIO(
                    get(
                        f"https://ak-static.cms.nba.com/referee/injury/Injury-Report_{ts:%Y-%m-%d_%I_%M%p}.pdf"
                    )
                )
            )
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                continue
            raise
        text = " ".join(" ".join(p.extract_text().split()) for p in doc.pages)
        if f"{ts:%m/%d/%y %I:%M %p}" not in text:
            continue
        blocks = re.split(r"(\d\d/\d\d/20\d\d)", text)
        for i in range(1, len(blocks), 2):
            if blocks[i] == now.strftime("%m/%d/%Y"):
                parts = re.split(r"([A-Z]{2,3}@[A-Z]{2,3})", blocks[i + 1])
                return ts, dict(zip(parts[1::2], parts[2::2], strict=True))
    raise ValueError("No current official report")


def out(name, body, status="Out"):
    first, *last = name.split()
    if not last:
        return False
    key = identity("".join(last) + first)
    return any(
        identity(v).endswith(key)
        for v in re.findall(r"(.{1,55}?,\s*[^,]{1,24}?)\s+" + status + r"\b", body)
    )


def build(now):
    day = str(now.date())
    season = now.year + int(now.month >= 9)
    data = json.loads(
        get(
            f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={now:%Y%m%d}"
        )
    )
    slate = []
    for e in data["events"]:
        if e["status"]["type"]["state"] != "pre" or pd.Timestamp(e["date"]) <= now:
            continue
        clubs = {
            t["homeAway"]: t["team"]["abbreviation"]
            for t in e["competitions"][0]["competitors"]
        }
        a, h = [ALIASES.get(clubs[k], clubs[k]) for k in ("away", "home")]
        slate.append((a, h, e["date"]))
    result = {
        "generated": now.isoformat(),
        "games": len(slate),
        "groups": [],
        "report": None,
    }
    if not slate:
        return result
    logs = table("player_game_logs", season)
    rot = table("game_rotations", season)
    names = table("player_seasons", season)
    names = names[~names.name.duplicated(False)].set_index("player_id").name.to_dict()
    stamp, reports = report(now)
    result["report"] = stamp.isoformat()
    result["through"] = str(logs.game_date.max())
    if (now.date() - logs.game_date.max()).days > 6:
        raise ValueError("box scores stale")
    for a, h, start in slate:
        body = reports.get(a + "@" + h, "")
        for club in (a, h):
            team = TEAM[club]
            recent = logs[(logs.team_id == team) & (logs.game_date.astype(str) < day)]
            recent = recent[
                recent.game_date.isin(sorted(recent.game_date.unique())[-10:])
            ]
            missing = {
                p
                for p in recent.player_id.unique()
                if p in names and out(names[p], body)
            }
            if not missing:
                continue
            rows = forecast(logs, rot, team, day, missing)
            for row in rows:
                pid = row.pop("player")
                row["name"] = names.get(pid, "")
                row["appearances"] = int((recent.player_id == pid).sum())
                row["uncertain"] = bool(
                    row["name"] and out(row["name"], body, "(?:Questionable|Doubtful)")
                )
            rows = [r for r in rows if r["name"] and r["minutes"] >= 8]
            rows.sort(key=lambda r: r["base"] - r["minutes"])
            if rows:
                result["groups"].append(
                    {
                        "team": club,
                        "game": f"{a} @ {h}",
                        "start": start,
                        "absent": sorted(names[p] for p in missing),
                        "players": rows,
                    }
                )
    return result


if __name__ == "__main__":
    payload = build(pd.Timestamp.now(tz=ET))
    payload["result"] = (
        "Historical 20+ points test, five-minute delay. After modeled fees and slippage, earlier games returned −15.5% and later games +11.9%. No consistent edge. These probabilities are estimates."
    )
    tmp = Path("next.json")
    tmp.write_text(json.dumps(payload, allow_nan=False))
    tmp.replace("projections.json")
    print("Projected teams", len(payload["groups"]))
