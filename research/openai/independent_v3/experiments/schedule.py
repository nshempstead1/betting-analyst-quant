"""Optional public, retrospective integrity cross-check. No keys or future seasons."""

from experiments.cache import *
from urllib.request import urlopen, Request


def download(team, y):
    assert y in range(2022, 2026) and team.isalpha() and len(team) <= 3
    url = f"https://api-web.nhle.com/v1/club-schedule-season/{team}/{y}{y + 1}"
    for delay in [0.42, 2, 5]:
        stop()
        time.sleep(delay)
        try:
            with urlopen(
                Request(url, headers={"User-Agent": "OpenAI-Quant-Research/3.0"}),
                timeout=12,
            ) as reply:
                return json.load(reply)["games"]
        except OSError as e:
            print(team, y, str(e)[:60])
    return []


if __name__ == "__main__":
    d, _ = data("NHL")
    folder = O / "schedule"
    folder.mkdir(exist_ok=True)
    records = {}
    for y in range(2022, 2026):
        hist = d[d.season == y]
        for team in sorted(hist.home_team.unique()):
            key = folder / f"{team}{y}.json"
            if not key.exists():
                allowed = set(hist.game_id)
                keep = {
                    str(g["id"]): [
                        g["homeTeam"].get("score"),
                        g["awayTeam"].get("score"),
                        g["gameDate"],
                        g["venueUTCOffset"],
                        g["neutralSite"],
                        g["startTimeUTC"],
                    ]
                    for g in download(team, y)
                    if str(g["id"]) in allowed
                }
                if keep:
                    key.write_text(json.dumps(keep))
            if key.exists():
                records.update(json.loads(key.read_text()))
        print(y, len(records))
    checked = bad = shootouts = dates = 0
    for g in d.itertuples():
        if g.game_id not in records:
            continue
        h, a, date, *_ = records[g.game_id]
        checked += 1
        bad += int((h, a) != (g.home_score, g.away_score))
        dates += int(date != g.game_date)
        shootouts += int(g.margin_home == 0)
    print(
        "verified, mismatches, date mismatches, resolved ties",
        checked,
        bad,
        dates,
        shootouts,
    )
