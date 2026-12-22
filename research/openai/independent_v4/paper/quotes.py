from common import *
from schedule import get
import re, math, hashlib
from collections import Counter

store = O.parent / "paper/data"
gateway = "https://gateway.polymarket.us/v1/"


def read(p):
    return json.loads(p.read_text())


def latest(s, day):
    b = store / f"{s}-{day}"
    p = max(b.glob("*.receipt"))
    meta = read(p)
    data = p.with_suffix(".json")
    assert meta["sha256"] == sha(data)
    f = read(data)
    assert utc(f["prediction_utc"]) <= utc(meta["recorded_utc"]) <= utc(now())
    return [
        dict(
            r,
            forecast_sha256=meta["sha256"],
            prediction_utc=f["prediction_utc"],
            forecast_saved_utc=meta["recorded_utc"],
        )
        for r in f["forecasts"]
    ]


def canon(s, t):
    if s != "NCAAB":
        a = t["abbreviation"].upper()
        return {
            "GS": "GSW",
            "MON": "MTL",
            "NAS": "NSH",
            "TB": "TBL",
            "NJ": "NJD",
            "LA": "LAK",
            "SJ": "SJS",
            "UTAH": "UTA",
            "VEG": "VGK",
            "WAS": "WSH" if s == "NHL" else "WAS",
        }.get(a, a)
    return norm(t["name"])


def norm(t):
    t = {
        "FSU": "Florida St.",
        "FDU": "Fairleigh Dickinson",
        "San José St.": "San Jose State",
        "St. Thomas (MN)": "St. Thomas",
        "Seattle": "Seattle U",
        "Ole Miss": "Mississippi",
        "UConn": "Connecticut",
        "Southern Miss": "Southern Miss.",
        "Miami (FL)": "Miami FL",
        "Pennsylvania": "Penn",
        "American University": "American",
        "Long Island University": "LIU",
    }.get(t, t)
    return re.sub("[^a-z0-9]", "", t.lower().replace(" state", " st"))


def match(s, day):
    events = {}
    for i in range(3):
        a = get(
            gateway
            + "events?series_id="
            + dict(NBA="4", NHL="6", NCAAB="7")[s]
            + f"&active=true&closed=false&limit=100&offset={100 * i}"
        )["events"]
        for e in a:
            if (
                e["slug"].endswith(day)
                and len(e.get("teams", [])) == 2
                and e.get("startTime")
                and utc(e["startTime"]) > utc(now())
            ):
                events[e["slug"]] = e
        if len(a) < 100:
            break
    for r in latest(s, day):
        if utc(r["scheduled_start_utc"]) <= utc(now()):
            continue
        pair = [r["away_team"], r["home_team"]]
        if s == "NCAAB":
            pair = list(map(norm, pair))
        ids = [
            k
            for k, e in events.items()
            if [canon(s, t) for t in e["teams"]] == pair
            and utc(e["startTime"]) == utc(r["scheduled_start_utc"])
        ]
        yield r, events[ids[0]] if len(ids) == 1 else None


if __name__ == "__main__":
    import sys

    for s in sports:
        l = list(match(s, sys.argv[1]))
        print(
            s,
            len(l),
            sum(bool(e) for r, e in l),
            [(r["away_team"], r["home_team"]) for r, e in l if not e],
        )


def mainlines(e):
    slug = e["slug"]
    assert re.fullmatch("[a-z0-9-]+", slug)
    event = get(gateway + "events/slug/" + slug)["event"]
    assert (
        event["slug"] == slug
        and event["active"]
        and not event["closed"]
        and not event.get("liveStartTime")
        and utc(event["startTime"]) == utc(e["startTime"])
    )
    picks = {}
    for m in event["markets"]:
        kind = m.get("sportsMarketType", "").split("_team_full_game_")
        if len(kind) != 2 or kind[1] not in ("winner", "spread", "total"):
            continue
        k = dict(winner="ML", spread="SPREAD", total="TOTAL")[kind[1]]
        if (
            m.get("status") != "MARKET_STATUS_OPEN"
            or m.get("closed")
            or not m.get("active")
        ):
            continue
        key = m["slug"]
        if slug not in key or not re.fullmatch("[a-z0-9-]+", key):
            continue
        try:
            bid, ask = [float(m[f"best{x}Quote"]["value"]) for x in ("Bid", "Ask")]
            if not (0.02 <= bid < ask <= 0.98 and ask - bid <= 0.08000001):
                continue
            side = next(a for a in m["marketSides"] if a["long"])
            if k == "TOTAL":
                if side["description"].lower() != "over":
                    continue
            elif str(side["teamId"]) != str(e["teams"][0]["id"]):
                continue
            line = None if k == "ML" else float(m["line"])
            if k == "SPREAD" and float(side["description"]) != line:
                continue
            val = (abs(bid + ask - 1), key, line)
            if k not in picks or val < picks[k]:
                picks[k] = val
        except (TypeError, KeyError, ValueError, StopIteration):
            continue
    return picks


def book(key):
    b = get(gateway + "markets/" + key + "/book")["marketData"]
    assert b["marketSlug"] == key and b["state"] == "MARKET_STATE_OPEN"
    bid = max((float(i["px"]["value"]), float(i["qty"])) for i in b["bids"])
    ask = min((float(i["px"]["value"]), float(i["qty"])) for i in b["offers"])
    assert (
        0.01 <= bid[0] < ask[0] < 0.98
        and ask[0] > 0.02
        and ask[0] - bid[0] <= 0.10000001
    )
    return dict(
        bestBid=bid[0],
        bestAsk=ask[0],
        bid_size=bid[1],
        ask_size=ask[1],
        quote_utc=b["transactTime"],
        observed_utc=now(),
    )


def evaluate(r, k, line, q):
    if k == "ML":
        yes = 1 - r["p_home"]
        push = 0
    else:
        z = r["margin" if k == "SPREAD" else "total"]
        yes = sum(
            v
            for a, v in z.items()
            if (int(a) < line if k == "SPREAD" else int(a) > line)
        )
        push = sum(v for a, v in z.items() if int(a) == line)
        assert 0 <= push < 1
        yes /= 1 - push
    choices = []
    for side, p, price, size in [
        ("YES", yes, q["bestAsk"], q["ask_size"]),
        ("NO", 1 - yes, round(1 - q["bestBid"], 6), q["bid_size"]),
    ]:
        if size < 1:
            continue
        fee = math.ceil(6.95 * price * (1 - price) - 1e-10) / 100
        edge = p - price - fee
        name = (
            ("Over" if side == "YES" else "Under")
            if k == "TOTAL"
            else r["away_team" if side == "YES" else "home_team"]
        )
        choices.append(
            dict(
                side=side,
                price=price,
                probability=p,
                fee=fee,
                edge=edge,
                push=push,
                selection=name,
                line=-line if k == "SPREAD" and side == "NO" else line,
                price_type="bestAsk" if side == "YES" else "1-bestBid",
            )
        )
    return max(choices, key=lambda x: x["edge"]) if choices else None
