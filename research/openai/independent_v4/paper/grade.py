"""Paper results only. Never reads evaluator outcomes or any order/account endpoint."""

from scan import *
from schedule import cache
import csv


def grade(x, home, away, void=False):
    if void:
        return "VOID"
    if x["market"] == "ML":
        v = away - home
    elif x["market"] == "SPREAD":
        v = (away - home if x["side"] == "YES" else home - away) + x["line"]
    else:
        v = home + away - x["line"]
    if x["market"] != "SPREAD" and x["side"] == "NO":
        v = -v
    return "WIN" if v > 0 else "LOSS" if v < 0 else "PUSH"


def results(s):
    with open(cache(s)) as f:
        for r in csv.DictReader(f):
            if r["home_score"] and r["away_score"]:
                yield r["game_id"], r


def grade_all():
    events = {}
    scores = {}
    stats = Counter()
    for path in (store / "issues").glob("*.json"):
        stop()
        x = verified(path)
        dest = store / "grades" / path.name
        if dest.exists():
            verified(dest)
            stats["existing"] += 1
            continue
        if utc(now()) <= utc(x["scheduled_start_utc"]):
            stats["pregame"] += 1
            continue
        try:
            slug = x["event_slug"]
            if slug not in events:
                events[slug] = get(gateway + "events/slug/" + slug)["event"]
            e = events[slug]
            assert e["id"] == x["event_id"]
            m = next(m for m in e["markets"] if m["slug"] == x["market_slug"])
            status = m["status"]
            if status in ("MARKET_STATUS_VOIDED", "MARKET_STATUS_VOID"):
                result = "VOID"
            elif status == "MARKET_STATUS_RESOLVED":
                prices = list(map(float, json.loads(m["outcomePrices"])))
                if prices in ([1, 0], [0, 1]):
                    result = "WIN" if prices[int(x["side"] == "NO")] == 1 else "LOSS"
                elif prices == [0.5, 0.5]:
                    s = x["sport"]
                    if s not in scores:
                        scores[s] = dict(results(s))
                    r = scores[s].get(x["game_id"])
                    if not r:
                        stats["awaiting_result"] += 1
                        continue
                    assert all(
                        x[k] == r[k] for k in ("home_team", "away_team", "game_date")
                    )
                    result = (
                        "PUSH"
                        if grade(x, float(r["home_score"]), float(r["away_score"]))
                        == "PUSH"
                        else "VOID"
                    )
                else:
                    raise ValueError("ambiguous settlement")
            else:
                stats["unsettled"] += 1
                continue
            persist(
                dest,
                dict(
                    issuance_id=path.stem,
                    issue_sha256=x["sha256"],
                    source="Polymarket US final status",
                    market_slug=x["market_slug"],
                    status=status,
                    graded_utc=now(),
                    grade=result,
                    paper_pnl=(int(result == "WIN") - x["price"] - x["fee"])
                    if result in ["WIN", "LOSS"]
                    else 0,
                ),
            )
            stats[result] += 1
        except Exception as exc:
            stats["error_" + type(exc).__name__] += 1
    print(dict(stats))
    if any(k.startswith("error") for k in stats):
        raise RuntimeError("unresolved grade errors")


if __name__ == "__main__":
    grade_all()
