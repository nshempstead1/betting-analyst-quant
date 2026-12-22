from scan import *
from collections import defaultdict


def audit(day):
    issues = [
        verified(p)
        for p in (store / "issues").glob("*.json")
        if read(p)["game_date"] == day
    ]
    scans = [
        verified(p)
        for p in sorted((store / "scans").glob("*.json"))
        if read(p)["day"] == day
    ]
    ids = {x["issuance_id"] for x in issues}
    assert len(ids) == len(issues)
    rows = []
    for s in sports:
        games = latest(s, day)
        batch = read(max((store / f"{s}-{day}").glob("*.json")))
        runs = [r for r in scans if r["sport"] == s]
        scan = runs[-1]
        plays = [x for x in issues if x["sport"] == s]
        prices = scan["evaluations"]
        qualified = {identity(x) for r in runs for x in r["evaluations"] if eligible(x)}
        assert qualified == {x["issuance_id"] for x in plays}
        starts = Counter()
        for x in plays:
            assert identity(x) == x["issuance_id"] and eligible(x)
            assert (
                utc(x["prediction_utc"])
                <= utc(x["forecast_saved_utc"])
                <= utc(x["observed_utc"])
                <= utc(x["issue_utc"])
                <= utc(x["recorded_utc"])
            )
            assert (
                0 <= (utc(x["issue_utc"]) - utc(x["quote_utc"])).total_seconds() < 1800
            )
            assert abs(x["probability"] - x["price"] - x["fee"] - x["edge"]) < 1e-10
            starts[x["scheduled_start_utc"]] += 1
        versions = {}
        for g in games:
            a = versions.setdefault(
                g["model_version"], dict(hash=g["model_sha256"], forecast=0, issued=0)
            )
            a["forecast"] += 1
        for x in plays:
            versions[x["model_version"]]["issued"] += 1
        rows.append(
            dict(
                sport=s,
                scheduled=batch["scheduled"],
                forecast=len(games),
                added=batch["added"],
                history_through=games[0]["history_through"],
                prediction_utc=batch["prediction_utc"],
                versions=versions,
                forecast_saved_utc=games[0]["forecast_saved_utc"],
                scheduled_start_counts=Counter(g["scheduled_start_utc"] for g in games),
                mapped=scan["counts"].get("mapped", 0),
                priced=Counter(x["market"] for x in prices),
                last_scan_qualified=scan["counts"].get("qualified", 0),
                issues=len(plays),
                writes=len(plays),
                missing_writes=len(qualified - ids),
                unpriced=sum(x.get("price") is None for x in plays),
                late=sum(
                    utc(x["recorded_utc"]) >= utc(x["scheduled_start_utc"])
                    for x in plays
                ),
                unique_games=len(set(x["game_id"] for x in plays)),
                by_market=Counter(x["market"] for x in plays),
                start_counts=starts,
                write_times=sorted(x["recorded_utc"] for x in plays),
                last_success=scan["recorded_utc"],
                errors=scan["errors"],
                scan_sha256=scan["sha256"],
                ledger_digest=hashlib.sha256(
                    encode(sorted(x["sha256"] for x in plays)).encode()
                ).hexdigest(),
            )
        )
    return dict(
        provider="codex",
        policy="DEC011-CX-ask2-v1",
        date=day,
        receipts=rows,
        next_run=None,
        timer="evaluator confirmation pending",
    )


if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1]), indent=2, sort_keys=True))
