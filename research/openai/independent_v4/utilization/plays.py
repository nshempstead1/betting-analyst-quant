"""DEC-011 U02 parallel paper ledger only. No orders or protected tape."""

from daily import *
from collections import Counter
from tempfile import TemporaryDirectory


def validate(s, day):
    batch = STORE / (s + "-" + day)
    p = max(batch.glob("*.receipt")).with_suffix(".json")
    meta = scan.verified(p)
    d = artifacts(s)
    rows = quotes.latest(s, day)
    for proof, arm in zip(meta["inference"], ARMS, strict=True):
        assert proof["model_sha256"] == sha(d / (arm + ".json")) and proof[
            "training_receipt_sha256"
        ] == sha(d / (arm + ".receipt"))
        group = [x for x in rows if x["model_version"] == proof["version"]]
        assert len(group) == proof["rows"] == len({x["game_id"] for x in group})
        for x in group:
            assert (
                x["model_sha256"] == proof["model_sha256"]
                and 0 < x["p_home"] < 1
                and x["game_date"] == day
                and x["sport"] == s
            )
            assert (
                utc(x["observed_utc"])
                <= utc(x["data_cutoff_utc"])
                <= utc(x["prediction_utc"])
                <= utc(x["forecast_saved_utc"])
                < utc(x["scheduled_start_utc"])
            )
            for k in ["margin", "total"]:
                assert abs(sum(x[k].values()) - 1) < 1e-7 and min(x[k].values()) >= 0
    return rows


def pair(s, day, rows):
    events = {}
    filt = "" if s == "NCAAF" else f"series_id={series[s]}&"
    for j in range(25 if s == "NCAAF" else 5):
        a = get(
            quotes.gateway
            + f"events?{filt}active=true&closed=false&limit=100&offset={100 * j}"
        )["events"]
        for e in a:
            if (
                e["slug"].endswith(day)
                and (s != "NCAAF" or e["slug"].startswith("cfb-"))
                and len(e.get("teams", [])) == 2
                and e.get("startTime")
                and utc(e["startTime"]) > utc(now())
            ):
                events[e["slug"]] = e
        if len(a) < 100:
            break
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["game_id"]].append(r)
    for group in grouped.values():
        r = group[0]
        start = utc(r["scheduled_start_utc"])
        if (start - utc(now())).total_seconds() <= 90:
            continue
        college = s in ["NCAAB", "NCAAF"]
        keys = [r["away_team"], r["home_team"]]
        if college:
            keys = list(map(quotes.norm, keys))

        def canon(t):
            if college:
                return quotes.norm(t["name"])
            if s == "NFL":
                return {"WAS": "WSH", "LA": "LAR"}.get(
                    t["abbreviation"].upper(), t["abbreviation"].upper()
                )
            return quotes.canon(s, t)

        matches = [
            e
            for e in events.values()
            if utc(e["startTime"]) == start and [canon(t) for t in e["teams"]] == keys
        ]
        yield group, matches[0] if len(matches) == 1 else None


def eligible(x):
    return x["edge"] >= 0.02 - 1e-10 and (
        x["market"] == "ML"
        or x["open_spread_home" if x["market"] == "SPREAD" else "open_total"]
        is not None
    )


def issue(x, folder):
    i = scan.identity(x)
    p = folder / "issues" / (i + ".json")
    if p.exists():
        scan.verified(p)
        return False
    t = now()
    assert (
        utc(x["forecast_saved_utc"])
        <= utc(x["observed_utc"])
        <= utc(t)
        < utc(x["scheduled_start_utc"]) - dt.timedelta(seconds=10)
    )
    assert 0 <= (utc(t) - utc(x["quote_utc"])).total_seconds() < 1800 and eligible(x)
    rec = scan.persist(
        p,
        dict(
            x, issuance_id=i, issue_utc=t, policy="DEC011-CX-U02-ask2", paper_only=True
        ),
    )
    assert utc(rec["recorded_utc"]) < utc(x["scheduled_start_utc"])
    return True


def tests():
    for market, line, h, a in [
        ("ML", None, 2, 3),
        ("TOTAL", 4, 2, 3),
        ("SPREAD", -1, 2, 4),
    ]:
        x = dict(market=market, line=line, side="YES")
        assert grade.grade(x, h, a) == "WIN" and grade.grade(x, h, a, True) == "VOID"
        assert (
            grade.grade(
                dict(x, side="NO", line=1 if market == "SPREAD" else line), h, a
            )
            == "LOSS"
        )
    assert grade.grade(dict(market="TOTAL", line=5, side="YES"), 3, 2) == "PUSH"
    with TemporaryDirectory(dir=O) as t:
        x = dict(
            provider="fixture",
            model_version="fixture",
            game_id="fixture",
            market_slug="fixture",
            side="YES",
            line=None,
            market="ML",
            edge=0.03,
            forecast_saved_utc=now(),
            observed_utc=now(),
            quote_utc=now(),
            scheduled_start_utc=(utc(now()) + dt.timedelta(hours=1)).isoformat(),
        )
        assert issue(x, Path(t)) and not issue(x, Path(t))
        assert scan.identity(x) != scan.identity(dict(x, model_version="other"))


def publish(s, day):
    tests()
    rows = validate(s, day)
    timestamp = now()
    assert (utc(timestamp) - utc(rows[0]["forecast_saved_utc"])).total_seconds() < 3600
    counts = Counter()
    evaluated = []
    errors = Counter()
    for group, e in pair(s, day, rows):
        check()
        counts["scheduled"] += 1
        if e is None:
            counts["unmapped"] += 1
            continue
        try:
            lines = quotes.mainlines(e)
        except Exception as exc:
            errors[type(exc).__name__] += 1
            continue
        for k, (_, slug, line) in lines.items():
            try:
                q = quotes.book(slug)
            except Exception as exc:
                errors[type(exc).__name__] += 1
                continue
            if not 0 <= (utc(now()) - utc(q["quote_utc"])).total_seconds() < 1800:
                counts["stale"] += 1
                continue
            counts["priced"] += 1
            for r in group:
                a = quotes.evaluate(r, k, line, q)
                if not a:
                    continue
                if (utc(r["scheduled_start_utc"]) - utc(now())).total_seconds() < 30:
                    counts["late_skip"] += 1
                    continue
                x = {k: v for k, v in r.items() if k not in ["margin", "total"]}
                x.update(
                    **a,
                    market=k,
                    market_slug=slug,
                    source="Polymarket US public book",
                    event_id=e["id"],
                    event_slug=e["slug"],
                    **q,
                )
                evaluated.append(x)
                if eligible(x):
                    counts["qualified"] += 1
                    if issue(x, STORE):
                        counts["new"] += 1
                    assert not issue(x, STORE)
    for f in (STORE / "issues").glob("*.json"):
        v = scan.verified(f)
        if v["sport"] != s or v["game_date"] != day:
            continue
        x = next(
            (
                z
                for z in evaluated
                if all(
                    z[k] == v[k] for k in ["game_id", "model_version", "market_slug"]
                )
            ),
            None,
        )
        if not x:
            continue
        state = "ACTIVE" if eligible(x) and scan.identity(x) == f.stem else "WITHDRAWN"
        path = STORE / "changes" / f.stem
        last = max(path.glob("*.json"), default=None)
        prev = scan.verified(last) if last else dict(state="ACTIVE", snapshot=v)
        if state != prev["state"] or x["price"] != prev["snapshot"]["price"]:
            scan.persist(
                path / (now() + ".json"),
                dict(issuance_id=f.stem, state=state, snapshot=x, changed_utc=now()),
            )
    info = dict(
        sport=s,
        game_date=day,
        started_utc=timestamp,
        finished_utc=now(),
        counts=dict(counts),
        errors=dict(errors),
    )
    scan.persist(
        STORE / "scans" / (timestamp + ".json"), dict(info, evaluations=evaluated)
    )
    print(info)


if __name__ == "__main__":
    if sys.argv[1] == "grade":
        grade.grade_all()
    elif sys.argv[1] == "test":
        tests()
        for p in STORE.glob("*-20??-??-??"):
            print(p.name, len(validate(*p.name.split("-", 1))))
    else:
        publish(*sys.argv[1:])
