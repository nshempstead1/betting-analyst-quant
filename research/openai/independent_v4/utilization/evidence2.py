"""Reconcile durable U02 issues to pregame forecasts and observed scans."""

from plays import *


def audit():
    train = []
    runs = []
    seals = {}
    models = {}
    all_sources = {}
    scanrows = []
    for s in series:
        d = artifacts(s)
        for a in ARMS:
            r = read(d / (a + ".receipt"))
            assert r["model_artifact_hash"] == sha(d / (a + ".json"))
            models[r["version"]] = r["model_artifact_hash"]
            # Prior code wrote the end of training under first_test.
            detail = r["evaluation_results"]
            if detail["first_test"] == r["historical_fit_cutoff"]:
                days = pd.read_parquet(d / "history.parquet", columns=["season", "day"])
                detail["first_test"] = days.day[days.season == r["seasons"][-2]].min()
            r["private_receipt_sha256"] = sha(d / (a + ".receipt"))
            r["source_files_read"] = refs(r["source_files_read"], all_sources)
            train.append(r)
    for p in sorted(STORE.glob("*-20??-??-??/*.receipt")):
        b = scan.verified(p.with_suffix(".json"))
        z = b["forecasts"]
        assert len({(x["game_id"], x["model_version"]) for x in z}) == len(z)
        for x in z:
            assert models[x["model_version"]] == x["model_sha256"]
            assert (
                utc(x["observed_utc"])
                <= utc(x["data_cutoff_utc"])
                <= utc(b["prediction_utc"])
                <= utc(b["recorded_utc"])
                < utc(x["scheduled_start_utc"])
            )
            seals[b["sha256"], x["model_version"], x["game_id"]] = x
        for v in b["inference"]:
            v["live_files"] = refs(v["live_files"], all_sources)
            assert v["rows"] == sum(x["model_version"] == v["version"] for x in z)
        runs.append(
            dict(
                sport=z[0]["sport"],
                day=z[0]["game_date"],
                scheduled=b["scheduled"],
                games=len(set(x["game_id"] for x in z)),
                starts=Counter(x["scheduled_start_utc"] for x in z),
                **{k: v for k, v in b.items() if k not in ("scheduled", "forecasts")},
            )
        )
    expected = set()
    all_issues = set()
    issued = []
    distinct = set()
    quotes_seen = []
    for f in sorted((STORE / "scans").glob("*.json")):
        row = scan.verified(f)
        xs = row.pop("evaluations")
        scanrows.append(row)
        for x in xs:
            quotes_seen.append(x["observed_utc"])
            if eligible(x):
                expected.add(scan.identity(x))
    for f in sorted((STORE / "issues").glob("*.json")):
        x = scan.verified(f)
        assert (
            f.stem == scan.identity(x) == x["issuance_id"]
            and x["paper_only"]
            and eligible(x)
        )
        base = seals[x["forecast_sha256"], x["model_version"], x["game_id"]]
        assert (
            base["scheduled_start_utc"] == x["scheduled_start_utc"]
            and base["model_sha256"] == x["model_sha256"]
        )
        assert (
            utc(x["forecast_saved_utc"])
            <= utc(x["observed_utc"])
            <= utc(x["issue_utc"])
            <= utc(x["recorded_utc"])
            < utc(x["scheduled_start_utc"])
        )
        assert 0 <= (utc(x["issue_utc"]) - utc(x["quote_utc"])).total_seconds() < 1800
        assert (
            abs(x["price"] - (x["bestAsk"] if x["side"] == "YES" else 1 - x["bestBid"]))
            < 1e-6
        )
        assert abs(x["probability"] - x["price"] - x["fee"] - x["edge"]) < 1e-7
        assert not issue(x, STORE)
        all_issues.add(f.stem)
        distinct.add((x["event_slug"], x["market_slug"], x["side"], x["line"]))
        result = STORE / "grades" / f.name
        if result.exists():
            assert scan.verified(result)["issue_sha256"] == x["sha256"]
        issued.append(
            dict(
                graded=result.exists(),
                **{
                    k: x[k]
                    for k in (
                        "issuance_id",
                        "model_version",
                        "sport",
                        "market",
                        "price_type",
                        "quote_utc",
                        "issue_utc",
                        "recorded_utc",
                        "scheduled_start_utc",
                        "sha256",
                    )
                },
            )
        )
    assert expected == all_issues
    summary = dict(
        utc=now(),
        versions=len(models),
        games=sum(r["games"] for r in runs),
        forecasts=len(seals),
        issues=len(issued),
        unique_selections=len(distinct),
        by_version=Counter(v["model_version"] for v in issued),
        by_sport=Counter(v["sport"] for v in issued),
        by_market=Counter(v["market"] for v in issued),
        graded=sum(v["graded"] for v in issued),
        missing=0,
        late=0,
        duplicate_replay_additions=0,
        price_observations_utc=[min(quotes_seen), max(quotes_seen)],
    )
    d = O / ("audit-" + now().replace(":", ""))
    d.mkdir()
    for name, obj in dict(
        training=train,
        inference=runs,
        files=all_sources,
        issues=issued,
        scans=scanrows,
        summary=summary,
    ).items():
        raw = encode(obj)
        assert not any(
            t in raw
            for t in [
                "/opt/",
                "/root/",
                '"price":',
                '"p_home":',
                '"home_team":',
                '"selection":',
                '"weights":',
            ]
        )
        dump(d / (name + ".json"), obj)
    print(summary)


def refs(data, all_sources):
    ids = []
    for k, v in data.items():
        key = digest([k, v])
        all_sources[key] = dict(file=k, **v)
        ids.append(key)
    return ids


if __name__ == "__main__":
    audit()
