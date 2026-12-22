from quotes import *
import sys


def candidates(s, day, counts, errors):
    for r, e in match(s, day):
        stop()
        counts["scheduled"] += 1
        if not e:
            counts["unmapped"] += 1
            continue
        counts["mapped"] += 1
        try:
            lines = mainlines(e)
        except Exception as exc:
            errors["event_" + type(exc).__name__] += 1
            continue
        for k, (_, key, line) in lines.items():
            counts[k + "_main"] += 1
            try:
                q = book(key)
            except Exception as exc:
                errors["book_" + type(exc).__name__] += 1
                continue
            a = evaluate(r, k, line, q)
            if not a:
                counts["thin"] += 1
                continue
            if not 0 <= (utc(now()) - utc(q["quote_utc"])).total_seconds() < 1800:
                counts["stale"] += 1
                continue
            counts[k + "_priced"] += 1
            row = {k1: v for k1, v in r.items() if k1 not in ["margin", "total"]}
            row.update(
                **a,
                market=k,
                market_slug=key,
                source="Polymarket US public book",
                event_id=e["id"],
                event_slug=e["slug"],
                **q,
            )
            yield row


def identity(x):
    return hashlib.sha256(
        encode(
            [
                x[k]
                for k in (
                    "provider",
                    "model_version",
                    "game_id",
                    "market_slug",
                    "side",
                    "line",
                )
            ]
        ).encode()
    ).hexdigest()


def eligible(x):
    return (
        "_informed_" in x["model_version"]
        and x["edge"] >= 0.02 - 1e-10
        and (
            x["market"] == "ML"
            or x["open_spread_home" if x["market"] == "SPREAD" else "open_total"]
            is not None
        )
    )


def persist(path, obj):
    save(path, encode(obj))
    receipt = dict(recorded_utc=now(), sha256=sha(path))
    save(path.with_suffix(".receipt"), encode(receipt))
    return receipt


def verified(p):
    meta = read(p.with_suffix(".receipt"))
    assert meta["sha256"] == sha(p)
    return dict(read(p), **meta)


def issue(x, folder=store):
    i = identity(x)
    path = folder / "issues" / (i + ".json")
    if path.exists():
        verified(path)
        return False
    when = now()
    assert (
        utc(x["forecast_saved_utc"])
        <= utc(x["observed_utc"])
        <= utc(when)
        < utc(x["scheduled_start_utc"])
    )
    assert 0 <= (utc(when) - utc(x["quote_utc"])).total_seconds() < 1800
    persist(
        path,
        dict(
            x,
            issuance_id=i,
            issue_utc=when,
            policy="DEC011-CX-ask2-v1",
            paper_only=True,
        ),
    )
    return True


def publish(s, day):
    timestamp = now()
    counts = Counter()
    errors = Counter()
    evaluations = []
    for x in candidates(s, day, counts, errors):
        stop()
        evaluations.append(x)
        if (utc(x["scheduled_start_utc"]) - utc(now())).total_seconds() < 10:
            counts["timing_skips"] += 1
            continue
        if eligible(x):
            counts["qualified"] += 1
            if issue(x):
                counts["new"] += 1
        else:
            counts["below_or_ineligible"] += 1
    active = {identity(x) for x in evaluations if eligible(x)}
    # Change feed is separate. No deletion or reissuance after a withdrawal.
    for p in (store / "issues").glob("*.json"):
        r = verified(p)
        if (
            r["sport"] != s
            or r["game_date"] != day
            or utc(r["scheduled_start_utc"]) <= utc(now())
        ):
            continue
        cur = next(
            (
                x
                for x in evaluations
                if x["game_id"] == r["game_id"] and x["market"] == r["market"]
            ),
            None,
        )
        if cur is None:
            continue
        state = "ACTIVE" if p.stem in active else "WITHDRAWN"
        revisions = store / "changes" / p.stem
        prev = max(revisions.glob("*.json"), default=None)
        prior = verified(prev) if prev else dict(state="ACTIVE", snapshot=r)
        if state != prior["state"] or (
            state == "ACTIVE"
            and any(
                cur[k] != prior["snapshot"][k]
                for k in ("price", "probability", "model_sha256")
            )
        ):
            persist(
                revisions / (now() + ".json"),
                dict(issuance_id=p.stem, state=state, snapshot=cur, changed_utc=now()),
            )
    result = dict(
        sport=s,
        day=day,
        started_utc=timestamp,
        completed_utc=now(),
        counts=dict(counts),
        errors=dict(errors),
    )
    persist(
        store / "scans" / (timestamp + ".json"), dict(result, evaluations=evaluations)
    )
    print(result)


if __name__ == "__main__":
    for s in sys.argv[2:] or sports:
        publish(s, sys.argv[1])
