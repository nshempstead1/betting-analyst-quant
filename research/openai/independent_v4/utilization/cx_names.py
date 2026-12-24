"""Schedule-only, symmetric college team aliases. No statistical matching on scores."""

from collections import defaultdict, Counter
import pandas as pd


def aliases(ref, raw):
    a = ref[["day", "hn", "an"]].copy()
    b = raw[["scheduled_start_utc", "hn", "an"]].copy()
    b["day"] = (
        pd.to_datetime(b.scheduled_start_utc, utc=True, format="mixed")
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m-%d")
    )
    known = set(a.hn) | set(a.an)
    used = set(b.hn) | set(b.an)
    proof = defaultdict(lambda: defaultdict(set))
    for anchor, target in [("hn", "an"), ("an", "hn")]:
        k = ["day", anchor]
        pairs = b[~b.duplicated(k, False)].merge(
            a[~a.duplicated(k, False)], on=k, suffixes=("_raw", "_ref"), validate="1:1"
        )
        for name, other, opp in pairs[
            [target + "_raw", target + "_ref", anchor]
        ].values:
            if name not in known:
                proof[name][other].add(opp)
    reverse = Counter(n for d in proof.values() for n in d)
    return {
        x: y
        for x, d in proof.items()
        for y, v in d.items()
        if len(d) == 1 and reverse[y] == 1 and y not in used and len(v) >= 3
    }
