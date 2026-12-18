from pathlib import Path

import pandas as pd
import polars as pl

from games import fix

c = pl.col


def aliases(slugs, d):
    keys = {
        s[4:].split("-20")[0] + "-20" + s.split("-20")[1][:8]
        for s in slugs
        if s.startswith("aec-cfb-")
    }
    obs = {}
    ref = {}
    for bucket, seq in [(obs, keys), (ref, d[d.sport == "NCAAF"].key)]:
        for k in seq:
            for ix, v in enumerate(k.split("-")[1:3]):
                bucket.setdefault(v, set()).add((ix, k[-10:]))
    mapping = {}
    for v, a in obs.items():
        r = sorted([(len(a & b), k) for k, b in ref.items()], reverse=True)
        if r[0][0] >= max(0.7 * len(a), 5) and r[0][0] >= r[1][0] + 2:
            mapping[v] = r[0][1]
        elif v in ref and len(a & ref[v]) >= max(0.65 * len(a), 3):
            mapping[v] = v
    return mapping


def crosswalk(slugs, games):
    alias = aliases(
        pl.scan_parquet("prints/*.parquet")
        .select(c("slug").unique())
        .collect(engine="streaming")["slug"]
        .to_list(),
        games,
    )
    game = set(games.key)
    for s in slugs:
        parts = s.split("-")
        kind, sport, away, home = parts[:4]
        if sport == "cfb":
            away, home = [alias.get(k, "?") for k in (away, home)]
        elif sport != "cbb":
            away, home = [fix(sport.upper(), k.upper()).lower() for k in (away, home)]
        key = "-".join([sport, away, home, *parts[4:7]])
        if key not in game:
            continue
        if kind == "aec" and len(parts) == 7:
            yield s, key, "ml", 0.0
        if kind == "asc" and len(parts) == 9:
            yield (
                s,
                key,
                "spread",
                float(parts[-1].replace("pt", ".")) * (-1 if parts[-2] == "neg" else 1),
            )
        if kind == "tsc" and len(parts) == 8:
            yield s, key, "total", float(parts[-1].replace("pt", "."))


def main(folder="prints", output="quotes.parquet"):
    games = pd.read_csv("games.csv")
    games.start = pd.to_datetime(games.start, utc=True)
    src = pl.scan_parquet(f"{folder}/*.parquet")
    slugs = src.select(c("slug").unique()).collect(engine="streaming")["slug"].to_list()
    meta = pd.DataFrame(
        crosswalk(slugs, games), columns=["slug", "key", "kind", "line"]
    ).merge(games[["key", "start", "sport"]], on="key")
    meta = meta[~meta.duplicated(["key", "kind", "line"], keep=False)]
    print(meta.groupby(["sport", "kind"]).size(), flush=True)
    lookup = pl.from_pandas(meta[["slug", "start"]])
    src = (
        src.join(lookup.lazy(), on="slug")
        .with_columns((c("start") - c("utc")).dt.total_seconds().alias("lead"))
        .filter(
            (c("lead") >= 900) & (c("price") > 0) & (c("price") < 1) & (c("qty") > 0)
        )
    )
    agg = [
        c("utc").min().alias("first"),
        c("price").sort_by("utc").first().alias("open"),
    ]
    for h in [360, 60, 15]:
        cond = c("lead").is_between(h * 60, h * 60 + 1799)
        agg.extend(
            [
                c("utc").filter(cond).max().alias(f"t{h}"),
                c("price")
                .filter(cond)
                .sort_by(c("utc").filter(cond))
                .last()
                .alias(f"p{h}"),
                c("qty").filter(cond).sum().alias(f"q{h}"),
                cond.sum().alias(f"n{h}"),
            ]
        )
    files = sorted(Path(folder).glob("*.parquet"))
    chunks = []
    for i in range(0, len(files), 5):
        b = (
            pl.read_parquet(files[i : i + 5])
            .join(lookup, on="slug")
            .with_columns((c("start") - c("utc")).dt.total_seconds().alias("lead"))
            .filter(
                (c("lead") >= 900)
                & (c("price") > 0)
                & (c("price") < 1)
                & (c("qty") > 0)
            )
        )
        chunks.append(b.group_by("slug").agg(agg))
        if i % 75 == 0:
            print(i, flush=True)
    allq = pl.concat(chunks)
    combine = [c("first").min(), c("open").sort_by("first").first()]
    for h in [360, 60, 15]:
        combine.extend(
            [
                c(f"t{h}").max(),
                c(f"p{h}").sort_by(f"t{h}", nulls_last=False).last(),
                c(f"q{h}").sum(),
                c(f"n{h}").sum(),
            ]
        )
    x = allq.group_by("slug").agg(combine).to_pandas()
    meta.merge(x, on="slug").to_parquet(output, index=False)


if __name__ == "__main__":
    main()
    main("extra_prints", "totals.parquet")
