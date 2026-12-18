"""Delayed entry probes. Side locked before observing the proxy price."""

from screen import *


def lag(g):
    lookup = (
        pd.read_parquet("quotes.parquet").query("kind=='ml'")[["key", "slug"]].merge(g)
    )
    lookup["morning"] = pd.to_datetime(lookup.day).dt.tz_localize(
        "America/New_York"
    ).dt.tz_convert("UTC") + pd.Timedelta(hours=9)
    import polars as pl

    c = pl.col
    meta = pl.from_pandas(lookup[["slug", "start", "morning"]])
    pieces = []
    files = sorted(Path("prints").glob("*.parquet"))
    for i in range(0, len(files), 8):
        b = (
            pl.read_parquet(files[i : i + 8])
            .filter(c("slug").str.starts_with("aec-"))
            .join(meta, on="slug")
        )
        lead = (c("start") - c("utc")).dt.total_seconds()
        b = b.filter((c("utc") >= c("morning")) & (lead >= 900) & (c("qty") >= 1))
        pieces.append(b.select("slug", "utc", "price", "qty"))
    tape = pl.concat(pieces)

    def first(df):
        return df.group_by("slug").agg(
            c("utc").min(), c("price").sort_by("utc").first()
        )

    begin = first(tape)
    for delay in (5, 30):
        b = tape.join(begin.select("slug", c("utc").alias("from_")), on="slug")
        entry = first(
            b.filter(
                (c("utc") - c("from_"))
                .dt.total_seconds()
                .is_between(delay * 60, (delay + 30) * 60)
            )
        )
        lookup = lookup.merge(
            entry.to_pandas().rename(
                columns={"price": f"lag{delay}", "utc": f"entry{delay}"}
            ),
            on="slug",
            how="left",
        )
    lookup = lookup.merge(begin.to_pandas(), on="slug")
    lookup.to_parquet("delayed.parquet")


if __name__ == "__main__":
    g = pd.read_csv("games.csv")
    g.start = pd.to_datetime(g.start, utc=True)
    lag(g)
