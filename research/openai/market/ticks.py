import pandas as pd
import polars as pl

c = pl.col
link = pl.read_csv("links.csv").with_columns(
    c("start").str.to_datetime(time_zone="UTC")
)
frames = []
for chunk in pd.read_csv(
    "trades.gz", names=["time", "slug", "yes", "size"], chunksize=120000
):
    t = (
        pl.from_pandas(chunk)
        .join(link, on="slug")
        .with_columns(c("time").str.to_datetime(time_zone="UTC", time_unit="ns"))
    )
    t = t.with_columns(
        (
            (c("start").cast(pl.Datetime("ns", "UTC")) - c("time")).dt.total_seconds()
        ).alias("lead")
    )
    assert t.filter((c("size") <= 0) | ~c("yes").is_between(0, 1)).height == 0
    for minutes in (360, 60, 15, 1):
        x = (
            t.filter(c("lead").is_between(60 * minutes, 60 * (minutes + 30)))
            .group_by("id")
            .agg(
                c("time").max(),
                c("yes").sort_by("time").last(),
                (c("size") * c("yes")).sum().alias("value"),
                c("size").sum(),
                pl.len().alias("count"),
                c("lead").min(),
            )
            .with_columns(pl.lit(minutes).alias("horizon"))
        )
        frames.append(x)
x = (
    pl.concat(frames)
    .group_by(["id", "horizon"])
    .agg(
        c("time").max(),
        c("yes").sort_by("time").last(),
        c("value").sum(),
        c("size").sum(),
        c("count").sum(),
        c("lead").min(),
    )
)
print(x.group_by("horizon").len())
x.write_csv("ticks.csv")
