"""Reduce public US trade prints. No order book or fill assumption."""

import gzip
from pathlib import Path

import polars as pl

c = pl.col


def compact(folder="prints", source="sports.gz"):
    Path(folder).mkdir(exist_ok=True)
    with gzip.open(source, "rb") as f:
        for i in range(5000):
            buf = f.readlines(16000000)
            if not buf:
                break
            if Path("/opt/quant-lab-v2/state/STOP").exists():
                raise SystemExit("stopped")
            df = pl.read_csv(
                b"".join(buf),
                has_header=False,
                new_columns=["utc", "slug", "price", "qty"],
                infer_schema=False,
            )
            df = df.filter(
                c("slug").str.contains(
                    r"^(aec|asc|tsc)-[a-z]+-[a-z0-9]+-[a-z0-9]+-20\d\d-\d\d-\d\d(-(pos-|neg-)?[0-9]+pt5)?$"
                )
            )
            df = df.with_columns(
                c("utc").str.to_datetime(time_zone="UTC", time_unit="ns"),
                c("price").cast(pl.Float64),
                c("qty").cast(pl.Float64),
            )
            df.write_parquet(f"{folder}/{i:04}.parquet")
            if i % 40 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    compact()
    compact("extra_prints", "extra.gz")
