from pathlib import Path
import os, json, hashlib, datetime as dt, sys
import pyarrow.parquet as pq

L = Path("/opt/quant-lab-v2")
O = Path(os.environ["O"])
M = L / "raw_warehouse/manifests/releases/raw_v2_20261222T213826Z_228356.json"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check():
    if (L / "state/STOP").exists():
        raise RuntimeError("STOP")


def dump(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def verify(r):
    check()
    p = Path(r["object_path"])
    if (
        p.resolve()
        != L
        / "raw_warehouse/objects/sha256"
        / r["sha256"][:2]
        / (r["sha256"] + ".parquet")
        or sha(p) != r["sha256"]
        or p.stat().st_size != r["bytes"]
    ):
        raise ValueError(r["dataset_key"])
    q = pq.ParquetFile(p)
    if (q.metadata.num_rows, len(q.schema_arrow)) != (r["rows"], r["cols"]):
        raise ValueError(r["dataset_key"])
    return q


if __name__ == "__main__":
    m = json.loads(M.read_text())
    rows = {}
    for r in m["datasets"]:
        q = verify(r)
        k = r["dataset_key"]
        if k in rows:
            raise ValueError(k)
        rows[k] = [
            r["sha256"],
            r["rows"],
            r["cols"],
            r["data_class"],
            hashlib.sha256(str(q.schema_arrow.remove_metadata()).encode()).hexdigest(),
        ]
    assert (
        len(rows) == m["dataset_count"]
        and sum(v[1] for v in rows.values()) == m["total_rows"]
    )
    dump(
        O / "inventory.json",
        dict(
            verified_utc=now(),
            release_id=m["release_id"],
            manifest_sha256=sha(M),
            rows=m["total_rows"],
            columns=["object_sha256", "rows", "columns", "class", "schema_sha256"],
            datasets=rows,
        ),
    )
    print(len(rows), len(set(v[0] for v in rows.values())), m["total_rows"])
