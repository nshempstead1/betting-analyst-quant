from base import T, O, sha, stop
from pathlib import Path
from datetime import datetime, timezone
import os, json, tempfile

root = O.parent / "forecast/data"
sports = dict(
    NHL="hockey/nhl", NBA="basketball/nba", NCAAB="basketball/mens-college-basketball"
)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def utc(t):
    x = datetime.fromisoformat(t.replace("Z", "+00:00"))
    if x.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("require UTC")
    return x


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(data.encode())
        f.flush()
        os.fchmod(f.fileno(), 0o400)
        os.fsync(f.fileno())
        os.link(f.name, path)
    for p in (path.parent, root):
        fd = os.open(p, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False) + "\n"


def batch(s, day):
    assert s in sports and datetime.strptime(day, "%Y-%m-%d").date().isoformat() == day
    return root / f"{s}-{day}"
