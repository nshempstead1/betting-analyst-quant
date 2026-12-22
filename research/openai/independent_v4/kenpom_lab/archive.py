"""Private normalized archive only. No transport or credentials. Source https://kenpom.com."""

from datetime import date, timedelta
from collections import defaultdict
from bisect import bisect_left
from pathlib import Path
import csv, math, hashlib, json, io

COLUMNS = ["season", "team", "archive_date", "preseason", "available_date", "adj_em"]


class Archive:
    def __init__(self, rows, season_start):
        self.pre = {}
        self.pre_dates = {}
        self.daily = defaultdict(list)
        self.keys = {}
        seen = set()
        for r in rows:
            if set(r) != set(COLUMNS):
                raise ValueError("Unexpected schema")
            s = int(r["season"])
            t = r["team"]
            key = (s, t)
            day = date.fromisoformat(r["archive_date"])
            available = date.fromisoformat(r["available_date"])
            v = float(r["adj_em"])
            first = season_start[s]
            if (
                not math.isfinite(v)
                or not t
                or t.strip() != t
                or available < day
                or day > date(2026, 12, 14)
            ):
                raise ValueError("Invalid snapshot")
            if r["preseason"] == "true":
                if key in self.pre or available > first:
                    raise ValueError("Invalid preseason prior")
                self.pre[key] = v
                self.pre_dates[key] = available.isoformat()
            elif r["preseason"] == "false":
                if day < first or (key, day) in seen:
                    raise ValueError("Invalid daily rating or revision")
                seen.add((key, day))
                self.daily[key].append((day, available, v))
            else:
                raise ValueError("Invalid flag")
        for key, rows in self.daily.items():
            rows.sort()
            self.keys[key] = [v[1] for v in rows]
            if self.keys[key] != sorted(self.keys[key]):
                raise ValueError("Unresolved publication ordering")

    def lookup(self, s, t, day):
        key = (s, t)
        if key not in self.keys:
            return None
        dt = date.fromisoformat(day)
        i = bisect_left(self.keys[key], dt) - 1
        if i < 0:
            return None
        a, b, v = self.daily[key][i]
        if (dt - a).days > 7:
            return None
        j = i - 1
        while j >= 0 and (a - self.daily[key][j][0]).days < 7:
            j -= 1
        rate = None
        if j >= 0:
            old, _, base = self.daily[key][j]
            span = (a - old).days
            if span <= 21:
                rate = 7 * (v - base) / span
        return dict(
            id=(s, t, a), pre=self.pre.get(key), value=v, rate=rate, age=(dt - a).days
        )


def load(manifest, starts):
    path = Path(manifest)
    info = json.loads(path.read_text())
    if not all(
        info.get(k) is True
        for k in (
            "validated",
            "historical_availability_verified",
            "private_research_allowed",
            "team_crosswalk_verified",
            "final_and_change_fields_excluded",
        )
    ):
        raise ValueError("Central verification incomplete")
    file = path.parent / "ratings.csv"
    if file.is_symlink():
        raise ValueError("No symbolic links")
    payload = file.read_bytes()
    if hashlib.sha256(payload).hexdigest() != info["sha256"]:
        raise ValueError("Archive digest mismatch")
    with io.StringIO(payload.decode("utf8")) as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != COLUMNS:
            raise ValueError("Whitelist only")
        return Archive(rows, starts)
