"""Teammate projections from prior rotation stints. No order or account access."""

from collections import Counter

import numpy as np

TEAMS = [
    "ATL",
    "BOS",
    "CLE",
    "NOP",
    "CHI",
    "DAL",
    "DEN",
    "GSW",
    "HOU",
    "LAC",
    "LAL",
    "MIA",
    "MIL",
    "MIN",
    "BKN",
    "NYK",
    "ORL",
    "IND",
    "PHI",
    "PHX",
    "POR",
    "SAC",
    "SAS",
    "OKC",
    "TOR",
    "UTA",
    "MEM",
    "WAS",
    "DET",
    "CHA",
]
TEAM = {x: str(1610612737 + i) for i, x in enumerate(TEAMS)}


def over(mean, threshold=20):
    # Negative binomial scoring distribution, variance = mean + mean^2/10.
    p = 10 / (10 + mean)
    term = p**10
    cdf = term
    for i in range(1, threshold):
        term *= ((i + 9) / i) * (1 - p)
        cdf += term
    return float(np.clip(1 - cdf, 0, 1))


def rotation_features(stints, missing):
    links = Counter()
    off = Counter()
    points = Counter()
    for _, s in stints.groupby(["game_id", "period"]):
        starts = {}
        ends = {}
        for r in s.itertuples():
            starts.setdefault(r.in_time, []).append(r.player_id)
            ends.setdefault(r.out_time, []).append(r.player_id)
        for t, leaving in ends.items():
            entering = starts.get(t, [])
            count = len(set(leaving) & missing)
            for sub in entering:
                if sub not in missing:
                    links[sub] += count / len(entering)
        # Credit points only on entire stints with no absent teammate on court.
        overlap = [
            (i.in_time, i.out_time) for i in s.itertuples() if i.player_id in missing
        ]
        if not overlap:
            continue
        for i in s.itertuples():
            if i.player_id in missing or any(
                a < i.out_time and b > i.in_time for a, b in overlap
            ):
                continue
            off[i.player_id] += (i.out_time - i.in_time) / 60
            points[i.player_id] += i.pts
    return links, off, points


def forecast(logs, rot, team, day, missing):
    history = logs[
        (logs.team_id == team)
        & (logs.game_date.astype(str) < day)
        & ~logs.game_id.str.startswith("001")
    ]
    days = sorted(history.game_date.unique())[-20:]
    if len(days) < 5:
        return []
    history = history[history.game_date.isin(days)]
    recent = history[history.game_date.isin(days[-10:])]
    a = recent.groupby("player_id")[["min", "pts"]].sum()
    a["base"] = (a["min"] / min(10, len(days))).clip(upper=42)
    absent = set(a.index) & set(missing)
    if not absent:
        return []
    s = rot[
        (rot.team_id == team)
        & rot.game_id.isin(history.game_id)
        & (rot.period <= 4)
        & rot.matches_box_score
    ]
    links, off, points = rotation_features(s, absent)
    a = a[~a.index.isin(absent) & (a.base > 0)].copy()
    if len(a) < 6 or a.base.sum() < 120:
        return []
    base = a.base.to_numpy()

    def allocate(w):
        m = base.copy()
        m *= min(1, 240 / m.sum())
        for _ in range(len(m)):
            avail = np.where(m < 42 - 1e-6, w, 0)
            if avail.sum() == 0 or m.sum() > 239.999:
                break
            m += np.minimum(42 - m, avail * (240 - m.sum()) / avail.sum())
        return m

    w = np.sqrt(base) * (42 - base)
    generic = allocate(w)
    m = allocate(w * (1 + np.array([min(links[i], 12) / 4 for i in a.index])))
    result = []
    for j, (pid, b) in enumerate(a.iterrows()):
        rate = b.pts / b["min"]
        adjusted = (points[pid] + 150 * rate) / (off[pid] + 150)
        result.append(
            {
                "player": pid,
                "base": float(b.base),
                "minutes": float(m[j]),
                "points": float(adjusted * m[j]),
                "subs": float(links[pid]),
                "off": float(off[pid]),
                "baseline": over(rate * generic[j]),
                "sub": over(rate * m[j]),
                "lineup": over(adjusted * m[j]),
            }
        )
    return result
