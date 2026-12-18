"""NFL: how much of each team's regular line-up is ruled out, and what that is worth in points.

For every non-quarterback who played at least 15% of his unit's snaps over the team's last six games,
the official injury report says whether he is Out or Doubtful this week. Adding up those players'
snap shares gives "starters missing" (1.0 = one every-down player). The points value of one missing
starter is measured from past games, as the slope of our model's margin error on the difference in
missing starters. Quarterbacks are left out: the model already has a quarterback feature.

Data: nflverse's public injury-report and snap-count files (no key). Kept outside the repository.

    PYTHONPATH=.:src python -m research.providers.claude.models.nfl_injuries test <nflverse dir> <nfl_games.csv> <model oos.csv>

Result of that test, seasons 2024-26 (778 games), slope refitted before each season on earlier ones:
average margin miss 9.76 points with the adjustment, 9.80 without, 9.61 for the closing line
(change -0.04, 95% interval -0.11 to +0.03); log loss 0.6108 against 0.6126 (-0.0017, interval
-0.0051 to +0.0016); spread picks 51.1% against 49.7%. Right direction, not yet proven, and it
earns no weight next to the closing price.
"""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
PARAMS_FILE = HERE / "nfl_injuries.json"
SOURCE = "https://github.com/nflverse/nflverse-data/releases/download"
FOLDER = "claude_nflverse"
TEAM_FIX = {"LAR": "LA", "OAK": "LV", "SD": "LAC", "STL": "LA", "JAC": "JAX", "WSH": "WAS"}
WEIGHT = {"Out": 1.0, "Doubtful": 0.9}  # doubtful players almost never play
WINDOW, MIN_GAMES, MIN_SHARE = 6, 3, 0.15
MAX_AGE_HOURS, REPORT_DAYS = 6.0, 6.5
SHRINK_GAMES = 150  # the slope is pulled toward zero as if 150 games showed no effect


def _name(s) -> str:
    return re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(s).lower()))


class Reports:
    """Snap counts and injury reports for a set of seasons."""

    def __init__(self, snaps: pd.DataFrame, injuries: pd.DataFrame) -> None:
        s = snaps[snaps["position"] != "QB"].copy()
        s["team"], s["p"] = s["team"].replace(TEAM_FIX), s["player"].map(_name)
        s["share"] = s[["offense_pct", "defense_pct"]].max(axis=1)
        self.games = {k: dict(zip(v["p"], v["share"])) for k, v in s.groupby(["team", "season", "week"])}
        self.order: dict[str, list[tuple[int, int]]] = {}
        for team, season, week in sorted(self.games):
            self.order.setdefault(team, []).append((int(season), int(week)))
        i = injuries.copy()
        i["team"], i["p"] = i["team"].replace(TEAM_FIX), i["full_name"].map(_name)
        self.status = {(int(r.season), int(r.week), r.team, r.p): r.report_status for r in i.itertuples() if isinstance(r.report_status, str) and r.report_status}
        # A team's report counts as published once any of its players carries a game status for that week.
        self.ready = {(s, w, t) for (s, w, t, _) in self.status}

    def missing(self, team: str, season: int, week: int) -> float | None:
        """Snap share of regulars ruled Out or Doubtful for this game. None without enough earlier games."""
        team = TEAM_FIX.get(team, team)
        before = [sw for sw in self.order.get(team, []) if sw < (season, week)][-WINDOW:]
        if len(before) < MIN_GAMES:
            return None
        base: dict[str, float] = {}
        for sw in before:
            for p, share in self.games[(team, *sw)].items():
                base[p] = base.get(p, 0.0) + share / len(before)
        return float(sum(WEIGHT.get(self.status.get((season, week, team, p)), 0.0) * b for p, b in base.items() if b >= MIN_SHARE))


def read(folder: str | Path, seasons) -> Reports:
    folder = Path(folder)
    got = [[pd.read_csv(folder / f"{kind}_{y}.csv", low_memory=False) for y in seasons if (folder / f"{kind}_{y}.csv").exists()] for kind in ("snap_counts", "injuries")]
    if not got[0] or not got[1]:
        raise FileNotFoundError("no nflverse files")
    return Reports(pd.concat(got[0]), pd.concat(got[1]))


def slope() -> float:
    return float(json.loads(PARAMS_FILE.read_text())["points_per_missing_starter"])


def _fit(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    return float((x * y).sum() / (x * x).sum()) * len(x) / (len(x) + SHRINK_GAMES)


def history(folder: str | Path, games_csv: str | Path, oos_csv: str | Path) -> pd.DataFrame:
    """Past games with our model's walk-forward forecast and each side's missing starters."""
    g = pd.read_csv(games_csv, usecols=["game_id", "season", "week", "game_date", "home_team", "away_team", "margin_home", "market_spread_home", "market_fair_prob_home", "home_win"])
    d = g.merge(pd.read_csv(oos_csv)[["game_id", "p_home", "margin"]], on="game_id")
    rep = read(folder, range(int(d["season"].min()) - 2, int(d["season"].max()) + 1))
    for side in ("home", "away"):
        d[f"{side}_missing"] = [rep.missing(t, int(s), int(w)) for t, s, w in zip(d[f"{side}_team"], d["season"], d["week"])]
    d = d.dropna(subset=["home_missing", "away_missing", "margin_home"]).reset_index(drop=True)
    d["missing"] = d["home_missing"].astype(float) - d["away_missing"].astype(float)
    return d


def adjust(p_home: np.ndarray, margin: np.ndarray, missing: np.ndarray, b: float | np.ndarray, sd: float = 13.5) -> tuple[np.ndarray, np.ndarray]:
    return norm.cdf(norm.ppf(np.clip(p_home, 1e-4, 1 - 1e-4)) + b * missing / sd), margin + b * missing


def test(d: pd.DataFrame, first: int = 2024) -> dict:
    from research.providers.claude.models.ncaaf import _boot, _ll

    d = d.copy()
    d["b"] = np.nan
    for s in sorted(set(d["season"][d["season"] >= first])):
        tr = d[d["season"] < s]
        d.loc[d["season"] == s, "b"] = _fit(tr["missing"].to_numpy(), (tr["margin_home"] - tr["margin"]).to_numpy())
    t = d[d["season"] >= first]
    p2, m2 = adjust(t["p_home"].to_numpy(), t["margin"].to_numpy(), t["missing"].to_numpy(), t["b"].to_numpy())
    y, wk, actual = t["home_win"].to_numpy(float), (t["season"] * 100 + t["week"]).to_numpy(), t["margin_home"].to_numpy()
    dm = np.abs(actual - m2) - np.abs(actual - t["margin"].to_numpy())
    dl = _ll(p2, y) - _ll(t["p_home"].to_numpy(), y)
    out = {"games": int(len(t)), "slopes": {int(s): round(float(v), 3) for s, v in t.groupby("season")["b"].first().items()},
           "margin_mae": {"model": round(float(np.abs(actual - t["margin"]).mean()), 3), "with_injuries": round(float(np.abs(actual - m2).mean()), 3), "change": round(float(dm.mean()), 3), "ci95": _boot(dm, wk)},
           "log_loss": {"model": round(float(_ll(t["p_home"].to_numpy(), y).mean()), 4), "with_injuries": round(float(_ll(p2, y).mean()), 4), "change": round(float(dl.mean()), 4), "ci95": _boot(dl, wk)}}
    has = t["market_spread_home"].notna().to_numpy()
    line, res = t["market_spread_home"].to_numpy()[has], (actual + t["market_spread_home"].to_numpy())[has]
    out["margin_mae"]["closing_line"] = round(float(np.abs(res).mean()), 3)
    for name, m in (("model", t["margin"].to_numpy()), ("with_injuries", m2)):
        gap = m[has] + line
        live = (np.abs(gap) >= 1) & (res != 0)
        out.setdefault("spread_picks", {})[name] = {"n": int(live.sum()), "win_rate": round(float(np.where(gap > 0, res > 0, res < 0)[live].mean()), 4)}
    out["slope_all_games"] = {"games": int(len(d)), "points_per_missing_starter": round(_fit(d["missing"].to_numpy(), (d["margin_home"] - d["margin"]).to_numpy()), 3)}
    return out


# ---------------------------------------------------------------------------------------------
# Live use. Public downloads only; if anything is missing the caller gets None and changes nothing.

def refresh(cache: Path, season: int, now: float | None = None) -> Path:
    import requests

    folder, now = Path(cache) / FOLDER, now or time.time()
    folder.mkdir(parents=True, exist_ok=True)
    for kind, years in (("snap_counts", (season - 1, season)), ("injuries", (season,))):
        for y in years:
            path = folder / f"{kind}_{y}.csv"
            if path.exists() and (y < season or now - path.stat().st_mtime < MAX_AGE_HOURS * 3600):
                continue
            try:
                r = requests.get(f"{SOURCE}/{kind}/{kind}_{y}.csv", timeout=25)
                if r.status_code == 200 and r.content[:6] in (b"game_i", b"season"):
                    tmp = path.with_suffix(".tmp")
                    tmp.write_bytes(r.content)
                    tmp.replace(path)
            except Exception:
                pass  # keep the file already on disk
    return folder


def _tuesday(day):
    return day - timedelta(days=(day.weekday() - 1) % 7)


class Live:
    """Missing starters for this week's games."""

    def __init__(self, cache: Path, games: pd.DataFrame, season: int) -> None:
        self.season, self.rep, self.b = season, None, slope()
        last = games[games["season"] == season].sort_values("game_date").iloc[-1]
        self.anchor = (_tuesday(pd.Timestamp(last["game_date"]).date()), int(last["week"]))  # NFL weeks run Tuesday to Monday
        try:
            self.rep = read(refresh(cache, season), (season - 1, season))
        except Exception:
            self.rep = None

    def team(self, team: str, start_utc: str, now: datetime) -> float | None:
        """None when the team's game statuses for that week are not published yet, or there is no data."""
        if self.rep is None or not (timedelta(0) < datetime.fromisoformat(start_utc.replace("Z", "+00:00")) - now <= timedelta(days=REPORT_DAYS)):
            return None
        code = TEAM_FIX.get(team, team)
        day = (datetime.fromisoformat(start_utc.replace("Z", "+00:00")) - timedelta(hours=5)).date()  # US Eastern, near enough for a week number
        week = self.anchor[1] + (_tuesday(day) - self.anchor[0]).days // 7
        return self.rep.missing(code, self.season, week) if (self.season, week, code) in self.rep.ready else None

    def shift(self, home: str, away: str, start_utc: str, now: datetime | None = None) -> dict | None:
        now = now or datetime.now(timezone.utc)
        h, a = self.team(home, start_utc, now), self.team(away, start_utc, now)
        if h is None or a is None:
            return None
        return {"home_missing": round(h, 2), "away_missing": round(a, 2), "points": round(self.b * (h - a), 2)}


if __name__ == "__main__":
    print(json.dumps(test(history(sys.argv[2], sys.argv[3], sys.argv[4])), indent=1))
