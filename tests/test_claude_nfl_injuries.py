"""Checks on the NFL missing-starters adjustment."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from research.providers.claude.models import nfl_injuries as I


def snaps(weeks=range(1, 7), season=2026) -> pd.DataFrame:
    rows = []
    for w in weeks:
        for team in ("KC", "BUF"):
            rows += [{"season": season, "week": w, "team": team, "player": "Every Down Jr.", "position": "T", "offense_pct": 1.0, "defense_pct": 0.0},
                     {"season": season, "week": w, "team": team, "player": "Half Timer", "position": "LB", "offense_pct": 0.0, "defense_pct": 0.5},
                     {"season": season, "week": w, "team": team, "player": "Rarely Used", "position": "WR", "offense_pct": 0.1, "defense_pct": 0.0},
                     {"season": season, "week": w, "team": team, "player": "The Passer", "position": "QB", "offense_pct": 1.0, "defense_pct": 0.0}]
    return pd.DataFrame(rows)


def report(rows) -> pd.DataFrame:
    return pd.DataFrame([{"season": 2026, "week": w, "team": t, "full_name": n, "report_status": s} for w, t, n, s in rows] or [{"season": 2026, "week": 0, "team": "x", "full_name": "x", "report_status": None}])


class Missing(unittest.TestCase):
    def test_counts_regulars_ruled_out_by_snap_share_and_ignores_quarterbacks(self):
        rep = I.Reports(snaps(), report([(7, "KC", "Every Down", "Out"), (7, "KC", "Half Timer", "Doubtful"), (7, "KC", "Rarely Used", "Out"), (7, "KC", "The Passer", "Out"), (7, "BUF", "Half Timer", "Questionable")]))
        self.assertAlmostEqual(rep.missing("KC", 2026, 7), 1.0 + 0.9 * 0.5)  # the 10% player and the quarterback do not count
        self.assertEqual(rep.missing("BUF", 2026, 7), 0.0)  # questionable players usually play
        self.assertEqual(rep.missing("KC", 2026, 8), 0.0)  # a report is for its own week only

    def test_uses_only_earlier_games_and_needs_three_of_them(self):
        rep = I.Reports(snaps(), report([(3, "KC", "Every Down", "Out"), (4, "KC", "Every Down", "Out")]))
        self.assertIsNone(rep.missing("KC", 2026, 3))  # two earlier games
        self.assertAlmostEqual(rep.missing("KC", 2026, 4), 1.0)
        later = snaps()
        later.loc[(later["week"] >= 4) & (later["player"] == "Every Down Jr."), "offense_pct"] = 0.0
        self.assertAlmostEqual(I.Reports(later, report([(4, "KC", "Every Down", "Out")])).missing("KC", 2026, 4), 1.0)  # week 4 and later snaps are not looked at

    def test_adjustment_moves_toward_the_healthier_team(self):
        p, m = I.adjust(np.array([0.5]), np.array([0.0]), np.array([2.0]), I.slope())  # the home team is missing two more starters
        self.assertLess(m[0], -1.5)
        self.assertLess(p[0], 0.5)
        self.assertLess(I.slope(), 0)
        t = json.loads(I.PARAMS_FILE.read_text())["walk_forward_2024_26"]
        self.assertLess(t["margin_mae_closing_line"], t["margin_mae_with_injuries"])  # still behind the market, and recorded as such


class Live(unittest.TestCase):
    def live(self, rows) -> I.Live:
        games = pd.DataFrame({"season": [2026, 2026], "week": [6, 6], "game_date": ["2026-10-11", "2026-10-12"], "home_team": ["KC", "BUF"], "away_team": ["DEN", "NYJ"]})
        with tempfile.TemporaryDirectory() as d, mock.patch.object(I, "refresh", lambda cache, season: Path(d)), mock.patch.object(I, "read", lambda folder, seasons: I.Reports(snaps(), report(rows))):
            return I.Live(Path(d), games, 2026)

    def test_waits_for_both_teams_reports_and_picks_the_right_week(self):
        now = datetime(2026, 10, 16, 22, tzinfo=timezone.utc)
        only_kc = self.live([(7, "KC", "Every Down", "Out")])
        self.assertIsNone(only_kc.shift("KC", "BUF", "2026-10-18T17:00:00Z", now))  # Buffalo's statuses are not out yet
        both = self.live([(7, "KC", "Every Down", "Out"), (7, "BUF", "Half Timer", "Questionable"), (8, "BUF", "Every Down", "Out")])
        out = both.shift("KC", "BUF", "2026-10-18T17:00:00Z", now)
        self.assertEqual((out["home_missing"], out["away_missing"]), (1.0, 0.0))
        self.assertAlmostEqual(out["points"], round(I.slope(), 2))
        self.assertEqual(both.shift("KC", "BUF", "2026-10-20T00:15:00Z", now)["home_missing"], 1.0)  # Monday night is still week 7
        self.assertIsNone(both.shift("KC", "BUF", "2026-10-22T00:15:00Z", now))  # Thursday is week 8: Kansas City has no week 8 report
        self.assertIsNone(both.shift("KC", "BUF", "2026-10-16T17:00:00Z", now))  # already started

    def test_no_data_means_no_change(self):
        games = pd.DataFrame({"season": [2026], "week": [6], "game_date": ["2026-10-11"], "home_team": ["KC"], "away_team": ["DEN"]})
        with tempfile.TemporaryDirectory() as d, mock.patch.object(I, "refresh", side_effect=OSError("offline")):
            self.assertIsNone(I.Live(Path(d), games, 2026).shift("KC", "BUF", "2026-10-18T17:00:00Z", datetime(2026, 10, 16, tzinfo=timezone.utc)))


if __name__ == "__main__":
    unittest.main()
