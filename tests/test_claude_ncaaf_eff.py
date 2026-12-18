"""Checks on the box-score college football model: it reads summaries correctly and never looks ahead."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from research.providers.claude.models import ncaaf_eff as E
from tests.test_claude_ncaaf import fake_games, load


def fake_box(g: pd.DataFrame, seed: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    box = {}
    for r in g.itertuples():
        teams = {}
        for team, pts in ((r.home_team, r.home_score), (r.away_team, r.away_score)):
            plays = int(rng.integers(55, 80))
            succ = int(plays * min(0.6, max(0.25, 0.3 + pts / 150 + rng.normal(0, 0.04))))
            teams[team] = {"yards": 5.5 * plays, "pass_att": 30.0, "rush_att": plays - 30.0, "turnovers": float(rng.integers(0, 4)), "drives": 12, "drive_pts": float(pts), "plays": plays, "succ": succ,
                           "expl": int(rng.integers(1, 8)), "play_yards": plays * (4.0 + pts / 20), "close_plays": plays - 10, "close_succ": max(0, succ - 4), "close_yards": 0.0,
                           "qbs": [{"id": f"{team}-qb{int(rng.random() < 0.15)}", "name": "x", "att": 30.0}]}
        box[str(r.game_id).rsplit("_", 1)[-1]] = teams
    return box


class Summary(unittest.TestCase):
    def test_success_rate_counts_only_scrimmage_plays_and_skips_garbage_time(self):
        play = lambda typ, down, dist, y, hs=0, aw=0, period=1: {"type": {"text": typ}, "start": {"down": down, "distance": dist}, "statYardage": y, "homeScore": hs, "awayScore": aw, "period": {"number": period}}  # noqa: E731
        d = {"boxscore": {"teams": [{"team": {"id": "1", "abbreviation": "aaa"}, "homeAway": "home", "statistics": [{"name": "totalYards", "displayValue": "300"}, {"name": "completionAttempts", "displayValue": "20/30"}, {"name": "thirdDownEff", "displayValue": "4-12"}]},
                                    {"team": {"id": "2", "abbreviation": "bbb"}, "homeAway": "away", "statistics": []}],
                          "players": [{"team": {"id": "1"}, "statistics": [{"name": "passing", "labels": ["C/ATT", "YDS", "AVG", "TD", "INT", "QBR"], "athletes": [{"athlete": {"id": "9", "displayName": "Q"}, "stats": ["20/30", "250", "8.3", "2", "1", "70"]}]}]}]},
             "drives": {"previous": [{"team": {"id": "1"}, "result": "TD", "plays": [play("Rush", 1, 10, 5), play("Pass Reception", 2, 5, 3), play("Rush", 3, 2, 2), play("Punt", 4, 8, 40), play("Pass Interception Return", 1, 10, 12),
                                                                                   play("Rush", 1, 10, 25, hs=45, aw=0, period=4)]}]}}
        out = E.extract("77", d)["teams"]
        a = out["AAA"]
        self.assertEqual((a["yards"], a["pass_att"], a["pass_cmp"], a["third_conv"], a["third_att"]), (300.0, 30.0, 20.0, 4.0, 12.0))
        self.assertEqual((a["plays"], a["succ"], a["expl"]), (5, 3, 1))  # the punt is not a play; the interception is not a success
        self.assertEqual((a["close_plays"], a["close_succ"]), (4, 2))  # the 45-0 fourth-quarter run is left out
        self.assertEqual((a["drives"], a["drive_pts"], a["qbs"][0]["att"]), (1, 7, 30.0))
        self.assertEqual(out["BBB"]["plays"], 0)


class Forecasts(unittest.TestCase):
    def setUp(self):
        self.g = load(fake_games(seasons=(2022, 2023, 2024, 2025), n=12, rounds=10))
        self.box = fake_box(self.g)
        self.sp = {k: {"mean": m, "sd": s, "noise": 0.8, "sd_team": 0.5, "keep": 0.8} for k, (m, s) in E._scale(E.with_box(self.g, self.box), (2022, 2023)).items()}

    def test_later_games_do_not_change_earlier_features(self):
        a = E.features(E.with_box(self.g, self.box), self.sp)
        cut = len(self.g) - 25
        box = dict(self.box)
        for gid in self.g["game_id"].astype(str).str.rsplit("_", n=1).str[-1].iloc[cut:]:
            box[gid] = {t: v | {"close_succ": 0, "succ": 0, "play_yards": 0.0, "drive_pts": 0.0, "turnovers": 6.0, "qbs": [{"id": "new", "name": "n", "att": 40.0}]} for t, v in box[gid].items()}
        h = self.g.copy()
        h.loc[cut:, ["home_score", "away_score"]] = [70.0, 0.0]
        b = E.features(E.with_box(h, box), self.sp)
        day = self.g["game_date"].iloc[cut]
        before = (self.g["game_date"] <= day).to_numpy()  # games on the changed day are forecast before any of them is seen
        np.testing.assert_allclose(a[before].to_numpy(), b[before].to_numpy())

    def test_each_season_is_forecast_from_earlier_seasons_only(self):
        g = E.with_box(self.g, self.box)
        a, _ = E.forecasts(g, self.sp)
        h = self.g.copy()
        last = (h["season"] == 2025).to_numpy()
        h.loc[last, ["home_score", "away_score"]] = h.loc[last, ["away_score", "home_score"]].to_numpy() * 2
        b, info = E.forecasts(E.with_box(h, self.box), self.sp)
        first_day = self.g.loc[last, "game_date"].min()
        rows = ((self.g["season"] == 2025) & (self.g["game_date"] == first_day)).to_numpy()
        np.testing.assert_allclose(a.loc[rows, "margin"].to_numpy(), b.loc[rows, "margin"].to_numpy())  # 2025's own results never reach its fit
        self.assertTrue(a.loc[self.g["season"] <= 2023, "margin"].isna().all())  # nothing is forecast without an earlier season to fit on
        self.assertTrue((a.loc[last, "margin_sd"] > 5).all() and a.loc[last, "p_home"].between(0, 1).all())
        self.assertEqual(sorted(info["fits"]), [2024, 2025])

    def test_a_game_without_a_box_score_still_gets_a_forecast(self):
        box = {k: v for i, (k, v) in enumerate(self.box.items()) if i % 3}
        out, _ = E.forecasts(E.with_box(self.g, box), self.sp)
        self.assertTrue(out.loc[self.g["season"] == 2025, "margin"].notna().all())


if __name__ == "__main__":
    unittest.main()
