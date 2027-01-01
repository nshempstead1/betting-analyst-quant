"""Checks on claude_v1: no look-ahead, coherent probabilities, and honest forward grading."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from research.providers.claude.models.game_model import ClaudeGameModel
from research.providers.claude.models.grade import grade, load_forecasts
from research.providers.claude.models.price import market_for, name_resolver, no_vig
from research.providers.claude.models.ratings import RatingParams, TeamRatings, run_ratings

PARAMS = RatingParams(noise=10.0, corr=0.2, sd_team=4.0, drift=0.1, keep=0.6, home_edge=3.0)
COLS = ("home_score", "away_score")


def season(n_teams: int = 12, rounds: int = 40, seed: int = 1) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    att, dfn = rng.normal(0, 4, n_teams), rng.normal(0, 4, n_teams)
    rows = []
    for d in range(rounds):
        order = rng.permutation(n_teams)
        for h, a in zip(order[::2], order[1::2]):
            rows.append({"game_date": (pd.Timestamp("2025-01-01") + pd.Timedelta(days=2 * d)).date().isoformat(), "season": 2025,
                         "home_team": f"T{h}", "away_team": f"T{a}", "neutral_site": 0,
                         "home_score": 101.5 + att[h] - dfn[a] + rng.normal(0, 10), "away_score": 98.5 + att[a] - dfn[h] + rng.normal(0, 10)})
    return pd.DataFrame(rows), att + dfn


class Ratings(unittest.TestCase):
    def test_future_and_same_day_results_never_change_a_prediction(self) -> None:
        g, _ = season()
        base, _ = run_ratings(g, PARAMS, COLS, base=100.0)
        day = g["game_date"].iloc[120]
        changed = g.copy()
        changed.loc[changed["game_date"] >= day, list(COLS)] = 500.0
        alt, _ = run_ratings(changed, PARAMS, COLS, base=100.0)
        seen = g["game_date"] <= day
        pd.testing.assert_frame_equal(base[seen], alt[seen])
        self.assertGreater((base[~seen] - alt[~seen]).abs().to_numpy().max(), 1.0)

    def test_recovers_team_strength_and_grows_more_certain(self) -> None:
        g, strength = season(rounds=80)
        pred, f = run_ratings(g, PARAMS, COLS, base=100.0)
        est = [f.x[f.index[("att", f"T{i}")]] + f.x[f.index[("def", f"T{i}")]] for i in range(len(strength))]
        self.assertGreater(np.corrcoef(est, strength)[0, 1], 0.9)
        self.assertLess(pred["margin_var"].iloc[-1], pred["margin_var"].iloc[0])

    def test_neutral_site_removes_home_edge(self) -> None:
        f = TeamRatings(PARAMS, 100.0)
        f.advance(pd.Timestamp("2025-01-01"), 2025)
        home, _ = f.predict("A", "B")
        neutral, _ = f.predict("A", "B", neutral=True)
        self.assertAlmostEqual(home[0] - home[1], 3.0)
        self.assertAlmostEqual(neutral[0] - neutral[1], 0.0)


class Distribution(unittest.TestCase):
    def setUp(self) -> None:
        self.m = ClaudeGameModel("NFL")
        self.m.margin_sd, self.m.total_sd = 13.0, 13.0
        self.m.margin_lift, self.m.total_lift = {3: 2.5, -3: 2.5, 7: 1.5, -7: 1.5, 0: 0.05}, {}

    def test_win_and_spread_probabilities_agree(self) -> None:
        self.assertAlmostEqual(self.m.cover_prob(4.0, 0.63, 0.0), 0.63, places=4)
        probs = [self.m.cover_prob(4.0, 0.63, line) for line in (3.5, 0.5, -0.5, -2.5, -3.5, -7.5)]
        self.assertEqual(probs, sorted(probs, reverse=True))

    def test_key_number_matters_more_than_an_ordinary_one(self) -> None:
        at = lambda line: self.m.cover_prob(3.0, 0.6, line)  # noqa: E731
        self.assertGreater(at(-2.5) - at(-3.5), 2 * (at(-4.5) - at(-5.5)))

    def test_a_favourite_rounded_to_certain_still_has_a_spread_price(self) -> None:
        self.assertTrue(0.5 < self.m.cover_prob(45.0, 1.0, -35.5) < 1)

    def test_only_version_two_learns_from_lines_outside_the_nfl(self) -> None:
        self.assertNotIn("line", ClaudeGameModel("NBA").signals)
        self.assertIn("line", ClaudeGameModel("NBA", past_lines=True).signals)
        self.assertEqual(ClaudeGameModel("NFL").signals, ClaudeGameModel("NFL", past_lines=True).signals)

    def test_total_at_its_mean_is_even(self) -> None:
        self.assertAlmostEqual(self.m.over_prob(44.5, 44.5), 0.5, delta=0.01)


class Pricing(unittest.TestCase):
    def test_no_vig(self) -> None:
        self.assertAlmostEqual(no_vig(-110, -110), 0.5)
        self.assertAlmostEqual(no_vig(-200, 170) + no_vig(170, -200), 1.0, places=6)

    def test_market_skips_alternates_and_closed_prices(self) -> None:
        def row(**kw):
            return {"matchupId": 1, "status": "open", "isAlternate": False, "type": "spread",
                    "prices": [{"designation": "home", "points": -3.0, "price": -110}, {"designation": "away", "points": 3.0, "price": -110}]} | kw
        self.assertEqual(market_for({"markets_p0": [row(isAlternate=True), row(status="closed"), row(matchupId=2)]}, 1), {})
        self.assertEqual(market_for({"markets_p0": [row()]}, 1)["spread"], -3.0)

    def test_college_names_are_never_guessed(self) -> None:
        r = name_resolver("NCAAB", {"Miami", "Miami OH", "Florida", "Louisiana"})
        self.assertEqual([r("Miami Florida"), r("Miami Ohio"), r("UL - Lafayette")], ["Miami", "Miami OH", "Louisiana"])
        self.assertIsNone(r("Florida Gulf Coast"))

    def test_grading_uses_the_last_forecast_before_the_start(self) -> None:
        base = {"sport": "NBA", "start_utc": "2026-12-17T01:00:00Z", "home": "A", "away": "B", "margin": 1.0, "total": 200.0,
                "pinnacle_p_home": 0.6, "pinnacle_spread": -2.0, "pinnacle_total": 201.0}
        rows = [base | {"p_home": 0.5, "prices_utc": "2026-12-16T10:00:00Z"}, base | {"p_home": 0.7, "prices_utc": "2026-12-16T20:00:00Z"},
                base | {"p_home": 0.99, "prices_utc": "2026-12-17T02:00:00Z"}]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "prices_x.jsonl").write_text("\n".join(map(json.dumps, rows)))
            fc = load_forecasts(Path(tmp))
        self.assertEqual(fc["p_home"].tolist(), [0.7])
        results = pd.DataFrame([{"game_date": "2026-12-16", "home_team": "A", "away_team": "B", "home_win": 1, "margin_home": 5, "total_points": 210}])
        g = grade(fc, results)
        self.assertEqual(g["finished_games"], 1)
        self.assertEqual(g["margin_error"], {"n": 1, "claude_v1": 4.0, "pinnacle": 3.0})


if __name__ == "__main__":
    unittest.main()
