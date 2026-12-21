"""Checks on the college football board: no look-ahead, safe team matching, honest labels."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from research.providers.claude.models import board, ncaaf


def fake_games(seasons=(2024, 2025, 2026), n: int = 12, rounds: int = 10, seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    strength = rng.normal(0, 8, n)
    rows = []
    for s in seasons:
        for r in range(rounds):
            order = rng.permutation(n)
            for h, a in zip(order[::2], order[1::2]):
                rows.append({"game_id": f"{s}_2_{r + 1}_{s}{r:02d}{h:02d}", "season": s, "game_date": (pd.Timestamp(f"{s}-09-01") + pd.Timedelta(days=7 * r)).date().isoformat(),
                             "home_team": f"T{h}", "away_team": f"T{a}", "home_score": float(round(max(0, 28 + strength[h] / 2 - strength[a] / 2 + 2 + rng.normal(0, 9)))),
                             "away_score": float(round(max(0, 26 + strength[a] / 2 - strength[h] / 2 + rng.normal(0, 9)))), "neutral_site": 0})
    return pd.DataFrame(rows)


def load(df: pd.DataFrame) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as d:
        df.to_csv(Path(d) / "g.csv", index=False)
        return ncaaf.load_games(Path(d) / "g.csv")


class Forecasts(unittest.TestCase):
    def test_later_results_do_not_change_earlier_forecasts(self):
        g = load(fake_games())
        a, _ = ncaaf.forecasts(g, ncaaf.params())
        h = g.copy()
        cut = len(h) - 30
        h.loc[cut:, ["home_score", "away_score"]] = [70.0, 0.0]
        b, _ = ncaaf.forecasts(h, ncaaf.params())
        np.testing.assert_allclose(a.iloc[: cut + 1].to_numpy(), b.iloc[: cut + 1].to_numpy())  # row `cut` is forecast before its own result

    def test_projection_is_coherent_and_neutral_site_removes_the_home_edge(self):
        g = load(fake_games())
        _, f = ncaaf.forecasts(g, ncaaf.params())
        home, neutral = ncaaf.project(f, "T0", "T1", False), ncaaf.project(f, "T0", "T1", True)
        self.assertGreater(home["margin"], neutral["margin"])
        self.assertTrue(0 < home["p_home"] < 1 and home["margin_sd"] > 8 and home["total_sd"] > 8)
        swapped = ncaaf.project(f, "T1", "T0", True)
        self.assertAlmostEqual(neutral["p_home"] + swapped["p_home"], 1.0, places=6)
        self.assertEqual(ncaaf.project(f, "T0", "NEWTEAM", True)["new_team"], ["NEWTEAM"])

    def test_spread_and_total_chances_move_the_right_way(self):
        m = ncaaf.Lines()
        self.assertAlmostEqual(m.cover_prob(7.0, 0.7, -7.0), 0.5)
        self.assertGreater(m.cover_prob(7.0, 0.7, -3.5), m.cover_prob(7.0, 0.7, -10.5))
        self.assertGreater(m.over_prob(50.0, 45.5), m.over_prob(50.0, 55.5))

    def test_settings_were_chosen_on_early_seasons_only(self):
        t = json.loads(ncaaf.PARAMS_FILE.read_text())
        self.assertEqual(t["dev_seasons"], [2022, 2023, 2024])
        self.assertFalse(set(t["dev_seasons"]) & set(ncaaf.TEST_SEASONS))


class Matching(unittest.TestCase):
    def test_mascots_must_match_exactly_one_way_round(self):
        s = {"home_mascot": "Runnin' Rebels", "away_mascot": "Aztecs"}
        self.assertTrue(ncaaf._same_teams(["aztecs", "rebels"], s))
        self.assertTrue(ncaaf._same_teams(["rebels", "aztecs"], s))
        self.assertFalse(ncaaf._same_teams(["aztecs", "bulldogs"], s))
        self.assertFalse(ncaaf._same_teams(["owls", "owls"], {"home_mascot": "Owls", "away_mascot": "Owls"}))  # cannot tell which is which

    def test_closing_lines_are_read_for_scoring_only(self):
        g = load(fake_games(seasons=(2026,), rounds=2))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "o.jsonl"
            eid = g["game_id"].iloc[0].rsplit("_", 1)[-1]
            p.write_text(json.dumps({"game_id": g["game_id"].iloc[0], "espn_id": eid, "odds": [{"book": "x", "spread": -3.5, "total": 51.5, "close": {"spread": -4.5, "total": 50.5}}]}) + "\n")
            out = ncaaf.with_lines(g, p)
        self.assertEqual(out["market_spread_home"].iloc[0], -4.5)
        self.assertEqual(int(out["market_spread_home"].notna().sum()), 1)
        self.assertNotIn("market", " ".join(ncaaf.NEED))


class Scan(unittest.TestCase):
    """The live pass with every network call replaced: Polymarket's first team is the YES side."""

    def run_scan(self, first_alias: str, second_alias: str, espn_home: str = "T0", neutral: bool = True, played_enough: bool = True, pinnacle: dict | None = None):
        g = fake_games()
        if not played_enough:
            g = g[~((g["season"] == 2026) & ((g["home_team"] == "T1") | (g["away_team"] == "T1")))]
        start = "2026-12-20T18:00:00Z"
        espn = {"espn_id": "9", "start_utc": "2026-12-20T18:00Z", "final": False, "home_team": espn_home, "away_team": "T1" if espn_home == "T0" else "T0",
                "home_mascot": "Zebras" if espn_home == "T0" else "Yaks", "away_mascot": "Yaks" if espn_home == "T0" else "Zebras",
                "home_name": "Zed State" if espn_home == "T0" else "Yak Tech", "away_name": "Yak Tech" if espn_home == "T0" else "Zed State", "home_score": 0.0, "away_score": 0.0, "neutral_site": int(neutral)}
        event = {"slug": "cfb-aaa-bbb-2026-12-20", "startTime": start, "title": "A vs. B", "teams": [{"alias": first_alias}, {"alias": second_alias}]}
        markets = [{"sport": "NCAAF", "event_slug": event["slug"], "event_date": "2026-12-20", "start_time": start, "market_slug": "aec-cfb-aaa-bbb-2026-12-20", "market_type": "ML",
                    "line": None, "away_team": "x", "home_team": "y", "yes_bid": 0.48, "yes_ask": 0.5, "tick": 0.01, "min_qty": 1}]
        resp = mock.Mock()
        resp.json.return_value = {"events": [event]}
        client = mock.Mock()
        client.events.retrieve_by_slug.return_value = {"event": event | {"markets": [{}]}}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ncaaf, "refresh_games", lambda cache, now: load(g)), mock.patch.object(ncaaf, "_week", lambda *a: []), \
                mock.patch.object(ncaaf, "_event_row", lambda e: e), mock.patch.object(ncaaf.requests, "get", return_value=resp), \
                mock.patch.object(ncaaf, "fetch_pinnacle", lambda cache: (pinnacle, "pinnacle_direct_live" if pinnacle else "pinnacle_direct_error")), \
                mock.patch("polymarket_us.PolymarketUS", return_value=client), mock.patch("betting_analyst.pm_us_paper.parse_pm_us_event_markets", side_effect=lambda full, sport, away, home: [dict(markets[0], away_team=away, home_team=home)]):
            with mock.patch.object(ncaaf, "_week", lambda *a: [espn]):
                return ncaaf.scan(Path(d), datetime(2026, 12, 19, tzinfo=timezone.utc), board.rows_for, board.main_lines)

    def test_orientation_follows_polymarket_not_espn(self):
        a = self.run_scan("Yaks", "Zebras")["games"][0]  # Polymarket lists ESPN's away team first
        b = self.run_scan("Zebras", "Yaks")["games"][0]  # ... and here ESPN's home team first
        self.assertEqual((a["away"], a["home"]), ("T1", "T0"))
        self.assertEqual((b["away"], b["home"]), ("T0", "T1"))
        self.assertAlmostEqual(a["p_home"] + b["p_home"], 1.0, places=3)
        self.assertAlmostEqual(a["margin"], -b["margin"], places=2)
        self.assertEqual(a["version"], ncaaf.VERSION)
        self.assertTrue(all(r["verdict"] == "NO_PINNACLE" and r["fair"] is None for r in a["markets"]))

    def test_fair_price_is_pinnacle_alone_whichever_way_round_pinnacle_lists_the_game(self):
        for home, away in (("Zed State", "Yak Tech"), ("Yak Tech", "Zed State")):
            board_ = self.run_scan("Yaks", "Zebras", pinnacle=pinnacle_feed(home, away, home_odds=-300, away_odds=250))
            self.assertEqual(board_["pinnacle"], "pinnacle_direct_live")
            rows = {r["pick"]: r for r in board_["games"][0]["markets"]}
            fav, dog = ("T0", "T1") if home == "Zed State" else ("T1", "T0")  # T0 is Zed State
            self.assertTrue(0.70 < rows[fav]["pinnacle"] < 0.75)  # -300 / +250 with the bookmaker's cut taken out
            self.assertAlmostEqual(rows[fav]["pinnacle"] + rows[dog]["pinnacle"], 1.0, places=3)
            for r in rows.values():
                self.assertEqual(r["fair"], r["pinnacle"])  # the model has earned no weight
                self.assertNotEqual(r["model"], r["pinnacle"])

    def test_unknown_game_or_thin_history_is_left_out(self):
        self.assertEqual(self.run_scan("Yaks", "Bulldogs")["games"], [])
        thin = self.run_scan("Yaks", "Zebras", played_enough=False)
        self.assertEqual(thin["games"], [])
        self.assertIn("too few games", thin["unmatched"][0])


def pinnacle_feed(home: str, away: str, home_odds: int = -300, away_odds: int = 250, start: str = "2026-12-20T18:00:00Z") -> dict:
    return {"fetched_utc": "2026-12-19T00:00:00Z", "matchups": [{"id": 7, "type": "matchup", "parentId": None, "isLive": False, "startTime": start,
                                                                "participants": [{"name": home, "alignment": "home"}, {"name": away, "alignment": "away"}]}],
            "markets": [{"matchupId": 7, "type": "moneyline", "period": 0, "status": "open", "side": None, "key": "s;0;m",
                         "prices": [{"designation": "home", "price": home_odds}, {"designation": "away", "price": away_odds}]}]}


class Pinnacle(unittest.TestCase):
    SCHED = [{"start_utc": "2026-12-20T18:00Z", "home_team": "M-OH", "away_team": "DEL", "home_name": "Miami (OH)", "away_name": "Delaware"},
             {"start_utc": "2026-12-20T18:30Z", "home_team": "MIA", "away_team": "TTU", "home_name": "Miami", "away_name": "Texas Tech"},
             {"start_utc": "2026-12-21T16:00Z", "home_team": "MTSU", "away_team": "APP", "home_name": "Middle Tennessee", "away_name": "App State"}]

    def test_names_pinnacle_spells_differently_still_match_the_right_game(self):
        got = ncaaf.pinnacle_prices(pinnacle_feed("Miami Ohio", "Delaware"), self.SCHED)
        self.assertEqual(list(got), [("DEL", "M-OH")])
        got = ncaaf.pinnacle_prices(pinnacle_feed("Miami Florida", "Texas Tech", start="2026-12-20T18:30:00Z"), self.SCHED)
        self.assertEqual(list(got), [("TTU", "MIA")])
        got = ncaaf.pinnacle_prices(pinnacle_feed("Middle Tennessee State", "Appalachian State", start="2026-12-21T16:00:00Z"), self.SCHED)
        self.assertEqual(list(got), [("APP", "MTSU")])

    def test_a_game_that_cannot_be_pinned_down_gets_no_price(self):
        self.assertEqual(ncaaf.pinnacle_prices(pinnacle_feed("Miami Ohio", "Delaware", start="2026-12-20T22:00:00Z"), self.SCHED), {})  # wrong kickoff
        self.assertEqual(ncaaf.pinnacle_prices(pinnacle_feed("Delaware", "Texas Tech"), self.SCHED), {})  # one team from each of two games
        self.assertEqual(ncaaf.pinnacle_prices(pinnacle_feed("Georgia", "Ohio State"), self.SCHED), {})  # nobody we know
        self.assertEqual(ncaaf.pinnacle_prices(None, self.SCHED), {})

    def test_the_model_earned_no_weight_next_to_the_market(self):
        t = board.MARKET_TEST["NCAAF"]
        self.assertEqual(t["weight"], 0)
        self.assertGreater(t["anchor_test"]["ci95"][0], 0)  # adding the model made the forecast worse on the later season
        self.assertNotEqual(t["anchor_test"]["fit_season"], t["anchor_test"]["test_season"])


class Board(unittest.TestCase):
    def test_college_football_is_priced_from_the_market_and_keeps_its_real_backtest(self):
        t = board.MARKET_TEST["NCAAF"]
        self.assertTrue(t["anchor"])  # priced from Pinnacle, not from our model
        self.assertFalse(t["own_view"])
        self.assertEqual(t["weight"], 0)
        self.assertLess(t["polymarket"]["roi_pct"], 0)  # shown as it came out: negative
        self.assertGreater(t["model"], t["close"])  # worse log loss than the closing line


if __name__ == "__main__":
    unittest.main()


class Record(unittest.TestCase):
    def test_saved_forecast_is_graded_against_the_final_score(self):
        import tempfile
        from pathlib import Path

        import pandas as pd

        from research.providers.claude.models import ncaaf
        from research.providers.claude.models.grade import grade_board

        with tempfile.TemporaryDirectory() as d:
            pd.DataFrame([{"game_id": "x", "season": 2026, "game_date": "2026-12-19", "home_team": "AAA", "away_team": "BBB", "home_score": 30.0, "away_score": 20.0, "neutral_site": 1}]).to_csv(Path(d) / ncaaf.GAMES_FILE, index=False)
            ml = {"type": "ML", "side": "NO", "line": None, "model": 0.6, "pinnacle": 0.7, "ask": 0.65, "fee": 0.01, "edge": -0.06, "verdict": "NO_EDGE"}
            spread = {"type": "SPREAD", "side": "YES", "line": 12.5, "model": 0.6, "pinnacle": 0.5, "ask": 0.5, "fee": 0.02, "edge": 0.08, "verdict": "MODEL_ONLY"}
            game = {"sport": "NCAAF", "start_utc": "2026-12-20T02:30:00Z", "away": "BBB", "home": "AAA", "markets": [ml, spread]}  # 9:30 pm Eastern on the 19th
            out = grade_board([game], "NCAAF", Path(d), ncaaf.results(Path(d)), hours_back=5)
        self.assertEqual(out["finished_games"], 1)
        self.assertEqual(out["moneyline"]["n"], 1)
        self.assertLess(out["moneyline"]["pinnacle"], out["moneyline"]["claude_v1"])  # home won, Pinnacle had it higher
        self.assertEqual(out["paper"], {"MODEL_ONLY": {"bets": 1, "wins": 1, "roi_pct": round(100 * 0.48 / 0.52, 1)}})  # away +12.5 covered in a 10-point loss
