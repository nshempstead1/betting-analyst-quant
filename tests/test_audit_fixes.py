import unittest
from unittest import mock

from betting_analyst.best_value import _get_active_market_quarantines, score_best_value_play
from betting_analyst.model_arena import build_live_arena_summary
from betting_analyst.pm_us_mm import _classify_market_universe
from betting_analyst.pm_us_paper import _fetch_espn_nfl_recent_scores, _lookup_game_result


class TestAuditFixes(unittest.TestCase):
    def test_lookup_game_result_swaps_reversed_neutral_site_order(self) -> None:
        lookup = {
            ("2026-12-20", "Connecticut", "Virginia"): (59.0, 70.0, 0),
            ("2026-12-18", "Florida Atlantic", "Loyola Chicago"): (50.0, 72.0, 1),
        }
        # Direct lookup unchanged
        self.assertEqual(_lookup_game_result(lookup, "2026-12-20", "Connecticut", "Virginia"), (59.0, 70.0, 0))
        # Reversed ledger order (away=Virginia, home=Connecticut) swaps scores back to (away=70, home=59)
        self.assertEqual(_lookup_game_result(lookup, "2026-12-20", "Virginia", "Connecticut"), (70.0, 59.0, 0))
        # Reversed + 1 day tolerance + OT preserved
        self.assertEqual(_lookup_game_result(lookup, "2026-12-19", "Loyola Chicago", "Florida Atlantic"), (72.0, 50.0, 1))

    def test_fetch_espn_nfl_recent_scores_parses_and_aliases_completed_games(self) -> None:
        fake_payload = {
            "events": [
                {
                    "date": "2026-12-20T18:00Z",
                    "competitions": [
                        {
                            "status": {"period": 4, "type": {"completed": True}},
                            "competitors": [
                                {"homeAway": "away", "score": "16", "team": {"abbreviation": "JAC"}},
                                {"homeAway": "home", "score": "10", "team": {"abbreviation": "HOU"}},
                            ],
                        }
                    ],
                },
                {
                    "date": "2026-12-20T21:25Z",
                    "competitions": [
                        {
                            "status": {"period": 5, "type": {"completed": True}},
                            "competitors": [
                                {"homeAway": "away", "score": "22", "team": {"abbreviation": "ATL"}},
                                {"homeAway": "home", "score": "21", "team": {"abbreviation": "WSH"}},
                            ],
                        }
                    ],
                },
                {
                    "date": "2026-12-21T01:15Z",
                    "competitions": [
                        {
                            "status": {"period": 2, "type": {"completed": False}},
                            "competitors": [
                                {"homeAway": "away", "score": "7", "team": {"abbreviation": "NE"}},
                                {"homeAway": "home", "score": "10", "team": {"abbreviation": "KC"}},
                            ],
                        }
                    ],
                },
            ]
        }

        class _Resp:
            status_code = 200

            def json(self):
                return fake_payload

        with mock.patch("requests.get", return_value=_Resp()):
            scores = _fetch_espn_nfl_recent_scores(days_back=1)

        self.assertEqual(scores.get(("2026-12-20", "JAX", "HOU")), (16.0, 10.0, 0))
        self.assertEqual(scores.get(("2026-12-20", "ATL", "WAS")), (22.0, 21.0, 1))
        self.assertNotIn(("2026-12-21", "NE", "KC"), scores)

    def test_best_value_enforces_active_config_quarantines(self) -> None:
        import betting_analyst.best_value as bv

        bv._ACTIVE_QUARANTINES_CACHE = None
        q_map = _get_active_market_quarantines()
        self.assertIn("NBA|nba_v8", q_map)
        self.assertIn("TOTAL", q_map["NBA|nba_v8"]["quarantined_market_types"])
        self.assertTrue(q_map["NHL|nhl_v8"]["quarantine_taker"])
        self.assertIn("PASS_YDS", q_map["NFL_PROPS|nfl_props_v4"]["quarantined_prop_types"])

        base_play = {
            "side": "YES",
            "price_paid": 0.48,
            "maker_bid_price": 0.47,
            "market_mid_prob": 0.475,
            "raw_model_prob": 0.56,
            "blended_prob": 0.54,
            "spread_cents": 1.0,
            "top3_book_depth_usd": 2000.0,
            "confidence_tier": "A (Solid)",
            "status": "PENDING",
        }
        # Quarantined: NBA TOTAL on nba_v8, NHL ML on nhl_v8, NFL PASS_YDS on nfl_props_v4
        nba_tot = score_best_value_play({**base_play, "sport": "NBA", "model_version": "nba_v8", "market_type": "TOTAL"})
        nhl_ml = score_best_value_play({**base_play, "sport": "NHL", "model_version": "nhl_v8", "market_type": "ML"})
        prop_py = score_best_value_play({**base_play, "sport": "NFL_PROPS", "model_version": "nfl_props_v4", "market_type": "PASS_YDS"})
        self.assertEqual(nba_tot["signal"], "CHECK INJURY")
        self.assertEqual(nhl_ml["signal"], "CHECK INJURY")
        self.assertEqual(prop_py["signal"], "CHECK INJURY")

        # Allowed: NBA SPREAD on nba_v8 and NFL ANYTIME_TD on nfl_props_v4
        nba_sp = score_best_value_play({**base_play, "sport": "NBA", "model_version": "nba_v8", "market_type": "SPREAD"})
        prop_td = score_best_value_play({**base_play, "sport": "NFL_PROPS", "model_version": "nfl_props_v4", "market_type": "ANYTIME_TD"})
        self.assertNotEqual(nba_sp["signal"], "CHECK INJURY")
        self.assertNotEqual(prop_td["signal"], "CHECK INJURY")

    def test_shadow_mm_does_not_mislabel_nba_or_nhl_props_as_nfl_props(self) -> None:
        self.assertEqual(_classify_market_universe("NFL", "nfl-chi-buf", "football_player_receiving_yards", True), ("NFL_PROPS", "NFL_PROP"))
        self.assertEqual(_classify_market_universe("NBA", "nba-sac-mia", "basketball_player_double_double", True), ("GAMES_ALTS", "NBA_PROP"))
        self.assertEqual(_classify_market_universe("NHL", "nhl-tb-det", "hockey_player_points", True), ("GAMES_ALTS", "NHL_PROP"))

    def test_arena_matched_head_to_head_removes_unequal_coverage_bias(self) -> None:
        def _row(prov: str, slug: str, sport: str, p: float, status: str, ask: float = 0.50) -> dict:
            return {
                "provider": prov,
                "sport": sport,
                "market_type": "ML",
                "market_slug": slug,
                "side": "YES",
                "status": status,
                "snapshot_utc": "2026-12-20T12:00:00Z",
                "start_time": "2026-12-20T23:00:00Z",
                "model_prob": p,
                "entry_market_mid": 0.50,
                "price_paid": ask,
                "maker_bid_price": round(ask - 0.01, 2),
                "paper_stake_usd": 25.0,
                "paper_pnl_usd": 25.0 if status == "WON" else -25.0,
                "maker_paper_pnl_usd": 26.0 if status == "WON" else -25.0,
            }

        # 2 common markets where all 5 providers agree closely (OpenAI best Brier) + 1 extra losing NCAAB market ONLY for gemini/incumbent/ensemble
        recs = []
        for prov, p1, p2 in [
            ("openai", 0.65, 0.35),
            ("claude", 0.62, 0.38),
            ("gemini", 0.60, 0.40),
            ("ensemble_3llm", 0.62, 0.38),
            ("incumbent", 0.55, 0.45),
        ]:
            recs.append(_row(prov, "nba-g1", "NBA", p1, "WON", ask=0.50))
            recs.append(_row(prov, "nba-g2", "NBA", p2, "LOST", ask=0.50))
        for prov in ("gemini", "ensemble_3llm", "incumbent"):
            recs.append(_row(prov, "ncaab-extra-loss", "NCAAB", 0.85, "LOST", ask=0.50))

        summary = build_live_arena_summary(recs)
        mh = summary["matched_head_to_head"]
        self.assertEqual(mh["common_markets_count"], 2)
        self.assertEqual(mh["by_provider"]["openai"]["settled"], 2)
        self.assertEqual(mh["by_provider"]["gemini"]["settled"], 2)
        # On matched set, all 3 challengers beat market mid (0.2500) and incumbent
        self.assertLess(mh["by_provider"]["openai"]["brier"], mh["market_brier"])
        self.assertLess(mh["by_provider"]["gemini"]["brier"], mh["by_provider"]["incumbent"]["brier"])
        self.assertEqual(mh["by_provider"]["openai"]["edge5c_n"], 1)
        self.assertEqual(mh["by_provider"]["openai"]["edge5c_wins"], 1)
        self.assertIn("gemini_vs_claude", mh["pairwise_mean_diff_pp"])


if __name__ == "__main__":
    unittest.main()
