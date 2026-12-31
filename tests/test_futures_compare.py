import unittest

from betting_analyst import futures_compare as fc


def _event(books):
    return [{"bookmakers": [{"key": k, "markets": [{"key": "outrights", "outcomes": [{"name": n, "price": p} for n, p in outs]}]} for k, outs in books.items()]}]


class FuturesCompareTests(unittest.TestCase):
    def test_conversions_roundtrip(self):
        self.assertAlmostEqual(fc.american_to_prob(900), 0.1, places=6)
        self.assertAlmostEqual(fc.american_to_prob(-200), 2 / 3, places=6)
        self.assertEqual(fc.prob_to_american(0.1), 900)
        self.assertEqual(fc.prob_to_american(2 / 3), -200)
        with self.assertRaises(ValueError):
            fc.american_to_prob(50)

    def test_classify(self):
        self.assertEqual(fc.classify_futures_key("americanfootball_nfl_super_bowl_winner", "NFL Super Bowl Winner"), "super_bowl")
        self.assertEqual(fc.classify_futures_key("americanfootball_nfl_nfc_championship_winner", "NFC Championship Winner"), "nfc_champion")
        self.assertIsNone(fc.classify_futures_key("basketball_nba_championship_winner", "NBA Championship Winner"))

    def test_parse_devig_and_best(self):
        ev = _event({"book_a": [("Chicago Bears", 850), ("Buffalo Bills", 400), ("San Francisco 49ers", 250), ("Rest of field", 120)], "book_b": [("Chicago Bears", 800), ("Buffalo Bills", 450), ("San Francisco 49ers", 240), ("Rest of field", 115)]})
        rows = fc.parse_outrights(ev, "chicago bears")
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertLess(r["devig"], r["implied"])  # overround > 1 so de-vig shrinks the price
            self.assertGreater(r["overround"], 1.0)
        summ = fc.summarize_books(rows)
        self.assertEqual(summ["best_book"], "book_a")
        self.assertEqual(summ["best_american"], 850)

    def test_build_comparison_with_injected_fetchers(self):
        sports = [{"key": "americanfootball_nfl_super_bowl_winner", "title": "NFL Super Bowl Winner", "has_outrights": True, "active": True}]
        ev = _event({"book_a": [("Chicago Bears", 850), ("Buffalo Bills", 400)]})
        pm = {fc.BEARS_PM_SLUGS["super_bowl"]: {"yes_bid": 0.09, "yes_ask": 0.10}, fc.BEARS_PM_SLUGS["nfc_champion"]: {"yes_bid": 0.18, "yes_ask": 0.19}, fc.BEARS_PM_SLUGS["nfc_north"]: {"yes_bid": 0.67, "yes_ask": 0.68}}
        out = fc.build_comparison("Chicago Bears", pm, fetch_sports=lambda: sports, fetch_outrights=lambda sk: ev, fee_per_contract=lambda a: 0.006)
        sb = out["legs"]["super_bowl"]
        self.assertEqual(sb["books_summary"]["best_american"], 850)
        self.assertAlmostEqual(sb["polymarket"]["ask_all_in"], 0.106, places=4)
        self.assertIn("verdict", sb["comparison"])
        self.assertIn("books_note", out["legs"]["nfc_north"])  # no matching outright market

    def test_missing_key_message_has_no_secret(self):
        import os

        old = os.environ.pop("THE_ODDS_API_KEY", None)
        try:
            with self.assertRaises(RuntimeError) as cm:
                fc._http_get("/sports", {})
            self.assertNotIn("apiKey", str(cm.exception))
        finally:
            if old is not None:
                os.environ["THE_ODDS_API_KEY"] = old


if __name__ == "__main__":
    unittest.main()
