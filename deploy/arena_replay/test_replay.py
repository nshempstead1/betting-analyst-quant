import unittest
from decimal import Decimal as D
from replay import buy, followup, money, eligible


class TestReplay(unittest.TestCase):
    def test_budget(self):
        r = buy(".5", True)
        self.assertEqual(
            r, dict(quantity=48, fee=D(".83"), spent=D("24.83"), net=D("23.17"))
        )
        self.assertEqual(buy(".5", False, 1)["net"], D("-.52"))
        self.assertIsNone(buy(".5", False, 0))
        self.assertEqual(buy(".5", True, rebate=True)["net"], D("23.75"))
        self.assertEqual(money(D(".025")), D(".02"))

    def test_later_no(self):
        r = dict(
            side="NO",
            snapshot_utc="2026-12-19T12:00Z",
            start_time="2026-12-19T14:00Z",
            closing_captured_utc="2026-12-19T13:00Z",
            closing_yes_bid=0.33,
            closing_yes_ask=0.36,
        )
        self.assertEqual(followup(r), D(".67"))
        for t in ("start_time", "snapshot_utc"):
            self.assertIsNone(followup(dict(r, closing_captured_utc=r[t])))

    def test_cutoff(self):
        r = dict(model_prob=0.54, price_paid=0.5)
        self.assertTrue(eligible(r, 2))
        self.assertFalse(eligible(r, 5))
