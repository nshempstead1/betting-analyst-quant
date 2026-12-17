"""Polymarket US combo fee math, validated against docs.polymarket.us/fees.md."""

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest import mock

from betting_analyst.pm_us_fees import (
    COMBO_P8_TERM_START_UTC,
    combo_maker_fee_exact,
    combo_taker_fee_estimate,
    combo_taker_fee_exact,
    p8_term_active,
    rebate_rate,
    straight_taker_fee_exact,
)

BEFORE = COMBO_P8_TERM_START_UTC - timedelta(minutes=1)
AFTER = COMBO_P8_TERM_START_UTC


class OfficialExampleTests(unittest.TestCase):
    """Worked examples published on the fee schedule (pre-change formula)."""

    def test_example_100_at_10c(self) -> None:
        self.assertAlmostEqual(float(combo_taker_fee_exact(0.10, 100, now_utc=BEFORE)), 1.01916, places=5)
        self.assertEqual(combo_taker_fee_estimate(0.10, 100, now_utc=BEFORE)["gross_usd"], 1.02)
        self.assertEqual(float(combo_maker_fee_exact(0.10, 100)), 0.27)

    def test_example_100_at_25c(self) -> None:
        self.assertAlmostEqual(float(combo_taker_fee_exact(0.25, 100, now_utc=BEFORE)), 1.777734375, places=8)
        self.assertEqual(combo_taker_fee_estimate(0.25, 100, now_utc=BEFORE)["gross_usd"], 1.78)
        self.assertEqual(float(combo_maker_fee_exact(0.25, 100)), 0.5625)

    def test_schedule_rows(self) -> None:
        for price, taker, maker in [(0.05, 0.57, 0.14), (0.30, 1.89, 0.63), (0.50, 1.92, 0.75), (0.75, 1.32, 0.56)]:
            est = combo_taker_fee_estimate(price, 100, now_utc=BEFORE)
            self.assertEqual(est["gross_usd"], taker, price)
            self.assertEqual(float(round(combo_maker_fee_exact(price, 100), 2)), maker, price)

    def test_bankers_rounding_on_exact_half_cent(self) -> None:
        # 0.5625 -> 0.56 (round half to even), per the fee schedule's own maker example
        self.assertEqual(round(combo_maker_fee_exact(0.25, 100).quantize(Decimal("0.01")), 2), Decimal("0.56"))


class ChangeoverTests(unittest.TestCase):
    def test_switch_is_exactly_1pm_et_dec_17(self) -> None:
        self.assertFalse(p8_term_active(BEFORE))
        self.assertTrue(p8_term_active(AFTER))
        self.assertEqual(COMBO_P8_TERM_START_UTC, datetime(2026, 12, 17, 18, 0, tzinfo=timezone.utc))

    def test_new_term_formula(self) -> None:
        p, c = Decimal("0.9"), Decimal("100")
        extra = Decimal("0.60") * p**8 * c * p * (1 - p)
        pre = combo_taker_fee_exact(0.9, 100, now_utc=BEFORE)
        post = combo_taker_fee_exact(0.9, 100, now_utc=AFTER)
        self.assertEqual(post - pre, extra)
        self.assertGreater(float(extra), 2.0)  # high-priced combos get much more expensive

    def test_term_is_negligible_at_low_prices(self) -> None:
        pre = combo_taker_fee_exact(0.10, 100, now_utc=BEFORE)
        post = combo_taker_fee_exact(0.10, 100, now_utc=AFTER)
        self.assertLess(float(post - pre), 1e-6)

    def test_rebate_applies_to_full_fee_including_new_term(self) -> None:
        est = combo_taker_fee_estimate(0.9, 100, now_utc=AFTER)
        self.assertAlmostEqual(est["rebate_usd"], round(est["gross_usd"] * 0.70, 2), places=2)
        self.assertAlmostEqual(est["net_usd"], est["gross_usd"] - est["rebate_usd"], places=2)
        self.assertEqual((est["formula"], est["rebate_paid"]), ("combo_taker_p8", "daily"))

    def test_rebate_expires_after_promo_window(self) -> None:
        self.assertEqual(rebate_rate(datetime(2026, 12, 31, 12, tzinfo=timezone.utc)), 0.70)
        self.assertEqual(rebate_rate(datetime(2027, 1, 2, tzinfo=timezone.utc)), 0.0)
        est = combo_taker_fee_estimate(0.5, 100, now_utc=datetime(2027, 1, 2, tzinfo=timezone.utc))
        self.assertEqual(est["net_usd"], est["gross_usd"])


class PropertyAndGuardTests(unittest.TestCase):
    def test_rebated_taker_beats_resting_maker_through_mid_prices(self) -> None:
        # Why the dashboard should not nudge users to rest combos: net taker < maker fee at 0.5
        est = combo_taker_fee_estimate(0.5, 100, now_utc=BEFORE)
        self.assertLess(est["net_usd"], float(combo_maker_fee_exact(0.5, 100)))

    def test_combo_taker_exceeds_straight_formula(self) -> None:
        for p in (0.1, 0.3, 0.5, 0.7, 0.9):
            self.assertGreaterEqual(
                float(combo_taker_fee_exact(p, 100, now_utc=BEFORE)),
                float(straight_taker_fee_exact(p, 100)) - 1e-9,
            )

    def test_invalid_inputs_raise(self) -> None:
        for p, c in [(0, 10), (1, 10), (-0.1, 10), (1.2, 10), (0.5, 0), (0.5, -3)]:
            with self.assertRaises(ValueError):
                combo_taker_fee_exact(p, c)

    def test_module_is_pure(self) -> None:
        from pathlib import Path

        src = Path(__file__).resolve().parents[1].joinpath("src", "betting_analyst", "pm_us_fees.py").read_text(encoding="utf-8")
        for banned in ("requests", "urllib", "socket", "subprocess", "open(", "POLYMARKET", "pm_us_trade"):
            self.assertNotIn(banned, src, banned)


class ComboQuoteIntegrationTests(unittest.TestCase):
    """request_combo_rfq_quote attaches fee estimates (exchange calls mocked, no network, no orders)."""

    @staticmethod
    def _fake_signed_request(client, method, path, body=None, query=None):
        if path == "/v1/combos":
            return {"combo": {"id": "combo-xyz"}}
        if path == "/v1/rfqs":
            return {"rfqId": "rfq-1"}
        if path == "/v1/rfqs/quotes":
            return {"quotes": [{"id": "q1", "buyPrice": "0.25", "buyQtyDecimal": "40", "status": "QUOTE_STATUS_ACTIVE"}]}
        raise AssertionError(f"unexpected call {method} {path}")

    def _quote(self):
        from betting_analyst import pm_us_trade

        legs = [{"market_slug": "aec-nba-a-b-2026-12-18", "side": "YES"}, {"market_slug": "aec-nba-c-d-2026-12-18", "side": "NO"}]
        with tempfile.TemporaryDirectory() as td, mock.patch.object(pm_us_trade, "_pm_signed_request", self._fake_signed_request):
            return pm_us_trade.request_combo_rfq_quote(client=object(), legs=legs, stake_usd=10.0, poll_seconds=0.1, pace_seconds=0, audit_path=Path(td) / "audit.jsonl")

    def test_quote_carries_combo_fee_not_straight_fee(self) -> None:
        q = self._quote()
        self.assertTrue(q["quoted"])
        est = q["fee_est"]
        as_of = datetime.strptime(est["as_of_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        expected = combo_taker_fee_estimate(0.25, 40.0, now_utc=as_of)
        self.assertEqual(est["gross_usd"], expected["gross_usd"])
        self.assertEqual(est["net_usd"], expected["net_usd"])
        straight = round(float(straight_taker_fee_exact(0.25, 40.0)), 2)
        self.assertGreater(est["gross_usd"], straight)  # combo curve is higher than the straight formula

    def test_pre_change_quote_also_shows_post_change_cost(self) -> None:
        q = self._quote()
        if datetime.now(timezone.utc) < COMBO_P8_TERM_START_UTC:
            self.assertFalse(q["fee_est"]["p8_term_active"])
            self.assertTrue(q["fee_est_after_change"]["p8_term_active"])
            self.assertGreaterEqual(q["fee_est_after_change"]["gross_usd"], q["fee_est"]["gross_usd"])
        else:
            self.assertTrue(q["fee_est"]["p8_term_active"])
            self.assertNotIn("fee_est_after_change", q)


if __name__ == "__main__":
    unittest.main()
