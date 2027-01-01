"""Claude's independent adversarial probes of `research/quant_lab/mm_simulator.py`.

PR #7 reports audit defects A1-A10 as resolved, with six passing fixtures. These probes
check the same claims on inputs those fixtures do not cover. Every test asserts the
behaviour the matching audit item needs before a replay result can be trusted.

`@unittest.expectedFailure` marks behaviour the simulator does not have today. When the
simulator is fixed the test turns into an "unexpected success" and fails the run, which is
the cue to delete the decorator and keep the test as a regression.
"""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from research.quant_lab.mm_simulator import (
    FeeSchedule,
    FeeScheduleEntry,
    IntegrityMMSimulator,
    ReplayEvent,
)

T0 = datetime(2026, 12, 15, 18, 0, 0, tzinfo=timezone.utc)


def _at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def _free() -> FeeSchedule:
    return FeeSchedule([FeeScheduleEntry("polymarket_us", "MAKER", T0 - timedelta(days=30), None, Decimal("0"))])


def _trade(sec: float, px: str, qty: str, seq: int | None = None) -> ReplayEvent:
    return ReplayEvent("TRADE", _at(sec), "m1", seq=seq, payload={"yes_price": px, "contracts": qty})


def _book(sec: float, bid: str, ask: str, seq: int | None = None) -> ReplayEvent:
    return ReplayEvent("BOOK_DELTA", _at(sec), "m1", seq=seq, payload={"yes_bid": bid, "yes_ask": ask})


def _settle(sec: float, outcome: str, correction: bool = False) -> ReplayEvent:
    return ReplayEvent(
        "OFFICIAL_SETTLEMENT", _at(sec), "m1", payload={"outcome": outcome, "is_correction": correction}
    )


def _sim(**kw) -> IntegrityMMSimulator:
    return IntegrityMMSimulator(fee_schedule=_free(), **kw)


class CausalOrderingProbes(unittest.TestCase):
    """A1: no fill may precede the order, and replay must be in receipt order."""

    @unittest.expectedFailure
    def test_trade_before_order_was_posted_cannot_fill_it(self) -> None:
        sim = _sim()
        sim.post_order(order_id="o", market_slug="m1", side="YES", price="0.50", contracts="10", posted_utc=_at(60))
        sim.replay([_trade(1, "0.50", "10")])
        self.assertEqual(len(sim.fills), 0)

    @unittest.expectedFailure
    def test_receipt_time_going_backwards_is_flagged(self) -> None:
        sim = _sim()
        rep = sim.replay([_book(10, "0.49", "0.51"), _book(5, "0.48", "0.52")])
        self.assertGreater(rep["ambiguous_event_count"] + len(rep["anomalies"]), 0)


class FillEvidenceProbes(unittest.TestCase):
    """A2: simulated fills must be supported by traded volume."""

    @unittest.expectedFailure
    def test_one_print_cannot_fill_two_orders_for_more_than_its_size(self) -> None:
        sim = _sim()
        for oid in ("a", "b"):
            sim.post_order(order_id=oid, market_slug="m1", side="YES", price="0.50", contracts="100", posted_utc=T0)
        sim.replay([_trade(1, "0.50", "100")])
        self.assertLessEqual(sum(f.contracts for f in sim.fills), Decimal("100"))

    def test_print_through_our_price_fills_at_most_the_printed_size(self) -> None:
        # Price priority: a sale at 0.49 cannot happen while our 0.50 bid rests unfilled, so this
        # fill is real evidence. It is still capped at the printed size.
        sim = _sim()
        sim.post_order(
            order_id="o", market_slug="m1", side="YES", price="0.50", contracts="50", posted_utc=T0, queue_ahead="5000"
        )
        sim.replay([_trade(1, "0.49", "10")])
        self.assertEqual(sum(f.contracts for f in sim.fills), Decimal("10"))


class SettlementProbes(unittest.TestCase):
    """A3: only a first settlement or an explicit correction may move cash."""

    @unittest.expectedFailure
    def test_conflicting_duplicate_after_zero_payout_is_ignored(self) -> None:
        sim = _sim(initial_cash_usd="100")
        sim.post_order(order_id="o", market_slug="m1", side="YES", price="0.40", contracts="100", posted_utc=T0)
        sim.replay([_trade(1, "0.40", "100"), _settle(10, "NO_WIN"), _settle(11, "YES_WIN")])
        self.assertEqual(sim.cash_usd, Decimal("60.0000"))

    def test_correction_after_zero_payout_is_applied(self) -> None:
        sim = _sim(initial_cash_usd="100")
        sim.post_order(order_id="o", market_slug="m1", side="YES", price="0.40", contracts="100", posted_utc=T0)
        sim.replay([_trade(1, "0.40", "100"), _settle(10, "NO_WIN"), _settle(11, "YES_WIN", correction=True)])
        self.assertEqual(sim.cash_usd, Decimal("160.0000"))

    @unittest.expectedFailure
    def test_no_new_order_or_fill_after_settlement(self) -> None:
        sim = _sim()
        sim.replay([_settle(10, "YES_WIN")])
        with self.assertRaises(RuntimeError):
            sim.post_order(order_id="o", market_slug="m1", side="YES", price="0.50", contracts="10", posted_utc=_at(11))


class InventoryAndCashProbes(unittest.TestCase):
    """A4: accounting must be bounded by capital, and unknown fees must be visible."""

    @unittest.expectedFailure
    def test_fills_cannot_spend_more_cash_than_exists(self) -> None:
        sim = _sim(initial_cash_usd="10")
        sim.post_order(order_id="o", market_slug="m1", side="YES", price="0.50", contracts="1000", posted_utc=T0)
        sim.replay([_trade(1, "0.50", "1000")])
        self.assertGreaterEqual(sim.cash_usd, Decimal("0"))

    def test_residual_inventory_reconciles_under_both_outcomes(self) -> None:
        for outcome, key in (
            ("YES_WIN", "scenario_gross_pnl_if_yes_wins_usd"),
            ("NO_WIN", "scenario_gross_pnl_if_no_wins_usd"),
        ):
            sim = _sim(initial_cash_usd="500")
            sim.post_equal_contract_pair(
                pair_id="p", market_slug="m1", yes_price="0.44", no_price="0.52", contracts="100", posted_utc=T0
            )
            before = sim.replay([_trade(1, "0.44", "100"), _trade(2, "0.48", "37")])["markets"]["m1"]
            sim.replay([_settle(3, outcome)])
            self.assertEqual(sim.cash_usd - Decimal("500"), Decimal(before[key]))


class StaleDataProbes(unittest.TestCase):
    """A5/A6: missing information must fail closed."""

    def _status(self, payload: dict) -> dict:
        sim = _sim()
        sim.post_order(order_id="o", market_slug="m1", side="YES", price="0.50", contracts="10", posted_utc=T0)
        return sim.replay([ReplayEvent("FEED_STATUS", _at(5), "m1", payload=payload)])

    @unittest.expectedFailure
    def test_absent_market_status_is_unknown_not_open(self) -> None:
        self.assertIn("m1", self._status({"feed_age_sec": 1.0})["invalidated_markets"])

    @unittest.expectedFailure
    def test_absent_feed_age_is_unknown_not_fresh(self) -> None:
        self.assertIn("m1", self._status({"market_status": "OPEN"})["invalidated_markets"])

    @unittest.expectedFailure
    def test_36h_of_silence_expires_a_resting_quote(self) -> None:
        # The feed dies without emitting a status event, so nothing invalidates the quote.
        sim = _sim()
        sim.post_order(order_id="o", market_slug="m1", side="YES", price="0.50", contracts="10", posted_utc=T0)
        sim.replay([_book(1, "0.50", "0.52"), _trade(36 * 3600, "0.50", "10")])
        self.assertEqual(len(sim.fills), 0)


class CancelTimingProbes(unittest.TestCase):
    """A1/A7: cancels must respect latency, and a gap hides possible fills."""

    def test_fail_closed_cancel_still_fills_inside_the_latency_window(self) -> None:
        sim = _sim(cancel_ack_latency_ms=150)
        sim.post_order(order_id="o", market_slug="m1", side="YES", price="0.50", contracts="10", posted_utc=T0)
        sim.replay([ReplayEvent("RECONNECT_GAP", _at(5), "m1"), _trade(5.1, "0.50", "10")])
        self.assertEqual(len(sim.fills), 1)

    @unittest.expectedFailure
    def test_order_resting_through_a_sequence_gap_is_ambiguous(self) -> None:
        # Events 2-8 were lost. "Canceled, zero fills" credits us with fills we could not have seen.
        sim = _sim()
        sim.post_order(order_id="o", market_slug="m1", side="YES", price="0.50", contracts="10", posted_utc=T0)
        rep = sim.replay([_book(1, "0.50", "0.52", seq=1), _book(60, "0.30", "0.32", seq=9), _book(70, "0.30", "0.32", seq=10)])
        self.assertGreater(rep["ambiguous_event_count"], 0)


class MarkoutProbes(unittest.TestCase):
    """A8: a fixed-horizon markout must be measured near its horizon or left missing."""

    @unittest.expectedFailure
    def test_one_late_quote_does_not_stamp_every_horizon(self) -> None:
        sim = _sim()
        sim.post_order(order_id="o", market_slug="m1", side="YES", price="0.50", contracts="10", posted_utc=T0)
        rep = sim.replay([_trade(1, "0.50", "10"), _book(3601, "0.30", "0.32")])
        self.assertIsNone(rep["immutable_markouts"]["1s"]["mean_cents"])


class FeeProbes(unittest.TestCase):
    """A9: fee periods must be unambiguous and unknown fees must not look reconciled."""

    @unittest.expectedFailure
    def test_adjacent_fee_periods_do_not_overlap_at_the_boundary(self) -> None:
        edge = T0
        old = FeeScheduleEntry("v", "MAKER", edge - timedelta(days=1), edge, Decimal("0"))
        new = FeeScheduleEntry("v", "MAKER", edge, None, Decimal("0.05"))
        self.assertEqual(sum(e.matches("v", "MAKER", edge) for e in (old, new)), 1)

    @unittest.expectedFailure
    def test_unknown_fee_prevents_a_cash_conserved_claim(self) -> None:
        sim = IntegrityMMSimulator(fee_schedule=FeeSchedule([]))
        sim.post_order(order_id="o", market_slug="m1", side="YES", price="0.50", contracts="10", posted_utc=T0)
        rep = sim.replay([_trade(1, "0.50", "10")])
        self.assertEqual(rep["unknown_fee_fill_count"], 1)
        self.assertFalse(rep["cash_conserved"])


if __name__ == "__main__":
    unittest.main()
