"""Deterministic offline regression fixtures covering all MM Simulator Audit Defects (A1–A10)."""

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


def _verified_maker_schedule() -> FeeSchedule:
    return FeeSchedule(
        [
            FeeScheduleEntry(
                venue="polymarket_us",
                role="MAKER",
                effective_from_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
                effective_to_utc=datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
                theta=Decimal("0"),
                source_doc="https://docs.polymarket.us/fees",
            )
        ]
    )


class TestMMSimulatorIntegrityFixtures(unittest.TestCase):
    def test_a1_fill_before_cancel_cancel_before_fill_and_ambiguous_tie(self) -> None:
        # 1. Fill-before-cancel: trade at t_req + 50ms < t_ack (t_req + 150ms) MUST FILL!
        sim1 = IntegrityMMSimulator(cancel_ack_latency_ms=150, fee_schedule=_verified_maker_schedule())
        sim1.post_order(order_id="o1", market_slug="m1", side="YES", price="0.50", contracts="100", posted_utc=T0)
        sim1.request_cancel("o1", T0 + timedelta(seconds=10), reason="TOXIC")
        rep1 = sim1.replay([
            ReplayEvent("TRADE", T0 + timedelta(seconds=10, milliseconds=50), "m1", seq=1, payload={"yes_price": "0.50", "contracts": "100"})
        ])
        self.assertEqual(rep1["confirmed_fill_count"], 1)
        self.assertEqual(sim1.orders["o1"].status, "FILLED")
        self.assertTrue(rep1["cash_conserved"])

        # 2. Cancel-before-fill: trade at t_req + 200ms > t_ack (t_req + 150ms) MUST BE CANCELED!
        sim2 = IntegrityMMSimulator(cancel_ack_latency_ms=150, fee_schedule=_verified_maker_schedule())
        sim2.post_order(order_id="o2", market_slug="m1", side="YES", price="0.50", contracts="100", posted_utc=T0)
        sim2.request_cancel("o2", T0 + timedelta(seconds=10), reason="TOXIC")
        rep2 = sim2.replay([
            ReplayEvent("TRADE", T0 + timedelta(seconds=10, milliseconds=200), "m1", seq=1, payload={"yes_price": "0.50", "contracts": "100"})
        ])
        self.assertEqual(rep2["confirmed_fill_count"], 0)
        self.assertEqual(sim2.orders["o2"].status, "CANCELED")

        # 3. Exact tie (trade_utc == cancel_ack_utc) & missing timestamp -> AMBIGUOUS (never credited as avoided loss)
        sim3 = IntegrityMMSimulator(cancel_ack_latency_ms=150, fee_schedule=_verified_maker_schedule())
        sim3.post_order(order_id="o3", market_slug="m1", side="YES", price="0.50", contracts="100", posted_utc=T0)
        sim3.request_cancel("o3", T0 + timedelta(seconds=10), reason="TOXIC")
        rep3 = sim3.replay([
            ReplayEvent("TRADE", T0 + timedelta(seconds=10, milliseconds=150), "m1", seq=1, payload={"yes_price": "0.50", "contracts": "100"}),
            ReplayEvent("TRADE", None, "m1", seq=2, payload={"yes_price": "0.49", "contracts": "50"}),
        ])
        self.assertEqual(sim3.orders["o3"].status, "AMBIGUOUS")
        self.assertEqual(rep3["ambiguous_event_count"], 2)

    def test_a2_cancel_only_book_drop_snapshot_only_and_partial_fills(self) -> None:
        sim = IntegrityMMSimulator(fee_schedule=_verified_maker_schedule())
        sim.post_order(order_id="o1", market_slug="m1", side="YES", price="0.50", contracts="50", posted_utc=T0, queue_ahead="30")
        rep = sim.replay([
            # Initial BBO 50/51, then bid disappears to 48/51 (cancel-only book drop) -> ZERO fills!
            ReplayEvent("BOOK_DELTA", T0 + timedelta(seconds=1), "m1", seq=1, payload={"yes_bid": "0.50", "yes_ask": "0.51"}),
            ReplayEvent("BOOK_DELTA", T0 + timedelta(seconds=2), "m1", seq=2, payload={"yes_bid": "0.48", "yes_ask": "0.51"}),
            # Snapshot-only event -> ZERO fills!
            ReplayEvent("SNAPSHOT_ONLY", T0 + timedelta(seconds=3), "m1", seq=3, payload={"yes_bid": "0.48", "yes_ask": "0.49"}),
            # Trade of 40 contracts @ 0.50 clears 30 queue_ahead -> PARTIAL FILL of 10 contracts (leaves 40)!
            ReplayEvent("TRADE", T0 + timedelta(seconds=4), "m1", seq=4, payload={"yes_price": "0.50", "contracts": "40"}),
        ])
        self.assertEqual(rep["unverified_book_drops"], 1)
        self.assertEqual(rep["unverified_snapshot_events"], 1)
        self.assertEqual(rep["confirmed_fill_count"], 1)
        self.assertEqual(sim.orders["o1"].status, "PARTIALLY_FILLED")
        self.assertEqual(sim.orders["o1"].filled_contracts, Decimal("10.0000"))
        self.assertEqual(sim.orders["o1"].leaves_contracts, Decimal("40.0000"))
        self.assertTrue(rep["cash_conserved"])

    def test_a3_near_99c_nonterminal_and_official_void_and_correction(self) -> None:
        sim = IntegrityMMSimulator(initial_cash_usd="100.00", fee_schedule=_verified_maker_schedule())
        sim.post_order(order_id="o1", market_slug="m1", side="YES", price="0.40", contracts="100", posted_utc=T0)
        rep_open = sim.replay([
            ReplayEvent("TRADE", T0 + timedelta(seconds=1), "m1", seq=1, payload={"yes_price": "0.40", "contracts": "100"}),
            # Near-99.5c midpoint MUST NOT settle!
            ReplayEvent("BOOK_DELTA", T0 + timedelta(seconds=5), "m1", seq=2, payload={"yes_bid": "0.99", "yes_ask": "0.999"}),
        ])
        self.assertEqual(rep_open["markets"]["m1"]["status"], "OPEN_UNSETTLED")
        self.assertIsNone(rep_open["markets"]["m1"]["realized_settlement_payout_usd"])
        self.assertEqual(rep_open["ending_cash_usd"], "60.0000")

        # Official YES_WIN -> pays $100 -> cash $160
        sim.process_event(ReplayEvent("OFFICIAL_SETTLEMENT", T0 + timedelta(minutes=10), "m1", seq=3, payload={"outcome": "YES_WIN"}))
        self.assertEqual(sim.cash_usd, Decimal("160.0000"))

        # Official CORRECTION to VOID_REFUND -> reverses $100 payout, refunds $40 principal -> cash back to $100.0000!
        rep_corr = sim.replay([
            ReplayEvent("OFFICIAL_SETTLEMENT", T0 + timedelta(minutes=20), "m1", seq=4, payload={"outcome": "VOID_REFUND", "is_correction": True})
        ])
        self.assertEqual(rep_corr["markets"]["m1"]["status"], "SETTLED:VOID_REFUND")
        self.assertEqual(rep_corr["ending_cash_usd"], "100.0000")
        self.assertTrue(rep_corr["cash_conserved"])

    def test_a4_equal_contract_pairing_and_residual_inventory_reconciliation(self) -> None:
        sim = IntegrityMMSimulator(initial_cash_usd="500.00", fee_schedule=_verified_maker_schedule())
        # Post equal 100 contracts: YES @ 0.44 and NO @ 0.52 (4c locked spread on paired contracts)
        sim.post_equal_contract_pair(
            pair_id="p1", market_slug="m1", yes_price="0.44", no_price="0.52", contracts="100", posted_utc=T0
        )
        # Fill 100 YES @ 0.44 ($44 cost) and only 40 NO @ 0.52 (YES trade @ 0.48, $20.80 cost) -> 40 paired + 60 residual YES
        rep = sim.replay([
            ReplayEvent("TRADE", T0 + timedelta(seconds=1), "m1", seq=1, payload={"yes_price": "0.44", "contracts": "100"}),
            ReplayEvent("TRADE", T0 + timedelta(seconds=2), "m1", seq=2, payload={"yes_price": "0.48", "contracts": "40"}),
        ])
        m = rep["markets"]["m1"]
        self.assertEqual(m["paired_contracts"], "40.0000")
        self.assertEqual(m["paired_locked_gross_pnl_usd"], "1.6000")  # 40 * (1.00 - 0.96)
        self.assertEqual(m["residual_yes_contracts"], "60.0000")
        self.assertEqual(m["residual_no_contracts"], "0.0000")
        # Exact scenario P&L: total cost = $44 + $20.80 = $64.80
        # If YES wins: payout $100.00 -> +$35.20; If NO wins: payout $40.00 -> -$24.80
        self.assertEqual(m["scenario_gross_pnl_if_yes_wins_usd"], "35.2000")
        self.assertEqual(m["scenario_gross_pnl_if_no_wins_usd"], "-24.8000")
        self.assertTrue(rep["cash_conserved"])
        self.assertEqual(rep["ending_cash_usd"], "435.2000")  # 500 - 64.80

    def test_a5_a6_a7_fail_closed_on_live_stale_feed_and_reconnect_gap(self) -> None:
        for ev_type, payload, expected_tag in (
            ("FEED_STATUS", {"is_live": True, "minutes_to_start": -1.0}, "LIVE_IN_PLAY"),
            ("FEED_STATUS", {"feed_age_sec": 300.0}, "STALE_FEED"),
            ("FEED_STATUS", {"missing_bbo": True}, "MISSING_BBO"),
            ("RECONNECT_GAP", {}, "RECONNECT_GAP"),
        ):
            sim = IntegrityMMSimulator(max_feed_age_sec=180.0, fee_schedule=_verified_maker_schedule())
            sim.post_order(order_id="o1", market_slug="m1", side="YES", price="0.50", contracts="50", posted_utc=T0)
            rep = sim.replay([
                ReplayEvent(ev_type, T0 + timedelta(seconds=5), "m1", seq=1, payload=payload),
                # Advance past cancel_ack_latency_ms
                ReplayEvent("BOOK_DELTA", T0 + timedelta(seconds=6), "m1", seq=2, payload={"yes_bid": "0.49", "yes_ask": "0.51"}),
            ])
            self.assertIn("m1", rep["invalidated_markets"])
            self.assertIn(expected_tag, rep["invalidated_markets"]["m1"])
            self.assertEqual(sim.orders["o1"].status, "CANCELED")
            # New quotes MUST be rejected on invalidated market
            with self.assertRaises(RuntimeError):
                sim.post_order(order_id="o2", market_slug="m1", side="YES", price="0.49", contracts="50", posted_utc=T0 + timedelta(seconds=7))

        # Sequence gap + duplicate seq rejection
        sim_seq = IntegrityMMSimulator(fee_schedule=_verified_maker_schedule())
        sim_seq.post_order(order_id="o1", market_slug="m1", side="YES", price="0.50", contracts="50", posted_utc=T0)
        rep_seq = sim_seq.replay([
            ReplayEvent("BOOK_DELTA", T0 + timedelta(seconds=1), "m1", seq=1, payload={"yes_bid": "0.50", "yes_ask": "0.51"}),
            ReplayEvent("BOOK_DELTA", T0 + timedelta(seconds=2), "m1", seq=1, payload={"yes_bid": "0.49", "yes_ask": "0.51"}),  # dup ignored
            ReplayEvent("BOOK_DELTA", T0 + timedelta(seconds=3), "m1", seq=5, payload={"yes_bid": "0.49", "yes_ask": "0.51"}),  # gap 1->5!
        ])
        self.assertIn("SEQUENCE_GAP", rep_seq["invalidated_markets"]["m1"])

    def test_a8_a9_a10_immutable_markouts_and_unknown_fee_never_zero(self) -> None:
        # Empty fee schedule -> fee_status MUST be UNKNOWN (fee_usd=None), NEVER silently $0.00!
        sim = IntegrityMMSimulator(fee_schedule=FeeSchedule([]))
        sim.post_order(order_id="o1", market_slug="m1", side="YES", price="0.50", contracts="100", posted_utc=T0)
        rep = sim.replay([
            ReplayEvent("TRADE", T0 + timedelta(seconds=1), "m1", seq=1, source_utc=T0 + timedelta(milliseconds=950), payload={"yes_price": "0.50", "contracts": "100"}),
            # +2s -> mid = 0.52 (+2.0c) stamps 1s markout
            ReplayEvent("BOOK_DELTA", T0 + timedelta(seconds=3), "m1", seq=2, payload={"yes_bid": "0.51", "yes_ask": "0.53"}),
            # +12s -> mid = 0.47 (-3.0c) stamps 10s markout, MUST NOT overwrite 1s markout!
            ReplayEvent("BOOK_DELTA", T0 + timedelta(seconds=13), "m1", seq=3, payload={"yes_bid": "0.46", "yes_ask": "0.48"}),
        ])
        self.assertEqual(rep["report_type"], "EVIDENCE_BASED_REPLAY")
        self.assertFalse(rep["counterfactual_included"])
        self.assertEqual(rep["unknown_fee_fill_count"], 1)
        self.assertIsNone(sim.fills[0].fee_usd)
        self.assertEqual(sim.fills[0].fee_status, "UNKNOWN")
        # 1s markout stays +2.0c, 10s is -3.0c, unsampled 60s & 300s stay None (never 0.0!)
        self.assertEqual(rep["immutable_markouts"]["1s"]["mean_cents"], 2.0)
        self.assertEqual(rep["immutable_markouts"]["10s"]["mean_cents"], -3.0)
        self.assertIsNone(rep["immutable_markouts"]["60s"]["mean_cents"])
        self.assertEqual(rep["immutable_markouts"]["60s"]["missing_fills"], 1)
        self.assertIsNone(rep["immutable_markouts"]["300s"]["mean_cents"])
        self.assertEqual(rep["clock_drift_ms_max"], 50.0)


if __name__ == "__main__":
    unittest.main()
