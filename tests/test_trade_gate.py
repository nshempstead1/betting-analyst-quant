"""Trade Gate: strict, explainable, advisory. Unknowns never earn points; the sharp price decides."""

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from betting_analyst.dashboard import DASHBOARD_HTML, build_dashboard_payload
from betting_analyst.trade_gate import (
    GATE_VERSION,
    UNVERIFIED_CAP,
    fill_ask_size_from_book,
    PASS_SCORE,
    WEIGHTS,
    gate_play,
    gate_validation,
    summarize_gate,
    weakest_reasons,
)

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def good(**kw):
    p = {"price_paid": 0.450, "net_effective_cost": 0.4575, "fee_per_contract": 0.017, "pinnacle_prob": 0.490, "raw_model_prob": 0.500,
         "top_ask_usd": 1200.0, "top3_book_depth_usd": 9000.0, "spread_cents": 1.0, "start_time": iso(NOW + timedelta(hours=4)),
         "arena_consensus": {"consensus_tag": "3/3 CONSENSUS", "agree_count": 3, "total_llms": 3}, "held_position": None, "has_open_order": False}
    p.update(kw)
    return p


class ScoringTests(unittest.TestCase):
    def test_weights_sum_to_100(self) -> None:
        self.assertEqual(sum(WEIGHTS.values()), 100.0)

    def test_strong_play_passes_with_a_full_explanation(self) -> None:
        g = gate_play(good(), now=NOW)
        self.assertTrue(g["passed"])
        self.assertGreaterEqual(g["score"], 85)
        self.assertEqual(g["blocks"], [])
        self.assertEqual({c["id"] for c in g["checks"]}, set(WEIGHTS))
        self.assertTrue(all(c["detail"] for c in g["checks"]))
        self.assertTrue(g["unvalidated"])
        self.assertEqual(g["version"], GATE_VERSION)

    def test_model_ev_does_not_earn_a_pass_when_the_sharp_price_disagrees(self) -> None:
        # the live example: model 54.2% (+10% EV) but Pinnacle says 46.7% -> price is worse than sharp fair
        g = gate_play(good(price_paid=0.475, net_effective_cost=0.4802, pinnacle_prob=0.4674, raw_model_prob=0.5422), now=NOW)
        self.assertFalse(g["passed"])
        self.assertTrue(any("sharp fair price" in b for b in g["blocks"]))
        self.assertLess(g["checks"][1]["score"], 0.4)  # model_agreement is weak on a 7.5 pt gap (0 at 10 pts)

    def test_thin_ask_blocks_even_with_a_perfect_edge(self) -> None:
        g = gate_play(good(top_ask_usd=2.61), now=NOW)
        self.assertFalse(g["passed"])
        self.assertTrue(any("offered at the best ask" in b for b in g["blocks"]))

    def test_about_to_start_or_started_blocks(self) -> None:
        for mins in (10, -5, -120):
            g = gate_play(good(start_time=iso(NOW + timedelta(minutes=mins))), now=NOW)
            self.assertFalse(g["passed"], mins)
            self.assertTrue(any("under 30 minutes" in b for b in g["blocks"]), mins)

    def test_existing_exposure_blocks(self) -> None:
        self.assertTrue(any("already holding" in b for b in gate_play(good(held_position={"contracts": 5}), now=NOW)["blocks"]))
        self.assertTrue(any("open order" in b for b in gate_play(good(has_open_order=True), now=NOW)["blocks"]))

    def test_no_sharp_reference_can_never_pass(self) -> None:
        g = gate_play(good(pinnacle_prob=None, sharp_prob=None), now=NOW)
        self.assertFalse(g["passed"])
        self.assertLessEqual(g["score"], UNVERIFIED_CAP)
        self.assertTrue(g["caps"])

    def test_unknown_liquidity_cannot_pass_either(self) -> None:
        for kw in ({"top_ask_usd": None, "top3_book_depth_usd": None}, {"top_ask_usd": 0.0, "top3_book_depth_usd": 0.0}):
            g = gate_play(good(**kw), now=NOW)
            self.assertFalse(g["passed"], kw)
            self.assertLessEqual(g["score"], UNVERIFIED_CAP)
            self.assertTrue(any("cannot verify the order can fill" in c for c in g["caps"]))

    def test_unknown_inputs_are_neutral_not_a_bonus(self) -> None:
        full = gate_play(good(), now=NOW)["score"]
        sparse = gate_play({"price_paid": 0.45, "net_effective_cost": 0.4575, "pinnacle_prob": 0.49, "top_ask_usd": 1200.0, "start_time": iso(NOW + timedelta(hours=4))}, now=NOW)
        self.assertLess(sparse["score"], full)
        by = {c["id"]: c for c in sparse["checks"]}
        self.assertEqual((by["spread"]["score"], by["consensus"]["score"], by["model_agreement"]["score"]), (None, None, None))
        self.assertEqual(by["spread"]["points"], 5.0)  # neutral half credit

    def test_sharp_edge_scales_with_cents_of_edge(self) -> None:
        scores = [gate_play(good(pinnacle_prob=0.4575 + c / 100), now=NOW)["checks"][0]["score"] for c in (0.5, 1.5, 3.5)]
        self.assertTrue(scores[0] < scores[1] < scores[2] or scores[1] < scores[2] == 1.0)
        self.assertEqual(scores[2], 1.0)

    def test_far_out_games_score_lower_on_timing(self) -> None:
        near = gate_play(good(), now=NOW)["checks"][4]["score"]
        far = gate_play(good(start_time=iso(NOW + timedelta(hours=100))), now=NOW)["checks"][4]["score"]
        self.assertGreater(near, far)

    def test_scores_bounded_and_deterministic(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(200):
            p = good(price_paid=float(rng.uniform(0.05, 0.95)), net_effective_cost=float(rng.uniform(0.05, 0.95)), pinnacle_prob=float(rng.uniform(0.05, 0.95)),
                     raw_model_prob=float(rng.uniform(0.05, 0.95)), top_ask_usd=float(rng.uniform(0, 5000)), spread_cents=float(rng.uniform(0, 10)))
            g = gate_play(p, now=NOW)
            self.assertTrue(0.0 <= g["score"] <= 100.0)
            self.assertEqual(g, gate_play(p, now=NOW))
            if g["blocks"] or g["caps"]:
                self.assertFalse(g["passed"])


class FunnelTests(unittest.TestCase):
    def test_summary_counts_and_skip_reasons(self) -> None:
        plays = [good(), good(top_ask_usd=1.0), good(pinnacle_prob=None, sharp_prob=None), good(price_paid=0.5, net_effective_cost=0.51, pinnacle_prob=0.47)]
        for p in plays:
            p["gate"] = gate_play(p, now=NOW)
        s = summarize_gate({"model_plays": plays, "book_edge": []})
        self.assertEqual((s["screened"], s["passed"]), (4, 1))
        self.assertEqual(s["by_source"]["model_plays"]["blocked"], 2)
        self.assertEqual(s["by_source"]["model_plays"]["unverified"], 1)
        self.assertTrue(s["advisory_only"] and s["unvalidated"])
        self.assertTrue(s["top_skip_reasons"])
        self.assertEqual(s["by_source"]["book_edge"]["screened"], 0)
        self.assertTrue(weakest_reasons(plays[1]["gate"]))


def ledger(n, *, edge_helps, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        strong = rng.random() < 0.5
        price = 0.45
        p_win = (0.52 if (strong and edge_helps) else 0.45) + 0.0
        won = bool(rng.random() < p_win)
        rows.append({
            "status": "WON" if won else "LOST", "price_paid": price, "fee_per_contract": 0.017, "effective_cost": 0.467,
            "sharp_prob": 0.495 if strong else 0.44, "raw_model_prob": 0.50, "top_ask_usd": 900.0, "top3_book_depth_usd": 5000.0, "spread_cents": 1.0,
            "start_time": iso(NOW + timedelta(hours=5)), "snapshot_utc": iso(NOW), "paper_stake_usd": 10.0,
            "paper_pnl_usd": 10.0 * (1 / price - 1) if won else -10.0,
        })
    return rows


class ValidationTests(unittest.TestCase):
    def test_unvalidated_when_the_gate_does_not_separate_outcomes(self) -> None:
        v = gate_validation(ledger(600, edge_helps=False))
        self.assertEqual(v["verdict_code"], "UNVALIDATED")
        self.assertGreater(v["groups"]["passed"]["n"], 100)

    def test_supported_only_when_passed_bets_truly_do_better(self) -> None:
        v = gate_validation(ledger(2000, edge_helps=True, seed=3))
        self.assertEqual(v["verdict_code"], "SUPPORTED")
        self.assertGreater(v["roi_gap_passed_minus_skipped_ci95"][0], 0)

    def test_small_samples_are_never_called_validated(self) -> None:
        v = gate_validation(ledger(60, edge_helps=True))
        self.assertEqual(v["verdict_code"], "UNVALIDATED")

    def test_scored_at_each_bets_own_snapshot_time(self) -> None:
        rows = ledger(50, edge_helps=False)
        for r in rows:
            r["snapshot_utc"] = iso(NOW + timedelta(hours=4, minutes=45))  # 15 min before the start -> blocked at that moment
        v = gate_validation(rows)
        self.assertEqual(v["groups"]["passed"]["n"], 0)


class DepthFillTests(unittest.TestCase):
    BOOK = {"top_ask_usd": 800.0, "top_bid_qty": 500.0, "yes_bid": 0.60}   # real stream field names

    def test_fills_side_specific_ask_size_only_when_missing(self) -> None:
        yes, no = good(top_ask_usd=None, side="YES"), good(top_ask_usd=0.0, side="NO")
        self.assertTrue(fill_ask_size_from_book(yes, self.BOOK))
        self.assertTrue(fill_ask_size_from_book(no, self.BOOK))
        self.assertEqual(yes["top_ask_usd"], 800.0)
        self.assertEqual(no["top_ask_usd"], 200.0)                      # 500 contracts x (1 - 0.60)
        self.assertEqual(yes["top_ask_source"], "live_book")
        keep = good(top_ask_usd=500.0, side="YES")
        self.assertFalse(fill_ask_size_from_book(keep, self.BOOK))
        self.assertEqual(keep["top_ask_usd"], 500.0)

    def test_missing_or_unusable_book_leaves_the_play_unverified(self) -> None:
        self.assertFalse(fill_ask_size_from_book(good(top_ask_usd=None), None))
        self.assertFalse(fill_ask_size_from_book(good(top_ask_usd=None, side="YES"), {"top_ask_usd": None}))
        self.assertFalse(fill_ask_size_from_book(good(top_ask_usd=None, side="NO"), {"top_bid_qty": 10.0}))
        self.assertFalse(fill_ask_size_from_book(good(top_ask_usd=None, side="YES"), {"yes_top_ask_usd": 900.0}))  # the key that does not exist

    def test_a_filled_size_lets_a_verified_play_be_scored_normally(self) -> None:
        p = good(top_ask_usd=None, top3_book_depth_usd=0.0, side="YES")
        self.assertFalse(gate_play(p, now=NOW)["passed"])             # unverifiable: capped
        fill_ask_size_from_book(p, self.BOOK)
        self.assertTrue(gate_play(p, now=NOW)["passed"])


class DashboardWiringTests(unittest.TestCase):
    def test_payload_has_gate_summary_and_is_json_safe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ldg, rep, bot = Path(td, "l"), Path(td, "r"), Path(td, "b")
            for d in (ldg, rep, bot):
                d.mkdir()
            payload = build_dashboard_payload(ledger_dir=ldg, reports_dir=rep, bot_state_dir=bot)
        tg = payload["trade_gate"]
        self.assertTrue(tg["advisory_only"] and tg["unvalidated"])
        self.assertEqual({"screened", "passed", "by_source", "validation"} <= set(tg), True)
        self.assertEqual(tg["validation"]["verdict_code"], "UNVALIDATED")
        json.dumps(tg)

    def test_ui_has_badge_filter_and_funnel_and_no_order_calls(self) -> None:
        for token in ('id="gate-funnel"', 'id="btn-gate-only"', "function toggleGateOnly()", "GATE_ONLY", "function renderGateFunnel()", "gateBadge"):
            self.assertIn(token, DASHBOARD_HTML)
        funnel_js = DASHBOARD_HTML.split("function renderGateFunnel()")[1].split("function renderModelTracking()")[0]
        self.assertNotIn("/api/order", funnel_js)
        self.assertIn("never to size up", funnel_js)


if __name__ == "__main__":
    unittest.main()
