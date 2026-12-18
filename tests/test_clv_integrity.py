"""CLV integrity: closes captured after the start are never trusted and never overwrite the pre-start close."""

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from betting_analyst import model_arena, pm_us_paper, pm_us_props
from betting_analyst.dashboard import DASHBOARD_HTML, _summarize_bucket, build_dashboard_payload
from betting_analyst.clv_quality import (
    MAX_CLOSE_AGE_MIN,
    close_status,
    gross_clv_cents,
    is_valid_close,
    parse_utc,
    should_capture_close,
)

NOW = datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def rec(start_in_min=60.0, captured_before_start_min=20.0, bid=0.40, ask=0.42, clv=-1.0, **kw):
    start = NOW + timedelta(minutes=start_in_min)
    r = {"status": "PENDING", "market_slug": "aec-nba-a-b-2099-01-01", "side": "YES", "price_paid": 0.41, "effective_cost": 0.42,
         "start_time": iso(start), "closing_yes_bid": bid, "closing_yes_ask": ask, "closing_mid_prob": (bid + ask) / 2 if bid is not None and ask is not None else None,
         "closing_captured_utc": iso(start - timedelta(minutes=captured_before_start_min)), "clv_cents": clv}
    r.update(kw)
    return r


class CloseStatusTests(unittest.TestCase):
    def test_trusted_close(self) -> None:
        s = close_status(rec())
        self.assertEqual((s["valid"], s["reason"]), (True, "ok"))
        self.assertAlmostEqual(s["minutes_before_start"], 20.0, places=0)

    def test_every_rejection_reason(self) -> None:
        cases = {
            "no_close": rec(clv=None),
            "no_quote": rec(bid=None),
            "no_start_time": rec(start_time=None),
            "no_capture_time": rec(closing_captured_utc=None),
            "captured_after_start": rec(captured_before_start_min=-90.0),
            "stale_close": rec(captured_before_start_min=MAX_CLOSE_AGE_MIN + 30),
            "wide_spread": rec(bid=0.30, ask=0.45),
            "near_resolved": rec(bid=0.01, ask=0.04),
        }
        for reason, r in cases.items():
            s = close_status(r)
            self.assertFalse(s["valid"], reason)
            self.assertEqual(s["reason"], reason)
            self.assertFalse(is_valid_close(r))

    def test_exactly_at_start_is_not_pre_start(self) -> None:
        self.assertEqual(close_status(rec(captured_before_start_min=0.0))["reason"], "captured_after_start")

    def test_matches_the_observed_bug_signature(self) -> None:
        # the real failing row: quote of 2c/15c captured long after the start, CLV -40c
        bad = rec(captured_before_start_min=-93, bid=0.02, ask=0.15, clv=-40.23)
        self.assertEqual(close_status(bad)["reason"], "captured_after_start")

    def test_gross_clv_is_close_mid_minus_entry_price_before_fees(self) -> None:
        r = rec(bid=0.42, ask=0.44, clv=-2.0, price_paid=0.41, effective_cost=0.4245)
        self.assertAlmostEqual(gross_clv_cents(r), 2.0, places=3)           # 0.43 - 0.41
        self.assertAlmostEqual(r["clv_cents"], -2.0)                         # ledger value is independent of this helper
        self.assertIsNone(gross_clv_cents({"price_paid": 0.4}))
        self.assertAlmostEqual(gross_clv_cents({"closing_market_prob": 0.5, "price_paid": 0.45}), 5.0, places=3)

    def test_parse_utc(self) -> None:
        self.assertEqual(parse_utc("2026-12-17T01:02:03Z"), datetime(2026, 12, 17, 1, 2, 3, tzinfo=timezone.utc))
        self.assertIsNone(parse_utc("garbage"))
        self.assertIsNone(parse_utc(None))


class ShouldCaptureTests(unittest.TestCase):
    def test_only_before_the_start(self) -> None:
        self.assertTrue(should_capture_close({"start_time": iso(NOW + timedelta(minutes=5))}))
        self.assertFalse(should_capture_close({"start_time": iso(NOW - timedelta(minutes=5))}))
        self.assertTrue(should_capture_close({}))  # unknown start: allowed, but close_status will mark it unverifiable
        self.assertFalse(is_valid_close({**rec(start_time=None)}))


def _write(path: Path, rows) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def _read(path: Path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


class CaptureDoesNotOverwriteAfterStartTests(unittest.TestCase):
    def _pair(self):
        before = {k: v for k, v in rec(start_in_min=45).items() if not k.startswith("closing") and k != "clv_cents"}
        before.update(market_slug="aec-nba-before-2099", trade_id="B")
        started_close = rec(start_in_min=-30, captured_before_start_min=15, bid=0.40, ask=0.42, clv=-1.0)
        started_close.update(market_slug="aec-nba-started-2099", trade_id="S")
        return before, started_close

    def test_paper_ledger_capture(self) -> None:
        before, started = self._pair()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "nba_paper_ledger.jsonl"
            _write(p, [before, started])
            with mock.patch.object(pm_us_paper, "PolymarketUS", mock.MagicMock()), \
                 mock.patch.object(pm_us_paper, "_fetch_pm_us_bbo_and_depth", return_value=(0.02, 0.15, 0, 0)):
                n = pm_us_paper.capture_closing_prices(p)
            rows = {r["trade_id"]: r for r in _read(p)}
        self.assertEqual(n, 1)
        self.assertEqual(rows["B"]["closing_yes_bid"], 0.02)                  # pre-start game still gets captured
        self.assertEqual(rows["B"].get("closing_phase"), "PRE_START")
        self.assertEqual((rows["S"]["closing_yes_bid"], rows["S"]["closing_yes_ask"], rows["S"]["clv_cents"]), (0.40, 0.42, -1.0))  # untouched

    def test_props_ledger_capture(self) -> None:
        before, started = self._pair()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "props_ledger.jsonl"
            _write(p, [before, started])
            with mock.patch.object(pm_us_props, "PolymarketUS", mock.MagicMock()), \
                 mock.patch.object(pm_us_props, "_fetch_pm_us_bbo_and_depth", return_value=(0.02, 0.15, 0, 0)):
                n = pm_us_props.capture_props_close(p, pause_s=0)
            rows = {r["trade_id"]: r for r in _read(p)}
        self.assertEqual(n, 1)
        self.assertEqual(rows["B"].get("closing_phase"), "PRE_START")
        self.assertEqual(rows["S"]["closing_yes_bid"], 0.40)

    def test_arena_ledger_capture(self) -> None:
        before, started = self._pair()
        before.update(market_slug="aec-nba-before-2099")
        ws = {"aec-nba-before-2099": {"yes_bid": 0.40, "yes_ask": 0.42, "received_utc": iso(NOW)},
              "aec-nba-started-2099": {"yes_bid": 0.01, "yes_ask": 0.04, "received_utc": iso(NOW)}}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model_arena_ledger.jsonl"
            _write(p, [before, started])
            n = model_arena.capture_arena_clv(p, ws_live_books=ws)
            rows = {r["trade_id"]: r for r in _read(p)}
        self.assertEqual(n, 1)
        self.assertEqual(rows["B"]["closing_yes_bid"], 0.40)
        self.assertEqual(rows["S"]["closing_yes_bid"], 0.40)  # still the old pre-start value, not 0.01


def settled(trade_id, status, valid, **kw):
    base = {"trade_id": trade_id, "sport": "NBA", "model_version": "nba_v9", "market_type": "ML", "selection": "A ML", "market_slug": f"aec-nba-{trade_id}",
            "side": "YES", "confidence_tier": "A+ (Strong)", "status": status, "price_paid": 0.45, "effective_cost": 0.465, "blended_prob": 0.5,
            "raw_model_prob": 0.5, "paper_stake_usd": 10.0, "paper_pnl_usd": 10.0 * (1 / 0.45 - 1) if status == "WON" else -10.0,
            "snapshot_utc": "2026-01-01T10:00:00Z", "event_date": "2026-01-01"}
    r = rec(start_in_min=-600, captured_before_start_min=25 if valid else -90, bid=0.46, ask=0.48, clv=-0.5 if valid else -41.0, **base)
    r.update(kw)
    return r


class DashboardIntegrationTests(unittest.TestCase):
    def test_summary_counts_only_trusted_closes(self) -> None:
        items = [settled("a", "WON", True), settled("b", "LOST", True), settled("c", "WON", False), settled("d", "LOST", False)]
        out = _summarize_bucket(items)
        self.assertEqual((out["clv_count"], out["clv_total"], out["clv_invalid_count"]), (2, 4, 2))
        self.assertAlmostEqual(out["mean_clv_cents"], -0.5)                # the two -41c post-kickoff rows are excluded
        self.assertIsNotNone(out["mean_gross_clv_cents"])

    def test_pending_bets_on_games_not_started_are_neither_valid_nor_invalid(self) -> None:
        future = rec(start_in_min=26 * 60, captured_before_start_min=26 * 60 - 5, bid=0.46, ask=0.48, clv=-0.5, status="PENDING")
        started_junk = settled("z", "LOST", False)
        out = _summarize_bucket([settled("a", "WON", True), started_junk, future])
        self.assertEqual((out["clv_count"], out["clv_total"], out["clv_invalid_count"]), (1, 2, 1))  # the open game is not counted at all

    def test_overview_payload_has_edge_evidence_and_ignores_post_kickoff_closes(self) -> None:
        rows = [settled(f"v{i}", "WON" if i % 2 else "LOST", True) for i in range(6)] + [settled(f"x{i}", "LOST", False) for i in range(20)]
        with tempfile.TemporaryDirectory() as td:
            ldg, rep, bot = Path(td, "l"), Path(td, "r"), Path(td, "b")
            for d in (ldg, rep, bot):
                d.mkdir()
            _write(ldg / "nba_paper_ledger.jsonl", rows)
            payload = build_dashboard_payload(ledger_dir=ldg, reports_dir=rep, bot_state_dir=bot)
        ev = payload["edge_evidence"]
        self.assertEqual(ev["overall"]["valid_closes"], 6)
        self.assertEqual(ev["data_quality"]["close_reasons"]["captured_after_start"], 20)
        self.assertEqual(ev["by_model"]["nba_v9"]["verdict_code"], "NOT_MEASURABLE")
        self.assertEqual(payload["clean_tiers"]["clv_count"], 6)
        json.dumps(ev)

    def test_html_has_the_evidence_card_in_the_tracking_tab(self) -> None:
        tab = DASHBOARD_HTML.split('id="tab-record"')[1][:900]
        self.assertIn('id="ev-card"', tab)
        for token in ("function renderEdgeEvidence()", "renderRecord = function(d) { _evOrigRenderRecord(d); renderEdgeEvidence(); renderGateFunnel(); };", "ev-tbl"):
            self.assertIn(token, DASHBOARD_HTML)
        self.assertNotIn("/api/order", tab)  # read-only card


if __name__ == "__main__":
    unittest.main()
