"""Post-submit order outcome resolution (read-only; exchange calls faked, no network, no orders)."""

import json
import tempfile
import unittest
from pathlib import Path

from betting_analyst.dashboard import DASHBOARD_HTML
from betting_analyst.pm_us_trade import classify_order_outcome, resolve_order_outcome

IOC = "TIME_IN_FORCE_IMMEDIATE_OR_CANCEL"
GTC = "TIME_IN_FORCE_GOOD_TILL_CANCEL"


class _Orders:
    def __init__(self, seq):
        self.seq, self.calls = list(seq), []

    def retrieve(self, order_id):
        self.calls.append(("retrieve", order_id))
        item = self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]
        if isinstance(item, Exception):
            raise item
        return item

    # Any write-style call must never happen from the outcome resolver.
    def create(self, *a, **k):
        raise AssertionError("resolver must not create orders")

    def cancel(self, *a, **k):
        raise AssertionError("resolver must not cancel orders")

    def modify(self, *a, **k):
        raise AssertionError("resolver must not modify orders")


class _Client:
    def __init__(self, seq):
        self.orders = _Orders(seq)


def _o(state, cum=0, leaves=None, avg=None, **extra):
    d = {"state": f"ORDER_STATE_{state}", "cumQuantity": cum, "leavesQuantity": leaves, "avgPx": avg}
    d.update(extra)
    return {"order": d}


class ClassifyTests(unittest.TestCase):
    def test_reject_insufficient_credit_explains_buying_power(self) -> None:
        r = classify_order_outcome(_o("REJECTED", rejectReason="ORD_REJECT_REASON_INSUFFICIENT_CREDIT_LIMIT")["order"], tif=IOC, requested_qty=515)
        self.assertEqual((r["outcome"], r["severity"], r["terminal"]), ("REJECTED", "bad", True))
        self.assertEqual(r["reject_reason"], "INSUFFICIENT_CREDIT_LIMIT")
        self.assertIn("buying power", r["detail"].lower())
        self.assertIn("resting orders", r["detail"].lower())

    def test_reject_reason_found_under_other_key_names(self) -> None:
        r = classify_order_outcome({"state": "ORDER_STATE_REJECTED", "ordRejectReason": "PRICE_OUT_OF_BOUNDS"}, tif=GTC)
        self.assertEqual(r["reject_reason"], "PRICE_OUT_OF_BOUNDS")
        self.assertIn("0.01", r["detail"])

    def test_filled(self) -> None:
        r = classify_order_outcome(_o("FILLED", cum=515, leaves=0, avg="0.4125")["order"], tif=IOC, requested_qty=515)
        self.assertEqual((r["outcome"], r["severity"]), ("FILLED", "ok"))
        self.assertIn("515", r["headline"])

    def test_ioc_cancelled_with_zero_fill_is_a_clear_no_fill(self) -> None:
        r = classify_order_outcome(_o("CANCELED", cum=0, leaves=0)["order"], tif=IOC, requested_qty=515)
        self.assertEqual((r["outcome"], r["severity"], r["terminal"]), ("NO_FILL", "bad", True))
        self.assertIn("limit", r["detail"].lower())

    def test_ioc_partial_fill(self) -> None:
        r = classify_order_outcome(_o("CANCELED", cum=200, leaves=315)["order"], tif=IOC, requested_qty=515)
        self.assertEqual((r["outcome"], r["severity"]), ("PARTIAL_FILL", "warn"))

    def test_gtc_new_is_resting_not_an_error(self) -> None:
        r = classify_order_outcome(_o("NEW", cum=0, leaves=539)["order"], tif=GTC)
        self.assertEqual((r["outcome"], r["severity"], r["terminal"]), ("RESTING", "ok", True))
        self.assertIn("no fee", r["detail"].lower())

    def test_pending_and_unknown_and_missing(self) -> None:
        self.assertEqual(classify_order_outcome(_o("PENDING_NEW")["order"], tif=IOC)["outcome"], "PENDING")
        self.assertEqual(classify_order_outcome(_o("SOMETHING_NEW")["order"], tif=IOC)["outcome"], "UNKNOWN")
        none = classify_order_outcome(None, tif=IOC)
        self.assertEqual((none["outcome"], none["terminal"]), ("UNKNOWN", False))


class ResolveTests(unittest.TestCase):
    def _resolve(self, seq, tif, attempts=5):
        sleeps: list[float] = []
        with tempfile.TemporaryDirectory() as td:
            audit = Path(td) / "audit.jsonl"
            client = _Client(seq)
            out = resolve_order_outcome(client, "EC1", tif=tif, requested_qty=515, attempts=attempts, delay=0.35, sleep=sleeps.append, audit_path=audit)
            lines = [json.loads(x) for x in audit.read_text().splitlines()] if audit.exists() else []
        return out, client, sleeps, lines

    def test_ioc_waits_through_pending_then_reports_the_reject(self) -> None:
        out, client, sleeps, audit = self._resolve(
            [_o("PENDING_NEW"), _o("REJECTED", rejectReason="ORD_REJECT_REASON_INSUFFICIENT_CREDIT_LIMIT")], IOC
        )
        self.assertEqual(out["outcome"], "REJECTED")
        self.assertEqual(out["polls"], 2)
        self.assertEqual(sleeps, [0.35])
        self.assertEqual(out["status_summary"]["state"], "ORDER_STATE_REJECTED")
        self.assertEqual(audit[-1]["event"], "order_outcome")
        self.assertEqual(audit[-1]["reject_reason"], "INSUFFICIENT_CREDIT_LIMIT")

    def test_ioc_new_does_not_count_as_final(self) -> None:
        out, client, _, _ = self._resolve([_o("NEW"), _o("CANCELED", cum=0)], IOC)
        self.assertEqual((out["outcome"], out["polls"]), ("NO_FILL", 2))

    def test_resting_order_returns_on_first_non_pending_read(self) -> None:
        out, client, sleeps, _ = self._resolve([_o("NEW", leaves=539)], GTC)
        self.assertEqual((out["outcome"], out["polls"], sleeps), ("RESTING", 1, []))

    def test_lookup_errors_never_raise_and_report_unknown(self) -> None:
        out, client, sleeps, _ = self._resolve([RuntimeError("404 order not found")], IOC, attempts=3)
        self.assertEqual((out["outcome"], out["polls"]), ("UNKNOWN", 3))
        self.assertIn("404 order not found", out["detail"])
        self.assertIn("error", out["status_summary"])
        self.assertEqual(len(sleeps), 2)

    def test_transient_error_then_success(self) -> None:
        out, _, _, _ = self._resolve([RuntimeError("temporary"), _o("FILLED", cum=515, avg="0.4125")], IOC)
        self.assertEqual((out["outcome"], out["polls"]), ("FILLED", 2))

    def test_resolver_only_ever_reads(self) -> None:
        _, client, _, _ = self._resolve([_o("PENDING_NEW"), _o("CANCELED")], IOC)
        self.assertTrue(client.orders.calls)
        self.assertTrue(all(c[0] == "retrieve" for c in client.orders.calls))


class WiringTests(unittest.TestCase):
    def test_ui_shows_outcome_headline_detail_and_order_id(self) -> None:
        for token in ("oc.headline", "oc.detail", "x.outcome", "order ${escHtml(String(x.order_id"):
            self.assertIn(token, DASHBOARD_HTML)

    def test_server_uses_resolver_and_never_resubmits(self) -> None:
        src = Path(__file__).resolve().parents[1].joinpath("src", "betting_analyst", "dashboard.py").read_text(encoding="utf-8")
        seg = src.split('if parsed.path == "/api/order/submit":')[1].split('if parsed.path == "/api/order/cancel":')[0]
        self.assertIn("resolve_order_outcome(", seg)
        self.assertEqual(seg.count("execute_single_order_gateway("), 1)  # one submit call per order, never retried


if __name__ == "__main__":
    unittest.main()
