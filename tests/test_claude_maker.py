"""Checks on paper maker bids: posting, cancelling, fills from real trades, and returns."""

import unittest
from datetime import datetime, timezone

import pandas as pd

from research.providers.claude.models import maker

NOW = datetime(2026, 12, 16, 19, 0, tzinfo=timezone.utc)  # 2 PM Eastern
START = "2026-12-17T00:00:00Z"


def row(**kw):
    return {"type": "ML", "pick": "B", "slug": "s", "side": "YES", "line": None, "model": 0.50, "maker_bid": 0.45, "maker_edge": 0.05, "first_in_line": True,
            "pinnacle": 0.47, "pinnacle_maker_edge": 0.02} | kw


def game(**kw):
    return {"sport": "NBA", "start_utc": START, "away": "B", "home": "A", "markets": [row(**kw)]}


def bid(**kw):
    bids = {}
    maker.update(bids, [game(**kw)], NOW)
    return bids


def trade(clock, price, qty, slug="s"):
    return f"2026-12-16T{clock}.123456789-05:00,{slug},{price},{qty}".encode()


class Files:
    """Stands in for the exchange's website."""

    def __init__(self, files, cut=0):
        self.files, self.cut, self.asked = files, cut, []

    def get(self, url, **kw):
        self.asked.append(url)
        outer = self

        class R:
            headers = {"content-length": str(len(outer.files.get(url.rsplit("/", 1)[1][:8], b"")) + outer.cut)}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def raise_for_status(self):
                return None

            def json(self):
                return {"files": [{"filename": f"{d}-time-and-sales.csv"} for d in outer.files]}

            def iter_content(self, size):
                body = outer.files[url.rsplit("/", 1)[1][:8]]
                for i in range(0, len(body), 7):  # rows are split across chunks
                    yield body[i : i + 7]

        return R()


class Maker(unittest.TestCase):
    def test_exchange_day_ends_at_five_eastern(self) -> None:
        at = lambda h, m: datetime(2026, 12, 16, h, m, tzinfo=maker.EASTERN)  # noqa: E731
        self.assertEqual((maker.trading_day(at(16, 59)), maker.trading_day(at(17, 0))), ("20261216", "20261217"))
        self.assertEqual(maker.days_needed(next(iter(bid().values()))), ["20261216", "20261217"])

    def test_first_price_is_kept_and_a_lost_edge_cancels(self) -> None:
        bids = bid()
        later = datetime(2026, 12, 16, 20, 0, tzinfo=timezone.utc)
        maker.update(bids, [game(maker_bid=0.48, pinnacle=0.49)], later)
        (b,) = bids.values()
        self.assertEqual((b["price"], b["end_utc"], b["last_pinnacle"]), (0.45, START, 0.49))
        maker.update(bids, [game(side="NO", model=0.56)], later)  # our side is now worth 0.44
        self.assertEqual(b["end_utc"], "2026-12-16T20:00:00Z")
        maker.update(bids, [game(model=0.60)], datetime(2026, 12, 16, 21, 0, tzinfo=timezone.utc))
        self.assertEqual(b["end_utc"], "2026-12-16T20:00:00Z")  # a cancelled bid is not revived
        self.assertEqual(bid(maker_edge=-0.01), {})

    def test_only_trades_while_resting_count(self) -> None:
        (b,) = bid().values()
        maker.add_trades([b], [trade("13:59:00", 0.40, 500), trade("14:30:00", 0.46, 500), trade("14:31:00", 0.45, 60), trade("14:32:00", 0.44, 50),
                               trade("14:33:00", 0.10, 900, "other"), trade("19:00:01", 0.20, 900), b"Transaction Time,Symbol,Last Price,Last Quantity"])
        self.assertEqual((b["at"], b["beyond"]), (60.0, 50.0))

    def test_no_side_uses_the_opposite_price(self) -> None:
        (b,) = bid(side="NO").values()  # a NO bid at 0.45 sells YES at 0.55
        maker.add_trades([b], [trade("14:30:00", 0.54, 5), trade("14:31:00", 0.55, 10), trade("14:32:00", 0.57, 20)])
        self.assertEqual((b["at"], b["beyond"]), (10.0, 20.0))

    def test_status_is_certain_only_when_the_queue_is_cleared(self) -> None:
        after, done = datetime(2026, 12, 18, tzinfo=timezone.utc), ["20261216", "20261217"]
        (b,) = bid().values()
        s = lambda **kw: maker.status(b | kw, done, after)  # noqa: E731
        self.assertEqual(s(at=100.0), "filled")
        self.assertEqual(s(at=5000.0, first_in_line=False), "maybe")
        self.assertEqual(s(beyond=100.0, first_in_line=False), "filled")
        self.assertEqual((s(beyond=20.0), s()), ("maybe", "missed"))
        self.assertEqual(maker.status(b, done[:1], after), "waiting")
        self.assertEqual(maker.status(b, done, NOW), "waiting")

    def test_files_are_read_once_and_a_cut_download_changes_nothing(self) -> None:
        state, body = {"bids": bid(), "files": []}, b"\n".join([trade("14:30:00", 0.45, 100), trade("14:31:00", 0.45, 1)])
        evening = datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc)
        self.assertIsNone(maker.check_fills(state, NOW, Files({})))  # the day is not over
        with self.assertRaises(ValueError):
            maker.check_fills(state, evening, Files({"20261216": body}, cut=5))
        self.assertEqual((state["files"], next(iter(state["bids"].values()))["at"]), ([], 0.0))
        self.assertEqual(maker.check_fills(state, evening, Files({"20261216": body})), "20261216")
        self.assertEqual(next(iter(state["bids"].values()))["at"], 101.0)
        self.assertIsNone(maker.check_fills(state, evening, Files({"20261216": body})))

    def test_returns_split_fills_from_all_bids(self) -> None:
        bids = bid() | {"x": next(iter(bid(slug="t").values())) | {"away": "C", "home": "D"}}
        a, b = bids.values()
        a["at"] = 100.0
        a["last_pinnacle"], a["last_pinnacle_utc"] = 0.43, "2026-12-16T23:30:00Z"
        b["last_pinnacle"], b["last_pinnacle_utc"] = 0.60, "2026-12-16T20:00:00Z"  # too early to be a closing price
        results = pd.DataFrame({"game_date": ["2026-12-16"] * 2, "home_team": ["A", "D"], "away_team": ["B", "C"], "margin_home": [5, -5], "total_points": [200, 200]})
        maker.settle(bids.values(), "NBA", results)
        r = maker.report({"bids": bids, "files": ["20261216", "20261217"]}, datetime(2026, 12, 18, tzinfo=timezone.utc))["groups"]["agrees"]
        self.assertEqual((r["checked"], r["filled"], r["missed"]), (2, 1, 1))
        self.assertEqual((r["fills"]["roi_pct"], r["fills"]["close_cents"], r["fills"]["close_n"]), (-100.0, -2.0, 1))
        self.assertAlmostEqual(r["if_all_filled"]["roi_pct"], round(100 * (1 - 0.9) / 0.9, 1))


if __name__ == "__main__":
    unittest.main()
