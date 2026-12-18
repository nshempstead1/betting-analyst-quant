import unittest

from evaluate import quote
from forward import assess


class NFL(unittest.TestCase):
    def test_quotes(self):
        self.assertEqual(
            quote({"yes_ask": {"close": 0.55}, "yes_bid": {"close": 0.5}}), (0.5, 0.55)
        )

    def test_fills(self):
        def check(size, delay=1):
            x = [
                {
                    "start": "2026-12-20T18:00Z",
                    "observed": f"2026-12-20T17:0{i}:05Z",
                    "exchange": f"2026-12-20T17:0{i}:00Z",
                    "modelTime": "2026-12-20T16:45Z",
                    "bestAsk": 0.5 + i * 0.05,
                    "bestBid": 0.48,
                    "bidSize": 1,
                    "askSize": size,
                    "codex": 0.7,
                    "form": 0.6,
                }
                for i in (0, delay)
            ]
            return assess({"game": x}, {"game": True})["ensemble"]

        self.assertEqual(check(0)["priced"], 0)
        self.assertEqual(check(2, 2)["priced"], 0)
        self.assertAlmostEqual(check(1)["roi"], 1 / 0.57 - 1)
