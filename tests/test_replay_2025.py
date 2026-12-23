"""Regression tests for Calendar Year 2025 Historical Replay Engine (DEC-024)."""

from __future__ import annotations

import unittest
import numpy as np

from betting_analyst.replay_2025.universe_and_prices import (
    _extract_book_quote,
    american_pair_to_novig,
    american_to_decimal,
)
from betting_analyst.replay_2025.evaluate_2025_replay import (
    _game_clustered_roi_ci,
    _max_drawdown,
    _spread_probs,
    _total_probs,
)


class TestReplay2025Integrity(unittest.TestCase):
    def test_american_odds_and_zero_double_vig(self) -> None:
        self.assertAlmostEqual(american_to_decimal(-110), 1.9090909, places=5)
        self.assertAlmostEqual(american_to_decimal(+150), 2.5, places=5)
        self.assertIsNone(american_to_decimal(0))
        self.assertIsNone(american_to_decimal(50))
        # -110/-110 no-vig is exactly 0.50; EV at p=0.50 against -110 is strictly negative (-4.55%)
        p_nv = american_pair_to_novig(-110, -110)
        self.assertAlmostEqual(p_nv, 0.5, places=6)
        dec = american_to_decimal(-110)
        ev_at_50 = 0.5 * (dec - 1.0) - 0.5
        self.assertAlmostEqual(ev_at_50, -0.0454545, places=5)

    def test_strict_no_close_for_open_substitution(self) -> None:
        # Only `close` exists; requesting `open` MUST return all None (never substitute close!)
        odds_only_close = [{"book": "DK", "close": {"ml_home": -130, "ml_away": 110, "spread": -2.5, "total": 45.5}}]
        q_open = _extract_book_quote(odds_only_close, "open")
        self.assertIsNone(q_open["ml_home"])
        self.assertIsNone(q_open["spread_home"])
        self.assertIsNone(q_open["total_line"])
        q_close = _extract_book_quote(odds_only_close, "close")
        self.assertEqual(q_close["ml_home"], -130.0)
        self.assertEqual(q_close["spread_home"], -2.5)

    def test_integer_push_probability_and_half_point_zero_push(self) -> None:
        # Half-point spread -3.5 -> exact 0 push probability, p_home + p_away = 1.0
        ph, pa, pp = _spread_probs(3.5, 10.0, -3.5)
        self.assertAlmostEqual(pp, 0.0, places=6)
        self.assertAlmostEqual(ph, 0.5, places=5)
        self.assertAlmostEqual(ph + pa, 1.0, places=6)

        # Integer spread -3.0 with pred_margin = +3.0 -> symmetric p_home == p_away and p_push > 0
        ph_i, pa_i, pp_i = _spread_probs(3.0, 10.0, -3.0)
        self.assertGreater(pp_i, 0.03)
        self.assertAlmostEqual(ph_i, pa_i, places=6)
        self.assertAlmostEqual(ph_i + pa_i + pp_i, 1.0, places=6)

        # Integer total 45.0 with pred_total = 45.0 -> symmetric over/under and non-zero push
        po, pu, pt = _total_probs(45.0, 10.0, 45.0)
        self.assertGreater(pt, 0.03)
        self.assertAlmostEqual(po, pu, places=6)
        self.assertAlmostEqual(po + pu + pt, 1.0, places=6)

    def test_max_drawdown_and_game_clustered_ci(self) -> None:
        # Equity path: +2, +1, -2, -3, +1 -> peak +3, trough -2 => max DD = 5.0
        dd = _max_drawdown(np.array([2.0, 1.0, -2.0, -3.0, 1.0]))
        self.assertAlmostEqual(dd, 5.0, places=6)

        gids = np.array([f"g{i // 2}" for i in range(40)])
        pnls = np.array([0.9 if i % 2 == 0 else -1.0 for i in range(40)])
        stakes = np.ones(40)
        lo, hi = _game_clustered_roi_ci(gids, pnls, stakes, n_boot=200, seed=7)
        self.assertTrue(np.isfinite(lo) and np.isfinite(hi) and lo <= hi)


if __name__ == "__main__":
    unittest.main()
