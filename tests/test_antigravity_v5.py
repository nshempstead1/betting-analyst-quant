"""Unit & Leakage Regression Tests for Antigravity V5 Market-Beating Strategy Lab."""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from betting_analyst.antigravity_v5.historical_odds_2020_2025 import (
    MAX_HISTORICAL_DATE,
    american_to_decimal,
    apply_slippage_decimal,
    pair_novig_and_vig,
    settle_bet_pnl,
    settle_ml,
    settle_spread,
    settle_total,
)
from betting_analyst.antigravity_v5.market_beating_features import add_causal_inefficiency_features
from betting_analyst.antigravity_v5.strategy_lab import (
    OffsetResidualLogistic,
    _passes_2024_gate,
    binary_log_loss,
    simulate_strategy,
)


class TestAntigravityV5Integrity(unittest.TestCase):
    def test_causal_inefficiency_features_future_perturbation_invariance(self):
        """Mutating any game on date >= T must leave all features on date < T BITWISE IDENTICAL."""
        rows = []
        teams = ["A", "B", "C", "D"]
        rng = np.random.default_rng(7)
        for day_idx in range(1, 25):
            dt = f"2024-01-{day_idx:02d}"
            # Two same-day games
            for g in range(2):
                ht = teams[(day_idx + 2 * g) % 4]
                at = teams[(day_idx + 2 * g + 1) % 4]
                m = float(rng.normal(2.0, 10.0))
                tot = float(210.0 + rng.normal(0.0, 15.0))
                rows.append({
                    "game_id": f"G_{day_idx}_{g}",
                    "game_date": dt,
                    "season": 2024,
                    "home_team": ht,
                    "away_team": at,
                    "actual_margin": m,
                    "actual_total": tot,
                    "ridge_exp_margin": 1.5,
                    "ridge_exp_total": 212.0,
                })
        df1 = pd.DataFrame(rows)
        df2 = df1.copy()
        # Massively corrupt all games on or after 2024-01-15
        mask_future = df2["game_date"] >= "2024-01-15"
        df2.loc[mask_future, "actual_margin"] = 999.0
        df2.loc[mask_future, "actual_total"] = 500.0

        f1, cols = add_causal_inefficiency_features(df1, "NBA")
        f2, _ = add_causal_inefficiency_features(df2, "NBA")

        # All rows strictly before 2024-01-15 (AND even ON 2024-01-15 pregame!) must be identical
        check_mask = f1["game_date"] <= "2024-01-15"
        for c in cols:
            np.testing.assert_array_equal(
                f1.loc[check_mask, c].values,
                f2.loc[check_mask, c].values,
                err_msg=f"Leakage detected in causal feature {c}!",
            )

    def test_settlement_and_slippage_exactness(self):
        self.assertEqual(MAX_HISTORICAL_DATE, "2025-12-31")
        self.assertAlmostEqual(american_to_decimal(-110), 1.9090909, places=5)
        self.assertAlmostEqual(american_to_decimal(+150), 2.5, places=5)
        p_nv, vig = pair_novig_and_vig(-110, -110)
        self.assertAlmostEqual(p_nv, 0.5, places=6)
        self.assertAlmostEqual(vig, 0.047619, places=4)

        # Spread & Total pushes settle to exactly $0.00
        self.assertEqual(settle_spread(actual_margin=3.0, spread_home=-3.0, side="HOME"), "PUSH")
        self.assertEqual(settle_bet_pnl("PUSH", 1.909, stake=100.0, slip_prob=0.01), 0.0)
        self.assertEqual(settle_total(actual_total=220.0, total_line=220.0, side="OVER"), "PUSH")
        self.assertEqual(settle_ml(actual_margin=0.0, side="HOME"), "PUSH")

        # Slippage strictly worsens winning payout
        d0 = american_to_decimal(-110)
        d1 = apply_slippage_decimal(d0, 0.01)
        self.assertLess(d1, d0)
        self.assertLess(settle_bet_pnl("WON", d0, 100.0, 0.01), settle_bet_pnl("WON", d0, 100.0, 0.0))

    def test_offset_residual_logistic_recovers_signal_and_shrinks_noise(self):
        rng = np.random.default_rng(123)
        n = 2500
        p_mkt = rng.uniform(0.30, 0.70, size=n)
        off = logit(p_mkt)
        x_sig = rng.normal(0.0, 1.0, size=(n, 1))
        x_noise = rng.normal(0.0, 1.0, size=(n, 5))
        X = np.hstack([x_sig, x_noise])
        p_true = expit(off + 0.50 * x_sig[:, 0])
        y = (rng.uniform(0, 1, size=n) < p_true).astype(float)

        m = OffsetResidualLogistic(l2_lambda=40.0).fit(X[:1500], y[:1500], off[:1500])
        p_pred = m.predict_proba(X[1500:], off[1500:])
        ll_mod = binary_log_loss(y[1500:], p_pred)
        ll_mkt = binary_log_loss(y[1500:], p_mkt[1500:])
        self.assertLess(ll_mod, ll_mkt)
        self.assertGreater(abs(m.w_[0]), 5.0 * np.max(np.abs(m.w_[1:])))

    def test_2024_gate_enforces_slippage_stability_and_abstention(self):
        # Strategy positive at base but negative after +1% slippage MUST fail
        bad_slip = {
            "n_plays": 60, "roi_base": 0.03, "roi_slip1pct": -0.005,
            "h1_roi": 0.03, "h2_roi": 0.03, "pos_months_frac": 0.75,
            "delta_ll_selected": -0.005, "max_drawdown_u": 5.0,
        }
        ok, reason = _passes_2024_gate(bad_slip, "NBA")
        self.assertFalse(ok)
        self.assertEqual(reason, "ROI_SLIP1PCT<=0")

        # Unstable half-year (one lucky half, one losing half) MUST fail
        unstable = {
            "n_plays": 60, "roi_base": 0.06, "roi_slip1pct": 0.03,
            "h1_roi": 0.15, "h2_roi": -0.03, "pos_months_frac": 0.67,
            "delta_ll_selected": -0.005, "max_drawdown_u": 6.0,
        }
        ok2, reason2 = _passes_2024_gate(unstable, "NBA")
        self.assertFalse(ok2)
        self.assertEqual(reason2, "HALF_YEAR_UNSTABLE")

        # Strong consistent calibrated strategy MUST pass
        good = {
            "n_plays": 60, "roi_base": 0.065, "roi_slip1pct": 0.038,
            "h1_roi": 0.05, "h2_roi": 0.08, "pos_months_frac": 0.75,
            "delta_ll_selected": -0.008, "max_drawdown_u": 6.5,
        }
        ok3, reason3 = _passes_2024_gate(good, "NBA")
        self.assertTrue(ok3)
        self.assertEqual(reason3, "PASSED_2024_GATE")

    def test_rejects_negative_vig_three_way_and_sign_inversion_quotes(self):
        from betting_analyst.antigravity_v5.historical_odds_2020_2025 import _extract_past_close_book

        # Bet365 3-way regulation NHL ML (+120/+175 -> negative vig -18%) MUST be bypassed for 2-way ESPN BET!
        olist = [
            {"book": "Bet365", "open": {"ml_home": 120, "ml_away": 175, "spread": -1.5, "spread_home": 150, "spread_away": -175}},
            {"book": "ESPN BET", "open": {"ml_home": -135, "ml_away": 115, "spread": -1.5, "spread_home": 165, "spread_away": -200}},
        ]
        q = _extract_past_close_book(olist, "open")
        self.assertEqual(q["book"], "ESPN BET")
        self.assertEqual(q["ml_home"], -135.0)
        self.assertGreater(q["vig_ml"], 0.0)

        # Standalone Bet365 3-way ML with no fallback MUST yield None ML
        q_bad = _extract_past_close_book([olist[0]], "open")
        self.assertIsNone(q_bad["ml_home"])
        self.assertIsNone(q_bad["p_ml_home_novig"])

        # Severe spread-vs-ML sign inversion (home -6.5 yet home ML +220 / away -270) MUST reject ML
        inv = [{"book": "ESPN BET", "open": {"spread": -6.5, "spread_home": -110, "spread_away": -110, "ml_home": 220, "ml_away": -270}}]
        q_inv = _extract_past_close_book(inv, "open", sport="NBA")
        self.assertIsNone(q_inv["p_ml_home_novig"])
        self.assertEqual(q_inv["spread_home"], -6.5)

        # Corrupted ESPN BET scraper rows where American odds (+135/-125) were placed into spread/total MUST be rejected
        corrupt = [
            {"book": "ESPN BET", "close": {"spread": 135.0, "spread_home": 135.0, "spread_away": -167.0, "total": -125.0, "over": -125.0, "under": 102.0}},
            {"book": "BetfairSportsbook", "close": {"spread": -1.5, "spread_home": 150.0, "spread_away": -175.0, "total": 6.5, "over": -105.0, "under": -115.0}},
        ]
        q_c = _extract_past_close_book(corrupt, "close", sport="NHL")
        self.assertEqual(q_c["spread_home"], -1.5)
        self.assertEqual(q_c["total_line"], 6.5)


if __name__ == "__main__":
    unittest.main()
