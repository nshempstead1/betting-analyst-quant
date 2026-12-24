"""Unit & anti-leakage regression tests for Antigravity V6."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from betting_analyst.antigravity_v6.features_v6 import (
    EXTRACTION_CUTOFF_BEFORE_DATE,
    _add_v6_causal_density_and_sos_form,
    classify_v6_feature_groups,
)
from betting_analyst.antigravity_v6.odds_2020_2026 import MAX_ORDINARY_DATE
from betting_analyst.antigravity_v6.rebuild_v6 import (
    V6StackedEnsemble,
    _date_clustered_roi_ci,
    _ece,
    _logloss,
)


class TestAntigravityV6(unittest.TestCase):
    def test_pre_holdout_cutoff_enforced(self) -> None:
        self.assertEqual(MAX_ORDINARY_DATE, "2026-12-21")
        self.assertEqual(EXTRACTION_CUTOFF_BEFORE_DATE, "2026-12-22")

    def test_causal_features_invariant_to_future_score_mutation(self) -> None:
        """Modifying a future game's outcome MUST NOT change any earlier game's V6 features."""
        df = pd.DataFrame(
            [
                {"game_id": "g1", "game_date": "2025-01-01", "season": "2025", "home_team": "A", "away_team": "B", "margin": 5.0, "rest_diff": 0.0, "b2b_diff": 0.0, "ridge_net_diff": 2.0, "ridge_o_diff": 1.0, "ridge_d_diff": 1.0},
                {"game_id": "g2", "game_date": "2025-01-03", "season": "2025", "home_team": "A", "away_team": "C", "margin": -4.0, "rest_diff": 1.0, "b2b_diff": 0.0, "ridge_net_diff": 1.5, "ridge_o_diff": 0.5, "ridge_d_diff": 1.0},
                {"game_id": "g3", "game_date": "2025-01-05", "season": "2025", "home_team": "B", "away_team": "A", "margin": 12.0, "rest_diff": -1.0, "b2b_diff": 1.0, "ridge_net_diff": -1.0, "ridge_o_diff": -0.5, "ridge_d_diff": -0.5},
                {"game_id": "g4", "game_date": "2025-01-08", "season": "2025", "home_team": "A", "away_team": "B", "margin": 3.0, "rest_diff": 0.0, "b2b_diff": 0.0, "ridge_net_diff": 0.0, "ridge_o_diff": 0.0, "ridge_d_diff": 0.0},
            ]
        )
        df_mut = df.copy()
        df_mut.loc[3, "margin"] = -99.0  # Massive future mutation on g4

        f1 = _add_v6_causal_density_and_sos_form(df)
        f2 = _add_v6_causal_density_and_sos_form(df_mut)
        v6_cols = [c for c in f1.columns if c.startswith("v6_")]
        for col in v6_cols:
            np.testing.assert_allclose(f1.loc[:2, col].to_numpy(), f2.loc[:2, col].to_numpy())

    def test_feature_groups_disjoint_and_kenpom_isolated(self) -> None:
        cols = ["h_efg_ewma", "ridge_net_diff", "pbox_top3_gs_diff", "rest_diff", "v6_fatigue_asym", "v6_sos_form_diff", "kp_pit_em_diff"]
        grps = classify_v6_feature_groups(cols)
        self.assertEqual(grps["kenpom_pit"], ["kp_pit_em_diff"])
        self.assertIn("v6_fatigue_asym", grps["schedule_fatigue"])
        self.assertIn("v6_sos_form_diff", grps["v6_matchup_interactions"])
        flat = [c for v in grps.values() for c in v]
        self.assertEqual(sorted(flat), sorted(cols))

    def test_v6_ensemble_and_metrics_on_synthetic_data(self) -> None:
        rng = np.random.default_rng(7)
        n = 260
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        margin = 4.0 * x1 - 2.0 * x2 + rng.normal(scale=8.0, size=n)
        total = 140.0 + 3.0 * x2 + rng.normal(scale=10.0, size=n)
        df = pd.DataFrame({"x1": x1, "x2": x2, "margin": margin, "total": total, "home_win": (margin > 0).astype(int)})
        ens = V6StackedEnsemble("NCAAB", seed=7).fit(df.iloc[:200], ["x1", "x2"])
        out = ens.predict(df.iloc[200:])
        self.assertEqual(len(out["p_home"]), 60)
        self.assertTrue(np.all((out["p_home"] > 0) & (out["p_home"] < 1)))
        ll = _logloss(df.iloc[200:]["home_win"].to_numpy(), out["p_home"])
        self.assertLess(ll, 0.72)
        self.assertGreaterEqual(_ece(df.iloc[200:]["home_win"].to_numpy(), out["p_home"]), 0.0)

        lo, hi = _date_clustered_roi_ci([f"2025-01-{i%10+1:02d}" for i in range(40)], [90.0 if i % 2 == 0 else -100.0 for i in range(40)])
        self.assertIsNotNone(lo)
        self.assertIsNotNone(hi)
        assert lo is not None and hi is not None
        self.assertLessEqual(lo, hi)


if __name__ == "__main__":
    unittest.main()
