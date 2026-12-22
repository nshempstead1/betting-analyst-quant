"""Unit and PIT leakage regression tests for Antigravity V4 and programmatic utilization receipts."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import pandas as pd
import polars as pl

from betting_analyst.antigravity_v4.feature_builders import _add_causal_opp_adjusted_rating, _causal_team_rollups
from betting_analyst.utilization_receipts import DatasetAccessTracker, ModelUtilizationReceipt, validate_receipt


class TestAntigravityV4AndReceipts(unittest.TestCase):
    def test_causal_rollups_and_opp_rating_future_immutability(self) -> None:
        """Modifying future games MUST NOT alter any earlier game's causal features."""
        tg1 = pd.DataFrame([
            {"game_id": "g1", "season": 2024, "game_date": "2024-10-01", "team": "A", "is_home": 1, "margin": 5.0},
            {"game_id": "g1", "season": 2024, "game_date": "2024-10-01", "team": "B", "is_home": 0, "margin": -5.0},
            {"game_id": "g2", "season": 2024, "game_date": "2024-10-05", "team": "A", "is_home": 1, "margin": 10.0},
            {"game_id": "g2", "season": 2024, "game_date": "2024-10-05", "team": "B", "is_home": 0, "margin": -10.0},
            {"game_id": "g3", "season": 2024, "game_date": "2024-10-10", "team": "A", "is_home": 1, "margin": 2.0},
            {"game_id": "g3", "season": 2024, "game_date": "2024-10-10", "team": "B", "is_home": 0, "margin": -2.0},
        ])
        tg2 = tg1.copy()
        # Drastically perturb future game g3!
        tg2.loc[tg2["game_id"] == "g3", "margin"] = [99.0, -99.0]

        r1 = _causal_team_rollups(tg1, ["margin"])
        r2 = _causal_team_rollups(tg2, ["margin"])
        # g1 & g2 features MUST be bit-for-bit identical!
        for gid in ("g1", "g2"):
            v1 = r1[r1["game_id"] == gid]["margin_ewma"].fillna(-999.0).values
            v2 = r2[r2["game_id"] == gid]["margin_ewma"].fillna(-999.0).values
            np.testing.assert_allclose(v1, v2, rtol=0, atol=0)

        # Also test whole-date causal opp-adjusted rating future immutability
        gm1 = pd.DataFrame([
            {"game_id": "g1", "season": 2024, "game_date": "2024-10-01", "home_team": "A", "away_team": "B", "actual_margin": 5.0, "actual_total": 200.0},
            {"game_id": "g2", "season": 2024, "game_date": "2024-10-01", "home_team": "C", "away_team": "A", "actual_margin": -8.0, "actual_total": 210.0},
            {"game_id": "g3", "season": 2024, "game_date": "2024-10-05", "home_team": "A", "away_team": "B", "actual_margin": 12.0, "actual_total": 205.0},
        ])
        gm2 = gm1.copy()
        gm2.loc[gm2["game_id"] == "g3", "actual_margin"] = -80.0
        o1 = _add_causal_opp_adjusted_rating(gm1)
        o2 = _add_causal_opp_adjusted_rating(gm2)
        np.testing.assert_allclose(o1.loc[o1["game_date"] == "2024-10-01", "opp_adj_net_diff"].values,
                                   o2.loc[o2["game_date"] == "2024-10-01", "opp_adj_net_diff"].values)

    def test_dataset_access_tracker_and_receipt_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "raw.parquet"
            pl.DataFrame({"game_id": [1, 2], "val": [3.0, 4.0]}).write_parquet(p)

            tracker = DatasetAccessTracker(allowed_data_classes=("RAW_EVENT", "RAW_BOX_STATS"))
            # Must block VENDOR_DERIVED
            with self.assertRaises(PermissionError):
                tracker.read_parquet(p, store="rw", release_id="r1", data_class="VENDOR_DERIVED")

            # Must allow RAW_EVENT and log exact rows & SHA-256
            df = tracker.read_parquet(p, store="rw", release_id="r1", data_class="RAW_EVENT", sport="NFL", source="test", season="2025")
            self.assertEqual(df.height, 2)
            s = tracker.summary()
            self.assertEqual(s["files_consumed_count"], 1)
            self.assertEqual(s["raw_rows_processed"], 2)

            r_path = pathlib.Path(td) / "receipt.json"
            rec = ModelUtilizationReceipt(
                model_owner="antigravity",
                sport="NFL",
                model_version="ag_v4_fundamental_v4.0",
                model_architecture="Nonlinear Stack",
                model_family="FUNDAMENTAL",
                lifecycle_stage="HISTORICALLY_TESTED",
                files_consumed_count=s["files_consumed_count"],
                raw_rows_processed=s["raw_rows_processed"],
                unique_historical_games_processed=2,
                features_passed_to_training=["f1"],
                access_log_sample=s["access_log"],
            )
            rec.save(r_path)
            self.assertTrue(validate_receipt(r_path)["ok"])


if __name__ == "__main__":
    unittest.main()
