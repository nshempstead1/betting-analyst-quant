"""Offline tests with fictional teams and outcomes only."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import refit_2025 as replay


def fake_history():
    days = list(pd.date_range("2024-11-01", "2025-01-05"))
    days += [pd.Timestamp(t) for t in ("2025-04-01", "2025-12-31", "2026-01-01")]
    return pd.DataFrame([
        dict(day=day.date().isoformat(), game_id=str(i), h=str(i % 5), a=str((i + 2) % 5),
             home_score=50 + i % 17, away_score=40 + i % 9)
        for i, day in enumerate(days)
    ])


class TestRefit(unittest.TestCase):
    def test_future_and_embargo_mutations_cannot_change_prefix(self):
        original = fake_history()
        modified = original.copy()
        modified.loc[modified.day >= "2025-01-02", "home_score"] += 20
        a, _ = replay.refit(original, "NCAAB", "synthetic")
        b, _ = replay.refit(modified.sample(frac=1, random_state=7), "NCAAB", "synthetic")
        prefix = a.game_date <= "2025-01-03"
        pd.testing.assert_frame_equal(a[prefix], b[prefix], check_exact=True)
        self.assertFalse(a[~prefix].model_sha256.equals(b[~prefix].model_sha256))
        self.assertTrue(((pd.to_datetime(a.game_date) - pd.to_datetime(a.train_cutoff_date)).dt.days >= 2).all())

    def test_daily_fit_matches_truncated_u02_and_ignores_market_columns(self):
        g = fake_history()
        g["q"] = 0.999
        g["eh"] = g["ea"] = np.nan
        rows, _ = replay.refit(g, "NFL", "synthetic")
        target = rows.iloc[0]
        data = g.loc[g.day <= target.game_date]
        raw, _ = replay.state(data, True, -1)
        labels = np.column_stack((data.home_score - data.away_score, data.home_score + data.away_score))
        model = replay.fit(raw[:-2, :4], labels[:-2])
        mu, p = replay.predict(model, raw[-1:, :4])
        self.assertAlmostEqual(p[0], target.p_home, places=12)
        self.assertAlmostEqual(mu[0, 0], target.pred_margin, places=12)
        self.assertAlmostEqual(mu[0, 1], target.pred_total, places=12)
        self.assertAlmostEqual(np.sqrt(model["cov"][1][1]), target.pred_total_sigma)
        self.assertEqual(target.train_cutoff_date, "2024-12-30")

    def test_full_calendar_and_private_output(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "history.parquet"
            out = Path(folder) / "new-run"
            fake_history().to_parquet(src, index=False)
            with self.assertRaises(ValueError):
                replay.run("NCAAB", src, "synthetic", out, "incorrect hash")
            replay.run("NCAAB", src, "synthetic", out, replay._digest(src))
            receipt = json.loads((out / "receipt.json").read_text())
            self.assertFalse(receipt["validated_for_profitability"])
            self.assertEqual(receipt["monthly_counts"]["2025-01"], 5)
            self.assertEqual(receipt["monthly_counts"]["2025-04"], 1)
            self.assertEqual(receipt["monthly_counts"]["2025-02"], 0)
            data = pd.read_parquet(out / "forecasts.parquet")
            self.assertEqual(set(data.timing_provenance), {"DATE_ONLY_RECONSTRUCTION"})
            self.assertEqual(data.game_date.max(), "2025-12-31")
            self.assertTrue({"home_score", "away_score", "max_feature_availability_utc"}.isdisjoint(data))
            self.assertEqual(len(data), 7)
            with self.assertRaises(FileExistsError):
                replay.run("NCAAB", src, "synthetic", out)

    def test_reject_duplicate_ids_and_missing_training_history(self):
        g = fake_history()
        with self.assertRaises(ValueError):
            replay.refit(pd.concat([g, g.iloc[:1]]), "NHL", "synthetic")
        with self.assertRaises(ValueError):
            replay.refit(g[g.day >= "2025-01-01"], "NHL", "synthetic")


if __name__ == "__main__":
    unittest.main()
