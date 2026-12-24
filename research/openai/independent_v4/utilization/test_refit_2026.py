"""Fictional U02 fixtures only. No external service or private file access."""
import datetime as dt
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

import refit_2025 as baseline
import refit_2026 as runner


def fixture():
    days = list(pd.date_range("2024-10-01", "2025-01-06"))
    days += list(pd.date_range("2025-12-18", "2026-01-06"))
    days += [pd.Timestamp("2026-04-01"), pd.Timestamp("2027-01-01")]
    return pd.DataFrame([
        dict(day=d.date().isoformat(), game_id=str(i), h=f"team-{i%5}", a=f"team-{(i+1)%5}",
             home_score=70+i%21, away_score=50+i%13)
        for i, d in enumerate(days)
    ])


def refit(g, cap="2026-01-06"):
    return runner.refit(g, "NBA", "fictional-v1", cap)


class Refit2026(unittest.TestCase):
    def test_frozen_2025_parity_and_monthly_coverage(self):
        g = fixture()
        prior, _ = baseline.refit(g, "NBA", "fictional-v1")
        full, report = refit(g.sample(frac=1, random_state=9))
        fields = prior.columns.drop("model_version")
        pd.testing.assert_frame_equal(prior[fields], full.loc[full.game_date < "2026", fields], check_exact=True)
        self.assertEqual(report["yearly_counts"], {"2025": 20, "2026": 6})
        self.assertEqual(report["monthly_counts"]["2025-04"], 0)
        self.assertEqual(len(report["monthly_counts"]), 13)
        self.assertEqual(sum(f["predictions"] for f in report["folds"]), 26)
        self.assertEqual(full.game_date.max(), "2026-01-06")
        self.assertTrue(((pd.to_datetime(full.game_date)-pd.to_datetime(full.train_cutoff_date)).dt.days >= 2).all())

    def test_embargo_crosses_year_boundary(self):
        g = fixture()
        initial, _ = refit(g)
        g.loc[g.day >= "2025-12-31", "home_score"] += 88
        g["future_price"] = 0.9
        later, _ = refit(g)
        prefix = initial.game_date <= "2026-01-01"
        pd.testing.assert_frame_equal(initial[prefix], later[prefix], check_exact=True)
        self.assertFalse(initial[~prefix].model_sha256.equals(later[~prefix].model_sha256))
        self.assertEqual(later.loc[later.game_date == "2026-01-01", "train_cutoff_date"].item(), "2025-12-30")

    def test_tied_target_predicted_but_not_used_for_training(self):
        g = fixture()
        as_played, _ = refit(g)
        tied = g.day.eq("2026-01-03")
        g.loc[tied, "home_score"] = g.loc[tied, "away_score"]
        result, report = refit(g)
        missing, _ = refit(g[~tied])
        self.assertEqual(report["tied_games_excluded_from_fit"], 1)
        pd.testing.assert_frame_equal(result[result.game_date == "2026-01-03"],
                                      as_played[as_played.game_date == "2026-01-03"], check_exact=True)
        pd.testing.assert_frame_equal(result[result.game_date != "2026-01-03"].reset_index(drop=True),
                                      missing, check_exact=True)

    def test_bad_inputs_fail_closed(self):
        for field, value in [("h", "  "), ("day", "2025-02-30"), ("day", "2024-1-5"),
                             ("game_id", None), ("home_score", np.inf), ("away_score", -1),
                             ("home_score", 3.5), ("sport", "NHL")]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                refit(fixture().assign(**{field: value}))
        g = fixture()
        for frame in [g[g.day >= "2025"], g[g.day < "2026"], g.assign(a=g.h),
                      g.assign(game_id="same"), pd.concat([g, g.iloc[:1].assign(game_id="alternate")])]:
            with self.assertRaises(ValueError):
                refit(frame)
        for cap in ["2026-01", "2026-01-32", "2024-12-31", "2027-01-01"]:
            with self.subTest(through=cap), self.assertRaises(ValueError):
                refit(g, cap)

    def test_file_receipt_and_no_overwrite(self):
        for date_objects in (False, True):
            with self.subTest(date_objects=date_objects), TemporaryDirectory() as folder:
                source = Path(folder)/"history.parquet"
                target = Path(folder)/"out"
                frame = fixture().assign(sport="NBA", ignored_price=0.9)
                if date_objects:
                    frame["day"] = frame.day.map(dt.date.fromisoformat)
                frame.to_parquet(source, index=False)
                args = ("NBA", source, "fictional-v1", target, "2026-01-06")
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    runner.run(*args, "0"*64)
                self.assertFalse(target.exists())
                runner.run(*args, digest)
                with self.assertRaises(FileExistsError):
                    runner.run(*args, digest)
                meta = (target/"receipt.json").read_bytes()
                self.assertEqual((target/"receipt.sha256").read_text().split()[0], hashlib.sha256(meta).hexdigest())
                report = json.loads(meta)
                self.assertFalse(report["validated_for_profitability"])
                self.assertEqual(report["history_sha256"], digest)
                self.assertEqual(report["forecast_sha256"], hashlib.sha256((target/"forecasts.parquet").read_bytes()).hexdigest())
                self.assertEqual(report["source_history_games"], len(frame)-2)
                results = pd.read_parquet(target/"forecasts.parquet")
                self.assertEqual(set(results.timing_provenance), {"DATE_ONLY_RECONSTRUCTION"})
                self.assertFalse({"home_score", "away_score", "ignored_price"} & set(results))
                self.assertEqual(results.game_date.max(), "2026-01-06")

    def test_forbidden_path_rejected_before_any_read(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            with self.assertRaisesRegex(ValueError, "protected path"):
                runner.run("NBA", p/"holdout"/"history.parquet", "fixture", p/"new", "2026-01-02", "0"*64)


if __name__ == "__main__":
    unittest.main()
