import unittest
import numpy as np, pandas as pd
from cx_names import aliases
from cx_features import features
from cx_fit import model, fit
from cx_eval import market


class Checks(unittest.TestCase):
    def test_ridge(self):
        x = np.random.default_rng(20).normal(size=(268, 12))
        x[:, 6] = 0
        y = x[:, [2, 4]] + 2
        z = np.column_stack([np.ones(len(x)), x, y])
        for k in [4, 6, 8, 12]:
            a = model(z.T @ z, k)
            b = fit(x[:, :k], y)
            for field in ["center", "scale", "weights", "cov"]:
                np.testing.assert_allclose(a[field], b[field], atol=1e-9)

    def test_no_same_or_previous_day(self):
        dates = ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-03"]
        g = pd.DataFrame(
            dict(
                h="A",
                a="B",
                home_score=[8, 2, 4, 6],
                away_score=1,
                query=False,
                game_id=list("abcd"),
                day=dates,
                eh=1.0,
                ea=2.0,
            )
        )
        a = features(g, {}, None)
        g.loc[0, ["home_score", "eh"]] = 111.0
        b = features(g, {("a", "A"): (0.2, 0.5)}, None)
        np.testing.assert_equal(a[:3], b[:3])
        self.assertFalse(np.array_equal(a[-1], b[-1]))

    def test_alias_collision(self):
        a = pd.DataFrame(
            dict(
                day=["2026-01-01", "2026-01-02", "2026-01-03"],
                hn=list("ABC"),
                an="School",
            )
        )
        b = a.assign(scheduled_start_utc=a.day + "T14:00:00Z", an="Alias")
        self.assertEqual(aliases(a, b), {"Alias": "School"})
        self.assertFalse(aliases(a.iloc[:2], b))
        a.loc[1, "an"] = "Other"
        self.assertFalse(aliases(a, b))

    def test_unpriced(self):
        self.assertEqual(
            market(
                pd.DataFrame(
                    dict(ml_home=[None], ml_away=[-110], decision_timestamp_utc=["t"])
                ),
                "ML",
                [],
            )["n"],
            0,
        )


if __name__ == "__main__":
    unittest.main()
