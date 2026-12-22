import unittest
from study import *
from state import update_correlated, mod


class Check(unittest.TestCase):
    def setUp(self):
        self.first = {2026: date(2025, 11, 1)}
        self.row = dict(
            season=2026,
            team="T",
            archive_date="2025-11-03",
            available_date="2025-11-04",
            preseason="false",
            adj_em=3.0,
        )

    def test_manifest(self):
        import tempfile, csv
        from archive import COLUMNS

        with tempfile.TemporaryDirectory(dir=K) as folder:
            root = Path(folder)
            file = root / "ratings.csv"
            with file.open("w") as dest:
                writer = csv.DictWriter(dest, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerow(self.row)
            flags = dict(
                validated=True,
                historical_availability_verified=True,
                private_research_allowed=True,
                team_crosswalk_verified=True,
                final_and_change_fields_excluded=True,
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            )
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(flags))
            self.assertIsNotNone(
                load(manifest, self.first).lookup(2026, "T", "2025-11-05")
            )
            manifest.write_text(
                json.dumps(dict(flags, historical_availability_verified=False))
            )
            with self.assertRaises(ValueError):
                load(manifest, self.first)
            manifest.write_text(json.dumps(flags))
            file.write_text("invalid")
            with self.assertRaises(ValueError):
                load(manifest, self.first)

    def test_availability(self):
        row = self.row
        a = Archive(
            [
                row,
                dict(
                    row,
                    archive_date="2025-11-10",
                    available_date="2025-11-11",
                    adj_em=10,
                ),
            ],
            self.first,
        )
        self.assertIsNone(a.lookup(2026, "T", "2025-11-04"))
        self.assertEqual(a.lookup(2026, "T", "2025-11-05")["value"], 3.0)
        self.assertIsNone(a.lookup(2026, "T", "2025-11-11"))
        self.assertEqual(a.lookup(2026, "T", "2025-11-12")["rate"], 7.0)
        self.assertIsNone(a.lookup(2027, "T", "2026-11-12"))

    def test_opening_day(self):
        sample = d[d.season == 2026].iloc[:250]
        start = starts(sample)
        rows = [
            dict(
                self.row,
                team=t,
                preseason="true",
                archive_date=str(start[2026]),
                available_date=str(start[2026]),
                adj_em=i % 23,
            )
            for i, t in enumerate(sorted(set(sample.home_team) | set(sample.away_team)))
        ]
        a = Archive(rows, start)
        old = replay(sample)
        new = replay(sample, a, "init")
        first = old.game_date == str(start[2026])
        np.testing.assert_array_equal(old.raw[first], new.raw[first])
        self.assertTrue((old.raw[~first] != new.raw[~first]).any())

    def test_reject(self):
        for change in [
            dict(AdjEMFinal=10),
            dict(AdjEMChange=1),
            dict(preseason="true"),
            dict(adj_em=float("nan")),
            dict(available_date="2025-11-02"),
        ]:
            with self.assertRaises(ValueError):
                Archive([dict(self.row, **change)], self.first)
        with self.assertRaises(ValueError):
            Archive([self.row, self.row], self.first)

    def test_correlated(self):
        for rho in [0, 0.25, 0.9]:
            f = mod._KalmanFilter()
            f.add("t", 0, 4)
            f.add("c", 0, 4)
            update_correlated(f, 0, 1, 1.0, rho)
            p = 0.5
            c = rho * np.sqrt(p)
            self.assertAlmostEqual(f.mean[:2].sum(), max(p - c, 0) / (p + 1 - 2 * c))
            self.assertAlmostEqual(
                f.cov[:2, :2].sum(), p - max(p - c, 0) ** 2 / (p + 1 - 2 * c)
            )

    def test_current_and_future(self):
        small = d.iloc[:350]
        a = synthetic()
        cut = small.game_date.iloc[150]
        altered = small.copy()
        altered.loc[altered.game_date >= cut, "home_score"] += 60
        for variant in ["init", "measure", "correlated", "enhanced"]:
            x = replay(small, a, variant, 0.25)
            y = replay(altered, a, variant, 0.25)
            np.testing.assert_allclose(
                x.raw[x.game_date <= cut], y.raw[y.game_date <= cut], rtol=0, atol=1e-12
            )

    def test_blend(self):
        g = align(cohort(), synthetic())
        g = g.iloc[:700].copy()
        alt = g.copy()
        cut = g.game_date.iloc[400]
        alt.loc[alt.game_date >= cut, "y"] = 0
        alt.loc[alt.game_date > cut, "ratings_only"] = 0.01
        for x in [g, alt]:
            dynamic(x)
        for col in ["dynamic", "dynamic_trend", "market_plus"]:
            np.testing.assert_allclose(
                g.loc[g.game_date <= cut, col],
                alt.loc[g.game_date <= cut, col],
                atol=1e-12,
                rtol=0,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
