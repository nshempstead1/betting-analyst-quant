import unittest
from pool import *


class Invariance(unittest.TestCase):
    def test_open_inputs(self):
        for s in SPORTS:
            d = dataset(s)
            v = gate(d)
            self.assertTrue(d.game_id.is_unique)
            assert (
                np.isfinite(d[["se", "early", "vol", "quality", "full", "open_p_home"]])
                .all()
                .all()
            )
            day = d.game_date.iloc[len(d) // 2]
            mask = d.game_date <= day
            altered = d.copy()
            altered.loc[d.game_date >= day, "y"] = 1 - d.loc[d.game_date >= day, "y"]
            altered.loc[~mask, ["full", "open_p_home", "early", "se", "quality"]] = 0.3
            w = gate(altered)
            prefix = gate(d.loc[mask].copy())
            for k in v:
                np.testing.assert_allclose(v[k][mask], w[k][mask], atol=1e-12, rtol=0)
                np.testing.assert_allclose(v[k][mask], prefix[k], atol=1e-12, rtol=0)
                self.assertTrue((v[k] > 0).all() and (v[k] < 1).all())
            if s in ["NHL", "NCAAF", "NBA"]:
                old = read(
                    T / f"out/submission/predictions/{s.lower()}_codex_informed.csv"
                ).set_index("game_id")
                np.testing.assert_allclose(
                    v["fixed"], old.loc[d.game_id, "p_home"], atol=1e-12, rtol=0
                )
            print(s, len(d), "prefix ok")

    def test_two_day_gap(self):
        t = dataset("NHL").iloc[:400].copy()
        day = pd.Timestamp(t.game_date.max()) - pd.Timedelta(days=1)
        z = t.copy()
        z.loc[z.game_date >= str(day.date()), "y"] = 0
        a = gate(t)
        b = gate(z)
        for k in a:
            np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-12)

    def test_state_fit(self):
        d = dataset("NHL")
        j = d.game_date.iloc[130]
        z = d.copy()
        z.loc[z.game_date >= j, "y"] = 0
        for f in [d, z]:
            f["out"] = correct(f, "open_p_home", ["early", "se"])
        np.testing.assert_allclose(
            d.out[d.game_date <= j], z.out[z.game_date <= j], rtol=0, atol=1e-12
        )

    def test_capture(self):
        for src in ["NHL", "NBA"]:
            files = list((O / "observed-v2" / src).glob("*.json"))
            assert files
            for p in files:
                row = json.loads(p.read_text())
                ts = datetime.datetime.fromisoformat
                for x in row["rows"]:
                    assert (
                        ts(row["published"]) <= ts(row["first_seen"]) < ts(x["start"])
                    )
                    if src == "NHL":
                        assert (
                            len(x["projected_pairs"]) == 3
                            and x["confirmed_starter"] is None
                        )
                    else:
                        assert "@" not in x["report"]


if __name__ == "__main__":
    unittest.main(verbosity=2)
