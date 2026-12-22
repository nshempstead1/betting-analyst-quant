import unittest
from experiments.cache import *
from models.fit import forecast, market
from models.law import law, settle, support


class Integrity(unittest.TestCase):
    def test_push_tie_void(self):
        u = np.array([[-3, 43], [0, 40], [3, 43]])
        w = law(
            u,
            np.array([0.45, 0.1, 0.45]),
            [0, 42],
            np.eye(2),
            np.array([0, 42]),
            1,
            0.55,
        )
        self.assertAlmostEqual(w[2] / (1 - w[1]), 0.55)
        self.assertAlmostEqual(settle(u[:, 0], 3, w)["push"], w[2])
        self.assertEqual(settle(u[:, 0], 3, w, True)["void"], 1)
        self.assertAlmostEqual(sum(settle(u[:, 1], 43, w).values()), 1)

    def test_residual(self):
        day = np.repeat(np.arange(150), 2)
        q = np.linspace(0.25, 0.75, len(day))
        y = np.tile([0.0, 1.0], 150)
        f = q[::-1].copy()
        a = market(day, y, f, q, q)
        y[day >= 80] = 1.0
        q[day > 80] = 0.9
        b = market(day, y, f, q, q)
        np.testing.assert_allclose(a[day <= 80], b[day <= 80], atol=1e-12, rtol=0)

    def test_prefix(self):
        for s in SPEC:
            d, digest = data(s)
            first = next(
                x
                for x in json.loads((D / s / "folds.json").read_text())
                if x[0] == "outer"
            )
            _, a, b, *_ = first
            k = (a + b) // 2
            dates = (
                pd.to_datetime(d.game_date).values.astype("datetime64[D]").astype(int)
            )
            future = dates >= dates[k]
            g = d.copy()
            g.loc[future, "m"] += 30
            g.loc[future, "t"] += 40
            for c in g.filter(regex="^raw_game|actual_pace"):
                g.loc[future, c] = 0
            f = graph(g, s)
            ref = np.load(O / (s + ".npz"))
            for key in f:
                np.testing.assert_allclose(
                    f[key][dates <= dates[k]],
                    ref[key][dates <= dates[k]],
                    atol=1e-12,
                    rtol=0,
                )
            p, *_ = forecast(
                f["full"],
                g[["m", "t"]].values,
                dates,
                a,
                b,
                SPEC[s][2],
                f["vol"],
                f["early"],
            )
            base = pd.read_csv(O / f"{s}.csv").full.values
            n = int((dates[a:b] <= dates[k]).sum())
            np.testing.assert_allclose(p[:n], base[:n], atol=1e-12, rtol=0)
            print(s, "prefix", n, "PASS")

    def test_causal_opening(self):
        from experiments.export import opens

        day = np.repeat(np.arange(100), 3)
        g = pd.DataFrame(
            dict(
                game_date=pd.Timestamp("2020-01-01") + pd.to_timedelta(day, unit="D"),
                y=np.tile([0.0, 1.0, 0.0], 100),
                early=np.ones(300),
                open_p_home=np.linspace(0.25, 0.75, 300),
                full=np.linspace(0.8, 0.2, 300),
            )
        )
        ref = opens(g.copy())
        g.loc[day >= 70, "y"] = 1.0
        g.loc[day > 70, "open_p_home"] = 0.9
        g["close_p_home"] = 0.001
        alt = opens(g)
        for k in ["residual_open", "informed"]:
            np.testing.assert_allclose(
                ref[k][day <= 70], alt[k][day <= 70], atol=1e-12, rtol=0
            )

    def test_no_current_goalie(self):
        from experiments.extensions import goalie

        d, _ = data("NHL")
        x = goalie(d.iloc[:35])
        assert np.isfinite(x).all()
        np.testing.assert_allclose(x[0], [0, 0, 0, 1.8, 0, 2])

    def test_law_consistency(self):
        u = np.array([[-3, 43], [0, 40], [3, 43], [7, 41]])
        w = law(u, np.ones(4) / 4, [0, 42], np.eye(2), np.array([0, 42]), 1, 0.55)
        assert np.all(
            np.diff([settle(u[:, 0], k, w)["win"] for k in range(-4, 10)]) <= 0
        )
        assert np.all((u[:, 0] + u[:, 1]) % 2 == 0)
