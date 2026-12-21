from observe import report
import unittest


class Tests(unittest.TestCase):
    def sample(self, side="YES", size=5, price=0.51, age="12:00:00"):
        a = dict(
            bid=0.49,
            ask=0.50,
            bq=size,
            aq=size,
            observed="2026-12-21T12:00:01Z",
            exchange="2026-12-21T" + age + "Z",
        )
        r = dict(
            stamp="2026-12-21T11:55:00Z",
            start="2026-12-21T13:00:00Z",
            event="game",
            sport="NFL",
            first=a,
            second=dict(a, observed="2026-12-21T12:00:06Z", ask=price),
            prob={"openai": 0.67},
            side=side,
        )
        return report({"k": r}, {"k": {"WON"}})["rows"]

    def test_trade(self):
        self.assertEqual(self.sample()[0]["band"], "15+")
        self.assertEqual(self.sample("NO")[0]["priced"], 1)
        self.assertEqual(self.sample(price=0.52)[0]["priced"], 0)
        self.assertEqual(self.sample(size=0.4)[0]["priced"], 0)
        self.assertFalse(self.sample(age="11:50:00"))
