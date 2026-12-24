"""Recalculate the six frozen 2025 diagnostics from quoted payouts.

Reuse the frozen forecasts and normalized prices. Use a scalar implementation
for the probability, side, threshold and payout calculations. Do not rescan
other rules or emit individual games.
"""
from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist

from strategy_trial import forecasts, load

FOLDER = Path(__file__).parent


def verify(folder):
    freeze = (FOLDER / "strategy_freeze_2024.json").read_bytes()
    dev = json.loads(freeze)
    report = json.loads((FOLDER / "strategy_score_2025.json").read_bytes())
    if report["freeze_sha256"] != sha256(freeze).hexdigest():
        raise ValueError("Freeze mismatch")
    checks = 0
    total = Decimal(0)
    counts = Counter()
    for sport, entry in report["sports"].items():
        g, q = load(folder, sport, 2025)
        f, meta = forecasts(g, 2025)
        if meta["model_sha256"] != dev["sports"][sport]["model_sha256"]:
            raise ValueError("Changed model")
        by_game = dict(zip(f.game_id, f.itertuples()))
        for market, row in entry["markets"].items():
            locked = dev["sports"][sport]["markets"][market]["selected"]
            if not locked:
                if row["diagnostic"] is not None or row["rule"] is not None:
                    raise ValueError("Unplanned diagnostic")
                continue
            rule = locked["rule"]
            if rule != row["rule"] or rule["version"] != "U02":
                raise ValueError("Rule mismatch or unsupported revision")
            net = Decimal(0)
            record = Counter()
            for price in q.itertuples():
                if price.price_regime != rule["horizon"]:
                    continue
                pred = by_game[price.game_id]
                if market == "ML":
                    a, b = price.ml_home, price.ml_away
                    if abs(price.spread_home) >= 3 and (a-b) * price.spread_home <= 0:
                        continue
                    p, r = pred.p_home, 1 - pred.p_home
                    actual = pred.actual_margin
                else:
                    if market == "SPREAD":
                        a, b = price.spread_home_odds, price.spread_away_odds
                        line = -price.spread_home
                        actual = pred.actual_margin - line
                        distribution = NormalDist(pred.margin, pred.margin_sd)
                    else:
                        a, b = price.over_odds, price.under_odds
                        line = price.total_line
                        actual = pred.actual_total - line
                        distribution = NormalDist(pred.total, pred.total_sd)
                    width = .5 if line.is_integer() else 0
                    p, r = 1 - distribution.cdf(line+width), distribution.cdf(line-width)
                if not 1 - 1e-10 <= 1/a + 1/b <= 1.2 + 1e-10:
                    continue
                left, right = p*(a-1) - r, r*(b-1) - p
                if max(left, right) * 100 < rule["edge"] + 1:
                    continue
                odds, side = (a, actual) if left >= right else (b, -actual)
                if rule["band"] == "at_most_5" and odds > 5:
                    continue
                if rule["band"] == "1.8_to_2.2" and not 1.8 <= odds <= 2.2:
                    continue
                verdict = "wins" if side > 0 else "losses" if side < 0 else "pushes"
                record[verdict] += 1
                net -= 101
                if side > 0:
                    net += 100 * Decimal(str(odds))
                elif side == 0:
                    net += 100
            expected = row["diagnostic"]
            if (any(record[k] != expected[k] for k in ["wins", "losses", "pushes"])
                    or sum(record.values()) != expected["plays"]
                    or round(net, 2) != Decimal(str(expected["net_usd"]))):
                raise ValueError(f"Settlement mismatch for {sport} {market}")
            total += net
            counts.update(record)
            checks += 1
            print(sport, market, sum(record.values()), round(net, 2))
    print("Diagnostic count", checks, "sum across selections", dict(counts), round(total, 2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
