"""Two-stage retrospective trial for the U02 score model and a market-shrunk revision.

See STRATEGY_PROTOCOL.md for the fixed split, costs, policy grid and reporting rules.
No trading, credentials, production writes or ingestion of other providers' forecasts.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import t

from refit_2025 import fit, predict, state

SPORTS = ("NFL", "NBA", "NHL", "NCAAB", "NCAAF")
MARKETS = ("ML", "SPREAD", "TOTAL")
PRICES = ("ml_home ml_away spread_home spread_home_odds spread_away_odds "
          "total_line over_odds under_odds").split()
GAME = ["game_id", "game_date", "home_team", "away_team", "home_score", "away_score"]
COST = .01
THRESHOLDS = (1, 2, 3, 5, 10)
BANDS = ("all", "at_most_5", "1.8_to_2.2")
VERSIONS = {"U02": 1.0, "shrink": .25}
CLASS = "DEVELOPMENT_ONLY_UNVERIFIED_TIMES"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"


def load(folder, sport, year):
    files = [folder / (sport.lower() + suffix + ".csv") for suffix in ("_history", "", "_fill")]
    rows = [pd.read_csv(f, dtype={k: str for k in GAME[:4]}) for f in files if f.is_file()]
    raw = pd.concat(rows, ignore_index=True)
    if not raw.sport.eq(sport).all() or raw[GAME + ["price_regime"]].isna().any().any():
        raise ValueError("missing identity, scores or horizon")
    dates = pd.to_datetime(raw.game_date, format="%Y-%m-%d", errors="raise")
    raw = raw.loc[dates.dt.year <= year].copy()
    if sport == "NBA":
        # Neutral-site 2024 NBA Cup final has conflicting home designations.
        raw = raw[raw.game_id.ne("Ign4B2eL")]
    if raw.duplicated(["game_id", "price_regime"]).any():
        raise ValueError("ambiguous snapshot")
    if raw.home_team.eq(raw.away_team).any():
        raise ValueError("self match")
    scores = raw[["home_score", "away_score"]].to_numpy(float)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores % 1 != 0).any():
        raise ValueError("bad score")
    g = raw[GAME].drop_duplicates().sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if g.game_id.duplicated().any():
        raise ValueError("conflicting results across horizons")
    if g.duplicated(["game_date", "home_team", "away_team"]).any():
        raise ValueError("ambiguous game identities")
    q = raw.loc[raw.price_regime.ne("NO_PRICES") & dates.loc[raw.index].dt.year.eq(year)].copy()
    fmt = q.odds_format.fillna("american") if "odds_format" in q else pd.Series("american", index=q.index)
    if not fmt.isin(["decimal", "american"]).all():
        raise ValueError("unrecognized quote format")
    for k in PRICES:
        v = pd.to_numeric(q[k], errors="raise").astype(float)
        if k not in ("spread_home", "total_line"):
            am = fmt.eq("american")
            if ((am & v.abs().lt(100)) | (~am & v.le(1)) | np.isinf(v)).any():
                raise ValueError("invalid payout")
            v = v.where(~am, 1 + (v / 100).where(v > 0, 100 / v.abs()))
        q[k] = v
    return g, q[["game_id", "price_regime"] + PRICES]


def forecasts(g, year):
    """Fit once on pre-2024 games. Only state, never weights, updates thereafter."""
    games = g.rename(columns={"game_date": "day", "home_team": "h", "away_team": "a"}).copy()
    ties = games.home_score.eq(games.away_score)
    reg = games[~ties]
    x = np.zeros((len(games), 4))
    x[~ties] = state(reg, False, -1)[0]
    # Query tied targets without ever feeding a tie into future history.
    for idx in games.index[ties & games.day.str.startswith(str(year))]:
        x[idx] = state(games.loc[(~ties & (games.index < idx)) | (games.index == idx)], False, -1)[0][-1]
    train = (~ties & games.day.lt("2023-12-31")).to_numpy()
    target = games.day.str.startswith(str(year)).to_numpy()
    if train.sum() < 200 or not target.any():
        raise ValueError("inadequate training or scoring window")
    y = np.column_stack([games.home_score - games.away_score, games.home_score + games.away_score])
    m = fit(x[train], y[train])
    mu, prob = predict(m, x[target])
    sigma = np.sqrt(np.diag(m["cov"]))
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all() and (sigma > 0).all()):
        raise ValueError("invalid distribution")
    f = g.loc[target, ["game_id", "game_date"]].copy()
    f["p_home"], f["margin"], f["total"] = prob, mu[:, 0], mu[:, 1]
    f["margin_sd"], f["total_sd"] = sigma
    f["actual_margin"], f["actual_total"] = y[target, 0], y[target, 1]
    meta = dict(train=int(train.sum()), first_train=min(games.day[train]), last_train=max(games.day[train]),
                games=len(f), first_target=f.game_date.min(), last_target=f.game_date.max(),
                model_sha256=sha256(canonical(m).encode()).hexdigest())
    return f, meta


def probability_metrics(win, p):
    p = np.clip(p, .000001, .999999)
    return dict(log_loss=round(float(-np.mean(np.where(win, np.log(p), np.log1p(-p)))), 6),
                brier=round(float(((p - win) ** 2).mean()), 6),
                accuracy=round(float(np.mean((p >= .5) == win)), 6))


def outcomes(f, market):
    """First side is home or over. Push probability applies to integer lines only."""
    if market == "ML":
        return f.p_home, 1 - f.p_home, f.actual_margin, f.ml_home, f.ml_away
    if market == "SPREAD":
        line, mu, sd, actual = -f.spread_home, f.margin, f.margin_sd, f.actual_margin
        a, b = f.spread_home_odds, f.spread_away_odds
    else:
        line, mu, sd, actual = f.total_line, f.total, f.total_sd, f.actual_total
        a, b = f.over_odds, f.under_odds
    if ((line * 2) % 1).dropna().ne(0).any():
        raise ValueError("split handicaps require separate settlement")
    half = (line % 1 == 0).astype(float) * .5
    return ndtr((mu - line - half) / sd), ndtr((line - mu - half) / sd), actual - line, a, b


def paired_book(f, market):
    p, r, result, a, b = outcomes(f, market)
    paired = a.notna() & b.notna() & result.notna()
    valid = paired & (1/a + 1/b).between(1 - 1e-10, 1.2 + 1e-10)
    if market == "ML":
        # Quarantine implausible side assignments. Never swap the two prices.
        suspect = f.spread_home.abs().ge(3) & ((a - b) * f.spread_home).le(0)
        valid &= ~suspect
    fav = p.ge(r)
    counts = dict(lines=int(result.notna().sum()), paired=int(valid.sum()), excluded=int((paired & ~valid).sum()),
                  line_wins=int(((result > 0) & fav | (result < 0) & ~fav).sum()),
                  line_losses=int(((result < 0) & fav | (result > 0) & ~fav).sum()),
                  pushes=int((result == 0).sum()))
    q = b / (a + b)
    test = valid & result.ne(0)
    if test.any():
        cond = (p / (p + r)).where((p + r) > 0, .5)
        for key, rates in [("U02", cond), ("shrink", .25 * cond + .75 * q), ("book", q)]:
            counts[key] = probability_metrics(result[test].gt(0).to_numpy(), rates[test].to_numpy())
    data = pd.DataFrame(dict(day=f.game_date, game=f.game_id, a=a, b=b, p=p, r=r,
                             q=q, result=result))
    return data[valid].sort_values(["day", "game"]), counts


def choices(d, variant):
    """Only prices and pregame probabilities affect selection."""
    w = VERSIONS[variant]
    mass = d.p + d.r
    prob = w * d.p + (1 - w) * mass * d.q
    other = w * d.r + (1 - w) * mass * (1 - d.q)
    e1, e2 = prob * d.a - mass - COST, other * d.b - mass - COST
    home = e1 >= e2
    return pd.DataFrame(dict(day=d.day, game=d.game, odds=d.a.where(home, d.b),
                             ev=e1.where(home, e2), outcome=d.result.where(home, -d.result)))


def pick(bets, edge, band):
    ok = bets.ev.ge(edge / 100)
    if band == "at_most_5":
        ok &= bets.odds.le(5)
    elif band == "1.8_to_2.2":
        ok &= bets.odds.between(1.8, 2.2)
    elif band != "all":
        raise ValueError("unknown band")
    return bets[ok]


def stats(bets, trials):
    """Flat $100 risk. One-sided lower bound with game-date cluster adjustment."""
    n = len(bets)
    if not n:
        return dict(plays=0, dates=0, wins=0, losses=0, pushes=0, net_usd=0, roi=None,
                    gross_roi=None, stress_roi=None, lower=None, stable=False, passed=False)
    if bets.game.duplicated().any():
        raise ValueError("repeated exposure in policy")
    won, lost = bets.outcome.gt(0), bets.outcome.lt(0)
    net = np.where(won, bets.odds - 1, np.where(lost, -1., 0.)) - COST
    roi = float(net.mean())
    codes, days = pd.factorize(bets.day, sort=True)
    g = len(days)
    lower = None
    if g >= 2:
        sums = np.bincount(codes, weights=net - roi)
        se = np.sqrt((g / (g - 1)) * (sums @ sums)) / n
        if se > 1e-12:
            lower = float(roi - t.ppf(1 - .05 / trials, g - 1) * se)
    halves = [float(net[mask].sum()) for mask in (codes < g // 2, codes >= g // 2)]
    stable = min(halves) > 0
    curve = np.r_[0., np.cumsum(net)]
    return dict(plays=n, dates=g, wins=int(won.sum()), losses=int(lost.sum()),
                pushes=int(n - won.sum() - lost.sum()), net_usd=round(float(net.sum()) * 100, 2),
                roi=round(roi, 8), gross_roi=round(roi + COST, 8), stress_roi=round(roi - COST, 8),
                lower=lower, stable=stable, half_usd=[round(v * 100, 2) for v in halves],
                drawdown_usd=round(float((np.maximum.accumulate(curve) - curve).max()) * 100, 2),
                passed=bool(n >= 50 and g >= 12 and stable and lower is not None and lower > 0))


def choose(tables):
    trials = len(tables) * len(THRESHOLDS) * len(BANDS) * len(VERSIONS)
    grid = []
    for horizon, table in sorted(tables.items()):
        for version in VERSIONS:
            bets = choices(table, version)
            for edge in THRESHOLDS:
                for band in BANDS:
                    rule = dict(horizon=horizon, version=version, edge=edge, band=band)
                    grid.append(dict(rule=rule, **stats(pick(bets, edge, band), trials)))
    eligible = [r for r in grid if r["plays"] >= 50 and r["dates"] >= 12 and r["lower"] is not None]
    eligible.sort(key=lambda r: (-r["lower"], canonical(r["rule"])))
    return dict(trials=trials, selected=eligible[0] if eligible else None, grid=grid)


def freeze_or_score(folder, year, pinned=None):
    if (year == 2025) != (pinned is not None) or year not in (2024, 2025):
        raise ValueError("development selection must precede scoring")
    result = dict(year=year, classification=CLASS, sports={})
    for sport in SPORTS:
        g, q = load(folder, sport, year)
        f, meta = forecasts(g, year)
        meta["history_digest"] = sha256(g[g.game_date < "2025-01-01"].to_csv(index=False).encode()).hexdigest()
        meta["markets"] = {}
        previous = pinned["sports"][sport] if pinned else None
        if previous and any(previous[k] != meta[k] for k in ("model_sha256", "history_digest")):
            raise ValueError("historical data or fit changed since freeze")
        result["sports"][sport] = meta
        eligible = f.actual_margin.ne(0)
        meta["forecast"] = probability_metrics(f.actual_margin[eligible].gt(0).to_numpy(),
                                               f.p_home[eligible].to_numpy())
        scored = f.merge(q, on="game_id", how="left", validate="one_to_many")
        for market in MARKETS:
            tables = {}
            snapshots = {}
            for horizon, frame in scored.groupby("price_regime"):
                table, counts = paired_book(frame, market)
                if counts["lines"] and (market != "ML" or counts["paired"]):
                    snapshots[horizon] = counts
                if len(table):
                    tables[horizon] = table
            entry = dict(coverage=snapshots)
            meta["markets"][market] = entry
            if year == 2024:
                entry.update(choose(tables))
                continue
            before = previous["markets"][market]
            entry["references"] = {
                h: stats(pick(choices(table, "U02"), 3, "all"), max(1, before["trials"]))
                for h, table in tables.items()}
            selected = before["selected"]
            entry.update(rule=None, diagnostic=None, decision="NO_PLAY", both_years_pass=False)
            if not selected:
                entry["reason"] = "insufficient 2024 sample or missing paired prices"
                continue
            rule = selected["rule"]
            entry["rule"] = rule
            if rule["horizon"] not in tables:
                entry["reason"] = "missing 2025 prices for locked horizon"
                continue
            bets = choices(tables[rule["horizon"]], rule["version"])
            score = stats(pick(bets, rule["edge"], rule["band"]), before["trials"])
            entry.update(diagnostic=score, both_years_pass=selected["passed"] and score["passed"])
            entry["reason"] = ("review only, unverified source times" if entry["both_years_pass"]
                               else "2024 or 2025 performance gate failed")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["freeze", "score"])
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--freeze-sha256")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = args.out / "freeze.json"
    software = {f: digest(Path(__file__).with_name(f)) for f in
                ["strategy_trial.py", "refit_2025.py", "STRATEGY_PROTOCOL.md"]}
    if args.stage == "freeze":
        data = freeze_or_score(args.folder, 2024)
        data.update(software=software)
        with frozen.open("x") as file:
            file.write(canonical(data))
        print("2024 freeze SHA256", digest(frozen))
    else:
        if digest(frozen) != args.freeze_sha256:
            raise ValueError("provide the exact 2024 freeze hash")
        dev = json.loads(frozen.read_text())
        if dev["year"] != 2024 or dev["software"] != software:
            raise ValueError("wrong freeze or code changed")
        data = freeze_or_score(args.folder, 2025, dev)
        data.update(freeze_sha256=args.freeze_sha256, software=software)
        with (args.out / "score.json").open("x") as file:
            file.write(canonical(data))
        print("2025 published in", args.out)


if __name__ == "__main__":
    main()
