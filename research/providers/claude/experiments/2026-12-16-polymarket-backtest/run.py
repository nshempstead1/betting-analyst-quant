"""Backtest the model against real past Polymarket US trades. The rules are in RULES.md.

    PYTHONPATH=.:src python <this file> <data dir> --check       matching and price direction only
    PYTHONPATH=.:src python <this file> <data dir> NBA NFL NHL NCAAB

<data dir> holds pm_trades/*.csv.gz (filtered Time & Sales files), start_times.csv (ESPN) and the
saved claude_v1 / claude_v2 predictions. None of it is committed: the repository is public.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from research.providers.claude.evaluation.espn_odds import NHL_CODES
from research.providers.claude.evaluation.oos_export import WARMUP_FRAC, log_loss_vec, week_clusters
from research.providers.claude.evaluation.stats import clustered_paired_bootstrap
from research.providers.claude.models.game_model import ClaudeGameModel
from research.providers.claude.models.tune_ratings import load_games

OUT = Path(__file__).with_name("results.json")
SLUG = re.compile(r"(aec|asc|tsc)-(nba|nhl|nfl|cbb)-([a-z0-9]+)-([a-z0-9]+)-(\d{4}-\d\d-\d\d)(?:-total)?(?:-(pos|neg))?(?:-(\d+)pt(\d+))?$")
SPORT = {"nba": "NBA", "nhl": "NHL", "nfl": "NFL", "cbb": "NCAAB"}
KIND = {"aec": "ML", "asc": "SPREAD", "tsc": "TOTAL"}
NFL_CODES = {"WSH": "WAS", "LAR": "LA"}
VERSIONS = {"NBA": ["claude_v2"], "NFL": ["claude_v1"], "NHL": ["claude_v1", "claude_v2"], "NCAAB": ["claude_v2"]}
THETA, MIN_EDGE, SIZE = 0.0695, 0.03, 100.0


def trade_files(data: Path) -> list[Path]:
    return sorted((data / "pm_trades").glob("2*.csv.gz"))


def all_slugs(data: Path) -> set[str]:
    cached = data / "pm_slugs.txt"
    if not cached.exists():
        seen: set[bytes] = set()
        for f in trade_files(data):
            with gzip.open(f, "rb") as h:
                seen.update(r.split(b",", 2)[1] for r in h)
        cached.write_text("\n".join(sorted(s.decode() for s in seen)))
    return set(cached.read_text().split("\n"))


def load_sport(sport: str, data: Path) -> pd.DataFrame:
    g = load_games(sport)
    g["game_date"], g["gid"] = g["game_date"].astype(str), g["game_id"].astype(str)
    t = pd.read_csv(data / "start_times.csv", dtype=str)
    t = t[t["sport"] == sport]
    if sport in ("NBA", "NCAAB"):
        start = t.drop_duplicates("espn_id").set_index("espn_id")["start_utc"]
        g["start"] = g["gid"].str.rsplit("_", n=1).str[-1].map(start)
    else:
        fix = NHL_CODES if sport == "NHL" else NFL_CODES
        by = {(r.day, fix.get(r.home, r.home), fix.get(r.away, r.away)): r.start_utc for r in t.itertuples()}
        g["start"] = [by.get(k) for k in zip(g["game_date"], g["home_team"], g["away_team"])]
    return g


def match(sport: str, games: pd.DataFrame, slugs: set[str]) -> tuple[dict[str, dict], dict]:
    """Learn which team each code means from who played on which days; keep only real pairings."""
    rows = [(s, m) for s in slugs if (m := SLUG.match(s)) and SPORT[m[2]] == sport]
    playing, pair = defaultdict(set), {}
    for r in games[games["game_date"] >= "2025-10-25"].itertuples():
        playing[r.game_date] |= {r.home_team, r.away_team}
        pair[(r.game_date, frozenset((r.home_team, r.away_team)))] = r
    days = defaultdict(set)
    for _, m in rows:
        for code in (m[3], m[4]):
            days[code].add(m[5])
    team = {}
    for code, ds in days.items():
        ds = [d for d in ds if playing[d]]
        votes = Counter(t for d in ds for t in playing[d]).most_common(2)
        if votes and votes[0][1] >= 0.8 * len(ds) and (len(votes) == 1 or votes[0][1] > votes[1][1]):
            team[code] = votes[0][0]
    for _ in range(3):  # a known opponent identifies the rest
        guess = defaultdict(Counter)
        for _, m in rows:
            for a, b in ((m[3], m[4]), (m[4], m[3])):
                if a in team and b not in team:
                    for (d, p) in ((m[5], p) for p in (frozenset((team[a], t)) for t in playing[m[5]] if t != team[a]) if (m[5], p) in pair):
                        guess[b][next(iter(p - {team[a]}))] += 1
        team |= {c: v.most_common(1)[0][0] for c, v in guess.items()}
    out = {}
    for s, m in rows:
        r = pair.get((m[5], frozenset((team.get(m[3]), team.get(m[4])))))
        if r is None or not isinstance(r.start, str):
            continue
        line = float(f"{m[7]}.{m[8]}") * (-1 if m[6] == "neg" else 1) if m[7] else None
        if (KIND[m[1]] == "ML") != (line is None):
            continue
        out[s] = {"gid": r.gid, "kind": KIND[m[1]], "line": line, "first_is_home": team[m[3]] == r.home_team, "start": datetime.fromisoformat(r.start.replace("Z", "+00:00")).timestamp()}
    return out, {"markets": len(rows), "matched": len(out), "games": len({v["gid"] for v in out.values()}), "codes": len(days), "first_is_home": sum(v["first_is_home"] for v in out.values())}


def quotes(markets: dict[str, dict], data: Path) -> None:
    """Attach the estimated prices one hour before the start, and what traded after that."""
    want = {s.encode(): v for s, v in markets.items()}
    for v in want.values():
        v["before"], v["after"] = [], []
    for f in trade_files(data):
        with gzip.open(f, "rb") as h:
            for raw in h:
                p = raw.rstrip().split(b",")
                v = want.get(p[1])
                if v is None:
                    continue
                ahead = v["start"] - datetime.fromisoformat(p[0].decode()).timestamp()
                if 3600 < ahead <= 3 * 3600:
                    v["before"].append(float(p[2]))
                elif 0 < ahead <= 3600:
                    v["after"].append((float(p[2]), float(p[3])))
    for v in want.values():
        last = v.pop("before")
        v["trades"] = len(last)
        if len(last) < 3:
            continue
        hi, lo, end = max(last[-10:]), min(last[-10:]), last[-1]
        buy, sell = max(hi, end + 0.01), min(lo, end - 0.01)
        if hi - lo > 0.06 + 1e-9 or buy > 0.98 or sell < 0.02:
            continue
        v |= {"mid": (hi + lo) / 2, "ask": {"YES": buy, "NO": 1 - sell}, "bid": {"YES": end - 0.01, "NO": 1 - end - 0.01}}


def boot(x: np.ndarray, weeks: np.ndarray) -> dict:
    return clustered_paired_bootstrap(np.asarray(x, dtype=float), weeks)


def returns(b: pd.DataFrame) -> dict:
    """Profit over stake, with whole weeks resampled."""
    if len(b) < 2:
        return {"n": len(b)}
    weeks = week_clusters(b["game_date"])
    by = pd.DataFrame({"k": weeks, "p": b["profit"].to_numpy(), "s": b["cost"].to_numpy()}).groupby("k").sum().to_numpy()
    pick = np.random.default_rng(7).integers(0, len(by), (10000, len(by)))
    sims = by[pick].sum(axis=1)
    lo, hi = np.percentile(100 * sims[:, 0] / sims[:, 1], [2.5, 97.5])
    return {"n": len(b), "won": int(b["won"].sum()), "roi_pct": round(100 * b["profit"].sum() / b["cost"].sum(), 2), "ci95_pct": [round(lo, 2), round(hi, 2)],
            "profit_usd_per_100_contracts": round(SIZE * b["profit"].sum(), 0), "weeks": len(by)}


def walk_forward(sport: str, version: str, games: pd.DataFrame, data: Path) -> dict[str, dict]:
    model_games = games.drop(columns=["gid", "start"])
    probe = ClaudeGameModel(sport, past_lines=version == "claude_v2")
    n = len(games)
    start = max(300, int(n * WARMUP_FRAC))
    step, out = max(100, (n - start) // 6), {}
    work = probe.prepare(model_games)
    for cut in range(start, n, step):
        m = ClaudeGameModel(sport, past_lines=version == "claude_v2")
        m.prepare(model_games.iloc[:400])  # sets the column lists; ratings come from `work`
        m.fit(work.iloc[:cut])
        te = work.iloc[cut : min(n, cut + step)]
        for gid, r in zip(games["gid"].iloc[cut : cut + step], m.predict(te).itertuples()):
            out[gid] = {"p_home": r.p_home, "margin": r.margin, "total": r.total, "model": m}
    folder = data / "v2" if version == "claude_v2" else data
    saved = pd.read_csv(folder / f"claude_v1_{sport.lower()}_oos.csv", dtype={"game_id": str}).set_index("game_id")["p_home"]
    worst = max(abs(out[g]["p_home"] - p) for g, p in saved.items() if g in out)
    if worst > 1e-9:
        raise RuntimeError(f"{sport} {version}: forecasts differ from the scored ones by {worst}")
    return out


def bets_for(sport: str, version: str, games: pd.DataFrame, markets: dict[str, dict], data: Path) -> pd.DataFrame:
    fc, info, rows = walk_forward(sport, version, games, data), games.set_index("gid"), []
    best: dict[tuple, dict] = {}
    for v in markets.values():
        if "mid" in v and v["gid"] in fc:
            k = (v["gid"], v["kind"])
            if k not in best or abs(v["mid"] - 0.5) < abs(best[k]["mid"] - 0.5):
                best[k] = v
    for (gid, kind), v in best.items():
        f, g = fc[gid], info.loc[gid]
        sign = 1 if v["first_is_home"] else -1  # YES is the first-named team, or the over
        if kind == "ML":
            yes, won = (f["p_home"] if sign > 0 else 1 - f["p_home"]), sign * g["margin_home"]
        elif kind == "SPREAD":
            home = f["model"].cover_prob(f["margin"], f["p_home"], sign * v["line"])
            yes, won = (home if sign > 0 else 1 - home), sign * g["margin_home"] + v["line"]
        else:
            yes, won = f["model"].over_prob(f["total"], v["line"]), g["total_points"] - v["line"]
        if won == 0:
            continue
        close = g.get("market_fair_prob_home", np.nan) if kind == "ML" else np.nan
        close = close if sign > 0 else 1 - close
        for side in ("YES", "NO"):
            p, w = (yes, won > 0) if side == "YES" else (1 - yes, won < 0)
            ask, bid = v["ask"][side], v["bid"][side]
            through = sum(q for x, q in v["after"] if (x if side == "YES" else 1 - x) < bid - 1e-6)
            at = sum(q for x, q in v["after"] if abs((x if side == "YES" else 1 - x) - bid) <= 1e-6)
            rows.append({"gid": gid, "game_date": g["game_date"], "kind": kind, "side": side, "model": p, "mid": v["mid"] if side == "YES" else 1 - v["mid"], "won": float(w),
                         "ask": ask, "fee": THETA * ask * (1 - ask), "bid": bid, "through": through, "at": at, "close": close if side == "YES" else 1 - close})
    return pd.DataFrame(rows)


def summarise(b: pd.DataFrame) -> dict:
    res = {}
    for kind, x in b.groupby("kind"):
        yes = x[x["side"] == "YES"]
        y, weeks = yes["won"].to_numpy(), week_clusters(yes["game_date"])
        p, q = (np.clip(yes[c].to_numpy(), 1e-4, 1 - 1e-4) for c in ("model", "mid"))
        lp, lq = np.log(p / (1 - p)), np.log(q / (1 - q))

        def weight(idx: np.ndarray) -> float:
            loss = lambda w: float(np.mean(np.logaddexp(0, -(2 * y[idx] - 1) * (w * lp[idx] + (1 - w) * lq[idx]))))  # noqa: E731
            return float(minimize_scalar(loss, bounds=(-2, 3), method="bounded").x)

        groups = [np.flatnonzero(weeks == k) for k in np.unique(weeks)]
        rng = np.random.default_rng(7)
        sims = [weight(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(500)]
        taker = x.assign(cost=x["ask"] + x["fee"]).assign(profit=lambda d: d["won"] - d["cost"], edge=lambda d: d["model"] - d["cost"])
        maker = x.assign(cost=x["bid"], profit=x["won"] - x["bid"], edge=x["model"] - x["bid"])
        maker = maker[maker["edge"] >= MIN_EDGE].sort_values("edge", ascending=False).drop_duplicates("gid")
        pick = taker[taker["edge"] >= MIN_EDGE]
        res[kind] = {
            "games": len(yes), "from": yes["game_date"].min(), "to": yes["game_date"].max(),
            "log_loss": {"model": round(float(log_loss_vec(p, y).mean()), 5), "polymarket": round(float(log_loss_vec(q, y).mean()), 5)},
            "model_minus_polymarket": boot(log_loss_vec(p, y) - log_loss_vec(q, y), weeks),
            "weight_beside_polymarket": {"weight": round(weight(np.arange(len(y))), 3), "ci95": [round(float(v), 3) for v in np.percentile(sims, [2.5, 97.5])]},
            "taker_3c": returns(pick), "taker_any_edge": returns(taker[taker["edge"] > 0]),
            "taker_3c_line_agrees_UPPER_BOUND": returns(pick[pick["close"] - pick["cost"] > 0]), "taker_3c_line_disagrees": returns(pick[pick["close"] - pick["cost"] <= 0]),
            "maker_3c": {"bids": len(maker), "if_all_filled": returns(maker), "filled": returns(maker[maker["through"] >= SIZE]),
                         "filled_or_touched": returns(maker[maker["through"] + maker["at"] > 0]), "not_touched": returns(maker[maker["through"] + maker["at"] == 0])},
        }
    return res


if __name__ == "__main__":
    data, args = Path(sys.argv[1]), sys.argv[2:]
    slugs = all_slugs(data)
    if args[:1] == ["--check"]:
        for sp in args[1:] or VERSIONS:
            games = load_sport(sp, data)
            mk, info = match(sp, games, slugs)
            quotes(mk, data)
            good = [v for v in mk.values() if "mid" in v]
            line = games.drop_duplicates("gid").set_index("gid")
            ml = [(v["mid"], (c if v["first_is_home"] else 1 - c)) for v in good if v["kind"] == "ML" and np.isfinite(c := line.loc[v["gid"]].get("market_fair_prob_home", np.nan))]
            a = np.array(ml)
            sd = {"NBA": 12.5, "NFL": 13.0, "NCAAB": 11.0, "NHL": 2.4}[sp]
            from scipy.stats import norm
            spr = np.array([(v["mid"], norm.cdf((v["line"] - (1 if v["first_is_home"] else -1) * line.loc[v["gid"]]["market_spread_home"]) / sd)) for v in good if v["kind"] == "SPREAD" and np.isfinite(line.loc[v["gid"]]["market_spread_home"])])
            tot = np.array([(v["mid"], line.loc[v["gid"]]["market_total"] - v["line"]) for v in good if v["kind"] == "TOTAL" and np.isfinite(line.loc[v["gid"]]["market_total"])])
            print(sp, info, "| priced:", dict(Counter(v["kind"] for v in good)), "| moneyline vs closing line: corr", round(np.corrcoef(a.T)[0, 1], 3), "mean gap", round(float(np.abs(a[:, 0] - a[:, 1]).mean()), 4),
                  "over 15 pts apart", int((np.abs(a[:, 0] - a[:, 1]) > 0.15).sum()), "| spread corr", round(np.corrcoef(spr.T)[0, 1], 3) if len(spr) > 2 else None, "total corr", round(np.corrcoef(tot.T)[0, 1], 3) if len(tot) > 2 else None, flush=True)
        sys.exit()
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for sp in args:
        if sp in results:
            sys.exit(f"{sp} was already scored; each sport is scored once.")
        games = load_sport(sp, data)
        mk, info = match(sp, games, slugs)
        quotes(mk, data)
        results[sp] = {"matching": info}
        for version in VERSIONS[sp]:
            b = bets_for(sp, version, games, mk, data)
            b.to_csv(data / f"pm_backtest_{sp.lower()}_{version}.csv", index=False)
            results[sp][version] = summarise(b)
        OUT.write_text(json.dumps(results, indent=2) + "\n")
        print(sp, "done", flush=True)
