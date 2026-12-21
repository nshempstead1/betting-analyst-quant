"""Live board: model probability against Polymarket US and Pinnacle prices.

Public market data only. It reads no keys, spends no paid credits and has no order code.

    PYTHONPATH=.:src python -m research.providers.claude.models.board
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scipy.special import expit, logit

from betting_analyst import pm_us_paper as paper
from betting_analyst.ncaab_data import project_kenpom_matchup
from betting_analyst.sharp_consensus import fetch_pinnacle_direct_cached, lookup_sharp_market_prob, parse_pinnacle_direct_to_consensus
from research.providers.claude.models import maker, ncaaf
from research.providers.claude.models.grade import grade_board
from research.providers.claude.models.lines import refresh
from research.providers.claude.models.price import SPORTS, LivePricer, name_resolver
from research.providers.claude.models.tune_ratings import load_games

MARKET_TEST = json.loads(Path(__file__).with_name("market_test.json").read_text())
HORIZON_HOURS = {"NFL": 168, "NBA": 48, "NHL": 48, "NCAAB": 36}
SHADOW = {"NHL": "claude_v2"}  # forecast saved for a forward test, never used in a price
NEUTRAL = ("neutral site", "neutral court", "invitational", "classic", "tournament", "championship", "london", "munich", "madrid", "mexico city", "super bowl")
MAX_GAP = 0.12  # beyond this, missing news is likelier than a real edge


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def load_kenpom(path: Path, known: set[str]) -> tuple[dict, str]:
    if not path.exists():
        return {}, ""
    resolve, out = name_resolver("NCAAB", known), {}
    for r in csv.DictReader(path.open(encoding="utf-8", errors="ignore")):
        team = resolve(r["TeamName"])
        if team:
            out[team] = {"kp_adjo": float(r["AdjOE"]), "kp_adjd": float(r["AdjDE"]), "kp_adjt": float(r["AdjTempo"])}
    for k, src in (("kp_league_eff", "kp_adjo"), ("kp_league_tempo", "kp_adjt")):
        mean = sum(v[src] for v in out.values()) / max(1, len(out))
        for v in out.values():
            v[k] = mean
    return out, datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).date().isoformat()


def main_lines(markets: list[dict]) -> list[dict]:
    """One market per type: the line priced closest to even. Alternate lines invite cherry-picking."""
    best: dict[str, dict] = {}
    for m in markets:
        if m["market_type"] not in ("ML", "SPREAD", "TOTAL") or m["yes_ask"] - m["yes_bid"] > 0.06:
            continue
        off = abs(m["yes_ask"] + m["yes_bid"] - 1)
        if m["market_type"] not in best or off < best[m["market_type"]]["off"]:
            best[m["market_type"]] = m | {"off": off}
    return list(best.values())


def yes_prob(m: dict, fc: dict, model) -> float:
    """YES is the away side, or the over. Whole-number lines are conditional on no push."""
    if m["market_type"] == "ML":
        return 1 - fc["p_home"]
    if m["market_type"] == "SPREAD":
        return 1 - model.cover_prob(fc["margin"], fc["p_home"], -m["line"])
    return model.over_prob(fc["total"], m["line"])


def fair_prob(model: float, pinnacle: float, weight: float) -> float:
    """Blend in log-odds. The weight is what the model earned against closing lines, never below 0 and only on moneylines, the one market that was tested."""
    z = weight * logit(min(max(model, 1e-4), 1 - 1e-4)) + (1 - weight) * logit(min(max(pinnacle, 1e-4), 1 - 1e-4))
    return float(expit(z))


def verdict(fair_edge: float | None, model_edge: float, gap: float | None, pinnacle_edge: float | None) -> str:
    if fair_edge is None or pinnacle_edge is None:
        return "NO_PINNACLE"
    if fair_edge > 0:
        if abs(gap or 0) > MAX_GAP:
            return "CHECK_NEWS"
        return "VALUE" if pinnacle_edge > 0 else "LEAN"  # LEAN needs the model's help to clear the cost
    return "MODEL_ONLY" if model_edge > 0 else "NO_EDGE"


def side_row(m: dict, side: str, yes: float, sharp: dict, sport: str) -> dict:
    """One side of one market, priced two ways: buy now at the ask, or post a bid and wait.

    No fill estimate: that needs order book calls, which share a rate limit with live trading.
    """
    prob = yes if side == "YES" else 1 - yes
    ask = m["yes_ask"] if side == "YES" else round(1 - m["yes_bid"], 4)
    bid = m["yes_bid"] if side == "YES" else round(1 - m["yes_ask"], 4)
    _, fee = paper.polymarket_us_fee_adj_ev_pct(prob, ask)
    post = paper._compute_maker_bid(bid, ask, m.get("tick", 0.01))  # resting orders pay no fee
    line = -m["line"] if m["market_type"] == "SPREAD" else m["line"]
    info = lookup_sharp_market_prob(sharp, m["away_team"], m["home_team"], m["market_type"], side, line=line, yes_is_home=False, event_date=m["event_date"]) or {}
    pin = info.get("pinnacle_prob")
    fair = None if pin is None else fair_prob(prob, pin, MARKET_TEST[sport]["weight"] if m["market_type"] == "ML" else 0.0)
    edge, cents = prob - ask - fee, lambda p, cost: None if p is None else round(p - cost, 4)
    if m["market_type"] == "ML":
        name = m["away_team"] if side == "YES" else m["home_team"]
    elif m["market_type"] == "SPREAD":
        name = f"{m['away_team']} {m['line']:+g}" if side == "YES" else f"{m['home_team']} {-m['line']:+g}"
    else:
        name = f"{'Over' if side == 'YES' else 'Under'} {m['line']:g}"
    return {"type": m["market_type"], "pick": name, "slug": m["market_slug"], "side": side, "line": m["line"], "model": round(prob, 4), "ask": ask, "bid": bid,
            "fee": round(fee, 4), "edge": round(edge, 4), "maker_bid": post, "first_in_line": post > bid + 1e-9, "maker_edge": round(prob - post, 4),
            "pinnacle": None if pin is None else round(pin, 4), "pinnacle_edge": cents(pin, ask + fee), "pinnacle_maker_edge": cents(pin, post),
            "fair": None if fair is None else round(fair, 4), "fair_edge": cents(fair, ask + fee),
            "verdict": verdict(None if fair is None else fair - ask - fee, edge, None if pin is None else prob - pin, None if pin is None else pin - ask - fee)}


def rows_for(m: dict, fc: dict, model, sharp: dict, sport: str) -> list[dict]:
    """The side our model prefers, plus the other side when Pinnacle says it is cheap.

    Sports marked `anchor` are priced from the market (claude_v3), which may favour either side, so both
    are kept. `edge` and `maker_edge` stay the raw model's: the paper maker bids depend on them.
    """
    yes = yes_prob(m, fc, model)
    a, b = sorted((side_row(m, s, yes, sharp, sport) for s in ("YES", "NO")), key=lambda r: -r["edge"])
    return [a, b] if MARKET_TEST[sport].get("anchor") or b["verdict"] in ("VALUE", "LEAN", "CHECK_NEWS") else [a]


def scan(sport: str, cache: Path, kenpom_csv: Path, now: datetime) -> dict:
    raw, source = fetch_pinnacle_direct_cached(sport, cache_dir=cache)
    horizon = now + timedelta(hours=HORIZON_HOURS[sport])
    days = sorted({(now + timedelta(days=i) - timedelta(hours=5)).date().isoformat() for i in range((horizon - now).days + 2)})
    events = [e for e in paper.fetch_live_pm_us_events(sport, dates_filter=days, max_events=100) if now < utc(e["startTime"]) <= horizon]
    quotes_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not events:
        return {"games": [], "unmatched": [], "pinnacle": source, "quotes_utc": quotes_at}
    want, shadow = MARKET_TEST[sport]["version"], None
    if "claude_v2" in (want, SHADOW.get(sport)):
        refresh(sport, cache)
    pricer = LivePricer(sport, cache, version=want)
    if sport in SHADOW:
        shadow = LivePricer(sport, cache, version=SHADOW[sport])
        shadow = shadow if shadow.version == SHADOW[sport] else None
    exact = name_resolver(sport, pricer.teams)
    resolve = exact if sport == "NCAAB" else lambda n: paper.resolve_pm_us_team(sport, n, pricer.teams)
    # Pinnacle is keyed with the same exact names, so a wrong team can never be matched to a price.
    sharp = {}
    if raw:
        fixed = []
        for g in raw.get("matchups") or []:
            parts = [dict(p, name=(exact(str(p.get("name") or "")) or "unmatched") if sport == "NCAAB" else p.get("name")) for p in g.get("participants") or []]
            if not any(p["name"] == "unmatched" for p in parts):
                fixed.append(dict(g, participants=parts))
        sharp = parse_pinnacle_direct_to_consensus(fixed, raw.get("markets") or [], sport, known_ncaab_teams=sorted(pricer.teams) if sport == "NCAAB" else None, fetched_utc=raw.get("fetched_utc"))
    kenpom, kp_date = load_kenpom(kenpom_csv, pricer.teams) if sport == "NCAAB" else ({}, "")
    games, unmatched = [], []
    for e in sorted(events, key=lambda e: e["startTime"]):
        names = paper._extract_event_teams(e)
        away, home = (resolve(n) for n in names)
        if not away or not home or away == home:
            unmatched.append(" at ".join(names))
            continue
        neutral = bool(e.get("neutralSite")) or any(k in " ".join(str(e.get(f) or "") for f in ("title", "description", "subtitle")).lower() for k in NEUTRAL)
        fc = pricer.project(away, home, e["startTime"], neutral)
        if fc is None:
            continue
        other = shadow.project(away, home, e["startTime"], neutral) if shadow else None
        kp = project_kenpom_matchup(kenpom[home], kenpom[away], neutral_site=neutral) if home in kenpom and away in kenpom else None
        markets = [r for m in main_lines(paper.parse_pm_us_event_markets(e, sport, away, home)) for r in rows_for(m, fc, pricer.model, sharp, sport)]
        games.append({"sport": sport, "start_utc": e["startTime"], "away": away, "home": home, "neutral": neutral, "version": pricer.version, **fc,
                      **({"shadow": {"version": shadow.version, **other}} if other else {}),
                      "kenpom_margin": kp["kp_margin_home"] if kp else None, "markets": markets, "quotes_utc": quotes_at})
    return {"games": games, "unmatched": unmatched, "pinnacle": source, "quotes_utc": quotes_at, "version": pricer.version, "data_through": pricer.data_through,
            "kenpom_date": kp_date, "pinnacle_games": len(sharp)}


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def track_maker(path: Path, sports: dict, fresh: list[str], cache: Path, errors: dict) -> dict:
    """Update the paper maker bids. A failed step is reported and leaves the saved bids as they were."""
    state, now = json.loads(path.read_text()) if path.exists() else {"bids": {}, "files": []}, datetime.now(timezone.utc)
    maker.update(state["bids"], [g for s in fresh for g in sports[s]["games"]], now)
    write_json(path, state)
    try:
        maker.check_fills(state, now)
    except Exception as exc:
        errors["maker fills"] = f"{type(exc).__name__}: {exc}"[:200]
    for s in {b["sport"] for b in state["bids"].values() if "won" not in b and maker.utc(b["start_utc"]) < now}:
        maker.settle(state["bids"].values(), s, load_games(s, cache))
    write_json(path, state)
    return maker.report(state, now)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--kenpom", type=Path, default=Path("data/kenpom_ratings.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/reports"))
    a = ap.parse_args()
    now = datetime.now(timezone.utc)
    board_path, log_path = a.out / "claude_v1_board.json", a.out / "claude_v1_forecasts.json"
    old = json.loads(board_path.read_text()) if board_path.exists() else {}
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    sports, errors = {}, {}
    for s in SPORTS:
        try:
            sports[s] = scan(s, a.cache, a.kenpom, now)
        except Exception as exc:  # one sport failing must not blank the others
            errors[s] = f"{type(exc).__name__}: {exc}"[:200]
            if s in old.get("sports", {}):
                sports[s] = old["sports"][s]  # keeps its own older quote time
        for g in sports.get(s, {}).get("games", []) if s not in errors else []:
            log[f"{s}|{g['start_utc'][:10]}|{g['away']}|{g['home']}"] = g  # last forecast before the start wins
    try:  # college football: its own ratings and schedule, moneyline, spread and total against Polymarket only
        sports["NCAAF"] = ncaaf.scan(a.cache, now, rows_for, main_lines)
    except Exception as exc:
        errors["NCAAF"] = f"{type(exc).__name__}: {exc}"[:200]
        if "NCAAF" in old.get("sports", {}):
            sports["NCAAF"] = old["sports"]["NCAAF"]
    else:
        for g in sports["NCAAF"]["games"]:
            if utc(g["start_utc"]) > now:  # never overwrite a pre-game forecast once the game has started
                log[f"NCAAF|{g['start_utc'][:10]}|{g['away']}|{g['home']}"] = g
    write_json(log_path, log)
    record = {}
    for s in SPORTS:
        try:
            record[s] = grade_board([g for g in log.values() if g["sport"] == s and g.get("version", "claude_v1") == MARKET_TEST[s]["version"]], s, a.cache)
        except Exception as exc:
            errors[f"{s} record"] = f"{type(exc).__name__}: {exc}"[:200]
    try:
        record["NCAAF"] = grade_board([g for g in log.values() if g["sport"] == "NCAAF"], "NCAAF", a.cache, ncaaf.results(a.cache), hours_back=5)
    except Exception as exc:
        errors["NCAAF record"] = f"{type(exc).__name__}: {exc}"[:200]
    paper_bids = old.get("maker")
    try:
        paper_bids = track_maker(a.out / "claude_maker_bids.json", {s: sports[s] for s in SPORTS if s in sports}, [s for s in SPORTS if s in sports and s not in errors], a.cache, errors)
    except Exception as exc:
        errors["maker"] = f"{type(exc).__name__}: {exc}"[:200]
    write_json(board_path, {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "model": {s: v.get("version", "claude_v1") for s, v in sports.items()}, "sports": sports,
                            "market_test": MARKET_TEST, "record": record, "maker": paper_bids, "errors": errors})
    print({s: len(v["games"]) for s, v in sports.items()}, "errors:", errors)


if __name__ == "__main__":
    main()
