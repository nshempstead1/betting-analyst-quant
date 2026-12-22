"""Read-only pre-filter comparison. One public event snapshot for all three models."""
import hashlib
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from betting_analyst import pm_us_paper as paper
from research.providers.claude.models import board

STATE = Path(os.environ.get("EDGE_COMPARISON_DIR", "/var/lib/edge-comparison"))
CODEX = Path("/opt/quant-lab-v2/workspaces/openai/research/providers/openai")
SPORTS = ("NFL", "NBA", "NHL", "NCAAB", "NCAAF")


def now():
    return datetime.now(timezone.utc)


def stamp():
    return now().strftime("%Y-%m-%dT%H:%M:%SZ")


def events(sport, errors):
    start = now()
    stop = start + timedelta(hours=board.HORIZON_HOURS.get(sport, 240))
    seen = set()
    with requests.Session() as client:
        def get(path, **params):
            r = client.get("https://gateway.polymarket.us/v1/events" + path, params=params, timeout=12)
            r.raise_for_status()
            return r.json()

        for offset in range(0, 1000, 100):
            items = get("", series_id=paper.SPORT_SERIES_MAP[sport], active="true",
                        closed="false", offset=offset, limit=100)["events"]
            for item in items:
                slug = item.get("slug", "")
                if not re.fullmatch("[a-z0-9-]{1,180}",slug) or slug in seen or not paper._DATE_SUFFIX_RE.search(slug) or not paper._extract_event_teams(item):
                    continue
                seen.add(slug)
                try:
                    if item.get("startTime") and not start < board.utc(item["startTime"]) <= stop:
                        continue
                    ev = get("/slug/" + slug)["event"]
                    if (ev["slug"] == slug and ev.get("active") and not ev.get("closed")
                            and now() < board.utc(ev["startTime"]) <= stop):
                        yield ev, stamp()
                except Exception as exc:
                    errors.append([sport, slug, type(exc).__name__])
            if len(items) < 100:
                return
        errors.append([sport, "pagination", "limit"])


def markets(ev):
    result = []
    for m in ev.get("markets", []):
        if m.get("status") != "MARKET_STATUS_OPEN" or m.get("closed") or m.get("active") is False:
            continue
        kind = (m.get("sportsMarketType") or "").lower()
        mt = next((t for k,t in (("winner","ML"), ("spread","SPREAD"), ("total","TOTAL"))
                   if kind.endswith("_team_full_game_" + k)), None)
        if not mt or not m.get("slug"):
            continue
        try:
            line = None if mt == "ML" else float(m["line"])
            if line is not None and (not math.isfinite(line) or line*2 != round(line*2)):
                continue
        except (ValueError, KeyError, TypeError):
            continue
        try:
            bid, ask = (float(m[k]["value"]) for k in ("bestBidQuote","bestAskQuote"))
            if not 0 < bid < ask < 1:
                bid = ask = None
        except (ValueError, KeyError, TypeError):
            bid = ask = None
        flag = m.get("isMainLine") is True or m.get("isAlternate") is False
        result.append(dict(market_type=mt, slug=m["slug"], line=line, bid=bid, ask=ask,
                           main="posted" if flag else None, probabilities={}))
    for mt in ("ML", "SPREAD", "TOTAL"):
        group = [m for m in result if m["market_type"] == mt]
        if not group:
            continue
        def rank(m):
            a, b = m["ask"], m["bid"]
            return (not m["main"], abs(a+b-1) if a else 2, a-b if a else 2, m["slug"])
        top = min(group, key=rank)
        for m in group:
            m["main"] = None if m is not top else (
                "posted" if m["main"] or len(group)==1 else "inferred" if m["ask"] else None)
    return result


def prob(proj, m):
    if m["market_type"] == "ML":
        return proj["hybrid_away_prob"]
    sim = proj["simulation"]
    if m["market_type"] == "SPREAD":
        return sim["spreads"][f"{-m['line']:+.1f}"]["away_cover_no_push"]
    return sim["totals"][f"{m['line']:.1f}"]["over_no_push"]


def scan(sport, errors):
    games = []
    for ev, at in events(sport, errors):
        ms = markets(ev)
        names = paper._extract_event_teams(ev)
        if not ms or not names:
            continue
        neutral = bool(ev.get("neutralSite") or ev.get("isNeutralSite")) or any(
            word in " ".join(str(ev.get(k) or "") for k in ("title","description","slug","subtitle")).lower()
            for word in board.NEUTRAL)
        games.append(dict(sport=sport, slug=ev["slug"], start=ev["startTime"], date=paper._extract_event_date(ev),
                          away=names[0], home=names[1], neutral=neutral, checked=at, markets=ms, versions={}))
    if not games:
        return []
    cache = STATE / "cache"
    cache_csv = cache / paper.SPORT_CACHE_FILES[sport]
    if sport == "NCAAF" and not cache_csv.exists():
        from betting_analyst.ncaaf_data import fetch_and_cache_ncaaf
        fetch_and_cache_ncaaf(force_refresh=False, cache_dir=cache)
    df = pd.read_csv(cache_csv)
    intel = paper.load_pregame_intel(sport, cache_dir=cache)
    df_teams = set(df["home_team"].dropna().astype(str)) | set(df["away_team"].dropna().astype(str))
    neutral_pairs = paper.fetch_espn_neutral_site_pairs(
        sport,
        {g.get("date") for g in games if g.get("date")},
        known_teams=df_teams,
        cache_dir=cache,
    )
    for key in ("codex","original","claude"):
        try:
            claude_ncaaf_mod = None
            claude_ncaaf_filt = None
            claude_ncaaf_lines = None
            custom_ncaab_mod = None
            if key == "claude":
                if sport == "NCAAF":
                    from research.providers.claude.models import ncaaf as claude_ncaaf_mod
                    cfb_games = claude_ncaaf_mod.refresh_games(cache, now())
                    _, claude_ncaaf_filt = claude_ncaaf_mod.forecasts(cfb_games, claude_ncaaf_mod.params())
                    claude_ncaaf_lines = claude_ncaaf_mod.Lines()
                    teams = {t for (k_idx, t) in claude_ncaaf_filt.index if k_idx == "att"}
                    version = claude_ncaaf_mod.VERSION
                    resolve = None
                elif sport == "NCAAB" and len(df) >= 120:
                    from betting_analyst.ncaab_challengers import ClaudeBayesRidgeNCAAB
                    custom_ncaab_mod = ClaudeBayesRidgeNCAAB().fit(df)
                    teams = set(custom_ncaab_mod.known_teams)
                    version = custom_ncaab_mod.model_version
                    resolve = board.name_resolver(sport, teams)
                else:
                    model = board.LivePricer(sport, cache, version=board.MARKET_TEST[sport]["version"])
                    teams = model.teams
                    version = model.version
                    resolve = board.name_resolver(sport, teams) if sport=="NCAAB" else None
            elif key == "codex" and sport == "NCAAB" and len(df) >= 120:
                from betting_analyst.ncaab_challengers import OpenAIKalmanNCAAB
                custom_ncaab_mod = OpenAIKalmanNCAAB().fit(df)
                teams = set(custom_ncaab_mod.known_teams)
                version = custom_ncaab_mod.model_version
                resolve = board.name_resolver(sport, teams)
            else:
                if key == "codex":
                    sp_dir = CODEX / sport.lower()
                    path = next(
                        (sp_dir / fn for fn in ("challenger_v2.json", "challenger_v1.json") if (sp_dir / fn).exists()),
                        sp_dir / "challenger_v2.json",
                    )
                else:
                    path = paper.DEFAULT_SPORT_CONFIGS[sport]
                cfg = paper.load_model_config(path)
                version = cfg["model_version"]
                ens = paper.ConfigurableEnsemble(cfg).fit(df)
                state = paper._build_latest_sport_state(df, sport, cfg)
                teams = set(state["snaps"])
                resolve = board.name_resolver(sport, teams) if sport=="NCAAB" else None
        except Exception as exc:
            errors.append([sport,key,type(exc).__name__])
            print(sport,key,type(exc).__name__,str(exc)[:120],flush=True)
            continue
        for g in games:
            try:
                away, home = [(resolve(n) if resolve else paper.resolve_pm_us_team(
                    sport,n,teams)) for n in (g["away"],g["home"])]
                if not away or not home or away==home:
                    raise ValueError("unmatched team")
                if g.setdefault("teams",[away,home]) != [away,home]:
                    raise ValueError("team mismatch")
                if not g["neutral"] and paper.is_neutral_site_game(sport, g.get("date"), away, home, neutral_pairs):
                    g["neutral"] = True
                if custom_ncaab_mod is not None:
                    spreads = sorted({-m["line"] for m in g["markets"] if m["market_type"]=="SPREAD"})
                    totals = sorted({m["line"] for m in g["markets"] if m["market_type"]=="TOTAL"})
                    proj = custom_ncaab_mod.predict_game(
                        away=away,
                        home=home,
                        neutral_site=g["neutral"],
                        spread_lines_home=spreads,
                        total_lines=totals,
                        event_date=g["date"],
                    )
                elif key=="claude":
                    if sport == "NCAAF":
                        fc = claude_ncaaf_mod.project(claude_ncaaf_filt, home, away, g["neutral"])
                        claude_ncaaf_lines.margin_sd = fc["margin_sd"]
                        claude_ncaaf_lines.total_sd = fc["total_sd"]
                        claude_line_model = claude_ncaaf_lines
                    else:
                        fc = model.project(away,home,g["start"],g["neutral"])
                        claude_line_model = model.model
                    if not fc:
                        raise ValueError("no forecast")
                else:
                    rest = [paper._compute_schedule_fatigue(state["recent_dates"].get(t,[]),
                            pd.Timestamp(g["date"]))[0] for t in (home,away)]
                    ov = paper.build_auto_game_override(sport,away,home,g["start"],*rest,intel=intel,cache_dir=cache)
                    spreads = sorted({-m["line"] for m in g["markets"] if m["market_type"]=="SPREAD"})
                    totals = sorted({m["line"] for m in g["markets"] if m["market_type"]=="TOTAL"})
                    seed = int(hashlib.sha256(g["slug"].encode()).hexdigest()[:8],16) % 1000000
                    proj = paper._project_sport_matchup(sport,away,home,g["date"],g["neutral"],df,ens,
                                                        state,cfg,spreads,totals,seed,ov or None)
                g["versions"][key] = version
                for m in g["markets"]:
                    p = float(board.yes_prob(m,fc,claude_line_model) if (key=="claude" and custom_ncaab_mod is None) else prob(proj,m))
                    if 0 <= p <= 1:
                        m["probabilities"][key] = round(p,6)
            except Exception as exc:
                errors.append([sport,g["slug"],key,type(exc).__name__])
                if len(errors)<6:
                    print(sport,key,g["slug"],type(exc).__name__,str(exc)[:100],flush=True)
        print(stamp(),sport,key,len(games),len(errors),flush=True)
    return games


def grade_market(row, scores):
    """Resolve the YES side of the exact saved line, excluding pushes and ties."""
    away, home = scores
    if away == home:
        return None
    kind = row["market_type"]
    if kind == "ML":
        return int(away > home)
    delta = away + home - row["line"] if kind == "TOTAL" else away - home + row["line"]
    return int(delta > 0) if delta else None


def market_sample(row, outcome):
    """Same two-sided quote and one-contract full-fee rule as Codex review."""
    bid, ask = row.get("bid"), row.get("ask")
    if bid is None or ask is None or not (.01 <= bid < ask < .98 and ask > .02):
        return None
    if ask - bid > .10000001:
        return None
    captured = board.utc(row["captured"])
    checked = board.utc(row.get("checked", row["captured"]))
    if not 0 <= (captured - checked).total_seconds() < 1800 or captured >= board.utc(row["start"]):
        return None
    p = row["probabilities"]["codex"]
    midpoint = (ask + bid) / 2
    sample = {"model": (p - outcome)**2, "market": (midpoint - outcome)**2}
    for fair, price, won in [(p, ask, outcome), (1-p, 1-bid, 1-outcome)]:
        gross = math.ceil(100 * paper.DEFAULT_TAKER_FEE_THETA * price * (1-price) - 1e-10) / 100
        cost = price + gross
        if fair - cost >= .02 - 1e-10:
            sample.update(cost=cost, won=won)
            break
    return sample


def summarize_market(samples, sport, kind):
    n = len(samples)
    picks = [r for r in samples if "cost" in r]
    cost = sum(r["cost"] for r in picks)
    wins = sum(r["won"] for r in picks)
    return dict(sport=sport, kind=kind, n=n, picks=len(picks), wins=wins,
                cost=round(cost, 6), net=round(wins-cost, 6),
                roi=round(wins/cost-1, 6) if cost else None,
                model=round(sum(r["model"] for r in samples)/n, 6) if n else None,
                market=round(sum(r["market"] for r in samples)/n, 6) if n else None)


def record_results(games, at, market_scores=None):
    """Retain one last pregame forecast per main market. Grade only exact final matches."""
    path = STATE/"history.json"
    history = json.loads(path.read_text()) if path.exists() else {}
    keys = ("codex", "original", "claude")
    for g in games:
        if board.utc(g["start"]) <= board.utc(at) or not g.get("teams"):
            continue
        for m in g["markets"]:
            mt = m["market_type"]
            if not m["main"] or mt not in ("ML","SPREAD","TOTAL") or not all(k in m["probabilities"] for k in keys):
                continue
            uid = g["slug"]+"|"+mt
            if uid in history and board.utc(history[uid]["start"]) <= board.utc(at):
                continue
            history[uid] = {k:g[k] for k in ("sport","date","teams","start","versions")}
            history[uid].update(m, captured=at, checked=g.get("checked", at))
    scores = []
    pooled = {kind: [] for kind in ("ML", "SPREAD", "TOTAL")}
    for sport in SPORTS:
        df = pd.read_csv(STATE/"cache"/paper.SPORT_CACHE_FILES[sport])
        final = {}
        for r in df.dropna(subset=["away_score","home_score"]).itertuples():
            k = (str(r.game_date)[:10],r.away_team,r.home_team)
            final[k] = None if k in final else (float(r.away_score), float(r.home_score))
        for kind in ("ML","SPREAD","TOTAL"):
            losses, samples = [], []
            for row in history.values():
                if row["sport"]!=sport or row["market_type"]!=kind or board.utc(row["start"])>=board.utc(at):
                    continue
                score = final.get((row["date"], *row["teams"]))
                if score is None:
                    continue
                outcome = grade_market(row, score)
                if outcome is None:
                    continue
                losses.append([(row["probabilities"][k]-outcome)**2 for k in keys])
                sample = market_sample(row, outcome)
                if sample is not None:
                    samples.append(sample)
            pooled[kind].extend(samples)
            if market_scores is not None:
                market_scores.append(summarize_market(samples, sport, kind))
            if losses:
                scores.append(dict(sport=sport,kind=kind,n=len(losses),
                                   brier=[round(sum(c)/len(c),5) for c in zip(*losses)]))
    if market_scores is not None:
        market_scores.extend(summarize_market(v, "ALL", k) for k, v in pooled.items())
    tmp = STATE/"history.tmp"
    tmp.write_text(json.dumps(history,allow_nan=False))
    tmp.replace(path)
    return scores


def main():
    import shutil
    from betting_analyst import past_close_odds

    cache = STATE/"cache"
    cache.mkdir(parents=True,exist_ok=True)
    for pattern in ("*_games.csv","*_latest_state.json","pregame*.json","past_close_odds_*.jsonl"):
        for src in paper.DEFAULT_CACHE_DIR.glob(pattern):
            dest = cache/src.name
            if not dest.exists() or dest.stat().st_mtime < src.stat().st_mtime:
                shutil.copy2(src,dest)
    paper.DEFAULT_CACHE_DIR = cache
    past_close_odds.DEFAULT_CACHE_DIR = cache
    games, errors = [], []
    for sport in SPORTS:
        try:
            games.extend(scan(sport,errors))
        except Exception as exc:
            errors.append([sport,type(exc).__name__])
            print(sport,type(exc).__name__,str(exc)[:100],flush=True)
    if not games:
        raise RuntimeError("No games retrieved")
    at = stamp()
    games = [g for g in games if board.utc(g["start"])>board.utc(at)]
    market_scores = []
    scores = record_results(games,at,market_scores)
    tmp = STATE/"latest.tmp"
    tmp.write_text(json.dumps(dict(games=games,errors=errors,generated=at,scores=scores,market_scores=market_scores),allow_nan=False))
    tmp.replace(STATE/"latest.json")


if __name__ == "__main__":
    main()
