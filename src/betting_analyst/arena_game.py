"""Read-only matchup detail for the Arena. No account client or order operations."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
SLUG = re.compile(r"(nba|nfl|nhl|ncaab|ncaaf)-[a-z0-9-]{3,90}-\d{4}-\d{2}-\d{2}")
INJURY_REPORT = "https://www.chargers.com/news/49ers-injury-report-derwin-james-week-15"
FEATURE = "nfl-sf-lac-2026-12-17"
REPORT = {
    "SF": {"Mike Evans": "Questionable", "Deebo Samuel Sr.": "Questionable", "Deommodore Lenoir": "Out"},
    "LAC": {"Daiyan Henley": "Out", "Kimani Vidal": "Out", "Derwin James Jr.": "Questionable", "Tre' Harris": "Questionable"},
}
_lock = threading.Lock()
_cache = {}


def _iso(t):
    return t.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _fetch(slug):
    url = "https://gateway.polymarket.us/v1/events/slug/" + slug
    with urllib.request.urlopen(url, timeout=8) as response:
        return json.load(response)["event"]


def _quotes(event):
    quotes = {}
    for market in event.get("markets", []):
        slug = market.get("slug", "")
        if (not re.fullmatch(r"[a-z0-9-]{1,180}", slug)
                or event["slug"] not in slug or market.get("closed")
                or market.get("active") is False or market.get("status") != "MARKET_STATUS_OPEN"):
            continue
        try:
            bid, ask = (float(market[k]["value"]) for k in ("bestBidQuote", "bestAskQuote"))
        except (KeyError, TypeError, ValueError):
            continue
        if 0 < bid < ask < 1:
            quotes[slug] = [bid, ask]
    return quotes


def _nfl(event, payload, root):
    import pandas as pd
    from betting_analyst import pm_us_props as props

    cache = root / "data/cache"
    slug = event["slug"]
    raw_teams = props._extract_event_teams(event)
    df = pd.read_csv(cache / "nfl_player_weeks.csv")
    df = df[df.game_date < slug[-10:]].sort_values(["season", "week"])
    known = set(df.team)
    teams = [props.resolve_pm_us_team("NFL", t, known) for t in raw_teams or []]
    if len(teams) != 2 or not all(teams) or teams[0] == teams[1]:
        raise ValueError("Unresolved team")
    payload["teams"] = teams
    # Historical replay used the pre-switch NFL worker file. The live ledger
    # identifies a version, but does not authenticate the bytes used at fit time.
    replay = "7313b6cf36abdc28998ccd415ebc38485224c044432c99bf17405a16fa090dac"
    try:
        from betting_analyst.model_arena import discover_provider_configs
        candidate = discover_provider_configs(sports=["NFL"])["NFL"]["openai"]
        payload["matches_replay"] = hashlib.sha256(candidate.read_bytes()).hexdigest() == replay
    except (KeyError, OSError, ValueError):
        payload["matches_replay"] = None
    payload["stats_through"] = str(df.game_date.max())
    intel = cache / "pregame_injuries_nfl.json"
    injuries = {}
    try:
        raw = json.loads(intel.read_text())
        payload["injury_time"] = _iso(datetime.fromtimestamp(intel.stat().st_mtime, timezone.utc))
        for t in teams:
            for item in raw.get(t, []):
                name, status = item.get("name"), item.get("status")
                if name and status and status.lower() not in ("active", "healthy"):
                    injuries[t, props.normalize_player_name(name)] = dict(team=t, name=name, status=status)
    except (OSError, ValueError, TypeError, AttributeError):
        payload["injury_time"] = None
    if slug == FEATURE:
        payload["report"] = INJURY_REPORT
        for t, entries in REPORT.items():
            for name, status in entries.items():
                key = t, props.normalize_player_name(name)
                item = injuries.setdefault(key, dict(team=t, name=name, status="No cache entry"))
                item["official"] = status
    payload["injuries"] = sorted(injuries.values(), key=lambda i: ("official" not in i, i["team"], i["name"]))
    config = json.loads((root / "configs/models/nfl_props_v4.json").read_text())
    cfg = config["projection"]
    pos, generic = props.compute_position_defense_multipliers(
        df, shrinkage=cfg["opp_defense_shrinkage"], clip_min=cfg["opp_defense_clip_min"],
        clip_max=cfg["opp_defense_clip_max"])
    current = df[df.team.isin(teams)]
    payload["usage"] = []
    for team in teams:
        season = current[(current.team == team) & (current.season == df.season.max())]
        weeks = sorted(season.week.unique())[-4:]
        sample = season[season.week.isin(weeks)]
        for stat in ("targets", "carries"):
            counts = sample.groupby("player_name")[stat].sum().sort_values(ascending=False)
            total = int(counts.sum())
            if total:
                payload["usage"].append(dict(
                    team=team, games=len(weeks), stat=stat, total=total,
                    players=[(str(name), int(n)) for name, n in counts.head(4).items() if n > 0],
                ))
    groups = dict(iter(current.groupby("player_norm")))
    output = []
    for p in props.parse_pm_us_nfl_player_props(event, *teams):
        market, name, col = p["market_slug"], p["player_norm"], p["stat_col"]
        if market not in payload["quotes"] or name not in groups:
            continue
        hist = groups[name]
        team = hist.iloc[-1].team
        hist = hist[hist.team == team]
        opponent = teams[1] if team == teams[0] else teams[0]
        mult = pos.get((opponent, hist.iloc[-1].position, col), generic.get((opponent, col), 1.0))
        recent = hist[hist.season == df.season.max()]
        if recent.empty or col not in recent:
            continue
        line = p["line"]
        if not market.endswith("-gte" + str(int(line))) or not line.is_integer():
            continue
        status = injuries.get((team, name), {})
        flags = {str(status.get(k, "")).lower() for k in ("status", "official")}
        blocked = bool(flags & {"out", "injured reserve", "doubtful", "ir", "suspended"})
        proj = None if blocked else props.project_player_prop_prob(
            hist, col, p["dist_family"], line, opp_multiplier=mult, proj_cfg=cfg)
        if proj and not all(math.isfinite(proj[k]) for k in ("proj_mean", "prob_yes")):
            proj = None
        values = recent[col].dropna().tolist()
        if not values:
            continue
        output.append(dict(slug=market, player=p["player_raw"], team=team, stat=p["prop_type"],
                           line=int(line), games=len(values), hits=sum(v >= line for v in values),
                           recent=values[-4:], status=status.get("status"), blocked=blocked,
                           mean=proj["proj_mean"] if proj else None, probability=proj["prob_yes"] if proj else None,
                           opponent_factor=round(mult, 3)))
    payload["props"] = output


def build_game(event, slug, checked, root=ROOT):
    if not SLUG.fullmatch(slug) or event.get("slug") != slug:
        raise ValueError("Invalid game")
    start = datetime.fromisoformat(event["startTime"].replace("Z", "+00:00"))
    if start <= checked or event.get("closed") or event.get("live") or not event.get("active"):
        raise ValueError("Not pregame")
    result = dict(event=slug, checked=_iso(checked), start=_iso(start), quotes=_quotes(event), props=[])
    if slug.startswith("nfl-"):
        try:
            _nfl(event, result, root)
        except (OSError, ValueError, KeyError, IndexError, TypeError, ArithmeticError):
            result["warning"] = "NFL inputs incomplete. Player projections unavailable."
    return result


def lookup(slug):
    if not SLUG.fullmatch(slug):
        raise ValueError("Invalid game")
    event_day = datetime.strptime(slug[-10:], "%Y-%m-%d").date()
    if not -1 <= (event_day - datetime.now(timezone.utc).date()).days <= 60:
        raise ValueError("Outside upcoming schedule")
    with _lock:
        now = time.monotonic()
        if slug in _cache and now - _cache[slug][0] < 20:
            return dict(_cache[slug][1], age_seconds=now - _cache[slug][0])
        event = _fetch(slug)
        result = build_game(event, slug, datetime.now(timezone.utc))
        if len(_cache) >= 24:
            _cache.pop(next(iter(_cache)))
        _cache[slug] = (time.monotonic(), result)
        return dict(result, age_seconds=time.monotonic() - now)
