"""College football (FBS) ratings for the Claude board. Scores only; no market input.

Each team has an attack and a defence rating, updated after every game by the shared online
filter in `ratings.py`. A forecast for a game uses only games played before it.

    PYTHONPATH=.:src python -m research.providers.claude.models.ncaaf tune <games.csv>
    PYTHONPATH=.:src python -m research.providers.claude.models.ncaaf test <games.csv>
"""

from __future__ import annotations

import itertools
import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

from research.providers.claude.models.ratings import RatingParams, TeamRatings, rating_nll, run_ratings

HERE = Path(__file__).parent
PARAMS_FILE = HERE / "ncaaf_params.json"
COLS = ("home_score", "away_score")
BASE = 27.0  # league average points per side
DEV_SEASONS, TEST_SEASONS = (2022, 2023, 2024), (2025, 2026)
NEED = ["game_id", "season", "game_date", "home_team", "away_team", "home_score", "away_score", "neutral_site"]


def load_games(path: str | Path) -> pd.DataFrame:
    g = pd.read_csv(path, low_memory=False)
    keep = NEED + [c for c in ("market_spread_home", "market_total") if c in g.columns]
    g = g[keep].dropna(subset=["home_score", "away_score"]).copy()
    g["game_date"] = pd.to_datetime(g["game_date"])
    return g.sort_values(["game_date", "game_id"], kind="mergesort").reset_index(drop=True)


def params() -> RatingParams:
    return RatingParams(**json.loads(PARAMS_FILE.read_text())["params"])


def forecasts(games: pd.DataFrame, p: RatingParams) -> tuple[pd.DataFrame, TeamRatings]:
    pred, f = run_ratings(games, p, COLS, base=BASE)
    pred["p_home"] = norm.cdf(pred["margin"] / np.sqrt(pred["margin_var"]))
    return pred, f


def project(f: TeamRatings, home: str, away: str, neutral: bool) -> dict:
    """Forecast for a game not yet played, from the final filter state."""
    known = {t for (k, t) in f.index if k == "att"}
    mean, S = f.predict(home, away, neutral=neutral)
    var_m, var_t = S[0, 0] + S[1, 1] - 2 * S[0, 1], S[0, 0] + S[1, 1] + 2 * S[0, 1]
    margin = float(mean[0] - mean[1])
    return {"p_home": float(norm.cdf(margin / np.sqrt(var_m))), "margin": margin, "total": float(mean[0] + mean[1]),
            "margin_sd": float(np.sqrt(var_m)), "total_sd": float(np.sqrt(var_t)), "new_team": [t for t in (home, away) if t not in known]}


def _ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(q) + (1 - y) * np.log(1 - q))


def _implied(american) -> float | None:
    """American odds to the chance they imply, bookmaker's cut still included."""
    if not isinstance(american, (int, float)) or abs(american) < 100:
        return None
    return float(-american / (-american + 100) if american < 0 else 100 / (american + 100))


def with_lines(games: pd.DataFrame, odds_jsonl: str | Path) -> pd.DataFrame:
    """Attach ESPN closing spreads and totals (kept off the public repository). Used for scoring only."""
    rows = {}
    for line in Path(odds_jsonl).read_text().splitlines():
        r = json.loads(line)
        for o in r.get("odds") or []:
            c = o.get("close") or {}
            sp = c.get("spread") if c.get("spread") is not None else o.get("spread")
            tot = c.get("total") if c.get("total") is not None else o.get("total")
            if isinstance(sp, (int, float)) and abs(sp) <= 70:
                raw = [_implied(c.get(k) if c.get(k) is not None else o.get(k)) for k in ("ml_home", "ml_away")]
                rows[r["espn_id"]] = {"market_spread_home": float(sp), "market_total": float(tot) if isinstance(tot, (int, float)) and 20 <= tot <= 100 else np.nan,
                                      "market_p_home": raw[0] / (raw[0] + raw[1]) if all(raw) else np.nan}
                break
    g = games.drop(columns=[c for c in ("market_spread_home", "market_total", "market_p_home") if c in games.columns]).copy()
    lines = pd.DataFrame.from_dict(rows, orient="index")
    return g.join(lines, on=g["game_id"].astype(str).str.rsplit("_", n=1).str[-1])


def tune(games: pd.DataFrame) -> dict:
    """Choose the filter's scales on the development seasons only."""
    dev = games[games["season"].isin(DEV_SEASONS)].reset_index(drop=True)
    score_from = int((dev["season"] > DEV_SEASONS[0]).to_numpy().argmax())  # the first season only warms up
    best, log = None, []
    for noise, sd_team, drift, keep, edge in itertools.product((9.0, 10.0, 11.0, 12.5, 14.0), (5.0, 6.5, 8.0, 10.0, 12.0), (0.0, 0.08, 0.16), (0.5, 0.65, 0.8, 0.9, 1.0), (4.0,)):
        p = RatingParams(noise=noise, corr=0.0, sd_team=sd_team, drift=drift, keep=keep, home_edge=edge)
        nll = rating_nll(run_ratings(dev, p, COLS, base=BASE)[0], dev, COLS, slice(score_from, None))
        log.append((round(nll, 5), noise, sd_team, drift, keep))
        if best is None or nll < best[0]:
            best = (nll, p)
    out = {"params": {k: getattr(best[1], k) for k in ("noise", "corr", "sd_team", "drift", "keep", "sd_conf", "home_edge")},
           "dev_seasons": list(DEV_SEASONS), "dev_nll": round(best[0], 5), "tried": len(log)}
    PARAMS_FILE.write_text(json.dumps(out, indent=1))
    return out


def _boot(delta: np.ndarray, weeks: np.ndarray, n: int = 4000, seed: int = 20261218) -> list[float]:
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(weeks, return_inverse=True)
    sums, cnt = np.bincount(inv, weights=delta), np.bincount(inv)
    pick = rng.integers(0, len(ids), size=(n, len(ids)))
    means = sums[pick].sum(1) / cnt[pick].sum(1)
    return [round(float(v), 5) for v in np.quantile(means, [0.025, 0.975])]


def test(games: pd.DataFrame) -> dict:
    """Score the frozen settings on the later seasons, against the closing spread."""
    pred, _ = forecasts(games, params())
    g = games.join(pred, rsuffix="_hat")
    dev = g[g["season"].isin(DEV_SEASONS) & g["market_spread_home"].notna()]
    # closing spread to win probability: one scale, fitted on development games only
    sd_line = float(np.sqrt(np.mean((dev["home_score"] - dev["away_score"] + dev["market_spread_home"]) ** 2)))
    t = g[g["season"].isin(TEST_SEASONS) & (g["home_score"] != g["away_score"])].copy()
    y = (t["home_score"] > t["away_score"]).to_numpy(dtype=float)
    weeks = (t["game_date"].dt.isocalendar().year.astype(int) * 100 + t["game_date"].dt.isocalendar().week.astype(int)).to_numpy()
    margin = (t["home_score"] - t["away_score"]).to_numpy()
    out = {"seasons": list(TEST_SEASONS), "games": int(len(t)), "log_loss": round(float(_ll(t["p_home"].to_numpy(), y).mean()), 4),
           "accuracy": round(float(((t["p_home"] > 0.5) == y).mean()), 4), "margin_mae": round(float(np.abs(margin - t["margin"]).mean()), 2),
           "coin_flip_log_loss": round(float(np.log(2)), 4)}
    has = t["market_spread_home"].notna().to_numpy()
    m = t[has]
    p_line = norm.cdf(-m["market_spread_home"].to_numpy() / sd_line)
    d = _ll(m["p_home"].to_numpy(), y[has]) - _ll(p_line, y[has])
    mm = margin[has]
    pick_home = (m["margin"].to_numpy() + m["market_spread_home"].to_numpy()) > 0
    result = mm + m["market_spread_home"].to_numpy()
    live = (np.abs(m["margin"].to_numpy() + m["market_spread_home"].to_numpy()) >= 1.0) & (result != 0)
    won = np.where(pick_home, result > 0, result < 0)[live]
    out["vs_closing_line"] = {
        "games": int(has.sum()), "model_log_loss": round(float(_ll(m["p_home"].to_numpy(), y[has]).mean()), 4), "line_log_loss": round(float(_ll(p_line, y[has]).mean()), 4),
        "model_minus_line": round(float(d.mean()), 4), "ci95": _boot(d, weeks[has]), "line_sd_from_dev": round(sd_line, 2),
        "model_margin_mae": round(float(np.abs(mm - m["margin"]).mean()), 2), "line_margin_mae": round(float(np.abs(result).mean()), 2),
        "spread_picks": int(live.sum()), "spread_win_rate": round(float(won.mean()), 4),
        "spread_win_rate_ci95": [round(v + float(won.mean()), 4) for v in _boot(won - won.mean(), weeks[has][live])], "break_even": 0.5238,
    }
    return out


ANCHOR_FIT_SEASON, ANCHOR_TEST_SEASON = 2025, 2026


def _blend(model: np.ndarray, market: np.ndarray, w: float) -> np.ndarray:
    lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    return 1 / (1 + np.exp(-(w * lo(model) + (1 - w) * lo(market))))


def anchor_test(games: pd.DataFrame) -> dict:
    """How much say does the model earn next to the closing moneyline?

    The weight is chosen on one season and scored on the next. A weight of 0 means the market price alone
    is the best forecast and the model adds nothing.
    """
    pred, _ = forecasts(games, params())
    g = games.join(pred, rsuffix="_hat")
    g = g[g["market_p_home"].notna() & (g["home_score"] != g["away_score"])]
    out = {}
    fit = g[g["season"] == ANCHOR_FIT_SEASON]
    y_fit = (fit["home_score"] > fit["away_score"]).to_numpy(dtype=float)
    grid = [round(w, 2) for w in np.arange(0.0, 1.0001, 0.05)]
    curve = {w: float(_ll(_blend(fit["p_home"].to_numpy(), fit["market_p_home"].to_numpy(), w), y_fit).mean()) for w in grid}
    w = min(curve, key=curve.get)
    t = g[g["season"] == ANCHOR_TEST_SEASON]
    y = (t["home_score"] > t["away_score"]).to_numpy(dtype=float)
    weeks = (t["game_date"].dt.isocalendar().year.astype(int) * 100 + t["game_date"].dt.isocalendar().week.astype(int)).to_numpy()
    market = _ll(t["market_p_home"].to_numpy(), y)
    for name, ww in (("fitted", w), ("tenth", 0.1), ("quarter", 0.25), ("model_alone", 1.0)):
        d = _ll(_blend(t["p_home"].to_numpy(), t["market_p_home"].to_numpy(), ww), y) - market
        out[name] = {"weight": ww, "blend_minus_market": round(float(d.mean()), 5), "ci95": _boot(d, weeks)}
    resid = (g["home_score"] - g["away_score"] - g["margin"]).to_numpy()
    return {"fit_season": ANCHOR_FIT_SEASON, "fit_games": int(len(fit)), "fit_curve": {str(k): round(v, 5) for k, v in curve.items()}, "weight": w,
            "test_season": ANCHOR_TEST_SEASON, "test_games": int(len(t)), "market_log_loss": round(float(market.mean()), 4), "blends": out,
            "model_margin_error_sd": round(float(np.sqrt(np.mean(resid ** 2))), 2), "model_margin_sd_used": round(float(g["margin_sd"].mean()), 2) if "margin_sd" in g else None}


# ---------------------------------------------------------------------------------------------
# Game history and live pricing. Public ESPN and Polymarket data only: no keys, no orders.

ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard"
PM_SERIES = "225"  # "College Football 2026" on gateway.polymarket.us
GAMES_FILE = "claude_ncaaf_games.csv"
VERSION = "claude_cfb_v1"
MIN_SEASON_GAMES = 6  # FCS teams appear only a few times in the FBS feed; too little to rate
HORIZON_HOURS = 240


def _season(now: datetime) -> int:
    return now.year if now.month >= 8 else now.year - 1


def _week(season: int, seasontype: int, week: int) -> list[dict]:
    r = requests.get(ESPN, params={"dates": season, "seasontype": seasontype, "week": week, "groups": 80, "limit": 250}, timeout=20)
    r.raise_for_status()
    return r.json().get("events", [])


def results(cache: Path) -> pd.DataFrame:
    """Finished games in the shape the board's grader reads. Dates are the start minus five hours, as saved."""
    g = pd.read_csv(Path(cache) / GAMES_FILE)
    g["margin_home"], g["total_points"] = g["home_score"] - g["away_score"], g["home_score"] + g["away_score"]
    g["home_win"] = (g["margin_home"] > 0).astype(int)
    return g


def _event_row(e: dict) -> dict:
    c = e["competitions"][0]
    t = {x["homeAway"]: x for x in c["competitors"]}
    team = lambda side: t[side]["team"]  # noqa: E731
    return {"espn_id": str(e["id"]), "start_utc": e["date"], "final": e["status"]["type"]["name"] == "STATUS_FINAL",
            "home_team": str(team("home").get("abbreviation") or team("home")["id"]).upper(), "away_team": str(team("away").get("abbreviation") or team("away")["id"]).upper(),
            "home_name": team("home").get("location"), "away_name": team("away").get("location"),
            "home_mascot": team("home").get("name"), "away_mascot": team("away").get("name"),
            "home_score": float(t["home"].get("score") or 0), "away_score": float(t["away"].get("score") or 0), "neutral_site": int(bool(c.get("neutralSite")))}


def fetch_games(season: int, weeks: list[tuple[int, int]]) -> pd.DataFrame:
    rows = []
    for seasontype, week in weeks:
        for e in _week(season, seasontype, week):
            r = _event_row(e)
            if r["final"]:
                day = (pd.Timestamp(r["start_utc"]) - pd.Timedelta(hours=5)).date().isoformat()
                rows.append({"game_id": f"{season}_{seasontype}_{week}_{r['espn_id']}", "season": season, "game_date": day, **{k: r[k] for k in NEED[3:]}})
        time.sleep(0.2)
    return pd.DataFrame(rows, columns=NEED)


ALL_WEEKS = [(2, w) for w in range(1, 17)] + [(3, 1)]


def refresh_games(cache: Path, now: datetime, max_age_hours: float = 6.0) -> pd.DataFrame:
    """The board's own copy of finished games. Built once, then only recent weeks are re-read."""
    path = Path(cache) / GAMES_FILE
    season = _season(now)
    if not path.exists():
        parts = [fetch_games(s, ALL_WEEKS) for s in range(season - 4, season + 1)]
    elif time.time() - path.stat().st_mtime > max_age_hours * 3600:
        parts = [pd.read_csv(path, dtype={"game_id": str}), fetch_games(season, [(2, 14), (2, 15), (2, 16), (3, 1)])]
    else:
        return load_games(path)
    g = pd.concat(parts, ignore_index=True)
    g["espn"] = g["game_id"].str.rsplit("_", n=1).str[-1]
    g = g.drop_duplicates("espn", keep="last").drop(columns="espn").sort_values(["game_date", "game_id"])
    tmp = path.with_suffix(".tmp")
    g.to_csv(tmp, index=False)
    tmp.replace(path)
    return load_games(path)


def _key(text: object) -> str:
    return re.sub(r"[^a-z]", "", str(text or "").lower())


def _alike(a: str, b: str) -> bool:
    """Mascots match when equal or one contains the other ("rebels" and "runninrebels")."""
    return bool(a) and bool(b) and (a == b or (len(min(a, b, key=len)) >= 5 and (a in b or b in a)))


def _same_teams(ours: list[str], s: dict) -> bool:
    h, a = _key(s["home_mascot"]), _key(s["away_mascot"])
    return (_alike(ours[0], a) and _alike(ours[1], h)) != (_alike(ours[0], h) and _alike(ours[1], a))  # exactly one way round


class Lines:
    """Spread and total chances from the forecast's own normal spread. Same interface as the other sports' model."""

    def __init__(self) -> None:
        self.margin_sd, self.total_sd = 16.0, 17.0

    def cover_prob(self, margin: float, p_home: float, home_line: float) -> float:
        return float(norm.cdf((margin + home_line) / self.margin_sd))

    def over_prob(self, total: float, line: float) -> float:
        return float(norm.cdf((total - line) / self.total_sd))


PINNACLE_LEAGUE = 880  # "NCAA" football on Pinnacle's public guest feed
PINNACLE_TTL = 120
# Pinnacle's spelling -> ESPN's, for the schools the two name differently.
PINNACLE_NAMES = {"appalachianstate": "appstate", "middletennesseestate": "middletennessee", "ullafayette": "louisiana", "centralflorida": "ucf",
                  "miamiohio": "miamioh", "miamiflorida": "miami", "mississippi": "olemiss", "southernmississippi": "southernmiss", "hawaii": "hawaii",
                  "connecticut": "uconn", "massachusetts": "umass", "louisianamonroe": "ulmonroe", "ulmonroe": "ulmonroe", "floridainternational": "fiu",
                  "texassanantonio": "utsa", "texaselpaso": "utep", "southernmethodist": "smu", "brighamyoung": "byu", "texaschristian": "tcu", "sanjosestate": "sanjosestate"}


def fetch_pinnacle(cache: Path) -> tuple[dict | None, str]:
    """Pinnacle's open college football prices. Public read, no key; kept on disk for two minutes."""
    from betting_analyst.sharp_consensus import PINNACLE_ARCADIA_BASE_URL as base

    path, now = Path(cache) / "pinnacle_direct_ncaaf.json", time.time()
    old = None
    try:
        old = json.loads(path.read_text())
        if now - float(old["fetched_epoch"]) <= PINNACLE_TTL:
            return old, f"pinnacle_direct_cache {int(now - old['fetched_epoch'])}s old"
    except Exception:
        old = None
    try:
        head = {"User-Agent": "Mozilla/5.0 (compatible; betting-analyst-quant/1.0)", "Accept": "application/json"}
        got = []
        for part in ("matchups", "markets/straight"):
            r = requests.get(f"{base}/leagues/{PINNACLE_LEAGUE}/{part}", headers=head, timeout=10)
            r.raise_for_status()
            got.append(r.json())
        if not all(isinstance(x, list) for x in got):
            raise ValueError("unexpected Pinnacle payload")
        raw = {"sport": "NCAAF", "fetched_epoch": now, "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "matchups": got[0], "markets": got[1]}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(raw))
        tmp.replace(path)
        return raw, "pinnacle_direct_live"
    except Exception:
        return None, "pinnacle_direct_error"  # an old price is worse than no price: rows then show no fair price


def pinnacle_prices(raw: dict | None, sched: list[dict]) -> dict:
    """Pinnacle prices keyed by ESPN team codes (away, home as Pinnacle lists them).

    A Pinnacle game is used only when it kicks off within 90 minutes of exactly one scheduled game and at
    least one school name is the same, with the other not naming a different scheduled team.
    """
    from betting_analyst.sharp_consensus import parse_pinnacle_direct_to_consensus

    if not raw:
        return {}
    name = lambda v: PINNACLE_NAMES.get(_key(v), _key(v))  # noqa: E731
    everyone = {_key(s[k]) for s in sched for k in ("home_name", "away_name")}
    by_game: dict[int, list] = {}
    for mk in raw.get("markets") or []:
        if isinstance(mk, dict) and mk.get("matchupId") is not None:
            by_game.setdefault(int(mk["matchupId"]), []).append(mk)
    out = {}
    for mu in raw.get("matchups") or []:
        if not isinstance(mu, dict) or mu.get("type") != "matchup" or mu.get("parentId") is not None or mu.get("isLive") or len(mu.get("participants") or []) != 2:
            continue
        try:
            t0 = pd.Timestamp(mu["startTime"])
            side = {str(p["alignment"]).lower(): name(p["name"]) for p in mu["participants"]}
        except Exception:
            continue
        if set(side) != {"home", "away"}:
            continue
        hits = []
        for g in sched:
            if abs((pd.Timestamp(g["start_utc"]) - t0).total_seconds()) > 5400:
                continue
            ours = {_key(g["home_name"]): g["home_team"], _key(g["away_name"]): g["away_team"]}
            same = [k for k in side.values() if k in ours]
            strangers = [k for k in side.values() if k not in ours and k in everyone]
            if len(ours) == 2 and same and not strangers and len(set(same)) == len(same):
                hits.append((g, ours, same))
        if len(hits) != 1:
            continue
        g, ours, same = hits[0]
        code = {}
        for where, k in side.items():
            code[where] = ours[k] if k in ours else next(v for kk, v in ours.items() if kk != same[0])
        if code["home"] == code["away"]:
            continue
        renamed = dict(mu, participants=[dict(p, name=code[str(p["alignment"]).lower()]) for p in mu["participants"]])
        rec = list(parse_pinnacle_direct_to_consensus([renamed], by_game.get(int(mu["id"]), []), "NCAAF", fetched_utc=raw.get("fetched_utc")).values())
        if len(rec) == 1:
            out[(code["away"], code["home"])] = rec[0]
    return out


def scan(cache: Path, now: datetime, rows_for, main_lines) -> dict:
    """Price every open Polymarket college football game. `rows_for` and `main_lines` are the board's own."""
    from polymarket_us import PolymarketUS

    from betting_analyst import pm_us_paper as paper

    games = refresh_games(cache, now)
    _, filt = forecasts(games, params())
    season = _season(now)
    played = pd.concat([games.loc[games["season"] == season, "home_team"], games.loc[games["season"] == season, "away_team"]]).value_counts()
    sched = [_event_row(e) for e in _week(season, 3, 1)]
    raw, source = fetch_pinnacle(cache)
    sharp = pinnacle_prices(raw, [s for s in sched if not s["final"]])
    listed = requests.get("https://gateway.polymarket.us/v1/events", params={"series_id": PM_SERIES, "active": "true", "closed": "false", "limit": 100}, timeout=20).json().get("events", [])
    horizon = now + timedelta(hours=HORIZON_HOURS)
    quotes_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    client, out, unmatched, model = PolymarketUS(), [], [], Lines()
    for ev in sorted(listed, key=lambda e: str(e.get("startTime"))):
        slug, start = str(ev.get("slug") or ""), str(ev.get("startTime") or "")
        if not re.search(r"-\d{4}-\d{2}-\d{2}$", slug) or not start or not (now < datetime.fromisoformat(start.replace("Z", "+00:00")) <= horizon):
            continue
        teams = ev.get("teams") or []
        if len(teams) != 2:
            continue
        # Same kickoff and both mascots: a wrong game can never be matched to a price.
        t0 = pd.Timestamp(start)
        ours = [_key(t.get("alias")) for t in teams]
        hit = [s for s in sched if abs((pd.Timestamp(s["start_utc"]) - t0).total_seconds()) <= 5400 and _same_teams(ours, s)]
        if len(hit) != 1:
            unmatched.append(str(ev.get("title")))
            continue
        g = hit[0]
        thin = [t for t in (g["home_team"], g["away_team"]) if int(played.get(t, 0)) < MIN_SEASON_GAMES]
        if thin:
            unmatched.append(f"{ev.get('title')} (too few games on record for {', '.join(thin)})")
            continue
        # Polymarket's first team is its YES side; the board calls that side "away".
        first_is_away = _alike(ours[0], _key(g["away_mascot"])) and not _alike(ours[0], _key(g["home_mascot"]))
        fc = project(filt, g["home_team"], g["away_team"], bool(g["neutral_site"]))
        if not first_is_away:  # turn the forecast around so "home" is Polymarket's second team
            fc = fc | {"p_home": 1 - fc["p_home"], "margin": -fc["margin"]}
        away, home = (g["away_team"], g["home_team"]) if first_is_away else (g["home_team"], g["away_team"])
        full = client.events.retrieve_by_slug(slug).get("event", {})
        model.margin_sd, model.total_sd = fc["margin_sd"], fc["total_sd"]
        markets = [r for m in main_lines(paper.parse_pm_us_event_markets(full, "NCAAF", away, home)) for r in rows_for(m, fc, model, sharp, "NCAAF")]
        out.append({"sport": "NCAAF", "start_utc": start, "away": away, "home": home, "neutral": bool(g["neutral_site"]), "version": VERSION,
                    "p_home": round(fc["p_home"], 4), "margin": round(fc["margin"], 2), "total": round(fc["total"], 2), "markets": markets, "quotes_utc": quotes_at,
                    "title": str(ev.get("title"))})
    return {"games": out, "unmatched": unmatched, "pinnacle": source, "quotes_utc": quotes_at, "version": VERSION,
            "data_through": str(games["game_date"].max().date()), "pinnacle_games": len(sharp)}


if __name__ == "__main__":
    if sys.argv[1] == "build":  # download the game history into <cache dir>
        print(len(refresh_games(Path(sys.argv[2]), datetime.now(timezone.utc))), "games")
    else:
        games = load_games(sys.argv[2])
        if len(sys.argv) > 3:
            games = with_lines(games, sys.argv[3])
        print(json.dumps({"tune": tune, "test": test, "anchor": anchor_test}[sys.argv[1]](games), indent=1))
