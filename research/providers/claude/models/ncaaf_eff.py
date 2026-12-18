"""College football projection from box scores: efficiency ratings and quarterback continuity.

The first model (ncaaf.py) rates teams on final scores only. This one adds what happened inside the
games, all from ESPN's public game summaries:

- success rate, yards per play, points per drive and explosive-play rate, each turned into
  opponent-adjusted team ratings with the same filter the points ratings use (garbage time left out
  of success rate);
- quarterback continuity: how much of the team's passing this season was thrown by the passer who led
  the previous game, and how many career attempts he has;
- turnover margin so far, which is mostly luck and should be discounted.

A ridge regression then combines these with the points-only projection. It is refitted before each
test season on earlier seasons only, so every forecast uses only games played before it.

    PYTHONPATH=.:src python -m research.providers.claude.models.ncaaf_eff test <games.csv> <box.jsonl> [odds.jsonl]

Box scores and odds stay outside the public repository.

Result, 2025-26 (1,839 games, run twice: the second run only widened tuning ranges chosen on 2022-24):
average margin miss 12.65 points against 12.74 for the points-only model and 11.81 for the closing
line; log loss 0.4893 against 0.4921 (difference -0.0028, 95% interval -0.0078 to +0.0027, so not a
proven gain); spread picks 48.5% against a 52.4% break-even. Next to the closing moneyline it still
earns no weight. It is therefore NOT wired into the live board.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from research.providers.claude.models import ncaaf as N
from research.providers.claude.models.ratings import RatingParams, rating_nll, run_ratings

STATS = ("sr", "ypp", "ppd", "expl", "plays")
FEATURES = ["pts_margin", "sr", "ypp", "ppd", "expl", "qb_share", "qb_career", "to_margin"]
TOTAL_FEATURES = ["pts_total", "sr_t", "ypp_t", "ppd_t", "plays_t"]
FIRST_FIT_SEASON = 2023  # 2022 only warms the ratings up
ALPHAS = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
GRID = list(itertools.product((0.6, 0.7, 0.8, 0.9, 1.0), (0.15, 0.25, 0.4, 0.55, 0.7, 0.9), (0.3, 0.5, 0.7, 0.9, 1.0)))  # noise, team spread, carry-over; in standard deviations of the stat


BOX_FILE = "claude_ncaaf_box.jsonl"
SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/college-football/summary"
SCRIM = ("rush", "pass", "sack", "interception", "fumble")

def num(v, i: int = 0) -> float | None:
    try:
        return float(str(v).replace("/", "-").split("-")[i])
    except Exception:
        return None

def extract(eid: str, d: dict) -> dict:
    out = {"espn_id": eid, "teams": {}}
    box = d.get("boxscore") or {}
    ids = {}
    for t in box.get("teams") or []:
        ab = str(t["team"].get("abbreviation") or t["team"]["id"]).upper(); ids[str(t["team"]["id"])] = ab
        s = {x["name"]: x.get("displayValue") for x in t.get("statistics") or []}
        out["teams"][ab] = {"side": t.get("homeAway"), "yards": num(s.get("totalYards")), "pass_yards": num(s.get("netPassingYards")), "pass_att": num(s.get("completionAttempts"), 1),
                            "pass_cmp": num(s.get("completionAttempts"), 0), "rush_yards": num(s.get("rushingYards")), "rush_att": num(s.get("rushingAttempts")), "first_downs": num(s.get("firstDowns")),
                            "third_conv": num(s.get("thirdDownEff"), 0), "third_att": num(s.get("thirdDownEff"), 1), "turnovers": num(s.get("turnovers")), "fumbles_lost": num(s.get("fumblesLost")),
                            "ints": num(s.get("interceptions")), "pen_yards": num(s.get("totalPenaltiesYards"), 1)}
    for t in box.get("players") or []:
        ab = ids.get(str(t["team"]["id"]))
        for cat in t.get("statistics") or []:
            if cat.get("name") == "passing" and ab in out["teams"]:
                qbs = []
                for a in cat.get("athletes") or []:
                    st = dict(zip(cat.get("labels") or [], a.get("stats") or []))
                    qbs.append({"id": str(a["athlete"].get("id")), "name": a["athlete"].get("displayName"), "att": num(st.get("C/ATT"), 1), "yds": num(st.get("YDS")), "int": num(st.get("INT")), "td": num(st.get("TD"))})
                out["teams"][ab]["qbs"] = qbs
    agg = {ab: {"drives": 0, "drive_pts": 0, "plays": 0, "succ": 0, "expl": 0, "play_yards": 0.0, "close_plays": 0, "close_succ": 0, "close_yards": 0.0} for ab in out["teams"]}
    for dr in (d.get("drives") or {}).get("previous") or []:
        ab = ids.get(str((dr.get("team") or {}).get("id")))
        if ab not in agg: continue
        a = agg[ab]; a["drives"] += 1
        res = str(dr.get("result") or "").upper()
        a["drive_pts"] += 7 if res == "TD" else 3 if res == "FG" else 0
        for p in dr.get("plays") or []:
            typ = str((p.get("type") or {}).get("text") or "").lower()
            st = p.get("start") or {}
            down, dist, y = st.get("down"), st.get("distance"), p.get("statYardage")
            if not any(k in typ for k in SCRIM) or not down or down < 1 or dist is None or y is None or "kickoff" in typ or "punt" in typ or "field goal" in typ: continue
            need = dist * (0.5 if down == 1 else 0.7 if down == 2 else 1.0)
            turnover = "intercept" in typ or ("fumble" in typ and "lost" in typ) or bool(p.get("isTurnover"))
            ok = (y >= need) and not turnover
            a["plays"] += 1; a["succ"] += ok; a["expl"] += y >= 20; a["play_yards"] += y
            hs, as_ = p.get("homeScore") or 0, p.get("awayScore") or 0
            if abs(hs - as_) <= (38 if (p.get("period") or {}).get("number", 1) <= 2 else 28 if (p.get("period") or {}).get("number") == 3 else 22):
                a["close_plays"] += 1; a["close_succ"] += ok; a["close_yards"] += y
    for ab, a in agg.items(): out["teams"][ab].update(a)
    return out


def refresh_box(cache: Path, games: pd.DataFrame, limit: int = 120, budget_seconds: float = 90.0) -> dict[str, dict]:
    """Add box scores for games not yet on disk, newest first, a bounded number per call.

    The first fill takes many calls; until coverage is high enough the caller keeps the points-only model.
    """
    import requests

    path = Path(cache) / BOX_FILE
    have = set()
    if path.exists():
        have = {json.loads(line)["espn_id"] for line in path.read_text().splitlines() if line.strip()}
    ids = games.sort_values("game_date", ascending=False)["game_id"].astype(str).str.rsplit("_", n=1).str[-1]
    todo, t0 = [i for i in ids if i not in have][:limit], time.time()
    if todo:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as fh:
            for eid in todo:
                if time.time() - t0 > budget_seconds:
                    break
                try:
                    r = requests.get(SUMMARY, params={"event": eid}, timeout=15)
                    rec = extract(eid, r.json()) if r.status_code == 200 else ({"espn_id": eid, "teams": {}, "missing": True} if r.status_code == 404 else None)
                except Exception:
                    rec = None
                if rec:
                    fh.write(json.dumps(rec) + "\n")
                time.sleep(0.15)
    return load_box(path) if path.exists() else {}


def load_box(path: str | Path) -> dict[str, dict]:
    out = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r.get("teams"):
            out[str(r["espn_id"])] = r["teams"]
    return out


def _stat(t: dict) -> dict:
    plays = t.get("plays") or 0
    att = (t.get("pass_att") or 0) + (t.get("rush_att") or 0)
    close = t.get("close_plays") or 0
    return {"sr": t["close_succ"] / close if close >= 20 else (t["succ"] / plays if plays >= 30 else np.nan),
            "ypp": t["play_yards"] / plays if plays >= 30 else (t["yards"] / att if att >= 30 and t.get("yards") is not None else np.nan),
            "ppd": t["drive_pts"] / t["drives"] if (t.get("drives") or 0) >= 5 else np.nan,
            "expl": t["expl"] / plays if plays >= 30 else np.nan,
            "plays": float(plays) if plays >= 30 else (float(att) if att >= 30 else np.nan),
            "to": t.get("turnovers") if t.get("turnovers") is not None else np.nan}


def with_box(games: pd.DataFrame, box: dict[str, dict]) -> pd.DataFrame:
    """Attach each side's in-game numbers and leading passer. These are results: only ever used for later games."""
    rows = []
    for gid, home, away in zip(games["game_id"].astype(str).str.rsplit("_", n=1).str[-1], games["home_team"], games["away_team"]):
        teams, row = box.get(gid) or {}, {}
        for side, name in (("h", home), ("a", away)):
            t = teams.get(str(name))
            s = _stat(t) if t else {k: np.nan for k in (*STATS, "to")}
            row |= {f"{side}_{k}": v for k, v in s.items()}
            qbs = sorted((t or {}).get("qbs") or [], key=lambda q: -(q.get("att") or 0))
            row[f"{side}_qb"] = qbs[0]["id"] if qbs and (qbs[0].get("att") or 0) >= 5 else None
            row[f"{side}_qb_att"] = {q["id"]: float(q.get("att") or 0) for q in qbs}
        rows.append(row)
    return pd.concat([games.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def _scale(g: pd.DataFrame, fit_seasons) -> dict[str, tuple[float, float]]:
    d = g[g["season"].isin(fit_seasons)]
    return {k: (float(np.nanmean(np.r_[d[f"h_{k}"], d[f"a_{k}"]])), float(np.nanstd(np.r_[d[f"h_{k}"], d[f"a_{k}"]]))) for k in STATS}


def tune_stats(g: pd.DataFrame) -> dict:
    """Pick each efficiency rating's scales on the development seasons only."""
    dev = g[g["season"].isin(N.DEV_SEASONS)].reset_index(drop=True)
    scale, score_from, out = _scale(g, N.DEV_SEASONS), int((dev["season"] > N.DEV_SEASONS[0]).to_numpy().argmax()), {}
    for k in STATS:
        z = dev.assign(zh=(dev[f"h_{k}"] - scale[k][0]) / scale[k][1], za=(dev[f"a_{k}"] - scale[k][0]) / scale[k][1])
        best = None
        for noise, sd_team, keep in GRID:
            p = RatingParams(noise=noise, corr=0.0, sd_team=sd_team, drift=0.0, keep=keep, home_edge=0.0)
            pred, _ = run_ratings(z, p, ("zh", "za"), base=0.0)
            nll = rating_nll(pred, z, ("zh", "za"), slice(score_from, None))
            if best is None or nll < best[0]:
                best = (nll, {"noise": noise, "sd_team": sd_team, "keep": keep})
        out[k] = {"mean": scale[k][0], "sd": scale[k][1], **best[1], "dev_nll": round(best[0], 5)}
    return out


def features(g: pd.DataFrame, stat_params: dict) -> pd.DataFrame:
    """Pre-game features for every row. Nothing from a game is used for that game or any earlier one."""
    pts, _ = N.forecasts(g, N.params())
    f = pd.DataFrame({"pts_margin": pts["margin"], "pts_total": pts["total"]}, index=g.index)
    for k in STATS:
        sp = stat_params[k]
        z = g.assign(zh=(g[f"h_{k}"] - sp["mean"]) / sp["sd"], za=(g[f"a_{k}"] - sp["mean"]) / sp["sd"])
        pred, _ = run_ratings(z, RatingParams(noise=sp["noise"], corr=0.0, sd_team=sp["sd_team"], drift=0.0, keep=sp["keep"], home_edge=0.0), ("zh", "za"), base=0.0)
        f[k], f[f"{k}_t"] = pred["margin"], pred["total"]
    # quarterback continuity and turnover margin, walked forward one date at a time
    season_att: dict[tuple, dict[str, float]] = {}
    career: dict[str, float] = {}
    last_qb: dict[tuple, str | None] = {}
    to_sum: dict[tuple, list[float]] = {}
    cols = {c: np.full(len(g), np.nan) for c in ("h_share", "a_share", "h_career", "a_career", "h_to", "a_to")}
    days = g["game_date"].to_numpy()
    start = 0
    while start < len(g):
        stop = start
        while stop < len(g) and days[stop] == days[start]:
            stop += 1
        block = g.iloc[start:stop]
        for i, r in zip(range(start, stop), block.itertuples()):
            for side, team in (("h", r.home_team), ("a", r.away_team)):
                key = (r.season, team)
                qb, att = last_qb.get(key), season_att.get(key) or {}
                if qb and sum(att.values()) > 0:
                    cols[f"{side}_share"][i] = att.get(qb, 0.0) / sum(att.values())
                    cols[f"{side}_career"][i] = np.log1p(career.get(qb, 0.0))
                if key in to_sum:
                    cols[f"{side}_to"][i] = to_sum[key][0] / to_sum[key][1]
        for r in block.itertuples():
            for side, other, team in (("h", "a", r.home_team), ("a", "h", r.away_team)):
                key = (r.season, team)
                att = getattr(r, f"{side}_qb_att") or {}
                for q, n in att.items():
                    season_att.setdefault(key, {})[q] = season_att.get(key, {}).get(q, 0.0) + n
                    career[q] = career.get(q, 0.0) + n
                if getattr(r, f"{side}_qb"):
                    last_qb[key] = getattr(r, f"{side}_qb")
                mine, theirs = getattr(r, f"{side}_to"), getattr(r, f"{other}_to")
                if np.isfinite(mine) and np.isfinite(theirs):
                    s = to_sum.setdefault(key, [0.0, 0.0])
                    s[0] += theirs - mine
                    s[1] += 1.0
        start = stop
    f["qb_share"] = cols["h_share"] - cols["a_share"]
    f["qb_career"] = cols["h_career"] - cols["a_career"]
    f["to_margin"] = cols["h_to"] - cols["a_to"]
    return f.fillna(0.0)  # a missing difference means "no information": neither side favoured


def _ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    pen = alpha * np.eye(Z.shape[1])
    pen[0, 0] = 0.0
    return np.linalg.solve(Z.T @ Z + pen, Z.T @ y), mu, sd


def _apply(model, X: np.ndarray) -> np.ndarray:
    beta, mu, sd = model
    return np.c_[np.ones(len(X)), (X - mu) / sd] @ beta


def _fit(f: pd.DataFrame, y: np.ndarray, season: np.ndarray, names: list[str], train: np.ndarray) -> dict:
    """Ridge strength by leaving one training season out; the spread of errors comes from those held-out seasons too."""
    X, seasons = f[names].to_numpy(), sorted(set(season[train]))
    best = None
    for alpha in ALPHAS:
        err = np.concatenate([y[train & (season == s)] - _apply(_ridge(X[train & (season != s)], y[train & (season != s)], alpha), X[train & (season == s)]) for s in seasons]) if len(seasons) > 1 else y[train] - _apply(_ridge(X[train], y[train], alpha), X[train])
        rmse = float(np.sqrt(np.mean(err**2)))
        if best is None or rmse < best[0]:
            best = (rmse, alpha)
    return {"model": _ridge(X[train], y[train], best[1]), "alpha": best[1], "sd": best[0], "names": names}


def forecasts(g: pd.DataFrame, stat_params: dict, seasons=None) -> tuple[pd.DataFrame, dict]:
    """Walk-forward projections: each season is forecast by a fit on the seasons before it."""
    f = features(g, stat_params)
    season = g["season"].to_numpy()
    margin, total = (g["home_score"] - g["away_score"]).to_numpy(float), (g["home_score"] + g["away_score"]).to_numpy(float)
    played = np.isfinite(margin)
    out = pd.DataFrame(index=g.index, columns=["margin", "total", "margin_sd", "total_sd"], dtype=float)
    fits = {}
    for s in (seasons or sorted(set(season[season > FIRST_FIT_SEASON]))):
        train = played & (season >= FIRST_FIT_SEASON) & (season < s)
        fm, ft = _fit(f, margin, season, FEATURES, train), _fit(f, total, season, TOTAL_FEATURES, train)
        rows = season == s
        out.loc[rows, "margin"], out.loc[rows, "total"] = _apply(fm["model"], f.loc[rows, FEATURES].to_numpy()), _apply(ft["model"], f.loc[rows, TOTAL_FEATURES].to_numpy())
        out.loc[rows, "margin_sd"], out.loc[rows, "total_sd"] = fm["sd"], ft["sd"]
        fits[int(s)] = {"margin": fm, "total": ft}
    out["p_home"] = norm.cdf(out["margin"] / out["margin_sd"])
    return out, {"fits": fits, "features": f}


def test(g: pd.DataFrame, stat_params: dict) -> dict:
    """Side by side on the same games: points-only model, this model, and the closing line."""
    new, info = forecasts(g, stat_params)
    old, _ = N.forecasts(g, N.params())
    t = g[g["season"].isin(N.TEST_SEASONS) & (g["home_score"] != g["away_score"])]
    y = (t["home_score"] > t["away_score"]).to_numpy(float)
    m = (t["home_score"] - t["away_score"]).to_numpy(float)
    tot = (t["home_score"] + t["away_score"]).to_numpy(float)
    weeks = (t["game_date"].dt.isocalendar().year.astype(int) * 100 + t["game_date"].dt.isocalendar().week.astype(int)).to_numpy()
    n, o = new.loc[t.index], old.loc[t.index]
    res = {"seasons": list(N.TEST_SEASONS), "games": int(len(t)),
           "points_only": {"log_loss": round(float(N._ll(o["p_home"].to_numpy(), y).mean()), 4), "margin_mae": round(float(np.abs(m - o["margin"]).mean()), 2), "total_mae": round(float(np.abs(tot - o["total"]).mean()), 2)},
           "box_score": {"log_loss": round(float(N._ll(n["p_home"].to_numpy(), y).mean()), 4), "margin_mae": round(float(np.abs(m - n["margin"]).mean()), 2), "total_mae": round(float(np.abs(tot - n["total"]).mean()), 2),
                         "margin_error_sd": round(float(np.sqrt(np.mean((m - n["margin"]) ** 2))), 2), "margin_sd_used": round(float(n["margin_sd"].mean()), 2)}}
    d = N._ll(n["p_home"].to_numpy(), y) - N._ll(o["p_home"].to_numpy(), y)
    res["box_minus_points_log_loss"] = {"diff": round(float(d.mean()), 4), "ci95": N._boot(d, weeks)}
    res["weights"] = {int(s): {"alpha": v["margin"]["alpha"], **{k: round(float(b), 3) for k, b in zip(FEATURES, v["margin"]["model"][0][1:])}} for s, v in info["fits"].items()}
    if "market_spread_home" in g.columns:
        has = t["market_spread_home"].notna().to_numpy()
        line, mm = t["market_spread_home"].to_numpy()[has], m[has]
        res["vs_closing_spread"] = {"games": int(has.sum()), "line_margin_mae": round(float(np.abs(mm + line).mean()), 2), "box_margin_mae": round(float(np.abs(mm - n["margin"].to_numpy()[has]).mean()), 2),
                                    "points_margin_mae": round(float(np.abs(mm - o["margin"].to_numpy()[has]).mean()), 2)}
        pick_home = (n["margin"].to_numpy()[has] + line) > 0
        result = mm + line
        live = (np.abs(n["margin"].to_numpy()[has] + line) >= 1.0) & (result != 0)
        won = np.where(pick_home, result > 0, result < 0)[live]
        res["vs_closing_spread"] |= {"spread_picks": int(live.sum()), "spread_win_rate": round(float(won.mean()), 4),
                                     "spread_win_rate_ci95": [round(v + float(won.mean()), 4) for v in N._boot(won - won.mean(), weeks[has][live])], "break_even": 0.5238}
        big = live & (np.abs(n["margin"].to_numpy()[has] + line) >= 4.0)
        wonb = np.where(pick_home, result > 0, result < 0)[big]
        res["vs_closing_spread"] |= {"picks_4pts_off": int(big.sum()), "win_rate_4pts_off": round(float(wonb.mean()), 4) if big.sum() else None}
    if "market_p_home" in g.columns:
        blends = {}
        for fit_s, test_s in ((2025, 2026),):
            a, b = t[(t["season"] == fit_s) & t["market_p_home"].notna()], t[(t["season"] == test_s) & t["market_p_home"].notna()]
            ya, yb = (a["home_score"] > a["away_score"]).to_numpy(float), (b["home_score"] > b["away_score"]).to_numpy(float)
            grid = [round(w, 2) for w in np.arange(0.0, 1.0001, 0.05)]
            curve = {w: float(N._ll(N._blend(new.loc[a.index, "p_home"].to_numpy(), a["market_p_home"].to_numpy(), w), ya).mean()) for w in grid}
            w = min(curve, key=curve.get)
            wk = (b["game_date"].dt.isocalendar().year.astype(int) * 100 + b["game_date"].dt.isocalendar().week.astype(int)).to_numpy()
            base = N._ll(b["market_p_home"].to_numpy(), yb)
            for name, ww in (("fitted", w), ("tenth", 0.1), ("model_alone", 1.0)):
                dd = N._ll(N._blend(new.loc[b.index, "p_home"].to_numpy(), b["market_p_home"].to_numpy(), ww), yb) - base
                blends[name] = {"weight": ww, "blend_minus_market": round(float(dd.mean()), 5), "ci95": N._boot(dd, wk)}
            blends |= {"fit_games": int(len(a)), "test_games": int(len(b)), "market_log_loss": round(float(base.mean()), 4)}
        res["next_to_closing_moneyline"] = blends
    return res


if __name__ == "__main__":
    games = N.load_games(sys.argv[2])
    if len(sys.argv) > 4:
        games = N.with_lines(games, sys.argv[4])
    g = with_box(games, load_box(sys.argv[3]))
    sp = tune_stats(g)
    print(json.dumps(sp if sys.argv[1] == "tune" else test(g, sp) | {"stat_params": sp, "box_coverage": round(float(g["h_sr"].notna().mean()), 3)}, indent=1))
