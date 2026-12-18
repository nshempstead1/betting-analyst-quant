"""Price upcoming games with claude_v1 and compare with Pinnacle. Read-only research output.

Uses the recorded Pinnacle tape for the schedule and prices, and the platform's own code for
live pre-game rows, so live inputs are built the same way as training inputs. It places no
orders and writes only to its output folder.

    PYTHONPATH=.:src python -m research.providers.claude.models.price --cache <dir> --tape <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import norm

import betting_analyst.pm_us_paper as paper
from betting_analyst import model_lab
from betting_analyst.ev_scanner import TEAM_NAME_TO_ABBR
from betting_analyst.model_lab import derive_sport_features
from betting_analyst.ncaab_data import _norm_key, build_team_matcher
from research.providers.claude.models.game_model import FEATURE_CONFIG, ClaudeGameModel
from research.providers.claude.models import nfl_injuries
from research.providers.claude.models.lines import coverage, no_vig
from research.providers.claude.models.tune_ratings import load_games

EASTERN = ZoneInfo("America/New_York")
SPORTS = ("NFL", "NBA", "NHL", "NCAAB")
# Pinnacle spellings the platform's own alias table does not cover.
COLLEGE_NAMES = {
    "Albany NY": "UAlbany", "Arkansas Little Rock": "Little Rock", "Cal Poly SLO": "Cal Poly", "Central Florida": "UCF",
    "Charlotte U": "Charlotte", "East Tenn State": "East Tennessee St.", "Long Island": "Long Island University",
    "MD Eastern Shore": "Maryland Eastern Shore", "Miami Florida": "Miami", "Miami Ohio": "Miami OH",
    "Middle Tennessee State": "Middle Tennessee", "NC Asheville": "UNC Asheville", "NC Greensboro": "UNC Greensboro",
    "Queens": "Queens University", "St. Joseph's": "Saint Joseph's", "St. Peter's": "Saint Peter's",
    "UL - Lafayette": "Louisiana", "USC Upstate": "South Carolina Upstate", "Wisc Milwaukee": "Milwaukee",
    # Polymarket US spellings.
    "FDU": "Fairleigh Dickinson", "FSU": "Florida St.", "Grambling State": "Grambling", "LIU": "Long Island University",
    "Louisiana-Monroe": "UL Monroe", "Miami (FL)": "Miami", "Miami (OH)": "Miami OH", "NAU": "Northern Arizona", "San Jose State": "San José St.",
}


class _Row(Exception):
    pass


class _RowCatcher:
    """Stands in for the current model so the platform hands over the live pre-game row."""

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        raise _Row(frame)


def name_resolver(sport: str, known: set[str]):
    if sport == "NCAAB":
        table = build_team_matcher(sorted(known))
        # Exact match only: a guessed college team is worse than a skipped game.
        table |= {k.lower(): v for k, v in COLLEGE_NAMES.items() if v in known}
        return lambda n: table.get(n.lower().strip()) or table.get(_norm_key(n))
    table = TEAM_NAME_TO_ABBR[sport]

    def resolve(name: str) -> str | None:
        low = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower().strip()
        code = table.get(low)
        return code if code in known else None

    return resolve


def latest_capture(tape: Path, sport: str) -> dict:
    files = sorted((tape / "pinnacle").glob(f"*/{sport.lower()}.jsonl"))
    return json.loads(files[-1].read_text().splitlines()[-1])


def market_for(capture: dict, gid: int) -> dict:
    out: dict = {}
    for m in capture["markets_p0"]:
        if m.get("matchupId") != gid or m.get("status") != "open" or m.get("isAlternate"):
            continue
        by = {p.get("designation"): p for p in m["prices"]}
        if m["type"] == "moneyline" and {"home", "away"} <= by.keys():
            out["home_prob"] = no_vig(by["home"]["price"], by["away"]["price"])
        elif m["type"] == "spread" and {"home", "away"} <= by.keys():
            out["spread"] = float(by["home"]["points"])
            out["cover_prob"] = no_vig(by["home"]["price"], by["away"]["price"])
        elif m["type"] == "total" and {"over", "under"} <= by.keys():
            out["total"] = float(by["over"]["points"])
            out["over_prob"] = no_vig(by["over"]["price"], by["under"]["price"])
    return out


def fitted_model(sport: str, version: str, games: pd.DataFrame, cache: Path) -> ClaudeGameModel:
    """Fit once per data change. The saved copy is used only if the games, lines and code are identical."""
    here, key = Path(__file__).parent, hashlib.sha256(version.encode())
    key.update(pd.util.hash_pandas_object(games, index=False).to_numpy().tobytes())
    for f in (here / "game_model.py", here / "ratings.py", here / "tune_ratings.py", here / "lines.py", here / "rating_params.json", Path(model_lab.__file__)):
        key.update(f.read_bytes())
    path = Path(cache) / f"claude_fit_{sport.lower()}_{version}.pkl"
    try:
        saved_key, model = pickle.loads(path.read_bytes())
        if saved_key == key.hexdigest():
            return model
    except Exception:  # missing, half-written or from an older library: fit again
        pass
    model = ClaudeGameModel(sport, past_lines=version == "claude_v2")
    model.fit(model.prepare(games))
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps((key.hexdigest(), model)))
    tmp.replace(path)
    return model


class LivePricer:
    """The model fitted on every finished game, ready to project upcoming ones."""

    def __init__(self, sport: str, cache: Path, injuries: bool = True, version: str = "claude_v1") -> None:
        self.sport, self.cache = sport, cache
        self.games = load_games(sport, cache)
        # claude_v2 needs recent closing lines. Without them, use claude_v1 rather than stale ratings.
        self.version = version if coverage(self.games) >= 0.5 else "claude_v1"
        self.cfg = json.loads(Path(f"configs/models/{FEATURE_CONFIG[sport]}.json").read_text())
        self.cfg["external_anchors"] = {"kenpom_csv_path": "none", "auto_espn_bpi_fallback": False}
        paper.DEFAULT_CACHE_DIR = cache
        self.state = paper._build_latest_sport_state(self.games, sport, self.cfg)
        self.model = fitted_model(sport, self.version, self.games, cache)
        self.teams = set(self.state["snaps"])
        self.season = int(self.games["season"].iloc[-1])
        self.data_through = str(self.games["game_date"].iloc[-1])
        self.played = set(zip(self.games["game_date"].astype(str), self.games["home_team"], self.games["away_team"]))
        self.use_injuries = injuries and sport != "NCAAB"
        self.intel = paper.load_pregame_intel(sport, cache_dir=cache) if self.use_injuries else {}
        self.starters = None
        if self.use_injuries and sport == "NFL" and "week" in self.games.columns:
            try:
                self.starters = nfl_injuries.Live(cache, self.games, self.season)
            except Exception:
                self.starters = None  # the projection then keeps the platform's own injury points

    def project(self, away: str, home: str, start_utc: str, neutral: bool = False) -> dict | None:
        """Home-win probability, margin and total, or None if the game has already been played."""
        sport, model, state = self.sport, self.model, self.state
        day = datetime.fromisoformat(start_utc.replace("Z", "+00:00")).astimezone(EASTERN).date().isoformat()
        if (day, home, away) in self.played:
            return None
        ov = {}
        if self.use_injuries:
            rest = {t: paper._compute_schedule_fatigue(state["recent_dates"].get(t, []), pd.Timestamp(day))[0] for t in (home, away)}
            ov = paper.build_auto_game_override(sport, away, home, game_start_utc=start_utc, intel=self.intel, cache_dir=self.cache,
                                                home_rest=rest[home], away_rest=rest[away])
        try:
            paper._project_sport_matchup(sport, away, home, day, neutral, self.games, _RowCatcher(), state, self.cfg, [], [], game_override=ov)
            raise RuntimeError("platform did not request a prediction")
        except _Row as caught:
            row = caught.args[0]
        shift_h, shift_a = float(ov.get("home_score_adj_pts", 0.0)), float(ov.get("away_score_adj_pts", 0.0))
        out = self.starters.shift(home, away, start_utc) if self.starters else None
        if out:
            # Measured value of non-quarterbacks ruled out, in place of the platform's untested skill-player points.
            shift_h, shift_a = out["points"] / 2, -out["points"] / 2
        if sport == "NHL":
            # The model already has a goalie feature: set it to the expected starter instead of adding goals.
            shift_h = shift_a = 0.0
            for side in ("home", "away"):
                mix = ov.get(f"{side}_goalie_mixture")
                if mix:
                    row[f"{side}_goalie_gsax_pre"] = (1 - mix["backup_prob"]) * mix["starter_gsax"] + mix["backup_prob"] * mix["backup_gsax"]
        row = derive_sport_features(row, sport)
        hc, ac = (str(state["snaps"][t].get("conf")) for t in (home, away)) if sport == "NCAAB" else (None, None)
        for k, v in model.live_ratings(home, away, pd.Timestamp(day), self.season, neutral, hc, ac).items():
            row[k] = v
        p = model.predict(row).iloc[0]
        prob = float(norm.cdf(norm.ppf(p["p_home"]) + (shift_h - shift_a) / model.margin_sd))
        return {"p_home": round(prob, 4), "margin": round(float(p["margin"] + shift_h - shift_a), 2),
                "total": round(float(p["total"] + shift_h + shift_a), 2), "injury_shift": round(shift_h - shift_a, 2), **({"starters_out": out} if out else {})}


def price_sport(sport: str, cache: Path, tape: Path, horizon_days: float, injuries: bool = True) -> list[dict]:
    pricer = LivePricer(sport, cache, injuries)
    cap = latest_capture(tape, sport)
    asof = datetime.fromisoformat(cap["captured_utc"].replace("Z", "+00:00"))
    resolve = name_resolver(sport, pricer.teams)
    out, skipped = [], []
    for g in sorted(cap["matchups"], key=lambda g: g["startTime"]):
        start = datetime.fromisoformat(g["startTime"].replace("Z", "+00:00"))
        if g.get("isLive") or not asof < start <= asof + timedelta(days=horizon_days):
            continue
        names = {p["alignment"]: p["name"] for p in g["participants"]}
        home, away = resolve(names.get("home", "")), resolve(names.get("away", ""))
        if not home or not away:
            skipped.append(f"{names.get('away')} at {names.get('home')}")
            continue
        fc = pricer.project(away, home, g["startTime"])
        if fc is None:
            continue
        rec = {"sport": sport, "start_utc": g["startTime"], "away": away, "home": home, **fc}
        mkt = market_for(cap, g["id"])
        if "home_prob" in mkt:
            rec["pinnacle_p_home"] = round(mkt["home_prob"], 4)
        if "spread" in mkt:
            rec |= {"pinnacle_spread": mkt["spread"], "p_cover": round(pricer.model.cover_prob(fc["margin"], fc["p_home"], mkt["spread"]), 4), "pinnacle_p_cover": round(mkt["cover_prob"], 4)}
        if "total" in mkt:
            rec |= {"pinnacle_total": mkt["total"], "p_over": round(pricer.model.over_prob(fc["total"], mkt["total"]), 4), "pinnacle_p_over": round(mkt["over_prob"], 4)}
        out.append(rec | {"prices_utc": cap["captured_utc"], "data_through": pricer.data_through, "model": pricer.model.version})
    if skipped:
        print(f"{sport}: skipped {len(skipped)} games with unmatched team names: {', '.join(skipped[:8])}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--tape", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--no-injuries", action="store_true")
    ap.add_argument("sports", nargs="*", default=list(SPORTS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    rows = [r for s in a.sports for r in price_sport(s, a.cache, a.tape, a.days, not a.no_injuries)]
    path = a.out / f"prices_{stamp}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} games -> {path}")


if __name__ == "__main__":
    main()
