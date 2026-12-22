"""Free, strictly historical past-closing-line cache & ESPN incremental refresher.

Stores completed-game closing odds in `data/cache/past_close_odds_{sport}.jsonl`
to feed the zero-leakage `line` channel of the 3-Signal Sequential Covariance Kalman
filter (`ThreeSignalKalman`).

STRICT ZERO-LEAKAGE RULES:
1. Only COMPLETED games (finite `home_score` and `away_score`, `game_date < today_utc`)
   are ever fetched or attached.
2. In the Kalman filter, day `d` predictions are ALWAYS computed strictly BEFORE any
   day `d` closing line is ingested as an update — today's odds NEVER enter today's
   features.
3. NHL 3-way regulation moneylines (where `imp_h + imp_a < 0.99`) are strictly filtered
   out via `0.995 <= imp_h + imp_a <= 1.16` before devigging.
4. Strictly read-only public ESPN endpoints; zero paid API credits and zero trading keys.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ESPN_SPORT_PATHS: dict[str, tuple[str, str]] = {
    "NBA": ("basketball", "nba"),
    "NHL": ("hockey", "nhl"),
    "NCAAB": ("basketball", "mens-college-basketball"),
    "NCAAF": ("football", "college-football"),
}

NHL_ESPN_TO_CANON: dict[str, str] = {
    "LA": "LAK",
    "NJ": "NJD",
    "SJ": "SJS",
    "TB": "TBL",
    "UTAH": "UTA",
}

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"
FALLBACK_ESPN_ODDS_DIR = Path("/root/quant-lab-claude-env/espn_odds")

# In-process file cache keyed by (resolved_path, mtime_ns, size)
_FILE_PARSE_CACHE: dict[tuple[str, int, int], dict[str, tuple[float | None, float | None, float | None]]] = {}


def american_to_implied(odds: Any) -> float | None:
    """Convert American odds (e.g. -110, +145, 'EVEN') to raw implied probability."""
    if odds is None:
        return None
    if isinstance(odds, str):
        raw = odds.strip().upper().replace("+", "")
        if not raw:
            return None
        if raw in {"EVEN", "EV"}:
            val = 100.0
        else:
            try:
                val = float(raw)
            except ValueError:
                return None
    else:
        try:
            val = float(odds)
        except (TypeError, ValueError):
            return None
    if not math.isfinite(val) or abs(val) < 100.0:
        return None
    if val < 0.0:
        return (-val) / (-val + 100.0)
    return 100.0 / (val + 100.0)


def devig_two_way_ml(ml_home: Any, ml_away: Any) -> float | None:
    """Devig a 2-way American moneyline, rejecting 3-way regulation lines and corrupt quotes."""
    ih = american_to_implied(ml_home)
    ia = american_to_implied(ml_away)
    if ih is None or ia is None:
        return None
    s = ih + ia
    # Reject 3-way regulation lines (sum < 0.99, e.g. NHL Bet365) and extreme corrupt vig (> 1.16)
    if s < 0.995 or s > 1.16:
        return None
    return float(ih / s)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, str):
        raw = val.strip().upper().replace("+", "")
        if not raw:
            return None
        if raw in {"PK", "PICK", "EVEN", "EV"}:
            return 0.0
        try:
            f = float(raw)
        except ValueError:
            return None
    else:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
    return f if math.isfinite(f) else None


def extract_game_close_odds(
    odds_items: list[dict[str, Any]] | None,
) -> tuple[float | None, float | None, float | None]:
    """Extract consensus median (close_p_home, close_spread_home, close_total) across books."""
    if not odds_items:
        return None, None, None
    cp_list: list[float] = []
    sp_list: list[float] = []
    tot_list: list[float] = []

    for item in odds_items:
        if not isinstance(item, dict):
            continue
        book_name = str(item.get("book") or (item.get("provider") or {}).get("name") or "").lower()
        if "live" in book_name:
            continue
        cl = item.get("close") if isinstance(item.get("close"), dict) else {}

        ml_h = cl.get("ml_home") if cl.get("ml_home") is not None else item.get("ml_home")
        ml_a = cl.get("ml_away") if cl.get("ml_away") is not None else item.get("ml_away")
        p_c = devig_two_way_ml(ml_h, ml_a)
        if p_c is not None:
            cp_list.append(p_c)

        sp = _safe_float(item.get("spread"))
        if sp is None:
            sp = _safe_float(cl.get("spread"))
        if sp is not None and abs(sp) <= 70.0:
            sp_list.append(sp)

        tot = _safe_float(item.get("total"))
        if tot is None:
            tot = _safe_float(cl.get("total"))
        if tot is not None and 1.0 <= tot <= 320.0:
            tot_list.append(tot)

    close_p = float(np.median(cp_list)) if cp_list else None
    close_sp = float(np.median(sp_list)) if sp_list else None
    close_tot = float(np.median(tot_list)) if tot_list else None
    return close_p, close_sp, close_tot


def _parse_jsonl_cached(path: Path) -> dict[str, tuple[float | None, float | None, float | None]]:
    if not path.exists():
        return {}
    try:
        st = path.stat()
    except OSError:
        return {}
    key = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    cached = _FILE_PARSE_CACHE.get(key)
    if cached is not None:
        return cached

    out: dict[str, tuple[float | None, float | None, float | None]] = {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                gid = str(rec.get("game_id") or "").strip()
                if not gid:
                    continue
                if "close_p_home" in rec or "close_spread_home" in rec or "close_total" in rec:
                    cp = _safe_float(rec.get("close_p_home"))
                    csp = _safe_float(rec.get("close_spread_home"))
                    ctot = _safe_float(rec.get("close_total"))
                    if cp is not None or csp is not None or ctot is not None:
                        out[gid] = (cp, csp, ctot)
                        continue
                odds_items = rec.get("odds")
                if isinstance(odds_items, list):
                    cp, csp, ctot = extract_game_close_odds(odds_items)
                    if cp is not None or csp is not None or ctot is not None:
                        out[gid] = (cp, csp, ctot)
    except OSError:
        return {}

    _FILE_PARSE_CACHE[key] = out
    return out


def past_close_odds_path(sport: str, cache_dir: Path | str | None = None) -> Path:
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    return cdir / f"past_close_odds_{sport.strip().lower()}.jsonl"


def load_past_close_odds_map(
    sport: str,
    *,
    cache_dir: Path | str | None = None,
) -> dict[str, tuple[float | None, float | None, float | None]]:
    """Load game_id -> (close_p_home, close_spread_home, close_total) from local cache.

    Gracefully returns an empty dict if no local odds cache exists (offline/test safe).
    """
    s = sport.strip().lower()
    primary = past_close_odds_path(s, cache_dir=cache_dir)
    fallback = FALLBACK_ESPN_ODDS_DIR / f"{s}.jsonl"

    merged: dict[str, tuple[float | None, float | None, float | None]] = {}
    try:
        if fallback.exists() and fallback.resolve() != primary.resolve():
            merged.update(_parse_jsonl_cached(fallback))
    except OSError:
        pass
    try:
        if primary.exists():
            merged.update(_parse_jsonl_cached(primary))
    except OSError:
        pass
    return merged


def attach_past_close_columns(
    df: pd.DataFrame,
    sport: str,
    *,
    cache_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Attach `past_close_p_home`, `past_close_spread_home`, `past_close_total` for completed games only."""
    work = df.copy()
    n = len(work)
    if n == 0:
        work["past_close_p_home"] = np.nan
        work["past_close_spread_home"] = np.nan
        work["past_close_total"] = np.nan
        return work

    s = sport.strip().upper()
    hs = (
        pd.to_numeric(work["home_score"], errors="coerce").to_numpy(dtype=np.float64)
        if "home_score" in work.columns
        else np.full(n, np.nan, dtype=np.float64)
    )
    as_ = (
        pd.to_numeric(work["away_score"], errors="coerce").to_numpy(dtype=np.float64)
        if "away_score" in work.columns
        else np.full(n, np.nan, dtype=np.float64)
    )
    completed = np.isfinite(hs) & np.isfinite(as_)

    p_arr = np.full(n, np.nan, dtype=np.float64)
    sp_arr = np.full(n, np.nan, dtype=np.float64)
    tot_arr = np.full(n, np.nan, dtype=np.float64)

    # First check explicit past_close_* columns if caller already supplied them (e.g., unit tests)
    if "past_close_p_home" in work.columns:
        p_arr = pd.to_numeric(work["past_close_p_home"], errors="coerce").to_numpy(dtype=float)
    if "past_close_spread_home" in work.columns:
        sp_arr = pd.to_numeric(work["past_close_spread_home"], errors="coerce").to_numpy(dtype=float)
    if "past_close_total" in work.columns:
        tot_arr = pd.to_numeric(work["past_close_total"], errors="coerce").to_numpy(dtype=float)

    # Next pull from disk cache for any missing entries
    if "game_id" in work.columns:
        odds_map = load_past_close_odds_map(s, cache_dir=cache_dir)
        if odds_map:
            gids = work["game_id"].astype(str).to_numpy()
            for idx, gid in enumerate(gids):
                if not completed[idx]:
                    continue
                rec = odds_map.get(gid)
                if rec is None:
                    continue
                cp, csp, ctot = rec
                if not math.isfinite(p_arr[idx]) and cp is not None:
                    p_arr[idx] = cp
                if not math.isfinite(sp_arr[idx]) and csp is not None:
                    sp_arr[idx] = csp
                if not math.isfinite(tot_arr[idx]) and ctot is not None:
                    tot_arr[idx] = ctot

    # Fallback to dataset-embedded historical closing lines (NFL & NCAAF CSVs)
    if s in {"NFL", "NCAAF"}:
        if "market_fair_prob_home" in work.columns:
            m_p = pd.to_numeric(work["market_fair_prob_home"], errors="coerce").to_numpy(dtype=float)
            p_arr = np.where(np.isfinite(p_arr), p_arr, m_p)
        if "market_spread_home" in work.columns:
            m_sp = pd.to_numeric(work["market_spread_home"], errors="coerce").to_numpy(dtype=float)
            sp_arr = np.where(np.isfinite(sp_arr), sp_arr, m_sp)
        if "market_total" in work.columns:
            m_tot = pd.to_numeric(work["market_total"], errors="coerce").to_numpy(dtype=float)
            tot_arr = np.where(np.isfinite(tot_arr), tot_arr, m_tot)

    # Zero-leakage hard guard: never populate past_close_* on incomplete/unplayed rows
    p_arr = np.where(completed, p_arr, np.nan)
    sp_arr = np.where(completed, sp_arr, np.nan)
    tot_arr = np.where(completed, tot_arr, np.nan)

    work["past_close_p_home"] = p_arr
    work["past_close_spread_home"] = sp_arr
    work["past_close_total"] = tot_arr
    return work


# ---------------------------------------------------------------------------
# Free Incremental Public ESPN Past-Close Odds Refresher (Completed Games Only)
# ---------------------------------------------------------------------------
def _espn_american_node(node: dict[str, Any] | None) -> float | None:
    if not isinstance(node, dict):
        return None
    return _safe_float(node.get("american"))


def _espn_snapshot(item: dict[str, Any], when: str) -> dict[str, float | None]:
    home = ((item.get("homeTeamOdds") or {}).get(when) or {}) if isinstance(item.get("homeTeamOdds"), dict) else {}
    away = ((item.get("awayTeamOdds") or {}).get(when) or {}) if isinstance(item.get("awayTeamOdds"), dict) else {}
    top = (item.get(when) or {}) if isinstance(item.get(when), dict) else {}
    return {
        "spread": _espn_american_node(home.get("pointSpread")),
        "spread_home": _espn_american_node(home.get("spread")),
        "spread_away": _espn_american_node(away.get("spread")),
        "ml_home": _espn_american_node(home.get("moneyLine")),
        "ml_away": _espn_american_node(away.get("moneyLine")),
        "total": _espn_american_node(top.get("total")),
        "over": _espn_american_node(top.get("over")),
        "under": _espn_american_node(top.get("under")),
    }


def _trim_espn_odds_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for it in payload.get("items") or []:
        if not isinstance(it, dict):
            continue
        name = str((it.get("provider") or {}).get("name") or "")
        if "live" in name.lower():
            continue
        home = it.get("homeTeamOdds") or {}
        away = it.get("awayTeamOdds") or {}
        out.append(
            {
                "book": name,
                "spread": it.get("spread"),
                "total": it.get("overUnder"),
                "over": it.get("overOdds"),
                "under": it.get("underOdds"),
                "ml_home": home.get("moneyLine"),
                "ml_away": away.get("moneyLine"),
                "spread_home": home.get("spreadOdds"),
                "spread_away": away.get("spreadOdds"),
                "open": _espn_snapshot(it, "open"),
                "close": _espn_snapshot(it, "close"),
            }
        )
    return out


def _espn_get_json(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    for wait in (0.5, 2.0, 5.0):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 404:
                return {}
            if resp.ok:
                data = resp.json()
                return data if isinstance(data, dict) else {}
        except requests.RequestException:
            pass
        time.sleep(wait)
    return {}


def _resolve_espn_event_ids(
    sport: str,
    missing_df: pd.DataFrame,
    session: requests.Session,
    pause_s: float = 0.15,
) -> dict[str, str]:
    s = sport.strip().upper()
    if s != "NHL":
        out: dict[str, str] = {}
        for gid in missing_df["game_id"].astype(str):
            eid = gid.rsplit("_", 1)[-1]
            if eid.isdigit():
                out[gid] = eid
        return out

    # NHL game_ids are NHL API ids (e.g., 2025020512); map via ESPN NHL scoreboard by date
    league_url = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"
    by_key: dict[tuple[str, str, str], str] = {}
    days = sorted(missing_df["game_date"].astype(str).str[:10].unique(), reverse=True)
    for day in days:
        payload = _espn_get_json(session, league_url, params={"dates": day.replace("-", ""), "limit": 50})
        for ev in payload.get("events") or []:
            comps = ev.get("competitions") or []
            if not comps:
                continue
            teams = {}
            for c in comps[0].get("competitors") or []:
                ha = c.get("homeAway")
                ab = str((c.get("team") or {}).get("abbreviation") or "").upper()
                if ha and ab:
                    teams[ha] = NHL_ESPN_TO_CANON.get(ab, ab)
            if "home" in teams and "away" in teams and ev.get("id"):
                by_key[(day, teams["home"], teams["away"])] = str(ev["id"])
        if pause_s > 0:
            time.sleep(pause_s)

    out = {}
    for row in missing_df.itertuples():
        key = (str(row.game_date)[:10], str(row.home_team).upper(), str(row.away_team).upper())
        if key in by_key:
            out[str(row.game_id)] = by_key[key]
    return out


def refresh_past_close_odds(
    sport: str,
    df_games: pd.DataFrame | None = None,
    *,
    cache_dir: Path | str | None = None,
    max_fetch: int = 120,
    pause_s: float = 0.20,
    today_utc: str | None = None,
) -> dict[str, Any]:
    """Incrementally fetch free ESPN closing odds for newly completed past games only.

    Idempotent & resumable: appends only missing completed games with `game_date < today_utc`.
    """
    s = sport.strip().upper()
    if s not in ESPN_SPORT_PATHS:
        return {"sport": s, "skipped": True, "reason": "unsupported_sport"}

    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    out_path = past_close_odds_path(s, cache_dir=cdir)

    if df_games is None:
        csv_path = cdir / f"{s.lower()}_games.csv"
        if not csv_path.exists():
            return {"sport": s, "fetched": 0, "skipped": True, "reason": "games_csv_missing"}
        df_games = pd.read_csv(
            csv_path,
            usecols=["game_id", "game_date", "home_team", "away_team", "home_score", "away_score"],
            dtype={"game_id": str},
        )

    if df_games.empty:
        return {"sport": s, "fetched": 0, "total_cached": 0}

    cutoff_date = today_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    work = df_games.copy()
    work["game_id"] = work["game_id"].astype(str)
    work["game_date_str"] = work["game_date"].astype(str).str[:10]
    hs = pd.to_numeric(work["home_score"], errors="coerce")
    as_ = pd.to_numeric(work["away_score"], errors="coerce")
    # Strictly completed games strictly prior to today UTC
    completed = work[hs.notna() & as_.notna() & (work["game_date_str"] < cutoff_date)].copy()
    completed = completed.sort_values(["game_date_str", "game_id"], ascending=[False, False])

    done_ids: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                done_ids.add(str(json.loads(line).get("game_id") or ""))
            except json.JSONDecodeError:
                continue

    missing = completed[~completed["game_id"].isin(done_ids)].head(max(0, int(max_fetch)))
    if missing.empty:
        return {"sport": s, "fetched": 0, "total_cached": len(done_ids)}

    sp_slug, lg_slug = ESPN_SPORT_PATHS[s]
    sess = requests.Session()
    sess.headers.update({"User-Agent": "betting-analyst-quant/1.0 (read-only research)"})
    eid_map = _resolve_espn_event_ids(s, missing, sess, pause_s=min(pause_s, 0.15))

    fetched = 0
    with_odds = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for gid in missing["game_id"].tolist():
            eid = eid_map.get(gid)
            if not eid:
                continue
            url = (
                f"https://sports.core.api.espn.com/v2/sports/{sp_slug}/leagues/{lg_slug}"
                f"/events/{eid}/competitions/{eid}/odds"
            )
            payload = _espn_get_json(sess, url)
            trimmed = _trim_espn_odds_payload(payload)
            rec = {"game_id": gid, "espn_id": eid, "odds": trimmed}
            fh.write(json.dumps(rec) + "\n")
            fetched += 1
            if trimmed:
                with_odds += 1
            if pause_s > 0:
                time.sleep(pause_s)

    return {
        "sport": s,
        "fetched": fetched,
        "with_odds": with_odds,
        "total_cached": len(done_ids) + fetched,
        "path": str(out_path),
    }
