"""Phase 3 — Ten Prioritized Read-Only Data Provider Adapters + Offline Fixtures.

Prioritized Providers Implemented:
  1. TheOddsApiHistoricalAdapter      (The Odds API v4 historical odds; credit-gated)
  2. KenPomOfficialApiAdapter         (KenPom Official JSON API `/ratings`, `/archive`; proprietary)
  3. CollegeBasketballDataAdapter     (CBBD REST API; Bearer key, non-redistributable raw)
  4. BartTorvikAdapter                (Existing Bart Torvik + Time Machine point-in-time ratings)
  5. NflverseAdapter                  (nflverse schedules, PBP, player stats, rosters, timestamped injuries)
  6. OfficialNbaInjuryAdapter         (Official NBA timestamped PDF injury reports 1:30/5:30/8:30 PM ET)
  7. MoneyPuckAdapter                 (MoneyPuck game-by-game team xG/HDxG & goalies; attribution required)
  8. HistoricalWeatherForecastAdapter (Open-Meteo Historical Forecast / Previous Runs API)
  9. PolymarketUsPublicAdapter        (Public Polymarket US Retail Gateway — zero auth/trading keys)
 10. KalshiPublicAdapter              (Public Kalshi Trade API v2 — bid-only book normalized to bid/ask)

STRICT SAFETY:
  - Strictly read-only: NO order placement, modification, cancellation, or trading keys anywhere.
  - Paid credit endpoints refuse live calls unless `allow_paid_credits=True` is explicitly set.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import requests

from research.shared.adapters.base import (
    AdapterResult,
    BaseProviderAdapter,
    ProviderSpec,
    ProviderUnavailableError,
)
from research.shared.odds import (
    classify_horizon_bucket,
    decimal_from_american,
    estimate_odds_api_historical_credits,
    normalize_two_way_novig,
)
from research.shared.schema import (
    canonical_hash,
    ensure_utc,
    make_contract_id,
    make_game_id,
    make_player_id,
    make_record_id,
    make_team_id,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


# ==============================================================================
# 1. The Odds API Historical Adapter
# ==============================================================================
class TheOddsApiHistoricalAdapter(BaseProviderAdapter):
    spec = ProviderSpec(
        provider_id="the_odds_api_historical",
        display_name="The Odds API v4 (Historical)",
        sports=("NCAAB", "NFL", "NBA", "NHL", "NCAAF"),
        target_tables=("historical_sportsbook_odds",),
        official_docs_url="https://the-odds-api.com/historical-odds-data/",
        base_url="https://api.the-odds-api.com/v4/historical",
        auth_env_var="THE_ODDS_API_KEY",
        requires_paid_subscription=True,
        consumes_paid_credits=True,
        cost_summary="10 credits / region / market / historical snapshot (paid tiers; 10x live cost)",
        license_notes="Commercial API ToS; internal research use only, no public raw redistribution.",
        allow_raw_retention=False,
        historical_depth="Since mid-2020 (5-min/10-min snapshots for major US/EU books incl. Pinnacle)",
        timestamp_granularity="Exact UTC snapshot timestamp & bookmaker last_update UTC",
    )

    SPORT_KEYS = {
        "NCAAB": "basketball_ncaab",
        "NBA": "basketball_nba",
        "NFL": "americanfootball_nfl",
        "NHL": "icehockey_nhl",
        "NCAAF": "americanfootball_ncaaf",
    }

    @staticmethod
    def estimate_credits(**kwargs: Any) -> dict[str, Any]:
        return estimate_odds_api_historical_credits(**kwargs)

    @classmethod
    def normalize_snapshot_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        sport: str,
        season: int,
        horizon_bucket_override: str | None = None,
        is_first_observed: bool = False,
        quality_flags: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Normalize a The Odds API v4 `/historical/sports/{sport}/odds` JSON response."""
        sp = sport.upper()
        snap_ts = ensure_utc(payload.get("timestamp") or datetime.now(timezone.utc))
        assert snap_ts is not None
        now_utc = datetime.now(timezone.utc)
        rows: list[dict[str, Any]] = []

        for ev in payload.get("data") or []:
            commence = ensure_utc(ev.get("commence_time"), allow_none=True)
            if commence is None:
                continue
            home = str(ev.get("home_team") or "").strip()
            away = str(ev.get("away_team") or "").strip()
            if not home or not away:
                continue
            gid = make_game_id(sp, commence.strftime("%Y-%m-%d"), away, home)
            mins_before = (commence - snap_ts).total_seconds() / 60.0
            if mins_before <= 0.0:
                continue  # Never ingest in-game / post-tipoff odds as pregame

            hb = horizon_bucket_override or classify_horizon_bucket(
                commence, snap_ts, is_first_observed=is_first_observed
            )
            if hb is None:
                continue
            is_close = (hb == "last_valid_pregame_close")

            for bm in ev.get("bookmakers") or []:
                book = str(bm.get("key") or bm.get("title") or "unknown").lower()
                bm_upd = ensure_utc(bm.get("last_update"), allow_none=True) or snap_ts
                avail_ts = max(snap_ts, bm_upd)
                if avail_ts >= commence:
                    continue

                for mkt in bm.get("markets") or []:
                    mkey = str(mkt.get("key") or "").lower()
                    mt = {"h2h": "ML", "spreads": "SPREAD", "totals": "TOTAL"}.get(mkey)
                    if not mt:
                        continue
                    outcomes = mkt.get("outcomes") or []
                    if len(outcomes) != 2:
                        continue

                    if mt == "TOTAL":
                        ov = next((o for o in outcomes if str(o.get("name", "")).lower() == "over"), None)
                        un = next((o for o in outcomes if str(o.get("name", "")).lower() == "under"), None)
                        if not ov or not un:
                            continue
                        a_lbl, b_lbl = "OVER", "UNDER"
                        line = float(ov["point"]) if ov.get("point") is not None else None
                        da, db_o = float(ov["price"]), float(un["price"])
                    else:
                        hm = next((o for o in outcomes if str(o.get("name", "")).strip() == home), None)
                        aw = next((o for o in outcomes if str(o.get("name", "")).strip() == away), None)
                        if not hm or not aw:
                            continue
                        a_lbl, b_lbl = "HOME", "AWAY"
                        line = float(hm["point"]) if (mt == "SPREAD" and hm.get("point") is not None) else None
                        da, db_o = float(hm["price"]), float(aw["price"])

                    if da <= 1.0 or db_o <= 1.0:
                        continue
                    nv = normalize_two_way_novig(da, db_o, method="proportional")
                    rows.append(
                        {
                            "record_id": make_record_id(
                                "historical_sportsbook_odds", gid, book, mt, hb, line, snap_ts.isoformat()
                            ),
                            "sport": sp,
                            "season": season,
                            "source": cls.spec.provider_id,
                            "event_ts": commence,
                            "published_ts": bm_upd,
                            "ingested_ts": now_utc,
                            "available_at_ts": avail_ts,
                            "data_version": "v1",
                            "quality_flags": list(quality_flags),
                            "game_id": gid,
                            "bookmaker": book,
                            "market_type": mt,
                            "horizon_bucket": hb,
                            "minutes_before_start": round(mins_before, 2),
                            "line": line,
                            "side_a_label": a_lbl,
                            "side_b_label": b_lbl,
                            "side_a_decimal_odds": round(da, 6),
                            "side_b_decimal_odds": round(db_o, 6),
                            "side_a_novig_prob": nv["prob_a"],
                            "side_b_novig_prob": nv["prob_b"],
                            "overround": nv["overround"],
                            "settlement_rules": "regulation_plus_ot_push_refund",
                            "is_closing_line": is_close,
                        }
                    )
        return rows

    def fetch_offline_fixture(self, *, sport: str = "NCAAB", season: int = 2027, **_: Any) -> AdapterResult:
        commence = "2026-12-18T00:00:00Z"
        fixture_snaps = [
            ("opening", "2026-12-16T18:00:00Z", 1.56, 2.52, -4.5, 1.93, 1.91, 145.5, 1.92, 1.92),
            ("T-24h", "2026-12-17T00:00:00Z", 1.54, 2.58, -4.5, 1.91, 1.93, 145.5, 1.91, 1.93),
            ("T-6h", "2026-12-17T18:00:00Z", 1.52, 2.65, -5.0, 1.92, 1.92, 146.0, 1.91, 1.93),
            ("T-60m", "2026-12-17T23:00:00Z", 1.50, 2.70, -5.5, 1.94, 1.90, 146.5, 1.93, 1.91),
            ("T-15m", "2026-12-17T23:45:00Z", 1.49, 2.74, -5.5, 1.92, 1.92, 146.5, 1.92, 1.92),
            ("last_valid_pregame_close", "2026-12-17T23:55:00Z", 1.48, 2.78, -5.5, 1.91, 1.93, 146.5, 1.91, 1.93),
        ]
        all_rows: list[dict[str, Any]] = []
        for hb, ts, ml_h, ml_a, sp_l, sp_h, sp_a, tot_l, ov, un in fixture_snaps:
            payload = {
                "timestamp": ts,
                "data": [
                    {
                        "id": "fixture_duke_unc_20261217",
                        "commence_time": commence,
                        "home_team": "Duke",
                        "away_team": "North Carolina",
                        "bookmakers": [
                            {
                                "key": "pinnacle",
                                "title": "Pinnacle",
                                "last_update": ts,
                                "markets": [
                                    {
                                        "key": "h2h",
                                        "outcomes": [
                                            {"name": "Duke", "price": ml_h},
                                            {"name": "North Carolina", "price": ml_a},
                                        ],
                                    },
                                    {
                                        "key": "spreads",
                                        "outcomes": [
                                            {"name": "Duke", "price": sp_h, "point": sp_l},
                                            {"name": "North Carolina", "price": sp_a, "point": -sp_l},
                                        ],
                                    },
                                    {
                                        "key": "totals",
                                        "outcomes": [
                                            {"name": "Over", "price": ov, "point": tot_l},
                                            {"name": "Under", "price": un, "point": tot_l},
                                        ],
                                    },
                                ],
                            }
                        ],
                    }
                ],
            }
            all_rows.extend(
                self.normalize_snapshot_payload(
                    payload,
                    sport=sport,
                    season=season,
                    horizon_bucket_override=hb,
                    quality_flags=["offline_fixture"],
                )
            )
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="offline_fixture",
            records_by_table={"historical_sportsbook_odds": all_rows},
            estimated_credits_used=0,
        )

    def fetch_live(
        self,
        *,
        sport: str = "NCAAB",
        season: int = 2027,
        date_iso: str = "",
        regions: Sequence[str] = ("eu",),
        markets: Sequence[str] = ("h2h", "spreads", "totals"),
        **_: Any,
    ) -> AdapterResult:
        key = self._require_live_authorization()
        sport_key = self.SPORT_KEYS.get(sport.upper())
        if not sport_key:
            raise ValueError(f"Unsupported sport '{sport}' for The Odds API")
        if not date_iso:
            raise ValueError("date_iso (RFC3339 UTC timestamp) is required for historical odds fetch")
        url = f"{self.spec.base_url}/sports/{sport_key}/odds"
        resp = requests.get(
            url,
            params={
                "apiKey": key,
                "regions": ",".join(regions),
                "markets": ",".join(markets),
                "oddsFormat": "decimal",
                "date": date_iso,
            },
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        payload = resp.json()
        rows = self.normalize_snapshot_payload(payload, sport=sport, season=season)
        est = 10 * len(regions) * len(markets)
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="live",
            records_by_table={"historical_sportsbook_odds": rows},
            estimated_credits_used=est,
        )


# ==============================================================================
# 2. KenPom Official API Adapter
# ==============================================================================
class KenPomOfficialApiAdapter(BaseProviderAdapter):
    spec = ProviderSpec(
        provider_id="kenpom_official_api",
        display_name="KenPom Official JSON API",
        sports=("NCAAB",),
        target_tables=("team_ratings",),
        official_docs_url="https://kenpom.com/register-api.php",
        base_url="https://kenpom.com/api.php",
        auth_env_var="KENPOM_API_KEY",
        requires_paid_subscription=True,
        consumes_paid_credits=False,
        cost_summary="$145/yr (API + web access; ~$120.05 prorated upgrade from existing web sub)",
        license_notes="STRICT PROPRIETARY: KenPom API ToS prohibits public redistribution or committing raw payloads.",
        allow_raw_retention=False,
        historical_depth="1999–present via `/archive` point-in-time ratings, `/four-factors`, `/height`, `/fanmatch`",
        timestamp_granularity="Daily point-in-time archive date (`d=YYYY-MM-DD`, available morning UTC)",
    )

    @classmethod
    def normalize_ratings(
        cls,
        rows_raw: Sequence[Mapping[str, Any]],
        *,
        season: int,
        as_of_date: str,
        quality_flags: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        now_utc = datetime.now(timezone.utc)
        # KenPom daily archive for date D reflects games completed through D-1; publish ~12:00 UTC on date D
        pub_ts = ensure_utc(f"{as_of_date[:10]}T12:00:00Z")
        assert pub_ts is not None
        out: list[dict[str, Any]] = []
        for r in rows_raw:
            team = str(r.get("TeamName") or r.get("team") or "").strip()
            if not team:
                continue
            tid = make_team_id("NCAAB", team)
            out.append(
                {
                    "record_id": make_record_id("team_ratings", "NCAAB", season, "kenpom", as_of_date[:10], tid),
                    "sport": "NCAAB",
                    "season": season,
                    "source": cls.spec.provider_id,
                    "event_ts": pub_ts,
                    "published_ts": pub_ts,
                    "ingested_ts": now_utc,
                    "available_at_ts": pub_ts,
                    "data_version": "v1",
                    "quality_flags": list(quality_flags),
                    "team_id": tid,
                    "team_name": team,
                    "rating_system": "kenpom_archive",
                    "as_of_date": as_of_date[:10],
                    "adj_em": float(r["AdjEM"]) if r.get("AdjEM") is not None else None,
                    "adj_oe": float(r["AdjOE"]) if r.get("AdjOE") is not None else None,
                    "adj_de": float(r["AdjDE"]) if r.get("AdjDE") is not None else None,
                    "adj_tempo": float(r["AdjTempo"]) if r.get("AdjTempo") is not None else None,
                    "rank": int(r["RankAdjEM"]) if r.get("RankAdjEM") is not None else None,
                    "sos": float(r["SOS"]) if r.get("SOS") is not None else None,
                    "luck": float(r["Luck"]) if r.get("Luck") is not None else None,
                    "extra_json": json.dumps({"conf": r.get("ConfShort")}, sort_keys=True),
                }
            )
        return out

    def fetch_offline_fixture(self, *, season: int = 2027, as_of_date: str = "2026-12-17", **_: Any) -> AdapterResult:
        sample = [
            {"TeamName": "Duke", "ConfShort": "ACC", "AdjEM": 28.4, "AdjOE": 122.1, "AdjDE": 93.7, "AdjTempo": 69.2, "RankAdjEM": 3, "SOS": 9.4, "Luck": 0.01},
            {"TeamName": "North Carolina", "ConfShort": "ACC", "AdjEM": 21.2, "AdjOE": 118.4, "AdjDE": 97.2, "AdjTempo": 71.5, "RankAdjEM": 14, "SOS": 10.1, "Luck": -0.02},
        ]
        rows = self.normalize_ratings(sample, season=season, as_of_date=as_of_date, quality_flags=["offline_fixture"])
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="offline_fixture",
            records_by_table={"team_ratings": rows},
        )

    def fetch_live(self, *, endpoint: str = "archive", season: int = 2027, as_of_date: str = "", **_: Any) -> AdapterResult:
        key = self._require_live_authorization()
        params: dict[str, Any] = {"endpoint": endpoint, "y": season}
        if as_of_date:
            params["d"] = as_of_date[:10]
        resp = requests.get(
            self.spec.base_url,
            params=params,
            headers={"Authorization": f"Bearer {key}"},
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        payload = resp.json()
        date_str = as_of_date[:10] if as_of_date else datetime.now(timezone.utc).strftime("%Y-%m-%d")
        rows = self.normalize_ratings(payload if isinstance(payload, list) else payload.get("data", []), season=season, as_of_date=date_str)
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="live",
            records_by_table={"team_ratings": rows},
        )


# ==============================================================================
# 3. CollegeBasketballData (CBBD) API Adapter
# ==============================================================================
class CollegeBasketballDataAdapter(BaseProviderAdapter):
    spec = ProviderSpec(
        provider_id="cbbd_api",
        display_name="CollegeBasketballData (CBBD) REST API",
        sports=("NCAAB",),
        target_tables=("games", "team_ratings", "historical_sportsbook_odds", "rosters"),
        official_docs_url="https://api.collegebasketballdata.com/usage-and-access",
        base_url="https://api.collegebasketballdata.com",
        auth_env_var="CBBD_API_KEY",
        requires_paid_subscription=False,
        consumes_paid_credits=False,
        cost_summary="Free API key (rate-limited free tier via collegebasketballdata.com/key); optional Patreon tiers",
        license_notes="CBBD ToS prohibits giving third parties direct access to API key or stored raw API responses.",
        allow_raw_retention=False,
        historical_depth="Multi-season D1 games, betting lines, adjusted efficiency, rosters, PBP & substitutions",
        timestamp_granularity="Exact UTC game startDate; lines/ratings season-to-date or game-level",
    )

    @staticmethod
    def _et_game_date(start_ts: datetime) -> str:
        # CBBD startDate is UTC (e.g. 7pm ET on Dec 9 = 2026-12-10T00:00:00Z); shift -5h to match US Eastern game_date.
        return (start_ts - timedelta(hours=5)).strftime("%Y-%m-%d")

    @classmethod
    def normalize_lines(
        cls,
        raw_games: Sequence[Mapping[str, Any]],
        *,
        season: int,
        quality_flags: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Normalize CBBD `/lines` response into `historical_sportsbook_odds` (opening spread/total + closing ML/spread/total)."""
        now_utc = datetime.now(timezone.utc)
        rows: list[dict[str, Any]] = []
        std_dec = decimal_from_american(-110) or 1.909091
        std_nv = normalize_two_way_novig(std_dec, std_dec)

        for g in raw_games:
            home = str(g.get("homeTeam") or "").strip()
            away = str(g.get("awayTeam") or "").strip()
            st = ensure_utc(g.get("startDate"), allow_none=True)
            if not home or not away or st is None:
                continue
            gdate = cls._et_game_date(st)
            gid = make_game_id("NCAAB", gdate, away, home)
            open_ts = st - timedelta(hours=24)
            close_ts = st - timedelta(minutes=5)

            for ln in g.get("lines") or []:
                book = re.sub(r"[^a-z0-9]+", "_", str(ln.get("provider") or "cbbd").lower()).strip("_") or "cbbd"

                # 1. Opening Spread & Opening Total (when published; standard -110/-110 juice explicitly flagged)
                sp_open = ln.get("spreadOpen")
                if sp_open is not None:
                    sp_o = float(sp_open)
                    rows.append(
                        {
                            "record_id": make_record_id("historical_sportsbook_odds", gid, book, "SPREAD", "opening", sp_o),
                            "sport": "NCAAB",
                            "season": season,
                            "source": cls.spec.provider_id,
                            "event_ts": st,
                            "published_ts": open_ts,
                            "ingested_ts": now_utc,
                            "available_at_ts": open_ts,
                            "data_version": "v1",
                            "quality_flags": list(quality_flags) + ["cbbd_open_line_standard_110_juice"],
                            "game_id": gid,
                            "bookmaker": book,
                            "market_type": "SPREAD",
                            "horizon_bucket": "opening",
                            "minutes_before_start": 1440.0,
                            "line": sp_o,
                            "side_a_label": "HOME",
                            "side_b_label": "AWAY",
                            "side_a_decimal_odds": std_dec,
                            "side_b_decimal_odds": std_dec,
                            "side_a_novig_prob": std_nv["prob_a"],
                            "side_b_novig_prob": std_nv["prob_b"],
                            "overround": std_nv["overround"],
                            "settlement_rules": "regulation_plus_ot_push_refund",
                            "is_closing_line": False,
                        }
                    )
                ou_open = ln.get("overUnderOpen")
                if ou_open is not None:
                    ou_o = float(ou_open)
                    rows.append(
                        {
                            "record_id": make_record_id("historical_sportsbook_odds", gid, book, "TOTAL", "opening", ou_o),
                            "sport": "NCAAB",
                            "season": season,
                            "source": cls.spec.provider_id,
                            "event_ts": st,
                            "published_ts": open_ts,
                            "ingested_ts": now_utc,
                            "available_at_ts": open_ts,
                            "data_version": "v1",
                            "quality_flags": list(quality_flags) + ["cbbd_open_line_standard_110_juice"],
                            "game_id": gid,
                            "bookmaker": book,
                            "market_type": "TOTAL",
                            "horizon_bucket": "opening",
                            "minutes_before_start": 1440.0,
                            "line": ou_o,
                            "side_a_label": "OVER",
                            "side_b_label": "UNDER",
                            "side_a_decimal_odds": std_dec,
                            "side_b_decimal_odds": std_dec,
                            "side_a_novig_prob": std_nv["prob_a"],
                            "side_b_novig_prob": std_nv["prob_b"],
                            "overround": std_nv["overround"],
                            "settlement_rules": "regulation_plus_ot_push_refund",
                            "is_closing_line": False,
                        }
                    )

                # 2. Closing Moneyline (exact two-way American odds -> decimal & no-vig probability!)
                h_ml = decimal_from_american(ln.get("homeMoneyline"))
                a_ml = decimal_from_american(ln.get("awayMoneyline"))
                if h_ml and a_ml and h_ml > 1.0 and a_ml > 1.0:
                    nv_ml = normalize_two_way_novig(h_ml, a_ml, method="proportional")
                    rows.append(
                        {
                            "record_id": make_record_id("historical_sportsbook_odds", gid, book, "ML", "last_valid_pregame_close"),
                            "sport": "NCAAB",
                            "season": season,
                            "source": cls.spec.provider_id,
                            "event_ts": st,
                            "published_ts": close_ts,
                            "ingested_ts": now_utc,
                            "available_at_ts": close_ts,
                            "data_version": "v1",
                            "quality_flags": list(quality_flags) + ["cbbd_closing_line_retrospective"],
                            "game_id": gid,
                            "bookmaker": book,
                            "market_type": "ML",
                            "horizon_bucket": "last_valid_pregame_close",
                            "minutes_before_start": 5.0,
                            "line": None,
                            "side_a_label": "HOME",
                            "side_b_label": "AWAY",
                            "side_a_decimal_odds": h_ml,
                            "side_b_decimal_odds": a_ml,
                            "side_a_novig_prob": nv_ml["prob_a"],
                            "side_b_novig_prob": nv_ml["prob_b"],
                            "overround": nv_ml["overround"],
                            "settlement_rules": "regulation_plus_ot",
                            "is_closing_line": True,
                        }
                    )

                # 3. Closing Spread & Closing Total
                sp_cl = ln.get("spread")
                if sp_cl is not None:
                    sp_c = float(sp_cl)
                    rows.append(
                        {
                            "record_id": make_record_id("historical_sportsbook_odds", gid, book, "SPREAD", "last_valid_pregame_close", sp_c),
                            "sport": "NCAAB",
                            "season": season,
                            "source": cls.spec.provider_id,
                            "event_ts": st,
                            "published_ts": close_ts,
                            "ingested_ts": now_utc,
                            "available_at_ts": close_ts,
                            "data_version": "v1",
                            "quality_flags": list(quality_flags) + ["cbbd_closing_line_standard_110_juice"],
                            "game_id": gid,
                            "bookmaker": book,
                            "market_type": "SPREAD",
                            "horizon_bucket": "last_valid_pregame_close",
                            "minutes_before_start": 5.0,
                            "line": sp_c,
                            "side_a_label": "HOME",
                            "side_b_label": "AWAY",
                            "side_a_decimal_odds": std_dec,
                            "side_b_decimal_odds": std_dec,
                            "side_a_novig_prob": std_nv["prob_a"],
                            "side_b_novig_prob": std_nv["prob_b"],
                            "overround": std_nv["overround"],
                            "settlement_rules": "regulation_plus_ot_push_refund",
                            "is_closing_line": True,
                        }
                    )
                ou_cl = ln.get("overUnder")
                if ou_cl is not None:
                    ou_c = float(ou_cl)
                    rows.append(
                        {
                            "record_id": make_record_id("historical_sportsbook_odds", gid, book, "TOTAL", "last_valid_pregame_close", ou_c),
                            "sport": "NCAAB",
                            "season": season,
                            "source": cls.spec.provider_id,
                            "event_ts": st,
                            "published_ts": close_ts,
                            "ingested_ts": now_utc,
                            "available_at_ts": close_ts,
                            "data_version": "v1",
                            "quality_flags": list(quality_flags) + ["cbbd_closing_line_standard_110_juice"],
                            "game_id": gid,
                            "bookmaker": book,
                            "market_type": "TOTAL",
                            "horizon_bucket": "last_valid_pregame_close",
                            "minutes_before_start": 5.0,
                            "line": ou_c,
                            "side_a_label": "OVER",
                            "side_b_label": "UNDER",
                            "side_a_decimal_odds": std_dec,
                            "side_b_decimal_odds": std_dec,
                            "side_a_novig_prob": std_nv["prob_a"],
                            "side_b_novig_prob": std_nv["prob_b"],
                            "overround": std_nv["overround"],
                            "settlement_rules": "regulation_plus_ot_push_refund",
                            "is_closing_line": True,
                        }
                    )
        return rows

    @classmethod
    def normalize_adjusted_ratings(
        cls,
        raw_ratings: Sequence[Mapping[str, Any]],
        *,
        season: int,
        as_of_date: str | None = None,
        quality_flags: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        now_utc = datetime.now(timezone.utc)
        ds = (as_of_date or now_utc.strftime("%Y-%m-%d"))[:10]
        pub_ts = now_utc
        out: list[dict[str, Any]] = []
        for r in raw_ratings:
            team = str(r.get("team") or "").strip()
            if not team:
                continue
            tid = make_team_id("NCAAB", team)
            ranks = r.get("rankings") or {}
            out.append(
                {
                    "record_id": make_record_id("team_ratings", "NCAAB", season, "cbbd_adjusted", ds, tid),
                    "sport": "NCAAB",
                    "season": season,
                    "source": cls.spec.provider_id,
                    "event_ts": pub_ts,
                    "published_ts": pub_ts,
                    "ingested_ts": now_utc,
                    "available_at_ts": pub_ts,
                    "data_version": "v1",
                    "quality_flags": list(quality_flags),
                    "team_id": tid,
                    "team_name": team,
                    "rating_system": "cbbd_adjusted",
                    "as_of_date": ds,
                    "adj_em": float(r["netRating"]) if r.get("netRating") is not None else None,
                    "adj_oe": float(r["offensiveRating"]) if r.get("offensiveRating") is not None else None,
                    "adj_de": float(r["defensiveRating"]) if r.get("defensiveRating") is not None else None,
                    "adj_tempo": None,
                    "rank": int(ranks["net"]) if ranks.get("net") is not None else None,
                    "sos": None,
                    "luck": None,
                    "extra_json": json.dumps({"conference": r.get("conference"), "rankings": ranks}, sort_keys=True),
                }
            )
        return out

    @classmethod
    def normalize_rosters(
        cls,
        raw_rosters: Sequence[Mapping[str, Any]],
        *,
        season: int,
        quality_flags: Sequence[str] = (),
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        now_utc = datetime.now(timezone.utc)
        preseason_ts = datetime(int(season) - 1, 10, 15, 0, 0, 0, tzinfo=timezone.utc)
        q_flags = sorted(set(list(quality_flags) + ["preseason_roster_snapshot"]))
        players_out: list[dict[str, Any]] = []
        rosters_out: list[dict[str, Any]] = []
        for t in raw_rosters:
            tname = str(t.get("team") or "").strip()
            if not tname:
                continue
            tid = make_team_id("NCAAB", tname)
            for p in t.get("players") or []:
                pname = str(p.get("name") or "").strip()
                if not pname:
                    continue
                ext_id = str(p.get("id") or p.get("sourceId") or "") or None
                pid = make_player_id("NCAAB", pname, ext_id)
                pos = str(p.get("position") or "").strip() or None
                players_out.append(
                    {
                        "record_id": make_record_id("players", "NCAAB", season, pid),
                        "sport": "NCAAB",
                        "season": season,
                        "source": cls.spec.provider_id,
                        "event_ts": preseason_ts,
                        "published_ts": preseason_ts,
                        "ingested_ts": now_utc,
                        "available_at_ts": preseason_ts,
                        "data_version": "v1",
                        "quality_flags": q_flags,
                        "player_id": pid,
                        "full_name": pname,
                        "position": pos,
                        "team_id": tid,
                        "external_ids_json": json.dumps({"cbbd_id": p.get("id"), "sourceId": p.get("sourceId")}),
                        "height_in": float(p["height"]) if p.get("height") is not None else None,
                        "weight_lb": float(p["weight"]) if p.get("weight") is not None else None,
                        "class_year": f"{p.get('startSeason')}-{p.get('endSeason')}" if p.get("startSeason") else None,
                    }
                )
                rosters_out.append(
                    {
                        "record_id": make_record_id("rosters", "NCAAB", season, tid, pid),
                        "sport": "NCAAB",
                        "season": season,
                        "source": cls.spec.provider_id,
                        "event_ts": preseason_ts,
                        "published_ts": preseason_ts,
                        "ingested_ts": now_utc,
                        "available_at_ts": preseason_ts,
                        "data_version": "v1",
                        "quality_flags": q_flags,
                        "team_id": tid,
                        "player_id": pid,
                        "player_name": pname,
                        "position": pos,
                        "depth_chart_rank": None,
                        "roster_status": "ACTIVE",
                        "week": None,
                    }
                )
        return players_out, rosters_out

    def fetch_offline_fixture(self, *, season: int = 2027, **_: Any) -> AdapterResult:
        now_utc = datetime.now(timezone.utc)
        ev_ts = ensure_utc("2026-12-18T00:00:00Z")
        assert ev_ts is not None
        gid = make_game_id("NCAAB", "2026-12-17", "North Carolina", "Duke")
        game_row = {
            "record_id": make_record_id("games", gid, "cbbd"),
            "sport": "NCAAB",
            "season": season,
            "source": self.spec.provider_id,
            "event_ts": ev_ts,
            "published_ts": ev_ts - timedelta(days=30),
            "ingested_ts": now_utc,
            "available_at_ts": ev_ts - timedelta(days=30),
            "data_version": "v1",
            "quality_flags": ["offline_fixture"],
            "game_id": gid,
            "source_game_id": "cbbd_401724001",
            "game_date": "2026-12-17",
            "home_team_id": make_team_id("NCAAB", "Duke"),
            "away_team_id": make_team_id("NCAAB", "North Carolina"),
            "home_team_name": "Duke",
            "away_team_name": "North Carolina",
            "home_conference": "ACC",
            "away_conference": "ACC",
            "is_conference_game": True,
            "neutral_site": False,
            "venue_name": "Cameron Indoor Stadium",
            "venue_lat": 35.9974,
            "venue_lon": -78.9422,
            "roof_type": "indoor",
            "status": "SCHEDULED",
        }
        line_rows = self.normalize_lines(
            [
                {
                    "gameId": 401724001,
                    "season": season,
                    "startDate": "2026-12-18T00:00:00.000Z",
                    "homeTeam": "Duke",
                    "awayTeam": "North Carolina",
                    "lines": [
                        {
                            "provider": "Draft Kings",
                            "spread": -5.5,
                            "spreadOpen": -4.5,
                            "overUnder": 146.5,
                            "overUnderOpen": 145.5,
                            "homeMoneyline": -220,
                            "awayMoneyline": 180,
                        }
                    ],
                }
            ],
            season=season,
            quality_flags=["offline_fixture"],
        )
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="offline_fixture",
            records_by_table={"games": [game_row], "historical_sportsbook_odds": line_rows},
        )

    def fetch_live(self, *, season: int = 2027, endpoint: str = "games", **params: Any) -> AdapterResult:
        key = self._require_live_authorization()
        ep = endpoint.strip("/")
        q = {"season": season, **params}
        resp = requests.get(
            f"{self.spec.base_url}/{ep}",
            params=q,
            headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        now_utc = datetime.now(timezone.utc)
        records: dict[str, list[dict[str, Any]]] = {}

        if ep == "games" and isinstance(data, list):
            games_out: list[dict[str, Any]] = []
            for g in data:
                home = str(g.get("homeTeam") or "").strip()
                away = str(g.get("awayTeam") or "").strip()
                st = ensure_utc(g.get("startDate"), allow_none=True)
                if not home or not away or st is None:
                    continue
                gdate = self._et_game_date(st)
                gid = make_game_id("NCAAB", gdate, away, home)
                games_out.append(
                    {
                        "record_id": make_record_id("games", gid, "cbbd"),
                        "sport": "NCAAB",
                        "season": season,
                        "source": self.spec.provider_id,
                        "event_ts": st,
                        "published_ts": st - timedelta(days=7),
                        "ingested_ts": now_utc,
                        "available_at_ts": st - timedelta(days=7),
                        "data_version": "v1",
                        "quality_flags": [],
                        "game_id": gid,
                        "source_game_id": str(g.get("id") or "") or None,
                        "game_date": gdate,
                        "home_team_id": make_team_id("NCAAB", home),
                        "away_team_id": make_team_id("NCAAB", away),
                        "home_team_name": home,
                        "away_team_name": away,
                        "home_conference": g.get("homeConference"),
                        "away_conference": g.get("awayConference"),
                        "is_conference_game": bool(g.get("conferenceGame")) if g.get("conferenceGame") is not None else None,
                        "neutral_site": bool(g.get("neutralSite")),
                        "venue_name": g.get("venue"),
                        "venue_lat": None,
                        "venue_lon": None,
                        "roof_type": "indoor",
                        "status": str(g.get("status") or "SCHEDULED").upper(),
                    }
                )
            records["games"] = games_out
        elif ep == "lines" and isinstance(data, list):
            records["historical_sportsbook_odds"] = self.normalize_lines(data, season=season)
        elif ep == "ratings/adjusted" and isinstance(data, list):
            records["team_ratings"] = self.normalize_adjusted_ratings(data, season=season)
        elif ep == "teams/roster" and isinstance(data, list):
            players_out, rosters_out = self.normalize_rosters(data, season=season)
            records["players"] = players_out
            records["rosters"] = rosters_out

        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="live",
            records_by_table=records,
        )


# ==============================================================================
# 4. Bart Torvik Adapter (Wraps existing integration + Time Machine ratings)
# ==============================================================================
class BartTorvikAdapter(BaseProviderAdapter):
    spec = ProviderSpec(
        provider_id="barttorvik",
        display_name="Bart Torvik (Super Sked + Time Machine Ratings)",
        sports=("NCAAB",),
        target_tables=("games", "team_statistics", "team_ratings", "official_results"),
        official_docs_url="https://barttorvik.com/",
        base_url="https://barttorvik.com",
        auth_env_var=None,
        requires_paid_subscription=False,
        consumes_paid_credits=False,
        cost_summary="Free public non-commercial access",
        license_notes="Public non-commercial use; respect crawl rates and do not bulk-redistribute raw dumps.",
        allow_raw_retention=True,
        historical_depth="2008–present (daily point-in-time Time Machine JSON snapshots available)",
        timestamp_granularity="Daily point-in-time (`YYYYMMDD_team_results.json.gz`)",
    )

    def fetch_offline_fixture(self, *, season: int = 2027, as_of_date: str = "2026-12-17", **_: Any) -> AdapterResult:
        now_utc = datetime.now(timezone.utc)
        pub_ts = ensure_utc(f"{as_of_date[:10]}T12:00:00Z")
        assert pub_ts is not None
        rows = [
            {
                "record_id": make_record_id("team_ratings", "NCAAB", season, "barttorvik_tm", as_of_date[:10], make_team_id("NCAAB", "Duke")),
                "sport": "NCAAB",
                "season": season,
                "source": self.spec.provider_id,
                "event_ts": pub_ts,
                "published_ts": pub_ts,
                "ingested_ts": now_utc,
                "available_at_ts": pub_ts,
                "data_version": "v1",
                "quality_flags": ["offline_fixture"],
                "team_id": make_team_id("NCAAB", "Duke"),
                "team_name": "Duke",
                "rating_system": "barttorvik_timemachine",
                "as_of_date": as_of_date[:10],
                "adj_em": 27.9,
                "adj_oe": 121.8,
                "adj_de": 93.9,
                "adj_tempo": 69.0,
                "rank": 3,
                "sos": 9.1,
                "luck": None,
                "extra_json": json.dumps({"barthag": 0.971}, sort_keys=True),
            }
        ]
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="offline_fixture",
            records_by_table={"team_ratings": rows},
        )

    def fetch_live(self, *, as_of_date: str = "2026-12-17", season: int = 2027, **_: Any) -> AdapterResult:
        ymd = as_of_date.replace("-", "")[:8]
        url = f"{self.spec.base_url}/timemachine/team_results/{ymd}_team_results.json.gz"
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=self.timeout_seconds)
        resp.raise_for_status()
        payload = resp.json()
        now_utc = datetime.now(timezone.utc)
        pub_ts = ensure_utc(f"{as_of_date[:10]}T12:00:00Z")
        assert pub_ts is not None
        out: list[dict[str, Any]] = []
        for r in payload if isinstance(payload, list) else []:
            if not isinstance(r, list) or len(r) < 7:
                continue
            team = str(r[1]).strip()
            adjo = float(r[4])
            adjd = float(r[6])
            tid = make_team_id("NCAAB", team)
            out.append(
                {
                    "record_id": make_record_id("team_ratings", "NCAAB", season, "barttorvik_tm", as_of_date[:10], tid),
                    "sport": "NCAAB",
                    "season": season,
                    "source": self.spec.provider_id,
                    "event_ts": pub_ts,
                    "published_ts": pub_ts,
                    "ingested_ts": now_utc,
                    "available_at_ts": pub_ts,
                    "data_version": "v1",
                    "quality_flags": [],
                    "team_id": tid,
                    "team_name": team,
                    "rating_system": "barttorvik_timemachine",
                    "as_of_date": as_of_date[:10],
                    "adj_em": round(adjo - adjd, 3),
                    "adj_oe": round(adjo, 3),
                    "adj_de": round(adjd, 3),
                    "adj_tempo": float(r[44]) if len(r) > 44 and r[44] is not None else None,
                    "rank": int(r[0]) if r[0] is not None else None,
                    "sos": None,
                    "luck": None,
                    "extra_json": json.dumps({"barthag": r[8] if len(r) > 8 else None}, sort_keys=True),
                }
            )
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="live",
            records_by_table={"team_ratings": out},
            raw_payloads=[(f"timemachine_{ymd}", {"count": len(out)})],
        )


# ==============================================================================
# 5. nflverse Adapter (Schedules, PBP, Rosters, Timestamped Weekly Injuries)
# ==============================================================================
class NflverseAdapter(BaseProviderAdapter):
    spec = ProviderSpec(
        provider_id="nflverse",
        display_name="nflverse Open NFL Data (Schedules, PBP, Rosters, Injuries)",
        sports=("NFL", "NFL_PROPS"),
        target_tables=("games", "team_statistics", "player_statistics", "play_by_play", "rosters", "injuries", "official_results"),
        official_docs_url="https://nflverse.nflverse.com/",
        base_url="https://github.com/nflverse/nflverse-data/releases/download",
        auth_env_var=None,
        requires_paid_subscription=False,
        consumes_paid_credits=False,
        cost_summary="Free open-source data",
        license_notes="CC-BY-4.0 / MIT; attribution to nflverse required. Raw archival permitted.",
        allow_raw_retention=True,
        historical_depth="1999–present PBP/schedules; 2009–present timestamped weekly NFL injury reports (`date_modified`)",
        timestamp_granularity="Exact UTC `date_modified` on injury reports; game kickoff timestamps in schedules",
    )

    def fetch_offline_fixture(self, *, season: int = 2026, **_: Any) -> AdapterResult:
        now_utc = datetime.now(timezone.utc)
        ev_ts = ensure_utc("2026-12-18T01:15:00Z")
        pub_ts = ensure_utc("2026-12-16T21:30:00Z")  # Official Wednesday/Thursday NFL injury report
        assert ev_ts is not None and pub_ts is not None
        gid = make_game_id("NFL", "2026-12-17", "SF", "LAC")
        inj = [
            {
                "record_id": make_record_id("injuries", "NFL", gid, "deommodore_lenoir", pub_ts.isoformat()),
                "sport": "NFL",
                "season": season,
                "source": self.spec.provider_id,
                "event_ts": ev_ts,
                "published_ts": pub_ts,
                "ingested_ts": now_utc,
                "available_at_ts": pub_ts,
                "data_version": "v1",
                "quality_flags": ["offline_fixture", "official_nfl_injury_report"],
                "game_id": gid,
                "team_id": make_team_id("NFL", "SF"),
                "player_id": make_player_id("NFL", "Deommodore Lenoir", "00-0036896"),
                "player_name": "Deommodore Lenoir",
                "position": "CB",
                "status": "OUT",
                "reason": "Knee",
                "report_type": "game_status",
                "practice_status": "DNP",
            }
        ]
        roster = [
            {
                "record_id": make_record_id("rosters", "NFL", season, 15, "brock_purdy"),
                "sport": "NFL",
                "season": season,
                "source": self.spec.provider_id,
                "event_ts": ev_ts,
                "published_ts": pub_ts,
                "ingested_ts": now_utc,
                "available_at_ts": pub_ts,
                "data_version": "v1",
                "quality_flags": ["offline_fixture"],
                "team_id": make_team_id("NFL", "SF"),
                "player_id": make_player_id("NFL", "Brock Purdy", "00-0037834"),
                "player_name": "Brock Purdy",
                "position": "QB",
                "depth_chart_rank": 1,
                "roster_status": "ACT",
                "week": 15,
            }
        ]
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="offline_fixture",
            records_by_table={"injuries": inj, "rosters": roster},
            raw_payloads=[("nflverse_injuries_fixture", inj)],
        )

    def fetch_live(self, *, season: int = 2026, **_: Any) -> AdapterResult:
        url = f"{self.spec.base_url}/injuries/injuries_{season}.parquet"
        df = pd.read_parquet(url)
        now_utc = datetime.now(timezone.utc)
        rows: list[dict[str, Any]] = []
        for r in df.to_dict(orient="records"):
            team = str(r.get("team") or "").strip()
            pname = str(r.get("full_name") or "").strip()
            status = str(r.get("report_status") or r.get("practice_status") or "").strip().upper()
            if not team or not pname or not status:
                continue
            pub = ensure_utc(r.get("date_modified"), allow_none=True) or now_utc
            rows.append(
                {
                    "record_id": make_record_id("injuries", "NFL", season, r.get("week"), team, pname, pub.isoformat()),
                    "sport": "NFL",
                    "season": season,
                    "source": self.spec.provider_id,
                    "event_ts": pub,
                    "published_ts": pub,
                    "ingested_ts": now_utc,
                    "available_at_ts": pub,
                    "data_version": "v1",
                    "quality_flags": ["official_nflverse_injury_parquet"],
                    "game_id": None,
                    "team_id": make_team_id("NFL", team),
                    "player_id": make_player_id("NFL", pname, str(r.get("gsis_id") or "") or None),
                    "player_name": pname,
                    "position": str(r.get("position") or "") or None,
                    "status": status,
                    "reason": str(r.get("report_primary_injury") or "") or None,
                    "report_type": "weekly_injury",
                    "practice_status": str(r.get("practice_status") or "") or None,
                }
            )
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="live",
            records_by_table={"injuries": rows},
        )


# ==============================================================================
# 6. Official NBA Injury Reports Adapter
# ==============================================================================
class OfficialNbaInjuryAdapter(BaseProviderAdapter):
    spec = ProviderSpec(
        provider_id="official_nba_injury_reports",
        display_name="Official NBA Timestamped Injury Reports (PDF)",
        sports=("NBA",),
        target_tables=("injuries",),
        official_docs_url="https://official.nba.com/nba-injury-report-2025-26-season/",
        base_url="https://ak-static.cms.nba.com/referee/injury",
        auth_env_var=None,
        requires_paid_subscription=False,
        consumes_paid_credits=False,
        cost_summary="Free official NBA public reports",
        license_notes="Public official league reports; retain timestamps and attribute NBA.com.",
        allow_raw_retention=True,
        historical_depth="Current + recent seasons via predictable UTC/ET report URLs (1:30/5:30/8:30 PM ET)",
        timestamp_granularity="Exact official NBA report publication timestamp (ET -> UTC)",
    )

    @staticmethod
    def build_report_url(report_date: str, hour_label_et: str = "05PM") -> str:
        # Official NBA URL convention: Injury-Report_YYYY-MM-DD_05PM.pdf
        return f"https://ak-static.cms.nba.com/referee/injury/Injury-Report_{report_date[:10]}_{hour_label_et}.pdf"

    @classmethod
    def parse_injury_report_text(
        cls,
        raw_text: str,
        *,
        report_date: str,
        published_ts: datetime,
        season: int = 2027,
        quality_flags: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Parse extracted text lines from an official NBA timestamped injury PDF into `injuries` rows."""
        now_utc = datetime.now(timezone.utc)
        rows: list[dict[str, Any]] = []
        status_re = re.compile(
            r"^(?P<player>[A-Za-zÀ-ÿ'’.\- ]+?,\s*[A-Za-zÀ-ÿ'’.\- ]+?)\s+"
            r"(?P<status>Out|Doubtful|Questionable|Probable|Available)\b\s*(?P<reason>.*)$"
        )
        matchup_re = re.compile(r"\b([A-Z]{2,3})@([A-Z]{2,3})\b")
        cur_game_id: str | None = None
        cur_team: str | None = None
        ev_ts = ensure_utc(f"{report_date[:10]}T23:30:00Z")
        assert ev_ts is not None

        for raw_line in raw_text.splitlines():
            line = " ".join(raw_line.split()).strip()
            if not line or line.startswith("Injury Report:") or line.startswith("Game Date"):
                continue
            m_match = matchup_re.search(line)
            if m_match:
                away_t, home_t = m_match.group(1), m_match.group(2)
                cur_game_id = make_game_id("NBA", report_date[:10], away_t, home_t)
                cur_team = home_t
            m_st = status_re.search(line)
            if m_st and cur_team:
                parts = [p.strip() for p in m_st.group("player").split(",", 1)]
                pname = f"{parts[1]} {parts[0]}".strip() if len(parts) == 2 else m_st.group("player").strip()
                st_u = m_st.group("status").upper()
                reason = m_st.group("reason").strip() or None
                rows.append(
                    {
                        "record_id": make_record_id("injuries", "NBA", cur_game_id or report_date, cur_team, pname, published_ts.isoformat()),
                        "sport": "NBA",
                        "season": season,
                        "source": cls.spec.provider_id,
                        "event_ts": ev_ts,
                        "published_ts": published_ts,
                        "ingested_ts": now_utc,
                        "available_at_ts": published_ts,
                        "data_version": "v1",
                        "quality_flags": list(quality_flags),
                        "game_id": cur_game_id,
                        "team_id": make_team_id("NBA", cur_team),
                        "player_id": make_player_id("NBA", pname),
                        "player_name": pname,
                        "position": None,
                        "status": st_u,
                        "reason": reason,
                        "report_type": "official_nba_pdf",
                        "practice_status": None,
                    }
                )
        return rows

    def fetch_offline_fixture(self, *, season: int = 2027, **_: Any) -> AdapterResult:
        now_utc = datetime.now(timezone.utc)
        ev_ts = ensure_utc("2026-12-18T02:00:00Z")
        pub_ts = ensure_utc("2026-12-17T22:30:00Z")  # 5:30 PM ET official NBA injury report
        assert ev_ts is not None and pub_ts is not None
        gid = make_game_id("NBA", "2026-12-17", "ATL", "DEN")
        rows = [
            {
                "record_id": make_record_id("injuries", "NBA", gid, "trae_young", pub_ts.isoformat()),
                "sport": "NBA",
                "season": season,
                "source": self.spec.provider_id,
                "event_ts": ev_ts,
                "published_ts": pub_ts,
                "ingested_ts": now_utc,
                "available_at_ts": pub_ts,
                "data_version": "v1",
                "quality_flags": ["offline_fixture", "official_nba_530pm_et_report"],
                "game_id": gid,
                "team_id": make_team_id("NBA", "ATL"),
                "player_id": make_player_id("NBA", "Trae Young"),
                "player_name": "Trae Young",
                "position": "PG",
                "status": "QUESTIONABLE",
                "reason": "Right Achilles Tendinitis",
                "report_type": "official_nba_0530pm_et",
                "practice_status": None,
            }
        ]
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="offline_fixture",
            records_by_table={"injuries": rows},
            raw_payloads=[("nba_injury_report_fixture", rows)],
        )

    def fetch_live(self, *, report_date: str = "", hour_label_et: str = "05PM", season: int = 2027, **_: Any) -> AdapterResult:
        import io

        rdate = report_date[:10] if report_date else datetime.now(timezone.utc).strftime("%Y-%m-%d")
        url = self.build_report_url(rdate, hour_label_et)
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=self.timeout_seconds)
        resp.raise_for_status()
        # Convert ET hour label (e.g. 01PM -> 18:00Z, 05PM -> 22:00Z, 08PM -> 01:00Z+1) conservatively
        hr_map = {"01PM": "18:30:00Z", "05PM": "22:30:00Z", "08PM": "23:59:00Z"}
        pub_ts = ensure_utc(f"{rdate}T{hr_map.get(hour_label_et.upper(), '22:30:00Z')}")
        assert pub_ts is not None
        warnings: list[str] = []
        raw_text = ""
        try:
            import pdfplumber

            with pdfplumber.open(io.BytesIO(resp.content)) as pdf:
                raw_text = "\n".join((pg.extract_text() or "") for pg in pdf.pages)
        except Exception as exc:
            warnings.append(f"PDF parse unavailable ({exc}); fetched {len(resp.content)} bytes from {url}")
            return AdapterResult(provider_id=self.spec.provider_id, mode="live", records_by_table={"injuries": []}, warnings=warnings)

        rows = self.parse_injury_report_text(
            raw_text,
            report_date=rdate,
            published_ts=pub_ts,
            season=season,
            quality_flags=[f"official_nba_{hour_label_et.lower()}_et"],
        )
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="live",
            records_by_table={"injuries": rows},
            raw_payloads=[(f"nba_injury_pdf_{rdate}_{hour_label_et}", {"url": url, "rows": len(rows), "chars": len(raw_text)})],
            warnings=warnings,
        )


# ==============================================================================
# 7. MoneyPuck NHL Adapter
# ==============================================================================
class MoneyPuckAdapter(BaseProviderAdapter):
    spec = ProviderSpec(
        provider_id="moneypuck",
        display_name="MoneyPuck NHL Expected Goals & Shot Quality",
        sports=("NHL",),
        target_tables=("team_statistics", "player_statistics"),
        official_docs_url="https://moneypuck.com/data.htm",
        base_url="https://moneypuck.com/moneypuck/playerData",
        auth_env_var=None,
        requires_paid_subscription=False,
        consumes_paid_credits=False,
        cost_summary="Free public data with mandatory attribution (`MoneyPuck.com`)",
        license_notes="Free with clear credit to MoneyPuck.com; raw archival permitted for internal research.",
        allow_raw_retention=True,
        historical_depth="2008–present game-by-game teams, skaters, goalies, lines & shot-level CSVs",
        timestamp_granularity="Post-game boxscore (`available_at_ts = game_date + 1d 05:00Z`)",
    )

    def fetch_offline_fixture(self, *, season: int = 2026, **_: Any) -> AdapterResult:
        now_utc = datetime.now(timezone.utc)
        ev_ts = ensure_utc("2026-12-17T00:00:00Z")
        avail_ts = ev_ts + timedelta(hours=5)
        assert ev_ts is not None
        gid = make_game_id("NHL", "2026-12-16", "CGY", "TBL")
        rows = [
            {
                "record_id": make_record_id("team_statistics", gid, make_team_id("NHL", "TBL"), "moneypuck"),
                "sport": "NHL",
                "season": season,
                "source": self.spec.provider_id,
                "event_ts": ev_ts,
                "published_ts": avail_ts,
                "ingested_ts": now_utc,
                "available_at_ts": avail_ts,
                "data_version": "v1",
                "quality_flags": ["offline_fixture", "attribution:MoneyPuck.com"],
                "game_id": gid,
                "team_id": make_team_id("NHL", "TBL"),
                "opponent_team_id": make_team_id("NHL", "CGY"),
                "is_home": True,
                "points_for": 3.0,
                "points_against": 2.0,
                "possessions": None,
                "off_rating": None,
                "def_rating": None,
                "efg_pct": None,
                "tov_pct": None,
                "orb_pct": None,
                "ftr": None,
                "epa_per_play": None,
                "xg_for": 3.18,
                "xg_against": 2.41,
                "hdxg_for": 1.42,
                "hdxg_against": 0.91,
                "extra_metrics_json": json.dumps({"situation": "5on5"}, sort_keys=True),
            }
        ]
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="offline_fixture",
            records_by_table={"team_statistics": rows},
        )

    def fetch_live(self, *, local_parquet: str | Path | None = None, **_: Any) -> AdapterResult:
        pq_path = Path(local_parquet) if local_parquet else (REPO_ROOT / "data" / "cache" / "moneypuck_nhl_xg.parquet")
        if pq_path.exists():
            df = pd.read_parquet(pq_path)
            df = df[df["situation"].astype(str).str.lower() == "all"].tail(500)
        else:
            url = f"{self.spec.base_url}/careers/gameByGame/all_teams.csv"
            df = pd.read_csv(url).tail(500)
        now_utc = datetime.now(timezone.utc)
        rows: list[dict[str, Any]] = []
        for r in df.to_dict(orient="records"):
            gd = str(r.get("gameDate") or "")
            if len(gd) == 8 and gd.isdigit():
                gdate = f"{gd[:4]}-{gd[4:6]}-{gd[6:8]}"
            else:
                gdate = gd[:10]
            team = str(r.get("team") or "").upper()
            if not team or len(gdate) != 10:
                continue
            ev_ts = ensure_utc(f"{gdate}T23:00:00Z")
            assert ev_ts is not None
            avail_ts = ev_ts + timedelta(hours=5)
            is_h = str(r.get("home_or_away") or "").upper() == "HOME"
            gid = f"NHL:{gdate}:game_{r.get('gameId')}"
            tid = make_team_id("NHL", team)
            rows.append(
                {
                    "record_id": make_record_id("team_statistics", gid, tid, "moneypuck"),
                    "sport": "NHL",
                    "season": int(r.get("season") or int(gdate[:4])),
                    "source": self.spec.provider_id,
                    "event_ts": ev_ts,
                    "published_ts": avail_ts,
                    "ingested_ts": now_utc,
                    "available_at_ts": avail_ts,
                    "data_version": "v1",
                    "quality_flags": ["attribution:MoneyPuck.com"],
                    "game_id": gid,
                    "team_id": tid,
                    "opponent_team_id": "NHL:team:unknown",
                    "is_home": is_h,
                    "points_for": None,
                    "points_against": None,
                    "possessions": None,
                    "off_rating": None,
                    "def_rating": None,
                    "efg_pct": None,
                    "tov_pct": None,
                    "orb_pct": None,
                    "ftr": None,
                    "epa_per_play": None,
                    "xg_for": float(r["flurryScoreVenueAdjustedxGoalsFor"]) if pd.notna(r.get("flurryScoreVenueAdjustedxGoalsFor")) else None,
                    "xg_against": float(r["flurryScoreVenueAdjustedxGoalsAgainst"]) if pd.notna(r.get("flurryScoreVenueAdjustedxGoalsAgainst")) else None,
                    "hdxg_for": float(r["highDangerxGoalsFor"]) if pd.notna(r.get("highDangerxGoalsFor")) else None,
                    "hdxg_against": float(r["highDangerxGoalsAgainst"]) if pd.notna(r.get("highDangerxGoalsAgainst")) else None,
                    "extra_metrics_json": json.dumps({"gameId": r.get("gameId"), "situation": r.get("situation")}),
                }
            )
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="local_cache" if pq_path.exists() else "live",
            records_by_table={"team_statistics": rows},
        )


# ==============================================================================
# 8. Historical Weather Forecasts Adapter (Open-Meteo Historical Forecast API)
# ==============================================================================
class HistoricalWeatherForecastAdapter(BaseProviderAdapter):
    spec = ProviderSpec(
        provider_id="open_meteo_historical_forecast",
        display_name="Open-Meteo Historical Forecast & Previous Runs API",
        sports=("NFL", "NCAAF"),
        target_tables=("weather_forecasts",),
        official_docs_url="https://open-meteo.com/en/docs/historical-forecast-api",
        base_url="https://historical-forecast-api.open-meteo.com/v1/forecast",
        auth_env_var=None,
        requires_paid_subscription=False,
        consumes_paid_credits=False,
        cost_summary="Free non-commercial API (10,000 calls/day); paid commercial plan if commercialized",
        license_notes="CC-BY-4.0 (attribution Open-Meteo.com); raw archival permitted.",
        allow_raw_retention=True,
        historical_depth="2021–present archived model forecasts (true pregame forecast, not ERA5 hindsight actuals)",
        timestamp_granularity="Hourly UTC forecasts + `previous-runs-api` lead-time runs (`previous_day1`, etc.)",
    )

    def fetch_offline_fixture(self, *, season: int = 2026, **_: Any) -> AdapterResult:
        now_utc = datetime.now(timezone.utc)
        ev_ts = ensure_utc("2026-12-20T18:00:00Z")
        pub_ts = ev_ts - timedelta(hours=24)  # T-24h pregame forecast run
        assert ev_ts is not None
        gid = make_game_id("NFL", "2026-12-20", "CHI", "BUF")
        rows = [
            {
                "record_id": make_record_id("weather_forecasts", gid, "open_meteo", "T-24h"),
                "sport": "NFL",
                "season": season,
                "source": self.spec.provider_id,
                "event_ts": ev_ts,
                "published_ts": pub_ts,
                "ingested_ts": now_utc,
                "available_at_ts": pub_ts,
                "data_version": "v1",
                "quality_flags": ["offline_fixture", "point_in_time_forecast_run"],
                "game_id": gid,
                "venue_lat": 42.7738,
                "venue_lon": -78.7870,
                "forecast_horizon_hours": 24.0,
                "is_observed_actual": False,
                "is_dome": False,
                "temp_f": 28.4,
                "wind_mph": 17.6,
                "wind_gust_mph": 26.1,
                "precip_mm": 0.4,
                "precip_prob_pct": 45.0,
            }
        ]
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="offline_fixture",
            records_by_table={"weather_forecasts": rows},
            raw_payloads=[("weather_forecast_fixture", rows)],
        )

    def fetch_live(
        self,
        *,
        game_id: str,
        event_ts: datetime | str,
        lat: float,
        lon: float,
        season: int = 2026,
        horizon_hours: float = 24.0,
        **_: Any,
    ) -> AdapterResult:
        ev = ensure_utc(event_ts)
        assert ev is not None
        d_str = ev.strftime("%Y-%m-%d")
        resp = requests.get(
            self.spec.base_url,
            params={
                "latitude": lat,
                "longitude": lon,
                "start_date": d_str,
                "end_date": d_str,
                "hourly": "temperature_2m,wind_speed_10m,wind_gusts_10m,precipitation",
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
                "timezone": "UTC",
            },
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        payload = resp.json()
        hourly = payload.get("hourly") or {}
        times = hourly.get("time") or []
        target_hr = ev.strftime("%Y-%m-%dT%H:00")
        idx = times.index(target_hr) if target_hr in times else (len(times) // 2 if times else -1)
        rows: list[dict[str, Any]] = []
        if idx >= 0:
            pub_ts = ev - timedelta(hours=float(horizon_hours))
            rows.append(
                {
                    "record_id": make_record_id("weather_forecasts", game_id, "open_meteo", f"T-{int(horizon_hours)}h"),
                    "sport": game_id.split(":")[0],
                    "season": season,
                    "source": self.spec.provider_id,
                    "event_ts": ev,
                    "published_ts": pub_ts,
                    "ingested_ts": datetime.now(timezone.utc),
                    "available_at_ts": pub_ts,
                    "data_version": "v1",
                    "quality_flags": [],
                    "game_id": game_id,
                    "venue_lat": float(lat),
                    "venue_lon": float(lon),
                    "forecast_horizon_hours": float(horizon_hours),
                    "is_observed_actual": False,
                    "is_dome": False,
                    "temp_f": float(hourly["temperature_2m"][idx]),
                    "wind_mph": float(hourly["wind_speed_10m"][idx]),
                    "wind_gust_mph": float(hourly["wind_gusts_10m"][idx]),
                    "precip_mm": float(hourly["precipitation"][idx]),
                    "precip_prob_pct": None,
                }
            )
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="live",
            records_by_table={"weather_forecasts": rows},
            raw_payloads=[(f"open_meteo_{d_str}", payload)],
        )


# ==============================================================================
# 9. Public Polymarket US Market Data Adapter (Strictly Read-Only, Zero Keys)
# ==============================================================================
class PolymarketUsPublicAdapter(BaseProviderAdapter):
    spec = ProviderSpec(
        provider_id="polymarket_us_public",
        display_name="Polymarket US Public Retail Market Data",
        sports=("NCAAB", "NFL", "NBA", "NHL", "NCAAF", "NFL_PROPS"),
        target_tables=("exchange_order_book_snapshots",),
        official_docs_url="https://docs.polymarket.us/",
        base_url="https://gateway.polymarket.us/v1",
        auth_env_var=None,
        requires_paid_subscription=False,
        consumes_paid_credits=False,
        cost_summary="Free public unauthenticated market data (read-only)",
        license_notes="Public exchange market data (CFTC-regulated US exchange); strictly read-only, zero order endpoints.",
        allow_raw_retention=True,
        historical_depth="Forward capture only (real-time snapshots/orderbook; archive continuously from Dec 2026+)",
        timestamp_granularity="Exact UTC capture timestamp (`available_at_ts = observed_ts`)",
    )

    @classmethod
    def normalize_market_book(
        cls,
        market: Mapping[str, Any],
        *,
        sport: str,
        season: int,
        game_id: str | None,
        observed_ts: datetime,
        quality_flags: Sequence[str] = (),
    ) -> dict[str, Any]:
        slug = str(market.get("slug") or "")
        mt = str(market.get("market_type") or "ML").upper()
        line = float(market["line"]) if market.get("line") is not None else None
        yes_bid = float(market["bestBidQuote"]["value"]) if isinstance(market.get("bestBidQuote"), Mapping) else market.get("yes_bid")
        yes_ask = float(market["bestAskQuote"]["value"]) if isinstance(market.get("bestAskQuote"), Mapping) else market.get("yes_ask")
        no_bid = round(1.0 - yes_ask, 4) if yes_ask is not None else None
        no_ask = round(1.0 - yes_bid, 4) if yes_bid is not None else None
        rules_str = str(market.get("rules") or "polymarket_us_full_game_ot_included_v1")
        rules_hash = canonical_hash(rules_str, length=12)
        ev_ts = ensure_utc(market.get("startTime") or observed_ts)
        assert ev_ts is not None
        cid = make_contract_id("polymarket_us", sport, game_id or slug, mt, "YES", line, rules_hash)
        return {
            "record_id": make_record_id("exchange_order_book_snapshots", "polymarket_us", slug, observed_ts.isoformat()),
            "sport": sport.upper(),
            "season": season,
            "source": cls.spec.provider_id,
            "event_ts": ev_ts,
            "published_ts": observed_ts,
            "ingested_ts": datetime.now(timezone.utc),
            "available_at_ts": observed_ts,
            "data_version": "v1",
            "quality_flags": list(quality_flags),
            "game_id": game_id,
            "contract_id": cid,
            "venue": "polymarket_us",
            "venue_ticker": slug,
            "market_type": mt,
            "line": line,
            "yes_bid": float(yes_bid) if yes_bid is not None else None,
            "yes_ask": float(yes_ask) if yes_ask is not None else None,
            "no_bid": no_bid,
            "no_ask": no_ask,
            "yes_bid_size": float(market["yes_bid_size"]) if market.get("yes_bid_size") is not None else None,
            "yes_ask_size": float(market["yes_ask_size"]) if market.get("yes_ask_size") is not None else None,
            "volume_contracts": float(market["volume"]) if market.get("volume") is not None else None,
            "sequence_num": int(market["sequence"]) if market.get("sequence") is not None else None,
            "settlement_rules_hash": rules_hash,
            "levels_json": json.dumps(market.get("levels") or {}, sort_keys=True),
        }

    def fetch_offline_fixture(self, *, sport: str = "NCAAB", season: int = 2027, **_: Any) -> AdapterResult:
        obs = ensure_utc("2026-12-17T23:00:00Z")
        assert obs is not None
        gid = make_game_id("NCAAB", "2026-12-17", "North Carolina", "Duke")
        sample = {
            "slug": "aec-cbb-unc-duke-2026-12-17",
            "market_type": "ML",
            "line": None,
            "startTime": "2026-12-18T00:00:00Z",
            "bestBidQuote": {"value": 0.35},
            "bestAskQuote": {"value": 0.37},
            "yes_bid_size": 450.0,
            "yes_ask_size": 620.0,
            "volume": 18420.0,
            "sequence": 10042,
        }
        row = self.normalize_market_book(
            sample, sport=sport, season=season, game_id=gid, observed_ts=obs, quality_flags=["offline_fixture"]
        )
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="offline_fixture",
            records_by_table={"exchange_order_book_snapshots": [row]},
            raw_payloads=[("pm_us_book_fixture", sample)],
        )

    def fetch_live(self, *, series_id: int = 10470, sport: str = "NCAAB", season: int = 2027, limit: int = 25, **_: Any) -> AdapterResult:
        obs = datetime.now(timezone.utc)
        resp = requests.get(
            f"{self.spec.base_url}/events",
            params={"series_id": series_id, "active": "true", "closed": "false", "limit": limit},
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        payload = resp.json()
        rows: list[dict[str, Any]] = []
        for ev in payload.get("events") or []:
            st = ev.get("startTime")
            for m in ev.get("markets") or []:
                if m.get("closed") or not m.get("slug"):
                    continue
                m_copy = dict(m)
                m_copy.setdefault("startTime", st)
                rows.append(
                    self.normalize_market_book(m_copy, sport=sport, season=season, game_id=None, observed_ts=obs)
                )
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="live",
            records_by_table={"exchange_order_book_snapshots": rows},
            raw_payloads=[(f"pm_us_events_{sport}", {"event_count": len(payload.get("events") or [])})],
        )


# ==============================================================================
# 10. Public Kalshi Market Data Adapter (Strictly Read-Only, Bid-Only Normalization)
# ==============================================================================
class KalshiPublicAdapter(BaseProviderAdapter):
    spec = ProviderSpec(
        provider_id="kalshi_public",
        display_name="Kalshi Public Market Data (Trade API v2)",
        sports=("NCAAB", "NFL", "NBA", "NHL", "NCAAF"),
        target_tables=("exchange_order_book_snapshots",),
        official_docs_url="https://docs.kalshi.com/getting_started/quick_start_market_data",
        base_url="https://api.elections.kalshi.com/trade-api/v2",
        auth_env_var=None,
        requires_paid_subscription=False,
        consumes_paid_credits=False,
        cost_summary="Free public unauthenticated market data (read-only REST)",
        license_notes="CFTC-regulated exchange public endpoints; subject to Kalshi Developer Agreement. Zero trading/order calls.",
        allow_raw_retention=True,
        historical_depth="Live L2 orderbooks + public trades & historical settled markets/candlesticks",
        timestamp_granularity="Exact UTC receipt timestamp & trade timestamps",
    )

    @classmethod
    def normalize_kalshi_orderbook(
        cls,
        ticker: str,
        orderbook_payload: Mapping[str, Any],
        *,
        sport: str,
        season: int,
        game_id: str | None,
        market_type: str = "ML",
        line: float | None = None,
        event_ts: datetime | str | None = None,
        observed_ts: datetime | None = None,
        rules_text: str = "kalshi_sports_binary_v1",
        quality_flags: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Normalize Kalshi's bid-only binary orderbook (`yes` bids + `no` bids in cents or dollars).

        Kalshi Trade API v2 returns YES bids and NO bids only:
          - `yes_ask = 1.0 - best_no_bid`
          - `no_ask  = 1.0 - best_yes_bid`
        """
        obs = ensure_utc(observed_ts or datetime.now(timezone.utc))
        ev = ensure_utc(event_ts or obs)
        assert obs is not None and ev is not None

        ob = orderbook_payload.get("orderbook") or orderbook_payload
        yes_levels = ob.get("yes") or []
        no_levels = ob.get("no") or []

        def _parse_best(levels: Sequence[Any]) -> tuple[float | None, float | None]:
            parsed: list[tuple[float, float]] = []
            for lv in levels:
                if isinstance(lv, (list, tuple)) and len(lv) >= 2:
                    px = float(lv[0])
                    sz = float(lv[1])
                    if px > 1.0:
                        px = px / 100.0  # Convert cents (1..99) to dollars (0.01..0.99)
                    parsed.append((round(px, 4), sz))
            if not parsed:
                return None, None
            best = max(parsed, key=lambda x: x[0])
            return best[0], best[1]

        best_yb, best_yb_sz = _parse_best(yes_levels)
        best_nb, best_nb_sz = _parse_best(no_levels)
        yes_ask = round(1.0 - best_nb, 4) if best_nb is not None else None
        no_ask = round(1.0 - best_yb, 4) if best_yb is not None else None
        rules_hash = canonical_hash(rules_text, length=12)
        cid = make_contract_id("kalshi", sport, game_id or ticker, market_type, "YES", line, rules_hash)
        return {
            "record_id": make_record_id("exchange_order_book_snapshots", "kalshi", ticker, obs.isoformat()),
            "sport": sport.upper(),
            "season": season,
            "source": cls.spec.provider_id,
            "event_ts": ev,
            "published_ts": obs,
            "ingested_ts": datetime.now(timezone.utc),
            "available_at_ts": obs,
            "data_version": "v1",
            "quality_flags": list(quality_flags),
            "game_id": game_id,
            "contract_id": cid,
            "venue": "kalshi",
            "venue_ticker": ticker,
            "market_type": market_type.upper(),
            "line": line,
            "yes_bid": best_yb,
            "yes_ask": yes_ask,
            "no_bid": best_nb,
            "no_ask": no_ask,
            "yes_bid_size": best_yb_sz,
            "yes_ask_size": best_nb_sz,
            "volume_contracts": None,
            "sequence_num": None,
            "settlement_rules_hash": rules_hash,
            "levels_json": json.dumps({"yes_bids": yes_levels, "no_bids": no_levels}, sort_keys=True),
        }

    def fetch_offline_fixture(self, *, sport: str = "NCAAB", season: int = 2027, **_: Any) -> AdapterResult:
        obs = ensure_utc("2026-12-17T23:00:00Z")
        assert obs is not None
        gid = make_game_id("NCAAB", "2026-12-17", "North Carolina", "Duke")
        # Kalshi returns cents [price_cents, qty] for YES bids and NO bids only:
        # best YES bid = 36c, best NO bid = 62c -> implied YES ask = 38c, NO ask = 64c
        sample_ob = {"orderbook": {"yes": [[34, 200], [36, 310]], "no": [[60, 150], [62, 400]]}}
        row = self.normalize_kalshi_orderbook(
            "KXNCAABGAME-26DEC17UNCDUKE-UNC",
            sample_ob,
            sport=sport,
            season=season,
            game_id=gid,
            market_type="ML",
            event_ts="2026-12-18T00:00:00Z",
            observed_ts=obs,
            quality_flags=["offline_fixture"],
        )
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="offline_fixture",
            records_by_table={"exchange_order_book_snapshots": [row]},
            raw_payloads=[("kalshi_ob_fixture", sample_ob)],
        )

    def fetch_live(
        self,
        *,
        ticker: str,
        sport: str = "NCAAB",
        season: int = 2027,
        game_id: str | None = None,
        market_type: str = "ML",
        line: float | None = None,
        **_: Any,
    ) -> AdapterResult:
        obs = datetime.now(timezone.utc)
        resp = requests.get(
            f"{self.spec.base_url}/markets/{ticker}/orderbook",
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        payload = resp.json()
        row = self.normalize_kalshi_orderbook(
            ticker,
            payload,
            sport=sport,
            season=season,
            game_id=game_id,
            market_type=market_type,
            line=line,
            observed_ts=obs,
        )
        return AdapterResult(
            provider_id=self.spec.provider_id,
            mode="live",
            records_by_table={"exchange_order_book_snapshots": [row]},
            raw_payloads=[(f"kalshi_ob_{ticker}", payload)],
        )


ALL_ADAPTER_CLASSES: tuple[type[BaseProviderAdapter], ...] = (
    TheOddsApiHistoricalAdapter,
    KenPomOfficialApiAdapter,
    CollegeBasketballDataAdapter,
    BartTorvikAdapter,
    NflverseAdapter,
    OfficialNbaInjuryAdapter,
    MoneyPuckAdapter,
    HistoricalWeatherForecastAdapter,
    PolymarketUsPublicAdapter,
    KalshiPublicAdapter,
)

ADAPTER_BY_ID: dict[str, type[BaseProviderAdapter]] = {
    cls.spec.provider_id: cls for cls in ALL_ADAPTER_CLASSES
}


def get_provider_coverage_matrix() -> list[dict[str, Any]]:
    """Return structured coverage, licensing, cost, and credential-presence matrix for all 10 adapters."""
    return [cls.spec.to_coverage_row() for cls in ALL_ADAPTER_CLASSES]
