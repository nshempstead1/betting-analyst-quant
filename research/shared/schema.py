"""Canonical Entity IDs and PyArrow Schemas for the 17 Shared Research Datasets.

Every table in the research lake enforces mandatory point-in-time provenance columns:
  - record_id       : Deterministic primary/idempotency key
  - sport           : Canonical sport code (NCAAB, NBA, NHL, NFL, NCAAF)
  - season          : Partition integer season year
  - source          : Upstream provider identifier (e.g. barttorvik, kenpom_api, cbbd, nflverse)
  - event_ts        : Scheduled or actual event timestamp (UTC)
  - published_ts    : Provider publication timestamp (UTC, nullable if unknown)
  - ingested_ts     : Local ingestion timestamp (UTC)
  - available_at_ts : Earliest UTC timestamp when this record could legally be known
  - data_version    : Schema/feed version string (e.g. "v1")
  - quality_flags   : JSON array of provenance/leak/staleness flags (e.g. '[]')
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import date, datetime, timezone
from typing import Any, Mapping

import pyarrow as pa

VALID_SPORTS: frozenset[str] = frozenset({"NCAAB", "NBA", "NHL", "NFL", "NCAAF", "NFL_PROPS"})

TS_UTC = pa.timestamp("us", tz="UTC")


def ensure_utc(value: Any, *, allow_none: bool = False) -> datetime | None:
    """Coerce an ISO string, date, or datetime to a timezone-aware UTC datetime."""
    if value is None or (isinstance(value, float) and value != value):
        if allow_none:
            return None
        raise ValueError("Timestamp is required and cannot be None/NaN")
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    text = str(value).strip()
    if not text:
        if allow_none:
            return None
        raise ValueError("Empty timestamp string")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        return datetime.fromisoformat(text + "T00:00:00+00:00").astimezone(timezone.utc)
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def normalize_team_slug(name: str) -> str:
    """Deterministic ASCII slug for canonical team/entity IDs."""
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    s = s.lower().strip().replace("'", "").replace("’", "")
    s = s.replace("&", "and")
    s = re.sub(r"\bstate\b", "st", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "unknown"


def canonical_hash(payload: Any, *, length: int = 16) -> str:
    """Deterministic SHA-256 hex digest for JSON-serializable structures."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:length]


def make_team_id(sport: str, canonical_name: str) -> str:
    return f"{sport.upper().strip()}:team:{normalize_team_slug(canonical_name)}"


def make_player_id(sport: str, player_name: str, external_id: str | None = None) -> str:
    if external_id and str(external_id).strip():
        ext = re.sub(r"[^a-zA-Z0-9_-]+", "", str(external_id).strip())
        return f"{sport.upper().strip()}:player:{ext}"
    return f"{sport.upper().strip()}:player:{normalize_team_slug(player_name)}"


def make_game_id(
    sport: str,
    game_date: str | date | datetime,
    away_team: str,
    home_team: str,
    *,
    doubleheader_seq: int = 0,
) -> str:
    if isinstance(game_date, datetime):
        d_str = game_date.astimezone(timezone.utc).strftime("%Y-%m-%d")
    elif isinstance(game_date, date):
        d_str = game_date.isoformat()
    else:
        d_str = str(game_date).strip()[:10]
    a_slug = normalize_team_slug(away_team)
    h_slug = normalize_team_slug(home_team)
    suffix = f":{doubleheader_seq}" if doubleheader_seq else ""
    return f"{sport.upper().strip()}:{d_str}:{a_slug}@{h_slug}{suffix}"


def make_contract_id(
    venue: str,
    sport: str,
    game_id: str,
    market_type: str,
    side: str,
    line: float | None = None,
    rules_hash: str = "default",
) -> str:
    ln = "ml" if line is None else f"{float(line):+.2f}"
    return f"{venue.lower().strip()}:{sport.upper().strip()}:{game_id}:{market_type.upper().strip()}:{side.upper().strip()}:{ln}:{rules_hash[:8]}"


def make_record_id(table: str, *parts: Any) -> str:
    return f"{table}:{canonical_hash(list(parts), length=20)}"


def _provenance_fields() -> list[pa.Field]:
    return [
        pa.field("record_id", pa.string(), nullable=False),
        pa.field("sport", pa.string(), nullable=False),
        pa.field("season", pa.int32(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("event_ts", TS_UTC, nullable=False),
        pa.field("published_ts", TS_UTC, nullable=True),
        pa.field("ingested_ts", TS_UTC, nullable=False),
        pa.field("available_at_ts", TS_UTC, nullable=False),
        pa.field("data_version", pa.string(), nullable=False),
        pa.field("quality_flags", pa.string(), nullable=False),
    ]


def _schema(*extra_fields: pa.Field) -> pa.Schema:
    return pa.schema(_provenance_fields() + list(extra_fields))


TABLE_SCHEMAS: dict[str, pa.Schema] = {
    "games": _schema(
        pa.field("game_id", pa.string(), nullable=False),
        pa.field("source_game_id", pa.string(), nullable=True),
        pa.field("game_date", pa.string(), nullable=False),
        pa.field("home_team_id", pa.string(), nullable=False),
        pa.field("away_team_id", pa.string(), nullable=False),
        pa.field("home_team_name", pa.string(), nullable=False),
        pa.field("away_team_name", pa.string(), nullable=False),
        pa.field("home_conference", pa.string(), nullable=True),
        pa.field("away_conference", pa.string(), nullable=True),
        pa.field("is_conference_game", pa.bool_(), nullable=True),
        pa.field("neutral_site", pa.bool_(), nullable=False),
        pa.field("venue_name", pa.string(), nullable=True),
        pa.field("venue_lat", pa.float64(), nullable=True),
        pa.field("venue_lon", pa.float64(), nullable=True),
        pa.field("roof_type", pa.string(), nullable=True),
        pa.field("status", pa.string(), nullable=False),
    ),
    "teams": _schema(
        pa.field("team_id", pa.string(), nullable=False),
        pa.field("canonical_name", pa.string(), nullable=False),
        pa.field("abbreviation", pa.string(), nullable=True),
        pa.field("conference", pa.string(), nullable=True),
        pa.field("division", pa.string(), nullable=True),
        pa.field("aliases_json", pa.string(), nullable=True),
        pa.field("home_venue", pa.string(), nullable=True),
        pa.field("altitude_ft", pa.float64(), nullable=True),
    ),
    "players": _schema(
        pa.field("player_id", pa.string(), nullable=False),
        pa.field("full_name", pa.string(), nullable=False),
        pa.field("position", pa.string(), nullable=True),
        pa.field("team_id", pa.string(), nullable=True),
        pa.field("external_ids_json", pa.string(), nullable=True),
        pa.field("height_in", pa.float64(), nullable=True),
        pa.field("weight_lb", pa.float64(), nullable=True),
        pa.field("class_year", pa.string(), nullable=True),
    ),
    "rosters": _schema(
        pa.field("team_id", pa.string(), nullable=False),
        pa.field("player_id", pa.string(), nullable=False),
        pa.field("player_name", pa.string(), nullable=False),
        pa.field("position", pa.string(), nullable=True),
        pa.field("depth_chart_rank", pa.int32(), nullable=True),
        pa.field("roster_status", pa.string(), nullable=True),
        pa.field("week", pa.int32(), nullable=True),
    ),
    "team_statistics": _schema(
        pa.field("game_id", pa.string(), nullable=False),
        pa.field("team_id", pa.string(), nullable=False),
        pa.field("opponent_team_id", pa.string(), nullable=False),
        pa.field("is_home", pa.bool_(), nullable=False),
        pa.field("points_for", pa.float64(), nullable=True),
        pa.field("points_against", pa.float64(), nullable=True),
        pa.field("possessions", pa.float64(), nullable=True),
        pa.field("off_rating", pa.float64(), nullable=True),
        pa.field("def_rating", pa.float64(), nullable=True),
        pa.field("efg_pct", pa.float64(), nullable=True),
        pa.field("tov_pct", pa.float64(), nullable=True),
        pa.field("orb_pct", pa.float64(), nullable=True),
        pa.field("ftr", pa.float64(), nullable=True),
        pa.field("epa_per_play", pa.float64(), nullable=True),
        pa.field("xg_for", pa.float64(), nullable=True),
        pa.field("xg_against", pa.float64(), nullable=True),
        pa.field("hdxg_for", pa.float64(), nullable=True),
        pa.field("hdxg_against", pa.float64(), nullable=True),
        pa.field("extra_metrics_json", pa.string(), nullable=True),
    ),
    "player_statistics": _schema(
        pa.field("game_id", pa.string(), nullable=True),
        pa.field("player_id", pa.string(), nullable=False),
        pa.field("team_id", pa.string(), nullable=False),
        pa.field("opponent_team_id", pa.string(), nullable=True),
        pa.field("player_name", pa.string(), nullable=False),
        pa.field("position", pa.string(), nullable=True),
        pa.field("week", pa.int32(), nullable=True),
        pa.field("minutes_or_snaps", pa.float64(), nullable=True),
        pa.field("stats_json", pa.string(), nullable=False),
    ),
    "play_by_play": _schema(
        pa.field("game_id", pa.string(), nullable=False),
        pa.field("play_id", pa.string(), nullable=False),
        pa.field("period", pa.int32(), nullable=True),
        pa.field("clock_seconds", pa.float64(), nullable=True),
        pa.field("offense_team_id", pa.string(), nullable=True),
        pa.field("defense_team_id", pa.string(), nullable=True),
        pa.field("play_type", pa.string(), nullable=True),
        pa.field("epa", pa.float64(), nullable=True),
        pa.field("xg", pa.float64(), nullable=True),
        pa.field("score_home", pa.int32(), nullable=True),
        pa.field("score_away", pa.int32(), nullable=True),
        pa.field("payload_json", pa.string(), nullable=True),
    ),
    "injuries": _schema(
        pa.field("game_id", pa.string(), nullable=True),
        pa.field("team_id", pa.string(), nullable=False),
        pa.field("player_id", pa.string(), nullable=False),
        pa.field("player_name", pa.string(), nullable=False),
        pa.field("position", pa.string(), nullable=True),
        pa.field("status", pa.string(), nullable=False),
        pa.field("reason", pa.string(), nullable=True),
        pa.field("report_type", pa.string(), nullable=True),
        pa.field("practice_status", pa.string(), nullable=True),
    ),
    "projected_lineups": _schema(
        pa.field("game_id", pa.string(), nullable=False),
        pa.field("team_id", pa.string(), nullable=False),
        pa.field("player_id", pa.string(), nullable=False),
        pa.field("player_name", pa.string(), nullable=False),
        pa.field("role", pa.string(), nullable=False),
        pa.field("start_probability", pa.float64(), nullable=True),
        pa.field("projected_minutes", pa.float64(), nullable=True),
    ),
    "confirmed_starters": _schema(
        pa.field("game_id", pa.string(), nullable=False),
        pa.field("team_id", pa.string(), nullable=False),
        pa.field("player_id", pa.string(), nullable=False),
        pa.field("player_name", pa.string(), nullable=False),
        pa.field("role", pa.string(), nullable=False),
        pa.field("confirmation_source", pa.string(), nullable=False),
        pa.field("is_postgame_boxscore", pa.bool_(), nullable=False),
    ),
    "weather_forecasts": _schema(
        pa.field("game_id", pa.string(), nullable=False),
        pa.field("venue_lat", pa.float64(), nullable=True),
        pa.field("venue_lon", pa.float64(), nullable=True),
        pa.field("forecast_horizon_hours", pa.float64(), nullable=True),
        pa.field("is_observed_actual", pa.bool_(), nullable=False),
        pa.field("is_dome", pa.bool_(), nullable=False),
        pa.field("temp_f", pa.float64(), nullable=True),
        pa.field("wind_mph", pa.float64(), nullable=True),
        pa.field("wind_gust_mph", pa.float64(), nullable=True),
        pa.field("precip_mm", pa.float64(), nullable=True),
        pa.field("precip_prob_pct", pa.float64(), nullable=True),
    ),
    "historical_sportsbook_odds": _schema(
        pa.field("game_id", pa.string(), nullable=False),
        pa.field("bookmaker", pa.string(), nullable=False),
        pa.field("market_type", pa.string(), nullable=False),
        pa.field("horizon_bucket", pa.string(), nullable=False),
        pa.field("minutes_before_start", pa.float64(), nullable=True),
        pa.field("line", pa.float64(), nullable=True),
        pa.field("side_a_label", pa.string(), nullable=False),
        pa.field("side_b_label", pa.string(), nullable=False),
        pa.field("side_a_decimal_odds", pa.float64(), nullable=False),
        pa.field("side_b_decimal_odds", pa.float64(), nullable=False),
        pa.field("side_a_novig_prob", pa.float64(), nullable=False),
        pa.field("side_b_novig_prob", pa.float64(), nullable=False),
        pa.field("overround", pa.float64(), nullable=False),
        pa.field("settlement_rules", pa.string(), nullable=False),
        pa.field("is_closing_line", pa.bool_(), nullable=False),
    ),
    "exchange_order_book_snapshots": _schema(
        pa.field("game_id", pa.string(), nullable=True),
        pa.field("contract_id", pa.string(), nullable=False),
        pa.field("venue", pa.string(), nullable=False),
        pa.field("venue_ticker", pa.string(), nullable=False),
        pa.field("market_type", pa.string(), nullable=False),
        pa.field("line", pa.float64(), nullable=True),
        pa.field("yes_bid", pa.float64(), nullable=True),
        pa.field("yes_ask", pa.float64(), nullable=True),
        pa.field("no_bid", pa.float64(), nullable=True),
        pa.field("no_ask", pa.float64(), nullable=True),
        pa.field("yes_bid_size", pa.float64(), nullable=True),
        pa.field("yes_ask_size", pa.float64(), nullable=True),
        pa.field("volume_contracts", pa.float64(), nullable=True),
        pa.field("sequence_num", pa.int64(), nullable=True),
        pa.field("settlement_rules_hash", pa.string(), nullable=False),
        pa.field("levels_json", pa.string(), nullable=True),
    ),
    "team_ratings": _schema(
        pa.field("team_id", pa.string(), nullable=False),
        pa.field("team_name", pa.string(), nullable=False),
        pa.field("rating_system", pa.string(), nullable=False),
        pa.field("as_of_date", pa.string(), nullable=False),
        pa.field("adj_em", pa.float64(), nullable=True),
        pa.field("adj_oe", pa.float64(), nullable=True),
        pa.field("adj_de", pa.float64(), nullable=True),
        pa.field("adj_tempo", pa.float64(), nullable=True),
        pa.field("rank", pa.int32(), nullable=True),
        pa.field("sos", pa.float64(), nullable=True),
        pa.field("luck", pa.float64(), nullable=True),
        pa.field("extra_json", pa.string(), nullable=True),
    ),
    "model_predictions": _schema(
        pa.field("prediction_id", pa.string(), nullable=False),
        pa.field("experiment_id", pa.string(), nullable=False),
        pa.field("provider", pa.string(), nullable=False),
        pa.field("model_version", pa.string(), nullable=False),
        pa.field("config_hash", pa.string(), nullable=False),
        pa.field("data_snapshot_hash", pa.string(), nullable=False),
        pa.field("game_id", pa.string(), nullable=False),
        pa.field("market_type", pa.string(), nullable=False),
        pa.field("side", pa.string(), nullable=False),
        pa.field("line", pa.float64(), nullable=True),
        pa.field("decision_cutoff_ts", TS_UTC, nullable=False),
        pa.field("horizon_bucket", pa.string(), nullable=False),
        pa.field("raw_prob", pa.float64(), nullable=False),
        pa.field("calibrated_prob", pa.float64(), nullable=False),
        pa.field("pred_margin_home", pa.float64(), nullable=True),
        pa.field("pred_total", pa.float64(), nullable=True),
        pa.field("uncertainty_std", pa.float64(), nullable=True),
        pa.field("is_holdout", pa.bool_(), nullable=False),
        pa.field("features_available_at_ts", TS_UTC, nullable=False),
    ),
    "model_performance": _schema(
        pa.field("evaluation_id", pa.string(), nullable=False),
        pa.field("experiment_id", pa.string(), nullable=False),
        pa.field("provider", pa.string(), nullable=False),
        pa.field("model_version", pa.string(), nullable=False),
        pa.field("market_type", pa.string(), nullable=False),
        pa.field("split_name", pa.string(), nullable=False),
        pa.field("slice_name", pa.string(), nullable=False),
        pa.field("n_obs", pa.int32(), nullable=False),
        pa.field("log_loss", pa.float64(), nullable=True),
        pa.field("brier_score", pa.float64(), nullable=True),
        pa.field("ece", pa.float64(), nullable=True),
        pa.field("margin_mae", pa.float64(), nullable=True),
        pa.field("total_mae", pa.float64(), nullable=True),
        pa.field("mean_clv", pa.float64(), nullable=True),
        pa.field("paper_roi", pa.float64(), nullable=True),
        pa.field("max_drawdown", pa.float64(), nullable=True),
        pa.field("metrics_json", pa.string(), nullable=False),
    ),
    "official_results": _schema(
        pa.field("game_id", pa.string(), nullable=False),
        pa.field("home_team_id", pa.string(), nullable=False),
        pa.field("away_team_id", pa.string(), nullable=False),
        pa.field("home_score", pa.float64(), nullable=True),
        pa.field("away_score", pa.float64(), nullable=True),
        pa.field("margin_home", pa.float64(), nullable=True),
        pa.field("total_points", pa.float64(), nullable=True),
        pa.field("home_win", pa.int32(), nullable=True),
        pa.field("went_to_ot", pa.bool_(), nullable=True),
        pa.field("settlement_status", pa.string(), nullable=False),
        pa.field("rules_version", pa.string(), nullable=False),
        pa.field("is_final", pa.bool_(), nullable=False),
    ),
}

ALL_TABLES: tuple[str, ...] = tuple(TABLE_SCHEMAS.keys())


def validate_record(table: str, row: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and coerce one record against the canonical schema for `table`.

    Enforces:
      - Table exists in TABLE_SCHEMAS
      - All non-nullable columns are present and non-null
      - UTC timestamps are timezone-aware
      - Point-in-time invariant: for model_predictions, features_available_at_ts <= decision_cutoff_ts
      - If published_ts is given and available_at_ts < published_ts, raises ValueError (lookahead)
    """
    if table not in TABLE_SCHEMAS:
        raise ValueError(f"Unknown research table '{table}'. Expected one of: {', '.join(ALL_TABLES)}")

    schema = TABLE_SCHEMAS[table]
    out: dict[str, Any] = {}
    for field in schema:
        name = field.name
        val = row.get(name)
        if name == "quality_flags" and val is None:
            val = "[]"
        elif name == "quality_flags" and isinstance(val, (list, tuple, set)):
            val = json.dumps(sorted(str(x) for x in val))
        elif name == "data_version" and (val is None or str(val).strip() == ""):
            val = "v1"
        elif name == "ingested_ts" and val is None:
            val = datetime.now(timezone.utc)

        if pa.types.is_timestamp(field.type):
            val = ensure_utc(val, allow_none=field.nullable)
        elif val is None:
            if not field.nullable:
                raise ValueError(f"Table '{table}' missing required non-null field '{name}'")
        elif pa.types.is_string(field.type):
            val = str(val)
        elif pa.types.is_boolean(field.type):
            val = bool(val)
        elif pa.types.is_integer(field.type):
            val = int(val)
        elif pa.types.is_floating(field.type):
            val = float(val)

        out[name] = val

    sport = str(out["sport"]).upper().strip()
    if sport not in VALID_SPORTS:
        raise ValueError(f"Invalid sport '{sport}' in table '{table}'")
    out["sport"] = sport

    if out.get("published_ts") is not None and out["available_at_ts"] < out["published_ts"]:
        raise ValueError(
            f"Point-in-time violation in '{table}': available_at_ts ({out['available_at_ts'].isoformat()}) "
            f"< published_ts ({out['published_ts'].isoformat()})"
        )

    if table == "model_predictions":
        if out["features_available_at_ts"] > out["decision_cutoff_ts"]:
            raise ValueError(
                f"Lookahead violation in model_predictions: features_available_at_ts "
                f"({out['features_available_at_ts'].isoformat()}) > decision_cutoff_ts ({out['decision_cutoff_ts'].isoformat()})"
            )
        for pcol in ("raw_prob", "calibrated_prob"):
            if not (0.0 <= out[pcol] <= 1.0):
                raise ValueError(f"Probability {pcol}={out[pcol]} out of [0, 1]")

    return out
