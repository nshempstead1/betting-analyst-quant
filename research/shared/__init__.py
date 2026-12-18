"""Shared multi-agent quantitative sports research foundation.

Strictly read-only with respect to live exchanges and trading.
Provides canonical schemas, point-in-time DuckDB/Parquet storage,
multi-provider data adapters, historical odds normalization, and
common prediction/experiment interfaces shared by Gemini, Claude, and OpenAI.
"""

from research.shared.schema import (
    ALL_TABLES,
    TABLE_SCHEMAS,
    canonical_hash,
    ensure_utc,
    make_contract_id,
    make_game_id,
    make_player_id,
    make_record_id,
    make_team_id,
    normalize_team_slug,
    validate_record,
)

__all__ = [
    "ALL_TABLES",
    "TABLE_SCHEMAS",
    "canonical_hash",
    "ensure_utc",
    "make_contract_id",
    "make_game_id",
    "make_player_id",
    "make_record_id",
    "make_team_id",
    "normalize_team_slug",
    "validate_record",
]
