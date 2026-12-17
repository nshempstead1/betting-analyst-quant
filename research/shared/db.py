"""Shared DuckDB + Partitioned Parquet Research Database.

Storage Layout under `<lake_root>` (default: `data/research_lake`):
  - `parquet/<table>/sport=<SPORT>/season=<SEASON>/part-<batch_hash>.parquet`
  - `raw/<source>/<dataset>/<YYYY-MM-DD>/<batch_id>.json.gz` (when licensing permits)
  - `checkpoints/ingestion_checkpoints.json` (incremental watermarks & idempotency ledger)
  - `research.duckdb` (DuckDB catalog exposing deduplicated SQL views over all 17 Parquet tables)

Key Guarantees:
  1. Point-in-time safety: `as_of_query(table, as_of_ts)` ALWAYS filters
     `available_at_ts <= as_of_ts`, preventing future data from entering historical features.
  2. Idempotency & deduplication: re-ingesting identical batches is a no-op via checkpoint
     batch hashes, and DuckDB views deduplicate by `record_id` keeping the latest `ingested_ts`.
  3. Licensing compliance: `archive_raw_payload()` explicitly refuses to persist raw responses
     unless `allow_raw_retention=True`.
  4. Concurrency: read-only connections (`read_only=True`) allow Gemini, Claude, and OpenAI
     workers to query immutable Parquet partitions concurrently without write lock contention.
"""

from __future__ import annotations

import gzip
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from research.shared.schema import (
    ALL_TABLES,
    TABLE_SCHEMAS,
    canonical_hash,
    ensure_utc,
    validate_record,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LAKE_ROOT = REPO_ROOT / "data" / "research_lake"


class ResearchDatabase:
    """Embedded DuckDB + Hive-partitioned Parquet research lake."""

    def __init__(self, lake_root: str | Path = DEFAULT_LAKE_ROOT, *, read_only: bool = False) -> None:
        self.lake_root = Path(lake_root)
        self.parquet_root = self.lake_root / "parquet"
        self.raw_root = self.lake_root / "raw"
        self.checkpoints_path = self.lake_root / "checkpoints" / "ingestion_checkpoints.json"
        self.duckdb_path = self.lake_root / "research.duckdb"
        self.read_only = read_only

        if not read_only:
            self.parquet_root.mkdir(parents=True, exist_ok=True)
            self.raw_root.mkdir(parents=True, exist_ok=True)
            self.checkpoints_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_catalog()

    def _connect(self, *, read_only: bool | None = None) -> duckdb.DuckDBPyConnection:
        ro = self.read_only if read_only is None else read_only
        if ro and not self.duckdb_path.exists():
            # Fallback to in-memory DuckDB if read-only caller opens before catalog init
            return duckdb.connect(":memory:")
        return duckdb.connect(str(self.duckdb_path), read_only=ro)

    def _init_catalog(self) -> None:
        with self._connect(read_only=False) as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS _lake_metadata (
                    table_name VARCHAR PRIMARY KEY,
                    schema_version VARCHAR,
                    updated_utc TIMESTAMPTZ,
                    partition_count BIGINT
                )
                """
            )
            self._refresh_views_conn(con)

    def _table_parquet_files(self, table: str) -> list[Path]:
        tdir = self.parquet_root / table
        if not tdir.exists():
            return []
        return sorted(tdir.rglob("*.parquet"))

    def _refresh_views_conn(self, con: duckdb.DuckDBPyConnection) -> None:
        now_utc = datetime.now(timezone.utc)
        for table in ALL_TABLES:
            files = self._table_parquet_files(table)
            if files:
                glob_path = str((self.parquet_root / table / "**" / "*.parquet")).replace("'", "''")
                con.execute(
                    f"""
                    CREATE OR REPLACE VIEW {table} AS
                    SELECT * EXCLUDE (_rn) FROM (
                        SELECT *, ROW_NUMBER() OVER (
                            PARTITION BY record_id
                            ORDER BY ingested_ts DESC, data_version DESC
                        ) AS _rn
                        FROM read_parquet('{glob_path}', hive_partitioning=false, union_by_name=true)
                    ) WHERE _rn = 1
                    """
                )
            else:
                # Create an empty typed view so SQL queries against unpopulated tables never fail
                empty_cols = []
                for field in TABLE_SCHEMAS[table]:
                    if pa.types.is_timestamp(field.type):
                        sql_t = "TIMESTAMPTZ"
                    elif pa.types.is_boolean(field.type):
                        sql_t = "BOOLEAN"
                    elif pa.types.is_int64(field.type):
                        sql_t = "BIGINT"
                    elif pa.types.is_integer(field.type):
                        sql_t = "INTEGER"
                    elif pa.types.is_floating(field.type):
                        sql_t = "DOUBLE"
                    else:
                        sql_t = "VARCHAR"
                    empty_cols.append(f"CAST(NULL AS {sql_t}) AS {field.name}")
                con.execute(
                    f"CREATE OR REPLACE VIEW {table} AS SELECT {', '.join(empty_cols)} WHERE FALSE"
                )
            con.execute(
                """
                INSERT OR REPLACE INTO _lake_metadata (table_name, schema_version, updated_utc, partition_count)
                VALUES (?, ?, ?, ?)
                """,
                [table, "v1", now_utc, len(files)],
            )

    def refresh_views(self) -> None:
        if self.read_only:
            raise PermissionError("Cannot refresh catalog views in read-only mode")
        with self._connect(read_only=False) as con:
            self._refresh_views_conn(con)

    # ------------------------------------------------------------------
    # Checkpoints (incremental, idempotent, resumable ingestion)
    # ------------------------------------------------------------------
    def load_checkpoints(self) -> dict[str, Any]:
        if not self.checkpoints_path.exists():
            return {"jobs": {}, "batches": {}}
        try:
            return json.loads(self.checkpoints_path.read_text(encoding="utf-8"))
        except Exception:
            return {"jobs": {}, "batches": {}}

    def save_checkpoints(self, state: Mapping[str, Any]) -> None:
        if self.read_only:
            raise PermissionError("Cannot write checkpoints in read-only mode")
        self.checkpoints_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.checkpoints_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.checkpoints_path)

    def get_job_watermark(self, job_key: str) -> str | None:
        cp = self.load_checkpoints()
        return (cp.get("jobs") or {}).get(job_key, {}).get("watermark")

    def set_job_watermark(self, job_key: str, watermark: str, *, meta: Mapping[str, Any] | None = None) -> None:
        cp = self.load_checkpoints()
        cp.setdefault("jobs", {})[job_key] = {
            "watermark": str(watermark),
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "meta": dict(meta or {}),
        }
        self.save_checkpoints(cp)

    # ------------------------------------------------------------------
    # Raw Payload Archival (license-gated)
    # ------------------------------------------------------------------
    def archive_raw_payload(
        self,
        source: str,
        dataset: str,
        payload: Any,
        *,
        allow_raw_retention: bool,
        batch_id: str | None = None,
        captured_ts: datetime | None = None,
    ) -> Path | None:
        """Archive immutable raw source payload as gzip JSON ONLY when licensing permits."""
        if self.read_only:
            raise PermissionError("Cannot archive raw payloads in read-only mode")
        if not allow_raw_retention:
            return None
        ts = ensure_utc(captured_ts or datetime.now(timezone.utc))
        assert ts is not None
        day_dir = self.raw_root / source / dataset / ts.strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        bid = batch_id or canonical_hash({"source": source, "dataset": dataset, "payload": payload}, length=16)
        target = day_dir / f"{bid}.json.gz"
        if target.exists():
            return target
        wrapper = {
            "source": source,
            "dataset": dataset,
            "batch_id": bid,
            "captured_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "payload": payload,
        }
        tmp = target.with_suffix(".gz.tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            json.dump(wrapper, fh, sort_keys=True, default=str)
        os.replace(tmp, target)
        return target

    # ------------------------------------------------------------------
    # Partitioned Parquet Ingestion (incremental + idempotent)
    # ------------------------------------------------------------------
    def write_records(
        self,
        table: str,
        records: Iterable[Mapping[str, Any]],
        *,
        batch_key: str | None = None,
        skip_if_batch_exists: bool = True,
        refresh_catalog: bool = True,
    ) -> dict[str, Any]:
        """Validate, partition by (sport, season), atomically write Parquet, and refresh DuckDB views."""
        if self.read_only:
            raise PermissionError("Cannot write records in read-only mode")
        if table not in TABLE_SCHEMAS:
            raise ValueError(f"Unknown research table '{table}'")

        validated = [validate_record(table, r) for r in records]
        if not validated:
            return {"table": table, "written": 0, "skipped": True, "partitions": []}

        # Deduplicate within the incoming batch by record_id (latest ingested_ts wins)
        dedup_map: dict[str, dict[str, Any]] = {}
        for rec in validated:
            rid = rec["record_id"]
            prev = dedup_map.get(rid)
            if prev is None or rec["ingested_ts"] >= prev["ingested_ts"]:
                dedup_map[rid] = rec
        clean_rows = list(dedup_map.values())

        # Deterministic batch hash for idempotency
        content_sig = canonical_hash(
            [(r["record_id"], r["data_version"], r["available_at_ts"].isoformat()) for r in sorted(clean_rows, key=lambda x: x["record_id"])],
            length=16,
        )
        bkey = batch_key or f"{table}:{content_sig}"
        cp = self.load_checkpoints()
        if skip_if_batch_exists and bkey in (cp.get("batches") or {}):
            return {
                "table": table,
                "written": 0,
                "skipped": True,
                "batch_key": bkey,
                "partitions": cp["batches"][bkey].get("partitions", []),
            }

        schema = TABLE_SCHEMAS[table]
        grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for r in clean_rows:
            grouped.setdefault((str(r["sport"]), int(r["season"])), []).append(r)

        written_files: list[str] = []
        for (sport, season), rows in sorted(grouped.items()):
            part_dir = self.parquet_root / table / f"sport={sport}" / f"season={season}"
            part_dir.mkdir(parents=True, exist_ok=True)
            part_file = part_dir / f"part-{content_sig}.parquet"

            cols = {field.name: [r[field.name] for r in rows] for field in schema}
            pa_table = pa.Table.from_pydict(cols, schema=schema)
            with tempfile.NamedTemporaryFile(dir=part_dir, suffix=".parquet.tmp", delete=False) as tf:
                tmp_path = Path(tf.name)
            try:
                pq.write_table(pa_table, tmp_path, compression="zstd")
                os.replace(tmp_path, part_file)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
            written_files.append(str(part_file.relative_to(self.lake_root)))

        cp.setdefault("batches", {})[bkey] = {
            "table": table,
            "rows": len(clean_rows),
            "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "partitions": written_files,
        }
        self.save_checkpoints(cp)

        if refresh_catalog:
            self.refresh_views()

        return {
            "table": table,
            "written": len(clean_rows),
            "skipped": False,
            "batch_key": bkey,
            "partitions": written_files,
        }

    # ------------------------------------------------------------------
    # Point-in-Time Query API (Strict Anti-Lookahead)
    # ------------------------------------------------------------------
    def query_df(self, sql: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
        """Execute an arbitrary read-only SQL query against the research DuckDB catalog."""
        with self._connect(read_only=True) as con:
            if params:
                return con.execute(sql, list(params)).df()
            return con.execute(sql).df()

    def as_of_query(
        self,
        table: str,
        as_of_ts: datetime | str,
        *,
        sport: str | None = None,
        season: int | None = None,
        game_ids: Sequence[str] | None = None,
        extra_where: str | None = None,
        extra_params: Sequence[Any] | None = None,
        order_by: str | None = None,
    ) -> pd.DataFrame:
        """Strict point-in-time query enforcing `available_at_ts <= as_of_ts`.

        Any record whose `available_at_ts` is strictly after `as_of_ts` is excluded so
        future information (post-game starters, closing odds, future ratings) can NEVER
        leak into historical feature generation or backtesting.
        """
        if table not in TABLE_SCHEMAS:
            raise ValueError(f"Unknown table '{table}'")
        cutoff = ensure_utc(as_of_ts)
        assert cutoff is not None

        clauses = ["available_at_ts <= ?"]
        params: list[Any] = [cutoff]
        if sport:
            clauses.append("sport = ?")
            params.append(sport.upper().strip())
        if season is not None:
            clauses.append("season = ?")
            params.append(int(season))
        if game_ids:
            placeholders = ", ".join(["?"] * len(game_ids))
            clauses.append(f"game_id IN ({placeholders})")
            params.extend(str(g) for g in game_ids)
        if extra_where:
            clauses.append(f"({extra_where})")
            if extra_params:
                params.extend(extra_params)

        sql = f"SELECT * FROM {table} WHERE {' AND '.join(clauses)}"
        if order_by:
            sql += f" ORDER BY {order_by}"
        return self.query_df(sql, params)

    def snapshot_manifest(self) -> dict[str, Any]:
        """Compute deterministic manifest & SHA-256 snapshot hash of all tables in the lake."""
        counts: dict[str, int] = {}
        file_sigs: list[tuple[str, int]] = []
        with self._connect(read_only=True) as con:
            for table in ALL_TABLES:
                try:
                    cnt = int(con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                except Exception:
                    cnt = 0
                counts[table] = cnt
                for fp in self._table_parquet_files(table):
                    file_sigs.append((str(fp.relative_to(self.lake_root)), fp.stat().st_size))
        return {
            "lake_root": str(self.lake_root),
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "table_counts": counts,
            "total_rows": sum(counts.values()),
            "parquet_files": len(file_sigs),
            "data_snapshot_hash": canonical_hash({"counts": counts, "files": file_sigs}, length=24),
        }
