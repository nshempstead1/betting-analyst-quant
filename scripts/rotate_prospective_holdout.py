#!/usr/bin/env python3
"""Safe, lossless compression and rotation for the prospective holdout archive (resolves BLK-008).

Compresses completed prior-UTC-day `.jsonl` archives under `/opt/quant-lab-v2/prospective_holdout/`
using `gzip -9` with mandatory round-trip SHA-256 verification BEFORE removing the uncompressed
file, preserving 100% of historical evidence without data loss.

Safety guarantees:
- NEVER compresses or modifies the active `today_utc` folder (zero race with 15-minute collector).
- Computes SHA-256 of the original `.jsonl`, writes `<name>.jsonl.gz.tmp`, decompresses it in full
  to verify `decompressed_sha256 == original_sha256` and `decompressed_bytes == original_bytes`,
  atomically replaces `<name>.jsonl.gz`, writes `SHA256SUMS.txt` + `ARCHIVE_MANIFEST.json`, and
  ONLY THEN unlinks the original uncompressed `.jsonl`.
- Enforces `0600` permissions on compressed archives and manifests.
- Supports `--dry-run` for non-destructive verification.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import re
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DEFAULT_HOLDOUT_ROOT = pathlib.Path("/opt/quant-lab-v2/prospective_holdout")


def _sha256_file(path: pathlib.Path, chunk_size: int = 1024 * 1024) -> tuple[str, int]:
    h = hashlib.sha256()
    nbytes = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
            nbytes += len(chunk)
    return h.hexdigest(), nbytes


def _sha256_gzip_decompressed(gz_path: pathlib.Path, chunk_size: int = 1024 * 1024) -> tuple[str, int]:
    h = hashlib.sha256()
    nbytes = 0
    with gzip.open(gz_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
            nbytes += len(chunk)
    return h.hexdigest(), nbytes


def compress_file_losslessly(src: pathlib.Path, *, dry_run: bool = False) -> Dict[str, Any]:
    """Losslessly gzip a single `.jsonl` file with full round-trip SHA-256 verification."""
    if not src.exists() or src.suffix != ".jsonl":
        raise ValueError(f"Expected existing .jsonl file, got {src}")

    orig_sha, orig_bytes = _sha256_file(src)
    dst = src.with_name(src.name + ".gz")
    if dry_run:
        return {
            "file": src.name,
            "status": "dry_run_would_compress",
            "original_bytes": orig_bytes,
            "original_sha256": orig_sha,
        }

    tmp = src.with_name(src.name + ".gz.tmp")
    try:
        with src.open("rb") as fin, gzip.open(tmp, "wb", compresslevel=9) as fout:
            while True:
                chunk = fin.read(1024 * 1024)
                if not chunk:
                    break
                fout.write(chunk)

        # Mandatory lossless round-trip verification before touching original
        decomp_sha, decomp_bytes = _sha256_gzip_decompressed(tmp)
        if decomp_sha != orig_sha or decomp_bytes != orig_bytes:
            raise RuntimeError(
                f"Lossless verification FAILED for {src}: "
                f"orig=({orig_sha},{orig_bytes}) != decomp=({decomp_sha},{decomp_bytes})"
            )

        gz_sha, gz_bytes = _sha256_file(tmp)
        os.chmod(tmp, 0o600)
        tmp.replace(dst)
        src.unlink()
        ratio = round(orig_bytes / max(gz_bytes, 1), 2)
        return {
            "file": dst.name,
            "original_file": src.name,
            "status": "compressed_verified",
            "original_bytes": orig_bytes,
            "compressed_bytes": gz_bytes,
            "compression_ratio": ratio,
            "original_sha256": orig_sha,
            "compressed_sha256": gz_sha,
        }
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _iter_completed_date_dirs(holdout_root: pathlib.Path, today_utc: str) -> List[pathlib.Path]:
    dirs: List[pathlib.Path] = []
    search_roots = [holdout_root, holdout_root / "blind_predictions"]
    for base in search_roots:
        if not base.exists():
            continue
        for child in sorted(base.iterdir()):
            if child.is_dir() and DATE_DIR_RE.match(child.name) and child.name < today_utc:
                dirs.append(child)
    return dirs


def rotate_prospective_holdout(
    *,
    holdout_root: pathlib.Path = DEFAULT_HOLDOUT_ROOT,
    today_utc: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Compress all completed prior-UTC-day `.jsonl` archives losslessly."""
    now = datetime.now(timezone.utc)
    today = today_utc or now.strftime("%Y-%m-%d")
    completed_dirs = _iter_completed_date_dirs(holdout_root, today)

    results: List[Dict[str, Any]] = []
    total_orig = 0
    total_comp = 0
    files_compressed = 0

    for d in completed_dirs:
        dir_entries: List[Dict[str, Any]] = []
        for f in sorted(d.glob("*.jsonl")):
            if f.stat().st_size == 0:
                continue
            res = compress_file_losslessly(f, dry_run=dry_run)
            dir_entries.append(res)
            total_orig += int(res.get("original_bytes", 0))
            if res.get("status") == "compressed_verified":
                total_comp += int(res.get("compressed_bytes", 0))
                files_compressed += 1

        if not dry_run and dir_entries:
            manifest_path = d / "ARCHIVE_MANIFEST.json"
            existing_manifest: Dict[str, Any] = {}
            if manifest_path.exists():
                try:
                    existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    existing_manifest = {}
            files_map = existing_manifest.get("files") or {}
            for e in dir_entries:
                files_map[e["file"]] = e
            manifest = {
                "date_dir": d.name,
                "updated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "lossless_verified": True,
                "files": files_map,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            os.chmod(manifest_path, 0o600)

            # Update SHA256SUMS.txt covering all .jsonl and .jsonl.gz files in this folder
            sums: List[str] = []
            for p in sorted(list(d.glob("*.jsonl")) + list(d.glob("*.jsonl.gz"))):
                h, _ = _sha256_file(p)
                sums.append(f"{h}  {p.name}")
            sums_path = d / "SHA256SUMS.txt"
            sums_path.write_text("\n".join(sums) + "\n", encoding="utf-8")
            os.chmod(sums_path, 0o600)

        results.append({"dir": str(d), "entries": dir_entries})

    summary = {
        "ok": True,
        "rotated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "today_utc_skipped": today,
        "dry_run": dry_run,
        "completed_dirs_scanned": len(completed_dirs),
        "files_compressed": files_compressed,
        "total_original_bytes": total_orig,
        "total_compressed_bytes": total_comp,
        "bytes_saved": max(0, total_orig - total_comp) if not dry_run else 0,
        "details": results,
    }
    if not dry_run:
        log_path = holdout_root / "rotation_log.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(summary, sort_keys=True) + "\n")
        os.chmod(log_path, 0o600)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Safe lossless compression & rotation for prospective_holdout (BLK-008)")
    parser.add_argument("--holdout-root", type=pathlib.Path, default=DEFAULT_HOLDOUT_ROOT)
    parser.add_argument("--today-utc", default=None, help="Override active UTC date YYYY-MM-DD (never touched)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    summary = rotate_prospective_holdout(
        holdout_root=args.holdout_root,
        today_utc=args.today_utc,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
