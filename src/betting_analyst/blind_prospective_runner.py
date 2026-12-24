"""Evaluator-controlled blind prospective inference runner (resolves BLK-007).

Centralized, root-only read-only runner that orchestrates frozen blind-registered
models across independent research providers (Codex, Claude Code, and frozen
Antigravity incumbent baselines) strictly before scheduled game start, sealing
immutable SHA-256-verified prediction records into `/opt/quant-lab-v2/prospective_holdout/blind_predictions/`.

Safety & governance guarantees:
- Strictly read-only: refuses execution if `POLYMARKET_LIVE_TRADING=1`.
- Never touches production models, live trading daemons, or order endpoints.
- Runs researcher model code strictly as unprivileged `quant-lab` (never leaks
  root secrets or protected holdout outcomes).
- Enforces strict pre-game timestamp validation (`prediction_utc < scheduled_start_utc`,
  `feature_availability_utc <= prediction_utc`, `0 < p_home < 1`). Any invalid or
  post-start record is quarantined separately (`quarantined_forecasts.jsonl`).
- Append-only & idempotent: deduplicates by `(provider, model_version, sport, game_id)`
  so re-runs never overwrite or duplicate sealed pregame forecasts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

DEFAULT_HOLDOUT_ROOT = pathlib.Path("/opt/quant-lab-v2/prospective_holdout")
DEFAULT_CODEX_FORECAST_DIR = pathlib.Path("/opt/quant-lab-v2/data/artifacts/openai-independent-v4/forecast")
DEFAULT_CODEX_U02_DIR = pathlib.Path("/opt/quant-lab-v2/data/artifacts/openai-utilization/u02")
DEFAULT_CODEX_U03_DIR = pathlib.Path("/opt/quant-lab-v2/data/artifacts/openai-utilization/u03")
DEFAULT_CLAUDE_WORKSPACE = pathlib.Path("/opt/quant-lab-v2/workspaces/claude/independent-v3")
DEFAULT_ANTIGRAVITY_V4_WORKSPACE = pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/independent-v4")
DEFAULT_ARENA_REPORT = pathlib.Path("/opt/betting-analyst-quant/data/reports/model_arena_latest.json")

CLAUDE_V31_RUNNERS: Dict[str, Dict[str, str]] = {
    "NCAAB": {
        "model_version": "ncaab_fundamental_v3.1",
        "cmd": "./run.sh -m v3.ncaab.prospective models/ncaab_fundamental_v3.1.json predictions/prospective/ncaab_fundamental_v3.1 30",
    },
    "NHL": {
        "model_version": "nhl_players_v3.1",
        "cmd": "./run.sh -m v3.nhl.players_prospective models/nhl_players_v3.1.json data_private/nhl_box.jsonl predictions/prospective/nhl_players_v3.1 30",
    },
    "NBA": {
        "model_version": "nba_players_v3.1",
        "cmd": "./run.sh -m v3.nba.prospective models/nba_players_v3.1.json predictions/prospective/nba_players_v3.1 30",
    },
    "NFL": {
        "model_version": "nfl_fundamental_v3.1",
        "cmd": "./run.sh -m v3.football.prospective models/nfl_fundamental_v3.1.json predictions/prospective/nfl_fundamental_v3.1 8",
    },
    "NCAAF": {
        "model_version": "ncaaf_fundamental_v3.1",
        "cmd": "./run.sh -m v3.football.prospective models/ncaaf_fundamental_v3.1.json predictions/prospective/ncaaf_fundamental_v3.1 8",
    },
}

CLAUDE_V32_RUNNERS: List[Dict[str, str]] = [
    {
        "sport": "NCAAB",
        "model_version": "ncaab_roster_v3.2",
        "cmd": "./run.sh -m v3.ncaab.roster_prospective models/ncaab_roster_v3.2.json predictions/prospective/ncaab_roster_v3.2 120",
    },
    {
        "sport": "NCAAB",
        "model_version": "ncaab_kenpom_v3.2",
        "cmd": "./run.sh -m v3.ncaab.kenpom_prospective models/ncaab_kenpom_v3.2.json predictions/prospective/ncaab_kenpom_v3.2 120",
    },
    {
        "sport": "NHL",
        "model_version": "nhl_players_v3.2",
        "cmd": "./run.sh -m v3.nhl.players_prospective_v32 models/nhl_players_v3.2.json data_private/nhl_box.jsonl predictions/prospective/nhl_players_v3.2 120",
    },
]


def _parse_utc(ts: Optional[str]) -> Optional[datetime]:
    if not ts or not isinstance(ts, str):
        return None
    raw = ts.strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _fmt_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_record_sha256(record: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 over immutable forecast fields."""
    payload = {
        k: record.get(k)
        for k in (
            "provider",
            "developer",
            "model_version",
            "model_sha256",
            "sport",
            "game_id",
            "game_date",
            "home_team",
            "away_team",
            "p_home",
            "pred_margin",
            "pred_total",
            "scheduled_start_utc",
            "prediction_utc",
            "feature_availability_utc",
            "data_cutoff_utc",
        )
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_blind_forecast_row(row: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Enforce strict pre-game timestamp and probability validity."""
    for req in ("provider", "model_version", "sport", "game_id", "home_team", "away_team"):
        if not str(row.get(req) or "").strip():
            return False, f"missing_{req}"

    try:
        p = float(row["p_home"])
    except (KeyError, TypeError, ValueError):
        return False, "invalid_p_home"
    if not (0.0 < p < 1.0):
        return False, "p_home_out_of_bounds"

    sched = _parse_utc(row.get("scheduled_start_utc"))
    pred = _parse_utc(row.get("prediction_utc"))
    if sched is None:
        return False, "missing_or_invalid_scheduled_start_utc"
    if pred is None:
        return False, "missing_or_invalid_prediction_utc"
    if pred >= sched:
        return False, "post_start_contamination"

    feat = _parse_utc(row.get("feature_availability_utc"))
    if feat is not None and feat > pred:
        return False, "future_feature_availability_utc"

    return True, None


def _float_or_none(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def parse_codex_predictions_csv(csv_path: pathlib.Path, sport: str) -> List[Dict[str, Any]]:
    """Parse Codex forecast CSV into normalized blind prediction records."""
    if not csv_path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            p_home = _float_or_none(r.get("p_home"))
            if p_home is None:
                continue
            sched_dt = _parse_utc(r.get("scheduled_start_utc"))
            pred_dt = _parse_utc(r.get("prediction_utc"))
            feat_dt = _parse_utc(r.get("feature_availability_utc"))
            cut_dt = _parse_utc(r.get("data_cutoff_utc"))
            rows.append(
                {
                    "provider": "codex",
                    "developer": "codex",
                    "model_version": str(r.get("model_version") or "").strip(),
                    "model_sha256": str(r.get("model_sha256") or "").strip() or None,
                    "sport": sport.upper(),
                    "game_id": str(r.get("game_id") or "").strip(),
                    "game_date": str(r.get("game_date") or "").strip(),
                    "home_team": str(r.get("home_team") or "").strip(),
                    "away_team": str(r.get("away_team") or "").strip(),
                    "p_home": round(p_home, 6),
                    "pred_margin": _float_or_none(r.get("pred_margin")),
                    "pred_total": _float_or_none(r.get("pred_total")),
                    "open_p_home": _float_or_none(r.get("open_p_home")),
                    "scheduled_start_utc": _fmt_utc(sched_dt) if sched_dt else None,
                    "prediction_utc": _fmt_utc(pred_dt) if pred_dt else None,
                    "feature_availability_utc": _fmt_utc(feat_dt) if feat_dt else None,
                    "data_cutoff_utc": _fmt_utc(cut_dt) if cut_dt else None,
                    "verification_tier": "TIMESTAMP_VERIFIED_PROSPECTIVE",
                    "source_artifact": str(csv_path),
                }
            )
    return rows


def parse_claude_prospective_csv(csv_path: pathlib.Path, sport: str = "NHL") -> List[Dict[str, Any]]:
    """Parse Claude frozen prospective CSV into normalized blind prediction records."""
    if not csv_path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            p_home = _float_or_none(r.get("p_home"))
            if p_home is None:
                continue
            sched_dt = _parse_utc(r.get("scheduled_start_utc"))
            pred_dt = _parse_utc(r.get("prediction_utc"))
            feat_dt = _parse_utc(r.get("feature_availability_utc"))
            cut_dt = _parse_utc(r.get("data_cutoff_utc"))
            rows.append(
                {
                    "provider": "claude_code",
                    "developer": str(r.get("developer") or "claude_code").strip(),
                    "model_version": str(r.get("model_version") or "").strip(),
                    "model_sha256": str(r.get("model_sha256") or "").strip() or None,
                    "sport": sport.upper(),
                    "game_id": str(r.get("game_id") or "").strip(),
                    "game_date": str(r.get("game_date") or "").strip(),
                    "home_team": str(r.get("home_team") or "").strip(),
                    "away_team": str(r.get("away_team") or "").strip(),
                    "p_home": round(p_home, 6),
                    "pred_margin": _float_or_none(r.get("pred_margin")),
                    "pred_total": _float_or_none(r.get("pred_total")),
                    "open_p_home": _float_or_none(r.get("open_p_home")),
                    "scheduled_start_utc": _fmt_utc(sched_dt) if sched_dt else None,
                    "prediction_utc": _fmt_utc(pred_dt) if pred_dt else None,
                    "feature_availability_utc": _fmt_utc(feat_dt) if feat_dt else None,
                    "data_cutoff_utc": _fmt_utc(cut_dt) if cut_dt else None,
                    "verification_tier": str(r.get("verification_tier") or "TIMESTAMP_VERIFIED_PROSPECTIVE").strip(),
                    "source_artifact": str(csv_path),
                }
            )
    return rows


def parse_antigravity_arena_snapshot(
    arena_json_path: pathlib.Path,
    sports: Iterable[str] = ("NHL", "NBA", "NCAAB"),
) -> List[Dict[str, Any]]:
    """Extract frozen Antigravity incumbent ML pregame baseline forecasts from model_arena_latest.json."""
    if not arena_json_path.exists():
        return []
    data = json.loads(arena_json_path.read_text(encoding="utf-8"))
    gen_utc = _parse_utc(data.get("generated_utc"))
    wanted = {s.upper() for s in sports}
    seen: set[Tuple[str, str]] = set()
    rows: List[Dict[str, Any]] = []

    for item in data.get("consensus_board") or []:
        sport = str(item.get("sport") or "").upper()
        if sport not in wanted:
            continue
        if str(item.get("market_type") or "").upper() != "ML":
            continue
        event_slug = str(item.get("event_slug") or "").strip()
        if not event_slug or (sport, event_slug) in seen:
            continue
        models = item.get("models") or {}
        ag = models.get("incumbent") or models.get("antigravity")
        if not isinstance(ag, dict):
            continue
        raw_prob = _float_or_none(ag.get("prob"))
        if raw_prob is None:
            continue

        matchup = str(item.get("matchup") or "")
        away_team, home_team = "", ""
        if " @ " in matchup:
            parts = matchup.split(" @ ", 1)
            away_team, home_team = parts[0].strip(), parts[1].strip()
        elif " vs " in matchup:
            parts = matchup.split(" vs ", 1)
            away_team, home_team = parts[0].strip(), parts[1].strip()

        selection = str(item.get("selection") or "").upper()
        # Convert selected-side probability to p_home deterministically
        p_home: Optional[float] = None
        if home_team and home_team.upper() in selection:
            p_home = raw_prob
        elif away_team and away_team.upper() in selection:
            p_home = 1.0 - raw_prob
        if p_home is None:
            continue

        seen.add((sport, event_slug))
        sched_dt = _parse_utc(item.get("start_time"))
        pred_dt = _parse_utc(ag.get("forecast_utc")) or gen_utc
        rows.append(
            {
                "provider": "prod_antigravity",
                "developer": "antigravity",
                "model_version": str(ag.get("version") or f"prod_antigravity_{sport.lower()}").strip(),
                "model_sha256": None,
                "sport": sport,
                "game_id": event_slug,
                "game_date": str(item.get("event_date") or "").strip(),
                "home_team": home_team,
                "away_team": away_team,
                "p_home": round(p_home, 6),
                "pred_margin": None,
                "pred_total": None,
                "open_p_home": None,
                "scheduled_start_utc": _fmt_utc(sched_dt) if sched_dt else None,
                "prediction_utc": _fmt_utc(pred_dt) if pred_dt else None,
                "feature_availability_utc": _fmt_utc(pred_dt) if pred_dt else None,
                "data_cutoff_utc": _fmt_utc(pred_dt) if pred_dt else None,
                "verification_tier": "TIMESTAMP_VERIFIED_PROSPECTIVE",
                "source_artifact": str(arena_json_path),
            }
        )
    return rows


def seal_blind_forecasts(
    records: Iterable[Dict[str, Any]],
    *,
    holdout_root: pathlib.Path,
    date_tag: str,
    sealed_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate and append immutable pregame records into root-only blind_predictions."""
    now_iso = sealed_utc or _fmt_utc(datetime.now(timezone.utc))
    out_dir = pathlib.Path(holdout_root) / "blind_predictions" / date_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    accepted_path = out_dir / "blind_forecasts.jsonl"
    quarantine_path = out_dir / "quarantined_forecasts.jsonl"
    checksums_path = out_dir / "SHA256SUMS.txt"

    existing_keys: set[Tuple[str, str, str, str]] = set()
    if accepted_path.exists():
        for line in accepted_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                old = json.loads(line)
                existing_keys.add(
                    (
                        str(old.get("provider")),
                        str(old.get("model_version")),
                        str(old.get("sport")),
                        str(old.get("game_id")),
                    )
                )
            except json.JSONDecodeError:
                continue

    accepted_new = 0
    skipped_dup = 0
    quarantined_new = 0
    by_provider_sport: Dict[str, int] = {}

    with accepted_path.open("a", encoding="utf-8") as fa, quarantine_path.open("a", encoding="utf-8") as fq:
        for raw in records:
            rec = dict(raw)
            rec["sealed_utc"] = now_iso
            ok, reason = validate_blind_forecast_row(rec)
            if not ok:
                rec["quarantine_reason"] = reason
                fq.write(json.dumps(rec, sort_keys=True) + "\n")
                quarantined_new += 1
                continue
            dedup_key = (
                str(rec["provider"]),
                str(rec["model_version"]),
                str(rec["sport"]),
                str(rec["game_id"]),
            )
            if dedup_key in existing_keys:
                skipped_dup += 1
                continue
            rec["record_sha256"] = canonical_record_sha256(rec)
            fa.write(json.dumps(rec, sort_keys=True) + "\n")
            existing_keys.add(dedup_key)
            accepted_new += 1
            ps = f"{rec['provider']}:{rec['sport']}"
            by_provider_sport[ps] = by_provider_sport.get(ps, 0) + 1

    # Write deterministic SHA256SUMS manifest for blind_forecasts.jsonl
    sums: List[str] = []
    for p in (accepted_path, quarantine_path):
        if p.exists():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            sums.append(f"{h}  {p.name}")
    checksums_path.write_text("\n".join(sums) + "\n", encoding="utf-8")

    return {
        "date_tag": date_tag,
        "sealed_utc": now_iso,
        "accepted_new": accepted_new,
        "skipped_duplicate": skipped_dup,
        "quarantined_new": quarantined_new,
        "total_sealed_records": len(existing_keys),
        "new_by_provider_sport": by_provider_sport,
        "accepted_path": str(accepted_path),
        "checksums_path": str(checksums_path),
    }


def parse_antigravity_v4_prospective_csv(csv_path: pathlib.Path, sport: str) -> List[Dict[str, Any]]:
    """Parse Antigravity V4/V6 raw-warehouse prospective CSV into normalized blind prediction records."""
    if not csv_path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            p_home = _float_or_none(r.get("p_home"))
            if p_home is None:
                continue
            sched_dt = _parse_utc(r.get("scheduled_start_utc"))
            pred_dt = _parse_utc(r.get("prediction_utc"))
            feat_dt = _parse_utc(r.get("feature_availability_utc"))
            cut_dt = _parse_utc(r.get("data_cutoff_utc"))
            mv = str(r.get("model_version") or "").strip()
            prov = "antigravity_v6" if mv.startswith("ag_v6_") else "antigravity_v4"
            rows.append(
                {
                    "provider": prov,
                    "developer": "antigravity",
                    "model_version": mv,
                    "model_family": str(r.get("model_family") or r.get("family") or "").strip() or None,
                    "model_sha256": str(r.get("model_sha256") or "").strip() or None,
                    "dataset_release_id": str(r.get("dataset_release_id") or r.get("warehouse_release") or "").strip() or None,
                    "qualification_tier": str(r.get("qualification_tier") or ("PROSPECTIVE_EXPERIMENTAL" if mv.startswith("ag_v6_") else "QUALIFIED_OFFICIAL")).strip(),
                    "sport": sport.upper(),
                    "game_id": str(r.get("game_id") or "").strip(),
                    "game_date": str(r.get("game_date") or "").strip(),
                    "home_team": str(r.get("home_team") or "").strip(),
                    "away_team": str(r.get("away_team") or "").strip(),
                    "p_home": round(p_home, 6),
                    "pred_margin": _float_or_none(r.get("pred_margin")),
                    "pred_total": _float_or_none(r.get("pred_total")),
                    "open_p_home": _float_or_none(r.get("open_p_home")),
                    "scheduled_start_utc": _fmt_utc(sched_dt) if sched_dt else None,
                    "prediction_utc": _fmt_utc(pred_dt) if pred_dt else None,
                    "feature_availability_utc": _fmt_utc(feat_dt) if feat_dt else None,
                    "data_cutoff_utc": _fmt_utc(cut_dt) if cut_dt else None,
                    "verification_tier": str(r.get("verification_tier") or "TIMESTAMP_VERIFIED_PROSPECTIVE").strip(),
                    "source_artifact": str(csv_path),
                }
            )
    return rows


def _run_as_quant_lab(cmd: str, timeout: int = 300) -> Dict[str, Any]:
    """Run a researcher inference script strictly as unprivileged quant-lab."""
    proc = subprocess.run(
        ["su", "-s", "/bin/bash", "quant-lab", "-c", cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return {
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-500:] if proc.stdout else "",
        "stderr_tail": proc.stderr[-500:] if proc.stderr else "",
    }


def _run_as_antigravity_research(cmd: str, timeout: int = 300) -> Dict[str, Any]:
    """Run Antigravity V4 inference strictly as unprivileged OS-isolated `antigravity-research`."""
    proc = subprocess.run(
        ["su", "-s", "/bin/bash", "antigravity-research", "-c", cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return {
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-500:] if proc.stdout else "",
        "stderr_tail": proc.stderr[-500:] if proc.stderr else "",
    }


def parse_codex_u02_forecast_json(json_path: pathlib.Path, sport: str) -> List[Dict[str, Any]]:
    """Parse Codex U02 raw-warehouse forecast JSON into normalized blind prediction records."""
    if not json_path.exists():
        return []
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    outer_pred_dt = _parse_utc(payload.get("prediction_utc")) if isinstance(payload, dict) else None
    fc_list = payload.get("forecasts") if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
    rows: List[Dict[str, Any]] = []
    for r in fc_list or []:
        if not isinstance(r, dict):
            continue
        p_home = _float_or_none(r.get("p_home"))
        if p_home is None:
            continue
        sched_dt = _parse_utc(r.get("scheduled_start_utc"))
        pred_dt = _parse_utc(r.get("prediction_utc")) or outer_pred_dt or _parse_utc(r.get("observed_utc"))
        cut_dt = _parse_utc(r.get("data_cutoff_utc"))
        # Clamp feature_availability_utc <= prediction_utc
        feat_dt = cut_dt if (cut_dt is not None and pred_dt is not None and cut_dt <= pred_dt) else pred_dt
        rows.append(
            {
                "provider": "codex_u02",
                "developer": "codex",
                "model_version": str(r.get("model_version") or "").strip(),
                "model_sha256": str(r.get("model_sha256") or "").strip() or None,
                "sport": sport.upper(),
                "game_id": str(r.get("game_id") or "").strip(),
                "game_date": str(r.get("game_date") or "").strip(),
                "home_team": str(r.get("home_team") or "").strip(),
                "away_team": str(r.get("away_team") or "").strip(),
                "p_home": round(p_home, 6),
                "pred_margin": _float_or_none(r.get("pred_margin")),
                "pred_total": _float_or_none(r.get("pred_total")),
                "open_p_home": _float_or_none(r.get("open_p_home")),
                "scheduled_start_utc": _fmt_utc(sched_dt) if sched_dt else None,
                "prediction_utc": _fmt_utc(pred_dt) if pred_dt else None,
                "feature_availability_utc": _fmt_utc(feat_dt) if feat_dt else None,
                "data_cutoff_utc": _fmt_utc(cut_dt) if cut_dt else None,
                "verification_tier": "TIMESTAMP_VERIFIED_PROSPECTIVE",
                "source_artifact": str(json_path),
            }
        )
    return rows


def run_evaluator_blind_inference(
    *,
    date_tag: str,
    holdout_root: pathlib.Path = DEFAULT_HOLDOUT_ROOT,
    codex_forecast_dir: pathlib.Path = DEFAULT_CODEX_FORECAST_DIR,
    codex_u02_dir: pathlib.Path = DEFAULT_CODEX_U02_DIR,
    codex_u03_dir: pathlib.Path = DEFAULT_CODEX_U03_DIR,
    claude_workspace: pathlib.Path = DEFAULT_CLAUDE_WORKSPACE,
    antigravity_v4_workspace: pathlib.Path = DEFAULT_ANTIGRAVITY_V4_WORKSPACE,
    arena_report: pathlib.Path = DEFAULT_ARENA_REPORT,
    sports: Iterable[str] = ("NCAAB", "NHL", "NBA", "NFL", "NCAAF"),
    invoke_runners: bool = True,
) -> Dict[str, Any]:
    """Execute frozen blind inference across providers and seal pregame outputs."""
    if os.environ.get("POLYMARKET_LIVE_TRADING", "").strip() == "1":
        raise RuntimeError("REFUSED: blind_prospective_runner cannot run with POLYMARKET_LIVE_TRADING=1")

    runner_logs: Dict[str, Any] = {}
    all_records: List[Dict[str, Any]] = []
    req_sports = [s.upper() for s in sports]

    # 1a. Codex pinned v3.1/v4 runner (invoked cleanly as quant-lab per Codex daily.sh contract)
    codex_daily = codex_forecast_dir / "code" / "daily.sh"
    for sp in [s for s in req_sports if s in ("NHL", "NBA", "NCAAB")]:
        sp_csv = codex_forecast_dir / "data" / f"{sp}-{date_tag}" / "predictions.csv"
        if invoke_runners and codex_daily.exists() and not sp_csv.exists():
            runner_logs[f"codex_{sp}"] = _run_as_quant_lab(
                f"env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/opt/quant-lab-v2/home/openai "
                f"bash {codex_daily} {sp} {date_tag}"
            )
        elif sp_csv.exists():
            runner_logs[f"codex_{sp}"] = {"status": "reused_existing_sealed_csv", "path": str(sp_csv)}
        all_records.extend(parse_codex_predictions_csv(sp_csv, sp))

    # 1b. Codex U02 Raw-Warehouse 5-sport runner (invoked cleanly as quant-lab via cycle.sh)
    codex_u02_cycle = codex_u02_dir / "code" / "cycle.sh"
    codex_u02_live = codex_u02_dir / "out" / "live"
    if invoke_runners and codex_u02_cycle.exists():
        runner_logs["codex_u02_cycle"] = _run_as_quant_lab(
            f"env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/opt/quant-lab-v2/home/openai "
            f"POLYMARKET_LIVE_TRADING=0 bash {codex_u02_cycle}",
            timeout=360,
        )
    if codex_u02_live.exists():
        u02_parsed = 0
        for sub in sorted(codex_u02_live.iterdir()):
            if not sub.is_dir() or "-" not in sub.name:
                continue
            sp_u, dt_part = sub.name.split("-", 1)
            sp_u = sp_u.upper()
            if sp_u not in req_sports or dt_part < date_tag:
                continue
            for jf in sorted(sub.glob("*.json")):
                recs = parse_codex_u02_forecast_json(jf, sp_u)
                u02_parsed += len(recs)
                all_records.extend(recs)
        runner_logs["codex_u02_forecasts"] = {"parsed_rows": u02_parsed}

    # 1c. Codex U03 Prospective Experimental hook (auto-activates when Codex submits u03/code/cycle.sh or u03/out/live)
    codex_u03_cycle = codex_u03_dir / "code" / "cycle.sh"
    codex_u03_live = codex_u03_dir / "out" / "live"
    if invoke_runners and codex_u03_cycle.exists():
        runner_logs["codex_u03_cycle"] = _run_as_quant_lab(
            f"env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/opt/quant-lab-v2/home/openai "
            f"POLYMARKET_LIVE_TRADING=0 bash {codex_u03_cycle}",
            timeout=360,
        )
    if codex_u03_live.exists():
        u03_parsed = 0
        for sub in sorted(codex_u03_live.iterdir()):
            if not sub.is_dir() or "-" not in sub.name:
                continue
            sp_u, dt_part = sub.name.split("-", 1)
            sp_u = sp_u.upper()
            if sp_u not in req_sports or dt_part < date_tag:
                continue
            for jf in sorted(sub.glob("*.json")):
                recs = parse_codex_u02_forecast_json(jf, sp_u)
                for rr in recs:
                    rr["qualification_tier"] = "PROSPECTIVE_EXPERIMENTAL"
                u03_parsed += len(recs)
                all_records.extend(recs)
        runner_logs["codex_u03_forecasts"] = {"parsed_rows": u03_parsed}
    else:
        runner_logs["codex_u03_forecasts"] = {"status": "pending_codex_runner_submission", "expected_dir": str(codex_u03_live)}

    # 2a. Claude frozen NHL v3.0 runner (invoked cleanly as quant-lab once per UTC date; refreshes nhl_box.jsonl)
    claude_out_dir = claude_workspace / "predictions" / "prospective" / "nhl_fundamental_v3.0"
    date_compact = date_tag.replace("-", "")
    existing_claude = sorted(claude_out_dir.glob(f"nhl_{date_compact}T*.csv")) if claude_out_dir.exists() else []
    if invoke_runners and claude_workspace.exists() and not existing_claude:
        runner_logs["claude_NHL_v3.0"] = _run_as_quant_lab(
            f"cd {claude_workspace} && ./run.sh -m v3.nhl.prospective "
            f"models/nhl_fundamental_v3.0.json data_private/nhl_box.jsonl "
            f"predictions/prospective/nhl_fundamental_v3.0 30"
        )
        existing_claude = sorted(claude_out_dir.glob(f"nhl_{date_compact}T*.csv")) if claude_out_dir.exists() else []
    elif existing_claude:
        runner_logs["claude_NHL_v3.0"] = {"status": "reused_existing_daily_csv", "path": str(existing_claude[-1])}

    for cp in existing_claude:
        all_records.extend(parse_claude_prospective_csv(cp, sport="NHL"))

    # 2b. Claude v3.1 Raw-Warehouse 5-sport challengers (per CHALLENGER_REGISTRATION.md, as quant-lab)
    if claude_workspace.exists():
        for sp in req_sports:
            spec = CLAUDE_V31_RUNNERS.get(sp)
            if not spec:
                continue
            mv = spec["model_version"]
            out_dir = claude_workspace / "predictions" / "prospective" / mv
            existing_v31 = sorted(out_dir.glob(f"{sp.lower()}_{date_compact}T*.csv")) if out_dir.exists() else []
            if invoke_runners and not existing_v31:
                runner_logs[f"claude_{mv}"] = _run_as_quant_lab(
                    f"cd {claude_workspace} && {spec['cmd']}",
                    timeout=360,
                )
                existing_v31 = sorted(out_dir.glob(f"{sp.lower()}_{date_compact}T*.csv")) if out_dir.exists() else []
            elif existing_v31:
                runner_logs[f"claude_{mv}"] = {"status": "reused_existing_daily_csv", "path": str(existing_v31[-1])}
            for cp in existing_v31:
                all_records.extend(parse_claude_prospective_csv(cp, sport=sp))

        # 2c. Claude v3.2 Prospective Experimental Challengers (REGISTRATION_REQUEST_v3.2.json, as quant-lab)
        for spec in CLAUDE_V32_RUNNERS:
            sp = spec["sport"]
            if sp not in req_sports:
                continue
            mv = spec["model_version"]
            out_dir = claude_workspace / "predictions" / "prospective" / mv
            existing_v32 = sorted(out_dir.glob(f"{sp.lower()}_{date_compact}T*.csv")) if out_dir.exists() else []
            if invoke_runners and not existing_v32:
                runner_logs[f"claude_{mv}"] = _run_as_quant_lab(
                    f"cd {claude_workspace} && POLYMARKET_LIVE_TRADING=0 {spec['cmd']}",
                    timeout=360,
                )
                existing_v32 = sorted(out_dir.glob(f"{sp.lower()}_{date_compact}T*.csv")) if out_dir.exists() else []
            elif existing_v32:
                runner_logs[f"claude_{mv}"] = {"status": "reused_existing_daily_csv", "path": str(existing_v32[-1])}
            for cp in existing_v32:
                recs = parse_claude_prospective_csv(cp, sport=sp)
                for rr in recs:
                    rr["qualification_tier"] = "PROSPECTIVE_EXPERIMENTAL"
                all_records.extend(recs)

    # 3. Frozen Antigravity incumbent baseline (read-only snapshot)
    ag_rows = parse_antigravity_arena_snapshot(arena_report, sports=req_sports)
    runner_logs["prod_antigravity"] = {"extracted_ml_rows": len(ag_rows), "source": str(arena_report)}
    all_records.extend(ag_rows)

    # 4a. Antigravity V4 Raw-Warehouse Challengers (OS-isolated `antigravity-research`, all 5 sports)
    ag_v4_out_dir = antigravity_v4_workspace / "predictions" / "prospective"
    missing_v4 = [sp for sp in req_sports if not (ag_v4_out_dir / f"{sp.lower()}_{date_tag}.csv").exists()]
    if invoke_runners and antigravity_v4_workspace.exists() and missing_v4:
        sp_arg = " ".join(missing_v4)
        runner_logs["antigravity_v4"] = _run_as_antigravity_research(
            f"env -i PATH=/usr/local/bin:/usr/bin:/bin HOME={antigravity_v4_workspace} "
            f"PYTHONPATH={antigravity_v4_workspace}/src "
            f"/opt/quant-lab-v2/venv/bin/python -m betting_analyst.antigravity_v4.daily_inference "
            f"--sports {sp_arg} --date {date_tag} --workspace {antigravity_v4_workspace}"
        )
    elif antigravity_v4_workspace.exists():
        runner_logs["antigravity_v4"] = {"status": "reused_existing_daily_csvs", "sports": req_sports}

    for sp in req_sports:
        v4_csv = ag_v4_out_dir / f"{sp.lower()}_{date_tag}.csv"
        all_records.extend(parse_antigravity_v4_prospective_csv(v4_csv, sport=sp))

    # 4b. Antigravity V6 Prospective Experimental Challengers (OS-isolated `antigravity-research`, all 5 sports)
    ag_v6_out_dir = antigravity_v4_workspace / "predictions" / "prospective_v6"
    missing_v6 = [sp for sp in req_sports if not (ag_v6_out_dir / f"{sp.lower()}_{date_tag}.csv").exists()]
    if invoke_runners and antigravity_v4_workspace.exists() and missing_v6:
        sp_arg_csv = ",".join(missing_v6)
        runner_logs["antigravity_v6"] = _run_as_antigravity_research(
            f"env -i PATH=/usr/local/bin:/usr/bin:/bin HOME={antigravity_v4_workspace} "
            f"POLYMARKET_LIVE_TRADING=0 PYTHONPATH={antigravity_v4_workspace}/src "
            f"/opt/quant-lab-v2/venv/bin/python -m betting_analyst.antigravity_v6.daily_inference_v6 "
            f"--sports {sp_arg_csv} --workspace {antigravity_v4_workspace}",
            timeout=480,
        )
    elif antigravity_v4_workspace.exists():
        runner_logs["antigravity_v6"] = {"status": "reused_existing_daily_csvs", "sports": req_sports}

    for sp in req_sports:
        v6_csv = ag_v6_out_dir / f"{sp.lower()}_{date_tag}.csv"
        all_records.extend(parse_antigravity_v4_prospective_csv(v6_csv, sport=sp))

    seal_summary = seal_blind_forecasts(
        all_records,
        holdout_root=holdout_root,
        date_tag=date_tag,
    )
    run_summary = {
        "ok": True,
        "date_tag": date_tag,
        "executed_utc": _fmt_utc(datetime.now(timezone.utc)),
        "runner_logs": runner_logs,
        "seal_summary": seal_summary,
    }
    runs_log = pathlib.Path(holdout_root) / "blind_inference_runs.jsonl"
    runs_log.parent.mkdir(parents=True, exist_ok=True)
    with runs_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(run_summary, sort_keys=True) + "\n")
    return run_summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluator-controlled blind prospective inference runner (read-only)")
    parser.add_argument(
        "--date",
        default=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        help="UTC date tag YYYY-MM-DD (default: today UTC)",
    )
    parser.add_argument("--holdout-root", type=pathlib.Path, default=DEFAULT_HOLDOUT_ROOT)
    parser.add_argument("--sports", default="NCAAB,NHL,NBA,NFL,NCAAF")
    parser.add_argument("--no-invoke", action="store_true", help="Seal existing daily exports without spawning subprocesses")
    args = parser.parse_args(argv)

    sports = [s.strip().upper() for s in args.sports.split(",") if s.strip()]
    summary = run_evaluator_blind_inference(
        date_tag=args.date,
        holdout_root=args.holdout_root,
        sports=sports,
        invoke_runners=not args.no_invoke,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
