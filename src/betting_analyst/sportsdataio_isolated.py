"""Isolated SportsDataIO ingestion pathways (Trial quarantine, Replay, Discovery Lab).

Strict data-hygiene guarantees:
1. Free-trial SportsDataIO payloads are empirically verified to be numerically
   and categorically scrambled (scores ~1.2x-1.6x real values, sportsbook names
   replaced with "Scrambled", injury statuses replaced with "Scrambled", betting
   splits >100%). Trial artifacts are strictly quarantined under root-only
   `/opt/quant-lab-v2/data/sportsdataio_trial` and may NEVER enter model
   training, backtesting, production, or protected prospective evaluation.
2. SportsDataIO Replay (unscrambled recorded multi-day event windows) has its
   own isolated integration-testing pathway (`sportsdataio_replay`).
3. SportsDataIO Discovery Lab (real unscrambled personal-use historical data,
   next-day delayed; free tier = last completed season) has its own isolated
   pathway (`sportsdataio_discovery`) authenticated via a separate personal key
   (`SPORTSDATAIO_DISCOVERY_API_KEY`) and never mixed with trial data.
4. All SportsDataIO timestamps (documented in US Eastern Time) are explicitly
   converted to UTC ISO-8601 (`...Z`) before storage.
"""

from __future__ import annotations

import json
import os
import pathlib
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional
from zoneinfo import ZoneInfo

EASTERN_TZ = ZoneInfo("America/New_York")

PROVENANCE_TRIAL_SCRAMBLED = "SPORTSDATAIO_TRIAL_SCRAMBLED_QUARANTINED"
PROVENANCE_REPLAY_DEV = "SPORTSDATAIO_REPLAY_UNSCRAMBLED_DEV"
PROVENANCE_DISCOVERY_LAB = "SPORTSDATAIO_DISCOVERY_LAB_PERSONAL"

DEFAULT_TRIAL_DIR = pathlib.Path("/opt/quant-lab-v2/data/sportsdataio_trial")
DEFAULT_REPLAY_DIR = pathlib.Path("/opt/quant-lab-v2/data/sportsdataio_replay")
DEFAULT_DISCOVERY_DIR = pathlib.Path("/opt/quant-lab-v2/data/sportsdataio_discovery")

ALLOWED_TRAINING_PROVENANCES = frozenset({PROVENANCE_DISCOVERY_LAB})


class ScrambledTrialDataError(RuntimeError):
    """Raised when scrambled SportsDataIO trial data attempts to enter modeling."""


def eastern_to_utc_iso(ts: Optional[str]) -> Optional[str]:
    """Convert a SportsDataIO US Eastern naive timestamp string to UTC ISO-8601.

    SportsDataIO documents that naive `DateTime`, `Created`, `Updated`, and
    `LastSeen` fields are in US Eastern Time (`America/New_York`). If the input
    already includes a timezone suffix (`Z` or `+HH:MM`), preserve/normalize it
    to UTC.
    """
    if not ts or not isinstance(ts, str):
        return None
    raw = ts.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=EASTERN_TZ)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def payload_contains_scrambling_markers(obj: Any) -> bool:
    """Detect unmistakable SportsDataIO trial scrambling signatures."""
    if isinstance(obj, str):
        return obj.strip().lower() == "scrambled"
    if isinstance(obj, dict):
        # Trial betting splits frequently exceed 100% due to numeric multiplier scrambling
        for pct_key in ("BetPercentage", "MoneyPercentage"):
            val = obj.get(pct_key)
            if isinstance(val, (int, float)) and (val > 100 or val < 0):
                return True
        if str(obj.get("provenance", "")).upper() == PROVENANCE_TRIAL_SCRAMBLED:
            return True
        return any(payload_contains_scrambling_markers(v) for v in obj.values())
    if isinstance(obj, list):
        return any(payload_contains_scrambling_markers(item) for item in obj)
    return False


def assert_not_scrambled_trial_data(
    payload: Any,
    *,
    provenance: Optional[str] = None,
    source_path: Optional[pathlib.Path] = None,
    purpose: str = "modeling",
) -> None:
    """Hard gate preventing scrambled SportsDataIO trial data from entering modeling."""
    if provenance is not None and provenance == PROVENANCE_TRIAL_SCRAMBLED:
        raise ScrambledTrialDataError(
            f"Refused {PROVENANCE_TRIAL_SCRAMBLED} payload for {purpose}"
        )
    if provenance is not None and purpose in ("training", "backtesting", "production", "prospective_holdout"):
        if provenance not in ALLOWED_TRAINING_PROVENANCES:
            raise ScrambledTrialDataError(
                f"Provenance {provenance!r} is not authorized for {purpose}; "
                f"allowed={sorted(ALLOWED_TRAINING_PROVENANCES)}"
            )
    if source_path is not None:
        norm = str(source_path).lower()
        if "sportsdataio_trial" in norm or "/trial/" in norm:
            raise ScrambledTrialDataError(
                f"Refused quarantined trial path {source_path} for {purpose}"
            )
    if payload_contains_scrambling_markers(payload):
        raise ScrambledTrialDataError(
            f"Detected scrambled SportsDataIO trial markers in payload for {purpose}"
        )


def _normalize_timestamps_recursive(obj: Any) -> Any:
    """Attach UTC companions (`*_utc`) alongside naive Eastern timestamp fields."""
    ts_keys = {"DateTime", "Created", "Updated", "LastSeen", "GameStartTime"}
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            out[k] = _normalize_timestamps_recursive(v)
            if k in ts_keys and isinstance(v, str):
                utc_val = eastern_to_utc_iso(v)
                if utc_val:
                    out[f"{k}_utc"] = utc_val
        return out
    if isinstance(obj, list):
        return [_normalize_timestamps_recursive(x) for x in obj]
    return obj


def save_isolated_snapshot(
    *,
    payload: Any,
    pathway: str,
    sport: str,
    endpoint_name: str,
    date_tag: str,
    base_dir: Optional[pathlib.Path] = None,
) -> pathlib.Path:
    """Persist a Replay or Discovery Lab snapshot with explicit provenance metadata.

    Refuses to write any scrambled trial payload into Replay or Discovery Lab
    directories.
    """
    pathway_key = pathway.strip().lower()
    if pathway_key == "replay":
        provenance = PROVENANCE_REPLAY_DEV
        root = base_dir or DEFAULT_REPLAY_DIR
        purpose = "replay_integration"
    elif pathway_key == "discovery":
        provenance = PROVENANCE_DISCOVERY_LAB
        root = base_dir or DEFAULT_DISCOVERY_DIR
        purpose = "training"
    else:
        raise ValueError(f"Unsupported non-trial pathway {pathway!r}; expected 'replay' or 'discovery'")

    assert_not_scrambled_trial_data(payload, provenance=provenance, source_path=root, purpose=purpose)

    normalized = _normalize_timestamps_recursive(payload)
    out_dir = pathlib.Path(root) / sport.lower() / date_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{endpoint_name}.json"
    envelope = {
        "provenance": provenance,
        "pathway": pathway_key,
        "sport": sport.upper(),
        "endpoint": endpoint_name,
        "date_tag": date_tag,
        "ingested_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "unscrambled_verified": True,
        "record_count": len(normalized) if isinstance(normalized, list) else 1,
        "data": normalized,
    }
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    return out_path


DEFAULT_DISCOVERY_ENV_PATH = pathlib.Path("/etc/polymarket-quant-sportsdataio-discovery.env")

DISCOVERY_SPORT_ENV_VARS: Dict[str, str] = {
    "NFL": "SPORTSDATAIO_DISCOVERY_NFL_KEY",
    "NBA": "SPORTSDATAIO_DISCOVERY_NBA_KEY",
    "NHL": "SPORTSDATAIO_DISCOVERY_NHL_KEY",
    "CBB": "SPORTSDATAIO_DISCOVERY_CBB_KEY",
    "NCAAB": "SPORTSDATAIO_DISCOVERY_CBB_KEY",
    "CFB": "SPORTSDATAIO_DISCOVERY_CFB_KEY",
    "NCAAF": "SPORTSDATAIO_DISCOVERY_CFB_KEY",
}


def load_discovery_lab_key(
    sport: str,
    *,
    env_path: pathlib.Path = DEFAULT_DISCOVERY_ENV_PATH,
) -> Optional[str]:
    """Load a sport-specific Discovery Lab API key from env or root-only discovery env file.

    Intentionally NEVER falls back to the scrambled trial `SPORTSDATAIO_API_KEY`.
    """
    sp = str(sport or "").upper().strip()
    var_name = DISCOVERY_SPORT_ENV_VARS.get(sp)
    if var_name:
        val = os.environ.get(var_name, "").strip()
        if val:
            return val
    generic = os.environ.get("SPORTSDATAIO_DISCOVERY_API_KEY", "").strip()
    if generic:
        return generic
    if env_path.exists():
        found: Dict[str, str] = {}
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            if s.startswith("export "):
                s = s[7:].strip()
            k, v = s.split("=", 1)
            found[k.strip()] = v.strip().strip('"').strip("'")
        if var_name and found.get(var_name):
            return found[var_name]
        if found.get("SPORTSDATAIO_DISCOVERY_API_KEY"):
            return found["SPORTSDATAIO_DISCOVERY_API_KEY"]
    return None


def fetch_discovery_lab_json(
    url: str,
    *,
    sport: Optional[str] = None,
    api_key: Optional[str] = None,
    env_path: pathlib.Path = DEFAULT_DISCOVERY_ENV_PATH,
    timeout: int = 20,
) -> Any:
    """Fetch a read-only JSON endpoint from SportsDataIO Discovery Lab.

    Requires a dedicated Discovery Lab key (`SPORTSDATAIO_DISCOVERY_<SPORT>_KEY` or
    `SPORTSDATAIO_DISCOVERY_API_KEY`) — intentionally refuses to fall back to
    `SPORTSDATAIO_API_KEY` (trial) so scrambled trial data can never silently enter
    the Discovery Lab store.
    """
    key = (api_key or "").strip()
    if not key and sport:
        key = load_discovery_lab_key(sport, env_path=env_path) or ""
    if not key:
        key = os.environ.get("SPORTSDATAIO_DISCOVERY_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            f"Discovery Lab API key for sport={sport or 'ANY'} is not configured. "
            "Run /root/setup-discovery-lab-keys.sh to store keys in "
            "/etc/polymarket-quant-sportsdataio-discovery.env "
            "(do NOT reuse the scrambled trial SPORTSDATAIO_API_KEY)."
        )
    req = urllib.request.Request(
        url,
        headers={
            "Ocp-Apim-Subscription-Key": key,
            "User-Agent": "quant-v2-discovery-research/1.0",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    assert_not_scrambled_trial_data(data, provenance=PROVENANCE_DISCOVERY_LAB, purpose="training")
    return data


def load_verified_discovery_records(
    paths: Iterable[pathlib.Path],
    *,
    purpose: str = "backtesting",
) -> List[Dict[str, Any]]:
    """Load saved Discovery Lab envelopes after verifying zero trial contamination."""
    out: List[Dict[str, Any]] = []
    for p in paths:
        path_obj = pathlib.Path(p)
        env = json.loads(path_obj.read_text(encoding="utf-8"))
        prov = env.get("provenance")
        assert_not_scrambled_trial_data(
            env,
            provenance=prov,
            source_path=path_obj,
            purpose=purpose,
        )
        out.append(env)
    return out
