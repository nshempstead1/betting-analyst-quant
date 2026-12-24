"""Bind each replay decision to the submitting model's own evidence."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .timing_contract import parse_utc, validate_decision_time
from .universe_and_prices import PRICE_TIMING_VERSION

AGENTS = ("antigravity", "claude", "codex")
SPORTS = ("NFL", "NBA", "NHL", "NCAAB", "NCAAF")
MODEL_KEY = ["agent", "sport", "model_version", "game_id"]
GAME_KEY = ["sport", "game_id"]
FLAGS = ("uses_closing_odds_input", "uses_opening_odds_input",
         "same_day_feature_unverified", "data_revised_after_decision")
TARGETS = ["game_date", "scheduled_start_utc", "calendar_month", "season_label",
           "home_win", "actual_margin", "actual_total", "is_tie"]


def _check_receipt(file, batch, owner):
    """Check a private export against its owner receipt before evaluating it.

    File integrity cannot prove authorship. The evaluator separately checks the
    commit, owner and data release against the independent handoff.
    """
    receipt = file.with_suffix(".receipt.json")
    if not receipt.is_file():
        raise ValueError(f"Missing owner receipt for {file.name}")
    metadata = json.loads(receipt.read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if (metadata.get("assignment") != "REPLAY-2025-02" or metadata.get("agent") != owner
            or metadata.get("forecast_sha256") != digest.hexdigest()
            or metadata.get("predictions") != len(batch)
            or not re.fullmatch("[0-9a-f]{40}", str(metadata.get("code_commit")))
            or not metadata.get("input_release_id")
            or not batch["input_release_id"].eq(metadata["input_release_id"]).fillna(False).all()):
        raise ValueError(f"Invalid owner receipt for {file.name}")


def load_forecasts(univ: pd.DataFrame, archive: Path, revised: Path, refits: Path):
    """Never grant a historical cache the provenance of a new owner submission."""
    parts = []
    original = revised.with_name("v42_replay_2025")
    for file in [archive / "forecasts_2025_all.parquet",
                 *(root / f"{prefix}_cy2025_{sport.lower()}.parquet"
                   for root in dict.fromkeys([original, revised])
                   for prefix in ("v42", "v42d") for sport in SPORTS)]:
        if file.is_file():
            parts.append(pd.read_parquet(file).assign(owner_refit=False, requested_regime="*"))
    for owner in AGENTS:
        for file in sorted((refits.parent / "reconstructions" / owner).glob("*/forecasts.parquet")):
            batch = pd.read_parquet(file)
            if batch.empty or not batch["agent"].eq(owner).fillna(False).all():
                raise ValueError(f"Wrong or missing owner in {file.name}")
            parts.append(batch.assign(owner_refit=False, requested_regime="*",
                                      timing_provenance="DATE_ONLY_RECONSTRUCTION"))
        for file in sorted((refits / owner).glob("*.parquet")):
            batch = pd.read_parquet(file)
            if batch.empty or not batch["agent"].eq(owner).fillna(False).all():
                raise ValueError(f"Wrong or missing owner in {file.name}")
            _check_receipt(file, batch, owner)
            # Every refit specifies its target horizon. No replay across later or earlier prices.
            if batch["price_regime"].isna().any() or batch.price_regime.eq("*").any():
                raise ValueError(f"Missing refit horizon in {file.name}")
            parts.append(batch.assign(owner_refit=True, requested_regime=batch.price_regime))
    if not parts:
        raise ValueError("No historical forecasts or owner refits found")
    fc = pd.concat(parts, ignore_index=True)
    for column in ("pred_margin", "pred_margin_sigma", "pred_total", "pred_total_sigma"):
        if column not in fc:
            fc[column] = np.nan
    if fc[MODEL_KEY + ["model_family"]].isna().any().any():
        raise ValueError("Missing forecast identity")
    fc["game_id"] = fc["game_id"].astype(str)
    truth = univ.copy()
    truth["game_id"] = truth.game_id.astype(str)
    if "alt_id" in truth:
        alias = truth[truth.alt_id.notna()].copy()
        alias["alt_id"] = alias.alt_id.astype(str)
        alias = alias[~alias.alt_id.str.strip().str.lower().isin({"nan", "none", "<na>", ""})]
        if alias.duplicated(["sport", "alt_id"]).any():
            raise ValueError("Ambiguous game aliases")
        alt = dict(zip(zip(alias.sport, alias.alt_id), alias.game_id))
        fc["game_id"] = [alt.get((s, g), g) for s, g in zip(fc.sport, fc.game_id)]
    if fc.duplicated(MODEL_KEY + ["requested_regime"]).any():
        raise ValueError("Duplicate forecast for the same model, game and horizon")
    if fc.groupby(MODEL_KEY[:3]).owner_refit.nunique().gt(1).any():
        raise ValueError("Refits must have independent version IDs")
    if not fc.p_home.between(0, 1).fillna(False).all():
        raise ValueError("Forecast probabilities must be finite and in [0,1]")
    # Only the canonical schedule and settlement can supply outcomes and starts.
    source = fc.drop(columns=TARGETS + ["price_regime"], errors="ignore")
    merged = source.merge(truth[GAME_KEY + TARGETS], on=GAME_KEY, how="left",
                          validate="many_to_one", indicator=True)
    if (merged.owner_refit & merged._merge.ne("both")).any():
        raise ValueError("Unmatched owner refit IDs")
    return merged[merged._merge == "both"].drop(columns="_merge")


def join_prices(fc, prices):
    if ("price_timing_version" not in prices or prices.empty or
            not prices.price_timing_version.eq(PRICE_TIMING_VERSION).fillna(False).all()):
        raise ValueError("Rebuild prices from source. Legacy kickoff timestamps are inadmissible.")
    px = prices.copy()
    px["game_id"] = px.game_id.astype(str)
    if px.duplicated(GAME_KEY + ["price_regime"]).any():
        raise ValueError("Ambiguous game/horizon price")
    # Do not let previously exported prices or score columns shadow the evaluator's inputs.
    collisions = fc.columns.intersection(px.columns).difference(GAME_KEY + TARGETS)
    joined = fc.drop(columns=collisions).merge(px, on=GAME_KEY, suffixes=("", "_px"))
    return joined[joined.requested_regime.eq("*") | joined.requested_regime.eq(joined.price_regime)]


def _get(row, name):
    value = getattr(row, name, None)
    return None if pd.isna(value) else value


def audit_pair(row):
    """Use explicit cutoffs from the evaluated forecast, never estimates from team history."""
    flags = {key: _get(row, key) for key in FLAGS}
    reasons = []
    if not row.owner_refit or _get(row, "timing_provenance") != "SOURCE_TIMESTAMPS":
        reasons.append("archived or reconstructed dates without source timing evidence")
    if not all(isinstance(x, (bool, np.bool_)) for x in flags.values()):
        reasons.append("missing or invalid input flags")
    for key in ("model_sha256", "timing_evidence_sha256"):
        if not re.fullmatch("[0-9a-fA-F]{64}", str(_get(row, key) or "")):
            reasons.append("missing " + key)
    release = str(_get(row, "input_release_id") or "").strip()
    revision = str(_get(row, "revision_tag") or "").strip()
    if {release.upper(), revision.upper()} & {"", "UNAVAILABLE", "UNKNOWN", "NONE", "NAN"}:
        reasons.append("missing release or revision")
    if not str(_get(row, "quote_source") or "").strip():
        reasons.append("missing quote source")
    if _get(row, "feature_timing_unverified_reason"):
        reasons.append(str(row.feature_timing_unverified_reason))
    sched = parse_utc(row.scheduled_start_utc)
    price_sched = parse_utc(row.scheduled_start_utc_px)
    if sched is None or price_sched is None or sched != price_sched:
        reasons.append("missing or inconsistent game start")
    if row.sport == "NFL" and row.agent == "antigravity" and not row.owner_refit:
        reasons.append("schedule weather, starter and injury timing not established")
    if row.agent == "claude" and row.model_version == "nhl_players_v3.1":
        reasons.append("unresolved EXP-011b overlap")
    rec = validate_decision_time(
        sport=row.sport, game_id=row.game_id, model_version=row.model_version,
        price_regime=row.price_regime, quote_source=row.quote_source,
        scheduled_start_utc=sched, quote_timestamp_utc=row.quote_timestamp_utc,
        observation_timestamp_utc=row.observation_timestamp_utc,
        revision_tag=str(_get(row, "revision_tag") or ""), data_release_id=release,
        train_label_cutoff_utc=_get(row, "train_label_cutoff_utc"),
        calibration_cutoff_utc=_get(row, "calibration_cutoff_utc"),
        max_feature_availability_utc=_get(row, "max_feature_availability_utc"),
        opening_input_timestamp_utc=_get(row, "opening_input_timestamp_utc"),
        feature_timing_unverified_reason="; ".join(reasons) or None,
        **{k: bool(v) if isinstance(v, (bool, np.bool_)) else False for k, v in flags.items()},
    )
    # A known late date is a veto even for descriptive legacy benchmarks.
    cutoff = str(_get(row, "train_cutoff_date") or "")[:10]
    try:
        late = date.fromisoformat(cutoff) >= date.fromisoformat(str(row.game_date)[:10])
    except ValueError:
        late = False
    if late:
        return replace(rec, validated_for_profitability=False,
                       timing_classification="LATER_TRAINED_WEIGHTS_REJECTED",
                       rejection_reason="Training date is on or after game date")
    return rec
