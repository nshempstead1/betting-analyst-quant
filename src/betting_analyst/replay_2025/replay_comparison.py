"""Matched decisions for rebuilt submissions and gate checks for historical candidates."""
from __future__ import annotations

import numpy as np
import pandas as pd

from betting_analyst.antigravity_v4.engine import (
    brier_vec, calibration_intercept_slope, compute_ece, log_loss_vec,
)
from .evaluate_2025_replay import _game_clustered_roi_ci, _max_drawdown
from .replay_evidence import AGENTS, SPORTS
from .validation_gate import evaluate_gate


def _intersection(group):
    # Intersect decisions BEFORE filtering for a qualifying play. A no-bet is
    # meaningful and does not remove a game for the other agents.
    sets = [set(x.game_id) for _, x in group.groupby(["agent", "model_version"])]
    return set.intersection(*sets) if sets else set()


def _stats(rows):
    if rows.empty:
        return dict(plays=0, net_usd=0.0, roi_pct=None, roi_ci95_lo_pct=None,
                    roi_ci95_hi_pct=None, max_dd_usd=None, longshot_bias=None)
    pnl = rows.pnl_u.to_numpy()
    lo, hi = _game_clustered_roi_ci(rows.game_date.to_numpy(), pnl, np.ones(len(pnl)), n_boot=1500)
    dogs = rows[(rows.market == "ML") & (rows.dec > 5)]
    bias = None if dogs.empty else float(dogs.p_model.mean() - dogs.result.eq("WIN").mean())
    return dict(plays=len(rows), net_usd=float(pnl.sum() * 100),
                roi_pct=float(pnl.mean() * 100), roi_ci95_lo_pct=lo * 100,
                roi_ci95_hi_pct=hi * 100, max_dd_usd=_max_drawdown(pnl) * 100, longshot_bias=bias)


def _cohort_plays(group, plays):
    eligible = group[group.timing_ok]
    keys = _intersection(eligible)
    if eligible[["agent", "model_version"]].drop_duplicates().shape[0] != group[
            ["agent", "model_version"]].drop_duplicates().shape[0]:
        keys = set()
    # Only compare markets supported for that game by every model.
    columns = ["sport", "price_regime", "game_id", "agent", "model_version"]
    cohort = eligible[eligible.game_id.isin(keys)]
    supported = cohort.groupby("game_id")[["ML", "SPREAD", "TOTAL"]].all()
    shared = supported[supported.any(axis=1)]
    cohort = cohort[cohort.game_id.isin(shared.index)]
    selected = plays.merge(cohort[columns], how="inner", on=columns, validate="many_to_one")
    selected = selected[[bool(shared.at[g, m]) for g, m in zip(selected.game_id, selected.market)]] if len(selected) else selected
    return cohort, selected


def compare_rebuilds(decisions, plays):
    rows, status = [], {}
    fresh = decisions[decisions.owner_refit]
    bets = plays[plays.validated_for_profitability.eq(True) & (plays.ev >= 0.03)]
    for sp in SPORTS:
        part = fresh[fresh.sport == sp]
        absent = sorted(set(AGENTS) - set(part.agent))
        if absent:
            status[sp] = "No priced refit submitted for " + ", ".join(absent)
            continue
        groups = 0
        for (family, regime), grp in part.groupby(["model_family", "price_regime"]):
            if set(grp.agent) != set(AGENTS):
                continue
            matched, selected = _cohort_plays(grp, bets)
            if matched.empty:
                continue
            groups += 1
            for (owner, version), model in matched.groupby(["agent", "model_version"]):
                chosen = selected[(selected.agent == owner) & (selected.model_version == version)]
                y, p = model.home_win.to_numpy(), model.p_home.to_numpy()
                rows.append(dict(sport=sp, model_family=family, price_regime=regime, agent=owner,
                                 model_version=version, n_matched=len(model),
                                 log_loss=float(log_loss_vec(y, p).mean()),
                                 brier=float(brier_vec(y, p).mean()), **_stats(chosen)))
        status[sp] = (f"{groups} matched family/horizon groups" if groups else
                      "No shared timing-eligible games, markets and horizons")
    return rows, status


def historical_gate(decisions, plays):
    """Score each prespecified horizon separately. No best-horizon selection."""
    results = []
    ag = decisions[decisions.agent == "antigravity"]
    bets = plays[plays.validated_for_profitability.eq(True) & (plays.ev >= 0.03)]
    for (sp, regime), sport in ag.groupby(["sport", "price_regime"]):
        if regime not in {"SPORTSBOOK_CLOSE_SIM", "CONSENSUS_DLAB_PREGAME", "CONSENSUS_DLAB_T24H"}:
            continue
        for version in sorted(set(sport.model_version)):
            if not version.startswith("ag_v4_2_") or "_v4.2" not in version:
                continue
            base = version.split("_v4.2")[0].replace("ag_v4_2_", "ag_v4_1_") + "_v4.1"
            pair = sport[sport.model_version.isin([base, version])]
            if pair.model_version.nunique() != 2:
                continue
            matched, selected = _cohort_plays(pair, bets)
            timing_ok = not matched.empty
            # Without timing evidence show descriptive accuracy only, never credit ROI.
            if not timing_ok:
                matched = pair[pair.game_id.isin(_intersection(pair))]
            if matched.empty:
                continue
            metrics, stakes = {}, {}
            for tag, mv in (("v41", base), ("v42", version)):
                forecasts = matched[matched.model_version == mv]
                y, p = forecasts.home_win.to_numpy(), forecasts.p_home.to_numpy()
                _, slope = calibration_intercept_slope(y, p)
                metrics["ll_" + tag] = float(log_loss_vec(y, p).mean())
                metrics["brier_" + tag] = float(brier_vec(y, p).mean())
                metrics["ece_" + tag] = float(compute_ece(y, p))
                metrics["cal_slope_" + tag] = float(slope) if len(np.unique(y)) > 1 else None
                stakes[tag] = _stats(selected[selected.model_version == mv])
                metrics["roi_" + tag + "_pct"] = stakes[tag]["roi_pct"]
                metrics["dd_" + tag + "_usd"] = stakes[tag]["max_dd_usd"]
            old, new = stakes["v41"], stakes["v42"]
            n = len(matched) // 2
            violation_count = int(pair.hard_reject.sum())
            verdict, reason = evaluate_gate(
                delta_ll=metrics["ll_v42"] - metrics["ll_v41"],
                delta_brier=metrics["brier_v42"] - metrics["brier_v41"],
                ece=metrics["ece_v42"], cal_slope=metrics["cal_slope_v42"],
                matched_games=n, timing_verified=timing_ok and bool(pair.timing_ok.all()),
                timing_violations=violation_count, baseline_roi=old["roi_pct"], candidate_roi=new["roi_pct"],
                candidate_roi_ci=(new["roi_ci95_lo_pct"], new["roi_ci95_hi_pct"]),
                baseline_dd=old["max_dd_usd"], candidate_dd=new["max_dd_usd"],
                baseline_longshot_bias=old["longshot_bias"], candidate_longshot_bias=new["longshot_bias"],
            )
            results.append(dict(sport=sp, price_regime=regime, v42_model=version, v41_model=base,
                                n_matched=n, n_timing_eligible=n if timing_ok else 0,
                                gate_verdict=verdict, gate_reason=reason, **metrics))
    return results
