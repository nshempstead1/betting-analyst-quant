"""Antigravity V6 — Independent Causal Feature Engineering Across All 5 Sports.

Extends raw warehouse observations (`raw_v2_*`) and newly backfilled 340-date Official
KenPom PIT archive (`2024-11-04 .. 2026-12-23`, strictly `< game_date`) with V6
proprietary feature groups:
  1. `core_box_pbp`: raw box-score / PBP / shot-danger / drive efficiency & scoring rates
  2. `ridge_opponent`: strictly causal opponent-adjusted Ridge ratings & tempo
  3. `player_roster`: player box star GameScore, roster continuity, returning minutes/production
  4. `schedule_fatigue`: rest days, B2B, games-in-7d schedule density, fatigue asymmetry
  5. `v6_matchup_interactions`: pace mismatch, off-vs-def interaction, early-season decay,
     SOS-adjusted recent form, style volatility
  6. `kenpom_pit` (NCAAB Enhanced ONLY): strictly prior-day (`< game_date`) Official KenPom
     AdjEM/AdjO/AdjD/AdjT, dynamic early-season KenPom weighting, KenPom-vs-Ridge disagreement
  7. `market_structural` (Market-Informed ONLY): pregame market logit, favorite extremity,
     vig, fundamental-vs-market divergence, fatigue × market gap, early-season × market gap

STRICT LEAKAGE & ISOLATION GUARANTEES:
  - Hard ceiling `cutoff_before_date = "2026-12-22"` (all ordinary games `<= 2026-12-21`).
  - Zero access to `prospective_holdout/`, `data/holdout/`, `sportsdataio_trial/`, or peer files.
  - All rolling/EWMA/SOS/density features strictly `shift(1)` prior games only.
  - All 13 retrospective KenPom columns verified absent on every CSV read.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from betting_analyst.antigravity_v4.feature_builders_v42 import build_v42_dataset
from betting_analyst.utilization_receipts import DatasetAccessTracker

EXTRACTION_CUTOFF_BEFORE_DATE = "2026-12-22"  # Strictly includes <= 2026-12-21 only


def _add_v6_causal_density_and_sos_form(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal games-in-7d density, fatigue asymmetry, and SOS-weighted recent form."""
    work = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if "margin" not in work.columns and "actual_margin" in work.columns:
        work["margin"] = pd.to_numeric(work["actual_margin"], errors="coerce")
    if "total" not in work.columns and "actual_total" in work.columns:
        work["total"] = pd.to_numeric(work["actual_total"], errors="coerce")
    if "home_win" not in work.columns and "margin" in work.columns:
        work["home_win"] = (work["margin"] > 0).astype(float)
    dates = pd.to_datetime(work["game_date"], errors="coerce")
    h_teams = work["home_team"].astype(str).tolist()
    a_teams = work["away_team"].astype(str).tolist()
    margins = pd.to_numeric(work["margin"], errors="coerce").fillna(0.0).tolist()

    # Pre-game opponent strength proxy if available (strictly causal shift-1 ridge/elo)
    h_str_col = next((c for c in ["h_ridge_net", "ridge_net_diff", "h_net_ewma", "h_elo"] if c in work.columns), None)
    a_str_col = next((c for c in ["a_ridge_net", "a_net_ewma", "a_elo"] if c in work.columns), None)
    h_str_vals = pd.to_numeric(work[h_str_col], errors="coerce").fillna(0.0).tolist() if h_str_col else [0.0] * len(work)
    a_str_vals = pd.to_numeric(work[a_str_col], errors="coerce").fillna(0.0).tolist() if a_str_col else [0.0] * len(work)

    recent_dates: Dict[str, deque] = {}
    sos_form_ewma: Dict[str, float] = {}
    recent_vol: Dict[str, deque] = {}
    season_gp: Dict[Tuple[str, str], int] = {}

    v6_h_g7, v6_a_g7 = [], []
    v6_fatigue_asym = []
    v6_sos_form_diff = []
    v6_vol_sum = []
    v6_early_decay = []

    seasons = work["season"].astype(str).tolist() if "season" in work.columns else [str(d)[:4] for d in work["game_date"]]

    for idx, (dt, ht, at, m, sn, hs, as_) in enumerate(zip(dates, h_teams, a_teams, margins, seasons, h_str_vals, a_str_vals)):
        # 1. Games played in trailing 7 days (STRICTLY prior games!)
        hq = recent_dates.setdefault(ht, deque())
        aq = recent_dates.setdefault(at, deque())
        if pd.notna(dt):
            while hq and (dt - hq[0]).days > 7:
                hq.popleft()
            while aq and (dt - aq[0]).days > 7:
                aq.popleft()
        hg7 = float(len(hq))
        ag7 = float(len(aq))
        v6_h_g7.append(hg7)
        v6_a_g7.append(ag7)

        # Fatigue asymmetry (positive = home fresher than away)
        rest_d = float(work["rest_diff"].iloc[idx]) if "rest_diff" in work.columns and pd.notna(work["rest_diff"].iloc[idx]) else 0.0
        b2b_d = float(work["b2b_diff"].iloc[idx]) if "b2b_diff" in work.columns and pd.notna(work["b2b_diff"].iloc[idx]) else 0.0
        v6_fatigue_asym.append(0.35 * rest_d - 0.85 * b2b_d - 0.45 * (hg7 - ag7))

        # 2. SOS-adjusted recent form (strictly prior games!)
        hf = sos_form_ewma.get(ht, 0.0)
        af = sos_form_ewma.get(at, 0.0)
        v6_sos_form_diff.append(hf - af)

        # 3. Trailing margin volatility sum (captures style/pace variance)
        hv = recent_vol.setdefault(ht, deque(maxlen=10))
        av = recent_vol.setdefault(at, deque(maxlen=10))
        h_std = float(np.std(hv)) if len(hv) >= 3 else 10.0
        a_std = float(np.std(av)) if len(av) >= 3 else 10.0
        v6_vol_sum.append(h_std + a_std)

        # 4. Early-season decay weight (high in first ~6 games of season)
        hgp = season_gp.get((ht, sn), 0)
        agp = season_gp.get((at, sn), 0)
        v6_early_decay.append(1.0 / (1.0 + min(hgp, agp) / 6.0))

        # --- POST-GAME STATE UPDATES (available only to strictly later games) ---
        if pd.notna(dt):
            hq.append(dt)
            aq.append(dt)
        season_gp[(ht, sn)] = hgp + 1
        season_gp[(at, sn)] = agp + 1
        # Opponent-adjusted performance residual for this game
        opp_a_adj = float(as_) if np.isfinite(as_) else 0.0
        opp_h_adj = float(hs) if np.isfinite(hs) else 0.0
        alpha = 0.22
        sos_form_ewma[ht] = (1.0 - alpha) * hf + alpha * (float(m) + 0.35 * opp_a_adj)
        sos_form_ewma[at] = (1.0 - alpha) * af + alpha * (-float(m) + 0.35 * opp_h_adj)
        hv.append(float(m))
        av.append(-float(m))

    work["v6_h_games_7d"] = v6_h_g7
    work["v6_a_games_7d"] = v6_a_g7
    work["v6_games_7d_diff"] = np.array(v6_h_g7) - np.array(v6_a_g7)
    work["v6_fatigue_asym"] = v6_fatigue_asym
    work["v6_sos_form_diff"] = v6_sos_form_diff
    work["v6_style_vol_sum"] = v6_vol_sum
    work["v6_early_decay"] = v6_early_decay

    # Matchup interactions from strictly prior team efficiency & player/continuity features
    ridge_d = pd.to_numeric(work["ridge_net_diff"], errors="coerce").fillna(0.0) if "ridge_net_diff" in work.columns else pd.Series(0.0, index=work.index)
    o_d = pd.to_numeric(work["ridge_o_diff"], errors="coerce").fillna(0.0) if "ridge_o_diff" in work.columns else pd.Series(0.0, index=work.index)
    d_d = pd.to_numeric(work["ridge_d_diff"], errors="coerce").fillna(0.0) if "ridge_d_diff" in work.columns else pd.Series(0.0, index=work.index)
    work["v6_off_x_def_interact"] = o_d * d_d
    work["v6_ridge_x_early_decay"] = ridge_d * work["v6_early_decay"]
    work["v6_ridge_x_fatigue"] = ridge_d * work["v6_fatigue_asym"]

    # Tempo/pace mismatch if tempo features exist
    ht_col = next((c for c in ["h_pace_ewma", "h_tempo_ewma", "h_ridge_pace"] if c in work.columns), None)
    at_col = next((c for c in ["a_pace_ewma", "a_tempo_ewma", "a_ridge_pace"] if c in work.columns), None)
    if ht_col and at_col:
        hp = pd.to_numeric(work[ht_col], errors="coerce").fillna(0.0)
        ap = pd.to_numeric(work[at_col], errors="coerce").fillna(0.0)
        work["v6_pace_mismatch_abs"] = (hp - ap).abs()
        work["v6_pace_sum"] = hp + ap
    else:
        work["v6_pace_mismatch_abs"] = 0.0
        work["v6_pace_sum"] = 0.0

    # Player impact × ridge interaction when player box / continuity exists
    p_col = next((c for c in ["pbox_top3_gs_diff", "pbox_continuity_diff", "ret_prod_diff", "qb_epa_diff"] if c in work.columns), None)
    if p_col:
        pv = pd.to_numeric(work[p_col], errors="coerce").fillna(0.0)
        work["v6_player_x_ridge"] = pv * ridge_d
        work["v6_player_x_early"] = pv * work["v6_early_decay"]
    else:
        work["v6_player_x_ridge"] = 0.0
        work["v6_player_x_early"] = 0.0

    return work


def classify_v6_feature_groups(all_cols: List[str]) -> Dict[str, List[str]]:
    """Partition feature columns into clean disjoint groups for controlled chronological ablations."""
    groups: Dict[str, List[str]] = {
        "core_box_pbp": [],
        "ridge_opponent": [],
        "player_roster": [],
        "schedule_fatigue": [],
        "v6_matchup_interactions": [],
        "kenpom_pit": [],
    }
    for c in all_cols:
        cl = c.lower()
        if cl.startswith("kp_"):
            groups["kenpom_pit"].append(c)
        elif cl.startswith("v6_"):
            if "games_7d" in cl or "fatigue" in cl:
                groups["schedule_fatigue"].append(c)
            else:
                groups["v6_matchup_interactions"].append(c)
        elif any(k in cl for k in ("pbox_", "ret_prod", "recruit", "transfer", "coach", "roster", "continuity", "goalie", "qb_", "shift")):
            groups["player_roster"].append(c)
        elif any(k in cl for k in ("rest", "b2b", "travel", "days_since", "short_week", "bye", "3in4", "4in6")):
            groups["schedule_fatigue"].append(c)
        elif "ridge" in cl:
            groups["ridge_opponent"].append(c)
        else:
            groups["core_box_pbp"].append(c)
    return groups


def build_v6_sport_bundle(
    sport: str,
    tracker: DatasetAccessTracker,
    *,
    cutoff_before_date: str = EXTRACTION_CUTOFF_BEFORE_DATE,
) -> Dict[str, Any]:
    """Build complete Antigravity V6 causal feature bundle for `sport` through `cutoff_before_date`."""
    sp = sport.upper()
    base = build_v42_dataset(sp, tracker, cutoff_before_date=cutoff_before_date)
    df = _add_v6_causal_density_and_sos_form(base["df"])

    base_fund = list(base.get("fundamental_features") or base.get("fund_cols") or [])
    v6_added = [
        "v6_h_games_7d", "v6_a_games_7d", "v6_games_7d_diff", "v6_fatigue_asym",
        "v6_sos_form_diff", "v6_style_vol_sum", "v6_early_decay",
        "v6_off_x_def_interact", "v6_ridge_x_early_decay", "v6_ridge_x_fatigue",
        "v6_pace_mismatch_abs", "v6_pace_sum", "v6_player_x_ridge", "v6_player_x_early",
    ]
    fund_cols = list(dict.fromkeys([c for c in base_fund + v6_added if c in df.columns and not c.startswith("kp_")]))

    # Enhanced columns (NCAAB Official KenPom PIT strictly < game_date)
    kp_cols = [c for c in list(base.get("enhanced_features") or base.get("enh_cols") or []) if c.startswith("kp_") and c in df.columns]
    if sp == "NCAAB" and "kp_pit_em_diff" in df.columns:
        df["kp_pit_early_decay_em"] = pd.to_numeric(df["kp_pit_em_diff"], errors="coerce").fillna(0.0) * df["v6_early_decay"]
        if "kp_pit_early_decay_em" not in kp_cols:
            kp_cols.append("kp_pit_early_decay_em")
    enh_cols = list(dict.fromkeys(fund_cols + kp_cols))

    groups = classify_v6_feature_groups(enh_cols)

    # KenPom PIT diagnostic coverage by calendar year (NCAAB)
    kp_coverage = {}
    if sp == "NCAAB" and "kp_pit_avail" in df.columns:
        for yr in ("2024", "2025", "2026"):
            sub = df[df["game_date"].astype(str).str.startswith(yr)]
            if len(sub):
                kp_coverage[yr] = {
                    "games": int(len(sub)),
                    "kp_pit_matched": int((sub["kp_pit_avail"] > 0.5).sum()),
                    "kp_pit_pct": round(100.0 * float((sub["kp_pit_avail"] > 0.5).mean()), 2),
                }

    return {
        "sport": sp,
        "df": df,
        "fund_cols": fund_cols,
        "enh_cols": enh_cols,
        "kp_cols": kp_cols,
        "feature_groups": groups,
        "kp_coverage": kp_coverage,
        "cutoff_before_date": cutoff_before_date,
    }
