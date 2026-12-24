"""Antigravity V6 — Executable Daily Live Pregame Inference Runner (ALL 5 Sports, OS-Isolated).

Executes STRICTLY as unprivileged OS user `antigravity-research` (refuses `root`), `POLYMARKET_LIVE_TRADING=0`.
Fits frozen V6StackedEnsemble models (`ag_v6_fundamental_v6.0` across all 5 sports +
`ag_v6_enhanced_v6.0` for NFL & NCAAB with Official KenPom PIT prior-day archive) strictly on
completed ordinary warehouse history (`<= 2026-12-21`, ZERO protected holdout access),
extracts latest causal team states, fetches upcoming strictly pregame ESPN slates,
enforces `prediction_utc < scheduled_start_utc`, and writes:
  1. `<workspace>/predictions/prospective_v6/<sport>_<YYYY-MM-DD>.csv`
  2. `<workspace>/receipts/inference_v6_<sport>_<YYYY-MM-DD>.json`
  3. `<workspace>/artifacts/v6/<sport>_<model_version>.pkl` (cached frozen model + SHA-256)
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import pathlib
import pickle
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from betting_analyst.antigravity_v4.daily_inference import (
    SPORT_LOOKAHEAD_DAYS,
    TEAM_NORM_MAP,
    _match_team_state,
    fetch_upcoming_espn_slate,
)
from betting_analyst.antigravity_v6.features_v6 import (
    EXTRACTION_CUTOFF_BEFORE_DATE,
    build_v6_sport_bundle,
)
from betting_analyst.antigravity_v6.rebuild_v6 import (
    DEFAULT_SIGMA_MARGIN,
    DEFAULT_SIGMA_TOTAL,
    SPORTS_ALL,
    V6StackedEnsemble,
)
from betting_analyst.utilization_receipts import (
    DatasetAccessTracker,
    sha256_file,
    utc_now_iso,
)

DEFAULT_WORKSPACE = pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/independent-v4")
KENPOM_PIT_DIR = pathlib.Path("/opt/quant-lab-v2/data/kenpom_official/archive_pit")


def _extract_v6_team_states(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float], str]:
    df_s = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    max_date = str(df_s["game_date"].max()) if len(df_s) else "unknown"
    h_cols = [c for c in df_s.columns if c.startswith("h_") and pd.api.types.is_numeric_dtype(df_s[c])]
    a_cols = [c for c in df_s.columns if c.startswith("a_") and pd.api.types.is_numeric_dtype(df_s[c])]

    medians: Dict[str, float] = {}
    for c in set(feature_cols) | set(h_cols) | set(a_cols):
        if c in df_s.columns and pd.api.types.is_numeric_dtype(df_s[c]):
            med = df_s[c].median()
            medians[c] = float(med) if np.isfinite(med) else 0.0
        else:
            medians[c] = 0.0

    states: Dict[str, Dict[str, float]] = {}
    for _, r in df_s.tail(min(len(df_s), 15000)).iterrows():
        ht = str(r["home_team"]).strip().upper()
        at = str(r["away_team"]).strip().upper()
        hs = states.setdefault(ht, {})
        for c in h_cols:
            v = r[c]
            if pd.notna(v):
                hs[c[2:]] = float(v)
        hs["_last_date"] = str(r["game_date"])
        as_ = states.setdefault(at, {})
        for c in a_cols:
            v = r[c]
            if pd.notna(v):
                as_[c[2:]] = float(v)
        as_["_last_date"] = str(r["game_date"])
    return states, medians, max_date


def _load_latest_kenpom_pit(game_date_str: str) -> Tuple[Dict[str, Dict[str, float]], Optional[str]]:
    """Load strictly prior-day (`archive_date < game_date_str`) Official KenPom PIT CSV."""
    if not KENPOM_PIT_DIR.exists():
        return {}, None
    pat = re.compile(r"kenpom_(?:pit_)?(\d{4}-\d{2}-\d{2})\.csv$")
    cands: List[Tuple[str, pathlib.Path]] = []
    for p in KENPOM_PIT_DIR.iterdir():
        m = pat.match(p.name)
        if m and m.group(1) < game_date_str:
            cands.append((m.group(1), p))
    if not cands:
        return {}, None
    cands.sort(key=lambda x: x[0])
    kp_date, kp_path = cands[-1]
    kdf = pd.read_csv(kp_path)
    out: Dict[str, Dict[str, float]] = {}
    team_col = next((c for c in ["TeamName", "team", "Team"] if c in kdf.columns), None)
    if not team_col:
        return {}, kp_date
    for _, r in kdf.iterrows():
        nm = str(r[team_col]).strip().upper()
        if not nm:
            continue
        out[nm] = {
            "adjem": float(r["AdjEM"]) if "AdjEM" in r and pd.notna(r["AdjEM"]) else np.nan,
            "adjo": float(r["AdjOE"]) if "AdjOE" in r and pd.notna(r["AdjOE"]) else np.nan,
            "adjd": float(r["AdjDE"]) if "AdjDE" in r and pd.notna(r["AdjDE"]) else np.nan,
            "adjt": float(r["AdjTempo"]) if "AdjTempo" in r and pd.notna(r["AdjTempo"]) else np.nan,
        }
    return out, kp_date


def _match_kp(kp_map: Dict[str, Dict[str, float]], loc: str, disp: str) -> Optional[Dict[str, float]]:
    for cand in (loc, disp, loc.replace("State", "St."), loc.replace("St.", "State")):
        u = cand.strip().upper()
        if u in kp_map:
            return kp_map[u]
    loc_u = loc.strip().upper()
    if loc_u:
        for k, v in kp_map.items():
            if k == loc_u or k.startswith(loc_u + " ") or loc_u.startswith(k + " "):
                return v
    return None


def _assemble_v6_live_row(
    feature_cols: Sequence[str],
    h_st: Dict[str, float],
    a_st: Dict[str, float],
    medians: Dict[str, float],
    game: Dict[str, Any],
    *,
    kp_h: Optional[Dict[str, float]] = None,
    kp_a: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    row: Dict[str, float] = {}
    for c in feature_cols:
        if c.startswith("h_"):
            k = c[2:]
            row[c] = float(h_st[k]) if (k in h_st and np.isfinite(h_st[k])) else float(medians.get(c, 0.0))
        elif c.startswith("a_"):
            k = c[2:]
            row[c] = float(a_st[k]) if (k in a_st and np.isfinite(a_st[k])) else float(medians.get(c, 0.0))
        else:
            row[c] = float(medians.get(c, 0.0))

    # Exact live situational & derived V6 diffs
    gdate = datetime.strptime(game["game_date"], "%Y-%m-%d")

    def _rest(st: Dict[str, float]) -> float:
        ld = st.get("_last_date")
        if isinstance(ld, str) and len(ld) == 10:
            try:
                return float(min(14, max(0, (gdate - datetime.strptime(ld, "%Y-%m-%d")).days)))
            except ValueError:
                pass
        return 3.0

    h_rest = _rest(h_st)
    a_rest = _rest(a_st)
    h_b2b = 1.0 if h_rest <= 1.0 else 0.0
    a_b2b = 1.0 if a_rest <= 1.0 else 0.0
    is_neut = 1.0 if game.get("neutral_site") else 0.0

    def _g(st: Dict[str, float], key: str, med_col: str) -> float:
        return float(st[key]) if (key in st and np.isfinite(st[key])) else float(medians.get(med_col, 0.0))

    overrides: Dict[str, float] = {
        "is_neutral": is_neut,
        "is_conf": 1.0 if game.get("conference_game") else 0.0,
        "h_rest_days": h_rest,
        "a_rest_days": a_rest,
        "rest_diff": h_rest - a_rest,
        "b2b_diff": a_b2b - h_b2b,
        "opp_adj_net_diff": _g(h_st, "opp_adj_net", "h_opp_adj_net") - _g(a_st, "opp_adj_net", "a_opp_adj_net"),
        "margin_ewma_diff": _g(h_st, "margin_ewma", "h_margin_ewma") - _g(a_st, "margin_ewma", "a_margin_ewma"),
        "net_rtg_diff": _g(h_st, "net_rtg_ewma", "h_net_rtg_ewma") - _g(a_st, "net_rtg_ewma", "a_net_rtg_ewma"),
        "ridge_net_diff": _g(h_st, "ridge_net", "h_ridge_net") - _g(a_st, "ridge_net", "a_ridge_net"),
        "v6_fatigue_asym": 0.35 * (h_rest - a_rest) - 0.85 * (a_b2b - h_b2b),
    }
    if kp_h and kp_a and np.isfinite(kp_h.get("adjem", np.nan)) and np.isfinite(kp_a.get("adjem", np.nan)):
        kp_em_diff = float(kp_h["adjem"] - kp_a["adjem"])
        overrides.update(
            {
                "kp_adjem_diff": kp_em_diff,
                "kp_pit_em_diff": kp_em_diff,
                "kp_adjo_diff": float(kp_h.get("adjo", 100.0) - kp_a.get("adjo", 100.0)),
                "kp_pit_oe_diff": float(kp_h.get("adjo", 100.0) - kp_a.get("adjo", 100.0)),
                "kp_adjd_diff": float(kp_a.get("adjd", 100.0) - kp_h.get("adjd", 100.0)),
                "kp_pit_de_diff": float(kp_a.get("adjd", 100.0) - kp_h.get("adjd", 100.0)),
                "kp_tempo_sum": float(kp_h.get("adjt", 68.0) + kp_a.get("adjt", 68.0)),
                "kp_pit_tempo_sum": float(kp_h.get("adjt", 68.0) + kp_a.get("adjt", 68.0)),
                "kp_tempo_mismatch": abs(float(kp_h.get("adjt", 68.0) - kp_a.get("adjt", 68.0))),
                "kp_available": 1.0,
                "kp_pit_avail": 1.0,
                "v6_kp_early_em": kp_em_diff * float(row.get("v6_early_decay", 0.3)),
                "kp_pit_early_decay_em": kp_em_diff * float(row.get("v6_early_decay", 0.3)),
                "v6_kp_vs_ridge_gap": kp_em_diff - float(overrides.get("ridge_net_diff", 0.0)),
            }
        )
    for k, v in overrides.items():
        if k in row and np.isfinite(v):
            row[k] = float(v)
    return row


def run_v6_daily_inference(
    *,
    sports: Sequence[str] = SPORTS_ALL,
    workspace: pathlib.Path = DEFAULT_WORKSPACE,
    refit: bool = False,
) -> Dict[str, Any]:
    if os.geteuid() == 0:
        raise RuntimeError("Refusing to run Antigravity V6 inference as root; run as antigravity-research")
    if os.environ.get("POLYMARKET_LIVE_TRADING", "0") == "1":
        raise RuntimeError("Refusing to run with POLYMARKET_LIVE_TRADING=1")

    now_dt = datetime.now(timezone.utc)
    today_str = now_dt.strftime("%Y-%m-%d")
    prosp_dir = workspace / "predictions" / "prospective_v6"
    receipts_dir = workspace / "receipts"
    art_dir = workspace / "artifacts" / "v6"
    prosp_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "generated_utc": utc_now_iso(),
        "os_user": getpass.getuser(),
        "train_cutoff_date": "2026-12-21",
        "sports": {},
    }

    for sp_raw in sports:
        sp = sp_raw.upper()
        tracker = DatasetAccessTracker()
        bundle = build_v6_sport_bundle(sp, tracker, cutoff_before_date=EXTRACTION_CUTOFF_BEFORE_DATE)
        df = bundle["df"]
        fund_cols = list(bundle["fund_cols"])
        enh_cols = list(bundle.get("enh_cols") or [])

        # Variants per sport: Fundamental across all 5 sports + Enhanced where distinct (NCAAB KenPom PIT / NFL)
        variants: List[Tuple[str, str, List[str], bool]] = [
            ("ag_v6_fundamental_v6.0", "fundamental", fund_cols, False),
        ]
        if enh_cols and set(enh_cols) != set(fund_cols):
            variants.append(("ag_v6_enhanced_v6.0", "enhanced", enh_cols, sp == "NCAAB"))

        all_cols = sorted(set(fund_cols) | set(enh_cols))
        states, medians, max_hist_date = _extract_v6_team_states(df, all_cols)

        lookahead = max(5, SPORT_LOOKAHEAD_DAYS.get(sp, 5))
        games = fetch_upcoming_espn_slate(sp, base_date_utc=now_dt, lookahead_days=lookahead)
        kp_map, kp_date = _load_latest_kenpom_pit(today_str) if sp == "NCAAB" else ({}, None)

        out_rows: List[Dict[str, Any]] = []
        model_hashes: Dict[str, str] = {}
        t_summary = tracker.summary() if hasattr(tracker, "summary") else {}
        wh_rel = str(t_summary.get("warehouse_release_id") or getattr(tracker, "warehouse_release_id", None) or "raw_v2_active")

        for mv, fam, cols, use_kp in variants:
            pkl_path = art_dir / f"{sp.lower()}_{mv}.pkl"
            if pkl_path.exists() and not refit:
                model: V6StackedEnsemble = pickle.loads(pkl_path.read_bytes())
            else:
                model = V6StackedEnsemble(sp).fit(df, cols)
                pkl_path.write_bytes(pickle.dumps(model))
            m_sha = sha256_file(pkl_path)[:16]
            model_hashes[mv] = m_sha

            for g in games:
                sched_dt = datetime.fromisoformat(str(g["scheduled_start_utc"]).replace("Z", "+00:00"))
                pred_dt = datetime.now(timezone.utc)
                if pred_dt >= sched_dt:
                    continue  # Strict pregame guard

                h_st = _match_team_state(
                    states, sport=sp, abbrev=g["home_abbrev"], location=g["home_location"], display=g["home_display"]
                )
                a_st = _match_team_state(
                    states, sport=sp, abbrev=g["away_abbrev"], location=g["away_location"], display=g["away_display"]
                )
                if h_st is None or a_st is None:
                    continue

                kp_h = _match_kp(kp_map, g["home_location"], g["home_display"]) if use_kp else None
                kp_a = _match_kp(kp_map, g["away_location"], g["away_display"]) if use_kp else None
                feat = _assemble_v6_live_row(cols, h_st, a_st, medians, g, kp_h=kp_h, kp_a=kp_a)
                pred_df = pd.DataFrame([feat])
                pred_out = model.predict(pred_df)
                p_arr = pred_out["p_home"]
                m_arr = pred_out["pred_margin"]
                t_arr = pred_out["pred_total"]

                home_lbl = g["home_abbrev"] if sp in ("NFL", "NBA", "NHL") else g["home_location"]
                away_lbl = g["away_abbrev"] if sp in ("NFL", "NBA", "NHL") else g["away_location"]
                out_rows.append(
                    {
                        "game_id": g["game_id"],
                        "game_date": g["game_date"],
                        "season": str(g["game_date"])[:4],
                        "sport": sp,
                        "home_team": home_lbl,
                        "away_team": away_lbl,
                        "neutral_site": 1 if g.get("neutral_site") else 0,
                        "provider": "antigravity",
                        "developer": "antigravity",
                        "model_version": mv,
                        "family": fam,
                        "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                        "train_cutoff_date": max_hist_date,
                        "data_cutoff_utc": f"{max_hist_date}T23:59:59Z",
                        "scheduled_start_utc": g["scheduled_start_utc"],
                        "prediction_utc": pred_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "p_home": round(float(p_arr[0]), 6),
                        "pred_margin": round(float(m_arr[0]), 4),
                        "pred_total": round(float(t_arr[0]), 4),
                        "pred_margin_sd": round(float(model.sigma_margin), 4),
                        "pred_total_sd": round(float(model.sigma_total), 4),
                        "model_sha256": m_sha,
                        "kenpom_pit_date": kp_date if use_kp else "",
                        "warehouse_release": wh_rel,
                    }
                )

        out_csv = prosp_dir / f"{sp.lower()}_{today_str}.csv"
        pd.DataFrame(out_rows).to_csv(out_csv, index=False)
        csv_sha = sha256_file(out_csv)

        receipt = {
            "generated_utc": utc_now_iso(),
            "sport": sp,
            "os_user": getpass.getuser(),
            "warehouse_release": wh_rel,
            "files_consumed": int(t_summary.get("files_consumed") or len(getattr(tracker, "files", []))),
            "raw_rows_processed": int(t_summary.get("raw_rows_processed") or 0),
            "train_cutoff_date": max_hist_date,
            "kenpom_pit_date": kp_date,
            "upcoming_espn_games": len(games),
            "forecasts_written": len(out_rows),
            "models": model_hashes,
            "csv_path": str(out_csv),
            "csv_sha256": csv_sha,
        }
        rec_path = receipts_dir / f"inference_v6_{sp.lower()}_{today_str}.json"
        rec_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        summary["sports"][sp] = receipt
        print(
            f"[AG-V6 LIVE] {sp}: upcoming={len(games)} forecasts={len(out_rows)} "
            f"models={list(model_hashes.keys())} kp={kp_date}",
            flush=True,
        )

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Antigravity V6 OS-Isolated Daily Pregame Inference")
    parser.add_argument("--sports", default=",".join(SPORTS_ALL))
    parser.add_argument("--workspace", type=pathlib.Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    sports = [s.strip().upper() for s in args.sports.split(",") if s.strip()]
    res = run_v6_daily_inference(sports=sports, workspace=args.workspace, refit=args.refit)
    print(json.dumps({k: v["forecasts_written"] for k, v in res["sports"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
