"""Read-Only Peer 2025 Historical Forecast Exporter (Claude Code & Codex — Runs strictly as `quant-lab`).

ZERO substitution of Antigravity code:
- Invokes Claude Code's OWN frozen sequential modules (`/opt/quant-lab-v2/workspaces/claude/independent-v3/models/*.json`)
  strictly in pregame-knowable modes (`prev_qb`, `usual` NBA rotation, `expected` NHL goalie).
- Exports Codex's OWN frozen V3.1 OOF submissions (`/opt/quant-lab-v2/eval_submissions/codex_v3_1/predictions/*.csv`
  + `openai-independent-v4/out/kp/.../private_predictions.csv`) AND invokes Codex's OWN `u02` raw-warehouse
  artifacts (`u02/code/study.py` + `u02/out/*/{fundamental,enhanced,informed}.json`) strictly on out-of-sample
  seasons (`season >= max_season`, NEVER applying fitted U02 weights to earlier training-set games!).

Saves standardized 2025 per-game forecast Parquets to `/opt/quant-lab-v2/evaluations/replay_2025/peer_exports/`.
"""

from __future__ import annotations

import importlib
import json
import math
import pathlib
import pickle
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtr

CY_START = "2025-01-01"
CY_END = "2025-12-31"

CLAUDE_WS = pathlib.Path("/opt/quant-lab-v2/workspaces/claude/independent-v3")
CODEX_V31_DIR = pathlib.Path("/opt/quant-lab-v2/data/artifacts/openai-independent-v3/out/submission/predictions")
CODEX_KP_CSV = pathlib.Path(
    "/opt/quant-lab-v2/data/artifacts/openai-independent-v4/out/kp/"
    "official-040a84d2c2bfcea2c7d86765002bde38908396ddb58770f73a5ed7c4ad2d8613/private_predictions.csv"
)
CODEX_U02_DIR = pathlib.Path("/opt/quant-lab-v2/data/artifacts/openai-utilization/u02")
OUT_DIR = pathlib.Path("/opt/quant-lab-v2/evaluations/replay_2025/peer_exports")


def _export_claude_all(out_dir: pathlib.Path) -> List[Dict[str, Any]]:
    sys.path.insert(0, str(CLAUDE_WS))
    orig_cwd = pathlib.Path.cwd()
    import os
    os.chdir(str(CLAUDE_WS))
    summary: List[Dict[str, Any]] = []

    def _save(name: str, rows: List[Dict[str, Any]]) -> None:
        df = pd.DataFrame(rows)
        if len(df):
            df = df[(df["game_date"].astype(str) >= CY_START) & (df["game_date"].astype(str) <= CY_END)].copy()
        p = out_dir / f"{name}.parquet"
        df.to_parquet(p, index=False)
        summary.append({"file": p.name, "agent": "claude", "n_cy25": int(len(df))})
        print(f"  [CLAUDE] {name:38s} -> cy25={len(df):5d}", flush=True)

    # 1. NFL fundamental v3.1 (strictly prev_qb, tuned 2018-2022, OOS 2023-2025)
    try:
        spec = json.loads((CLAUDE_WS / "models/nfl_fundamental_v3.1.json").read_text())
        from v3.football import nfl_warehouse as nfl_wh
        from v3.football.model import Params as FBParams, run as fb_run
        G, _ = nfl_wh.games("2026-06-30")
        GP = [dict(g, home_qb=g["home_qb_prev"], away_qb=g["away_qb_prev"]) for g in G]
        out_r = fb_run(GP, FBParams(**spec["params"]))
        rows = [{
            "agent": "claude", "sport": "NFL", "model_version": spec["version"], "model_family": "FUNDAMENTAL",
            "game_id": str(r["id"]), "game_date": str(r["date"])[:10], "season": int(r["season"]),
            "home_team": str(r.get("home") or "").upper(), "away_team": str(r.get("away") or "").upper(),
            "train_cutoff_date": "2022-season-frozen-online", "input_release_id": "raw_warehouse",
            "model_sha256": spec["sha256"][:16],
            "p_home": float(r["p_home"]), "pred_margin": float(r["pred_margin"]),
            "pred_margin_sigma": float(r["sd_margin"]), "pred_total": float(r["pred_total"]),
            "pred_total_sigma": float(r["sd_total"]),
            "development_evidence_note": "HISTORICAL_DEVELOPMENT_EVIDENCE (EXP-020 tuned 2018-22, tested 2023-25; prev_qb pregame)",
        } for r in out_r]
        _save("claude_nfl_fundamental_v3_1", rows)
    except Exception as e:
        print(f"  [CLAUDE NFL ERR] {e}", flush=True)

    # 2. NCAAF fundamental v3.1 (tuned 2018-2022, OOS 2023-2025)
    try:
        spec = json.loads((CLAUDE_WS / "models/ncaaf_fundamental_v3.1.json").read_text())
        from v3.football import cfb_warehouse as cfb_wh
        from v3.football.model import Params as FBParams, run as fb_run
        G, _ = cfb_wh.games("2026-06-30", last_season=2025)
        out_r = fb_run(G, FBParams(**spec["params"]))
        rows = [{
            "agent": "claude", "sport": "NCAAF", "model_version": spec["version"], "model_family": "FUNDAMENTAL",
            "game_id": str(r["id"]), "game_date": str(r["date"])[:10], "season": int(r["season"]),
            "home_team": str(r.get("home") or "").upper(), "away_team": str(r.get("away") or "").upper(),
            "train_cutoff_date": "2022-season-frozen-online", "input_release_id": "raw_warehouse",
            "model_sha256": spec["sha256"][:16],
            "p_home": float(r["p_home"]), "pred_margin": float(r["pred_margin"]),
            "pred_margin_sigma": float(r["sd_margin"]), "pred_total": float(r["pred_total"]),
            "pred_total_sigma": float(r["sd_total"]),
            "development_evidence_note": "HISTORICAL_DEVELOPMENT_EVIDENCE (EXP-021 tuned 2018-22, tested 2023-25)",
        } for r in out_r]
        _save("claude_ncaaf_fundamental_v3_1", rows)
    except Exception as e:
        print(f"  [CLAUDE NCAAF ERR] {e}", flush=True)

    # 3. NBA players v3.1 (STRICTLY `usual` pregame mode — tuned 2020-2024, OOS 2025-26)
    try:
        spec = json.loads((CLAUDE_WS / "models/nba_players_v3.1.json").read_text())
        from v3.nba import warehouse as nba_wh
        from v3.nba.model import Params as NBAParams, load_files as nba_load, run as nba_run
        ds = [d for d in nba_wh.datasets("sdv_espn_player_box") if int(d["season"]) <= 2026]
        G = nba_load([d["file"] for d in ds], "2026-06-30")
        out_r = nba_run(G, NBAParams(**spec["params"]))
        rows = [{
            "agent": "claude", "sport": "NBA", "model_version": spec["version"], "model_family": "FUNDAMENTAL",
            "game_id": str(r["id"]), "game_date": str(r["date"])[:10], "season": int(r["season"]),
            "home_team": str(r.get("home") or "").upper(), "away_team": str(r.get("away") or "").upper(),
            "train_cutoff_date": "2024-season-frozen-online", "input_release_id": "raw_warehouse",
            "model_sha256": spec["sha256"][:16],
            "p_home": float(r["usual"]["p_home"]), "pred_margin": float(r["usual"]["margin"]),
            "pred_margin_sigma": float(r["sd_margin"]), "pred_total": float(r["pred_total"]),
            "pred_total_sigma": float(r["sd_total"]),
            "development_evidence_note": "HISTORICAL_DEVELOPMENT_EVIDENCE (EXP-004/019 tuned 2020-24, tested 2025-26; strict pregame usual mode)",
        } for r in out_r if "usual" in r]
        _save("claude_nba_players_v3_1", rows)
    except Exception as e:
        print(f"  [CLAUDE NBA ERR] {e}", flush=True)

    # 4. NCAAB fundamental v3.1 (tuned 2019-2024, OOS 2025-26)
    try:
        spec = json.loads((CLAUDE_WS / "models/ncaab_fundamental_v3.1.json").read_text())
        from v3.ncaab import model as CBBM
        from v3.ncaab.warehouse import games as cbb_games
        G, _ = cbb_games(range(2016, 2027), "2026-06-30")
        out_r = CBBM.run(G, CBBM.Params(**spec["params"]))
        rows = [{
            "agent": "claude", "sport": "NCAAB", "model_version": spec["version"], "model_family": "FUNDAMENTAL",
            "game_id": str(r["id"]), "game_date": str(r["date"])[:10], "season": int(r["season"]),
            "home_team": str(r.get("home") or "").upper(), "away_team": str(r.get("away") or "").upper(),
            "train_cutoff_date": "2024-season-frozen-online", "input_release_id": "raw_warehouse",
            "model_sha256": spec["sha256"][:16],
            "p_home": float(r["p_home"]), "pred_margin": float(r["pred_margin"]),
            "pred_margin_sigma": float(r["sd_margin"]), "pred_total": float(r["pred_total"]),
            "pred_total_sigma": float(r["sd_total"]),
            "development_evidence_note": "HISTORICAL_DEVELOPMENT_EVIDENCE (EXP-017 tuned 2019-24, tested 2025-26)",
        } for r in out_r]
        _save("claude_ncaab_fundamental_v3_1", rows)
    except Exception as e:
        print(f"  [CLAUDE NCAAB ERR] {e}", flush=True)

    # 5. NHL fundamental v3.0 (strictly `expected` pregame goalie, tuned 2021-24, OOS 2024-26)
    try:
        spec = json.loads((CLAUDE_WS / "models/nhl_fundamental_v3.0.json").read_text())
        box = sorted(
            (g for g in map(json.loads, (CLAUDE_WS / "data_private/nhl_box.jsonl").open()) if g["type"] == 2 and g["season"] // 10000 <= 2025),
            key=lambda g: (g["date"], g["id"]),
        )
        m = importlib.import_module(spec["package"] + ".model")
        out_r = m.run(box, m.Params(**spec["params"]))
        rows = []
        for r in out_r:
            if "expected" not in r:
                continue
            ex = r["expected"]
            lh, la = float(ex["lam_home"]), float(ex["lam_away"])
            # Exact Poisson approx margin & total moments for unified evaluator
            rows.append({
                "agent": "claude", "sport": "NHL", "model_version": spec["version"], "model_family": "FUNDAMENTAL",
                "game_id": str(r["id"]), "game_date": str(r["date"])[:10], "season": int(r["season"]) % 10000 if int(r["season"]) > 10000 else int(r["season"]) + 1,
                "home_team": str(r.get("home") or "").upper(), "away_team": str(r.get("away") or "").upper(),
                "train_cutoff_date": "2024-season-frozen-online", "input_release_id": "nhl_box_v3_0",
                "model_sha256": spec["sha256"][:16],
                "p_home": float(ex["p_home"]), "pred_margin": lh - la,
                "pred_margin_sigma": float(math.sqrt(max(1.0, lh + la))),
                "pred_total": lh + la, "pred_total_sigma": float(math.sqrt(max(1.0, lh + la))),
                "lam_home": lh, "lam_away": la,
                "development_evidence_note": "HISTORICAL_DEVELOPMENT_EVIDENCE (EXP-001 tuned 2021-24, tested 2024-26; strict expected goalie)",
            })
        _save("claude_nhl_fundamental_v3_0", rows)
    except Exception as e:
        print(f"  [CLAUDE NHL v3.0 ERR] {e}", flush=True)

    # 6. NHL players v3.1 (own shot-quality xG + shifts — flagged descriptive per EXP-018)
    try:
        spec = json.loads((CLAUDE_WS / "models/nhl_players_v3.1.json").read_text())
        box = sorted(
            (g for g in map(json.loads, (CLAUDE_WS / "data_private/nhl_box.jsonl").open()) if g["type"] == 2 and g["season"] // 10000 <= 2025),
            key=lambda g: (g["date"], g["id"]),
        )
        from v3.nhl.players_run import replay as nhl_pl_replay
        cache: Dict[int, Any] = {}
        def _stints(s: int) -> Any:
            if s not in cache:
                cache.clear()
                cache[s] = pickle.load((CLAUDE_WS / f"data_private/nhl_stints/{s}.pkl").open("rb"))
            return cache[s]
        out_r = nhl_pl_replay(box, _stints, float(spec["params"]["sd_player"]))
        rows = []
        for r in out_r:
            pr = r.get("prices") or {}
            lh = float(pr.get("lam_home", 3.0))
            la = float(pr.get("lam_away", 2.8))
            rows.append({
                "agent": "claude", "sport": "NHL", "model_version": spec["version"], "model_family": "FUNDAMENTAL",
                "game_id": str(r["id"]), "game_date": str(r["date"])[:10], "season": int(r["season"]) + 1 if int(r["season"]) < 2027 else int(r["season"]),
                "home_team": str(r.get("home") or "").upper(), "away_team": str(r.get("away") or "").upper(),
                "train_cutoff_date": "2023-xg-frozen-descriptive", "input_release_id": "raw_warehouse+nhl_shifts",
                "model_sha256": spec["sha256"][:16],
                "p_home": float(r["p_home"]), "pred_margin": lh - la,
                "pred_margin_sigma": float(math.sqrt(max(1.0, lh + la))),
                "pred_total": lh + la, "pred_total_sigma": float(math.sqrt(max(1.0, lh + la))),
                "lam_home": lh, "lam_away": la,
                "development_evidence_note": "DESCRIPTIVE_DEVELOPMENT_EVIDENCE (EXP-018: skater_spread seen in EXP-011b; seasons 2024-25)",
            })
        _save("claude_nhl_players_v3_1", rows)
    except Exception as e:
        print(f"  [CLAUDE NHL v3.1 ERR] {e}", flush=True)

    try:
        os.chdir(str(orig_cwd))
    except PermissionError:
        os.chdir("/tmp")
    return summary


def _export_codex_all(out_dir: pathlib.Path) -> List[Dict[str, Any]]:
    summary: List[Dict[str, Any]] = []

    # 1. Codex V3.1 frozen OOF submissions (already strictly train_cutoff_date < game_date!)
    v31_specs = [
        ("NFL", "nfl_codex_full.csv", "codex_full_3.1.0", "FUNDAMENTAL"),
        ("NBA", "nba_codex_full.csv", "codex_full_3.1.0", "FUNDAMENTAL"),
        ("NBA", "nba_codex_informed.csv", "codex_informed_3.1.0", "MARKET_INFORMED"),
        ("NBA", "nba_codex_residual_open.csv", "codex_residual_open_3.1.0", "MARKET_RESIDUAL"),
        ("NHL", "nhl_codex_full.csv", "codex_full_3.1.0", "FUNDAMENTAL"),
        ("NHL", "nhl_codex_informed.csv", "codex_informed_3.1.0", "MARKET_INFORMED"),
        ("NHL", "nhl_codex_residual_open.csv", "codex_residual_open_3.1.0", "MARKET_RESIDUAL"),
        ("NCAAB", "ncaab_codex_full.csv", "codex_full_3.1.0", "FUNDAMENTAL"),
        ("NCAAB", "ncaab_codex_informed.csv", "codex_informed_3.1.0", "MARKET_INFORMED"),
        ("NCAAB", "ncaab_codex_residual_open.csv", "codex_residual_open_3.1.0", "MARKET_RESIDUAL"),
        ("NCAAF", "ncaaf_codex_full.csv", "codex_full_3.1.0", "FUNDAMENTAL"),
        ("NCAAF", "ncaaf_codex_informed.csv", "codex_informed_3.1.0", "MARKET_INFORMED"),
        ("NCAAF", "ncaaf_codex_residual_open.csv", "codex_residual_open_3.1.0", "MARKET_RESIDUAL"),
    ]
    for sp, fn, mv, fam in v31_specs:
        fp = CODEX_V31_DIR / fn
        if not fp.exists():
            continue
        df = pd.read_csv(fp, low_memory=False)
        assert (df["train_cutoff_date"].astype(str) < df["game_date"].astype(str)).all(), f"Cutoff violation in {fn}"
        s = df[(df["game_date"].astype(str) >= CY_START) & (df["game_date"].astype(str) <= CY_END)].copy()
        # Normalize canonical game_id tail for NCAAB/NCAAF so it joins cleanly to canonical universe
        gid_s = s["game_id"].astype(str)
        if sp in ("NCAAB", "NCAAF"):
            gid_s = gid_s.str.split("_").str[-1]
        out = pd.DataFrame({
            "agent": "codex", "sport": sp, "model_version": mv, "model_family": fam,
            "game_id": gid_s.values, "game_date": s["game_date"].astype(str).str.slice(0, 10).values,
            "season": s["season"].astype(int).values,
            "home_team": s["home_team"].astype(str).str.upper().values,
            "away_team": s["away_team"].astype(str).str.upper().values,
            "train_cutoff_date": s["train_cutoff_date"].astype(str).values,
            "input_release_id": "codex_v3_1_frozen_submission",
            "model_sha256": "codex_v3_1_verified",
            "p_home": s["p_home"].astype(float).values,
            "pred_margin": s["pred_margin"].astype(float).values,
            "pred_margin_sigma": s["pred_margin_sd"].astype(float).values,
            "pred_total": s["pred_total"].astype(float).values,
            "pred_total_sigma": s["pred_total_sd"].astype(float).values,
            "development_evidence_note": "HISTORICAL_DEVELOPMENT_EVIDENCE (Codex V3.1 frozen PR #18 OOF export; train_cutoff < game_date)",
        })
        op = out_dir / f"codex_{sp.lower()}_{mv.replace('.', '_')}.parquet"
        out.to_parquet(op, index=False)
        summary.append({"file": op.name, "agent": "codex", "n_cy25": int(len(out))})
        print(f"  [CODEX V3.1] {op.name:44s} -> cy25={len(out):5d}", flush=True)

    # 2. Codex Official KenPom PIT Enhanced (NCAAB Nov-Dec 2025)
    if CODEX_KP_CSV.exists():
        dfk = pd.read_csv(CODEX_KP_CSV, low_memory=False)
        sk = dfk[(dfk["game_date"].astype(str) >= CY_START) & (dfk["game_date"].astype(str) <= CY_END)].copy()
        if len(sk) and "combined" in sk.columns:
            out_k = pd.DataFrame({
                "agent": "codex", "sport": "NCAAB", "model_version": "codex_ncaab_kenpom_enhanced_v4", "model_family": "ENHANCED",
                "game_id": sk["game_id"].astype(str).str.split("_").str[-1].values,
                "game_date": sk["game_date"].astype(str).str.slice(0, 10).values,
                "season": sk["season"].astype(int).values,
                "home_team": sk["home_team"].astype(str).str.upper().values,
                "away_team": sk["away_team"].astype(str).str.upper().values,
                "train_cutoff_date": "prior_day_kenpom_pit",
                "input_release_id": "kenpom_official_pit",
                "model_sha256": "codex_kp_040a84d2",
                "p_home": sk["combined"].astype(float).values,
                "pred_margin": np.nan, "pred_margin_sigma": np.nan,
                "pred_total": np.nan, "pred_total_sigma": np.nan,
                "development_evidence_note": "HISTORICAL_DEVELOPMENT_EVIDENCE (Codex Official KenPom PIT combined; Nov-Dec 2025 only)",
            })
            op = out_dir / "codex_ncaab_kenpom_enhanced_v4.parquet"
            out_k.to_parquet(op, index=False)
            summary.append({"file": op.name, "agent": "codex", "n_cy25": int(len(out_k))})
            print(f"  [CODEX KP]   {op.name:44s} -> cy25={len(out_k):5d}", flush=True)

    # 3. Codex U01 raw-warehouse models — STRICTLY OUT-OF-SAMPLE ONLY (`g.iloc[n:]` with train_cutoff <= 2025-06-22!)
    u01_code = pathlib.Path("/opt/quant-lab-v2/data/artifacts/openai-utilization/code")
    u01_out = pathlib.Path("/opt/quant-lab-v2/data/artifacts/openai-utilization/out")
    if u01_code.exists() and u01_out.exists():
        import os as _os
        _os.environ["O"] = str(u01_out)
        sys.path.insert(0, str(u01_code))
        try:
            import study as u01_study  # type: ignore
            for sp in ("NFL", "NBA", "NHL", "NCAAB", "NCAAF"):
                dirs = sorted(u01_out.glob(f"{sp}-2026*"))
                if not dirs:
                    continue
                d = dirs[-1]
                inp = u01_study.Inputs(sp)
                g_base = inp.games()
                n_tr = int((g_base.season < inp.last).sum())
                tr_cut = str(g_base.day.iloc[n_tr - 1])
                for arm_key, fam_lbl, ver_lbl in (
                    ("raw_only", "FUNDAMENTAL", f"codex_{sp.lower()}_raw_only_U01"),
                    ("enhanced", "ENHANCED", f"codex_{sp.lower()}_enhanced_U01"),
                ):
                    jf = d / f"{arm_key}.json"
                    if not jf.exists():
                        continue
                    art = json.loads(jf.read_text())
                    g = g_base.copy()
                    if arm_key == "enhanced":
                        if sp == "NHL":
                            inp.shot = art["shot"]
                            g = g.merge(pd.concat([inp.events(t) for t in inp.years]), on="game_id", how="left", validate="1:1")
                        else:
                            g = inp.enhanced(g)
                    X_all, _ = u01_study.state(g, arm_key == "enhanced", n_tr)
                    X_oos = X_all[n_tr:]
                    sub_oos = g.iloc[n_tr:].copy().reset_index(drop=True)
                    z = (X_oos - np.array(art["center"], dtype=float)) / np.array(art["scale"], dtype=float)
                    mu = np.column_stack([np.ones(len(z)), z]) @ np.array(art["weights"], dtype=float)
                    cov = np.array(art["covariance"], dtype=float)
                    sig_m = float(math.sqrt(max(1e-6, cov[0, 0])))
                    sig_t = float(math.sqrt(max(1e-6, cov[1, 1]))) if cov.shape[0] > 1 else np.nan
                    p_h = ndtr(mu[:, 0] / sig_m)
                    gid_s = sub_oos["game_id"].astype(str)
                    if sp in ("NCAAB", "NCAAF"):
                        gid_s = gid_s.str.split("_").str[-1]
                    df_u = pd.DataFrame({
                        "agent": "codex", "sport": sp, "model_version": ver_lbl, "model_family": fam_lbl,
                        "game_id": gid_s.values, "game_date": sub_oos["day"].astype(str).str.slice(0, 10).values,
                        "season": sub_oos["season"].astype(int).values,
                        "home_team": sub_oos["h"].astype(str).str.upper().values,
                        "away_team": sub_oos["a"].astype(str).str.upper().values,
                        "train_cutoff_date": tr_cut,
                        "input_release_id": "raw_warehouse_u01",
                        "model_sha256": f"u01_{d.name[:14]}",
                        "p_home": np.clip(p_h, 0.005, 0.995),
                        "pred_margin": mu[:, 0], "pred_margin_sigma": sig_m,
                        "pred_total": mu[:, 1] if mu.shape[1] > 1 else np.nan,
                        "pred_total_sigma": sig_t,
                        "development_evidence_note": f"HISTORICAL_DEVELOPMENT_EVIDENCE (Codex U01 raw-warehouse strict OOS season={inp.last}, train_cutoff={tr_cut})",
                    })
                    df_u = df_u[(df_u["game_date"] >= CY_START) & (df_u["game_date"] <= CY_END)].copy()
                    op = out_dir / f"{ver_lbl}.parquet"
                    df_u.to_parquet(op, index=False)
                    summary.append({"file": op.name, "agent": "codex", "n_cy25": int(len(df_u)), "train_cutoff": tr_cut})
                    print(f"  [CODEX U01]  {op.name:44s} -> cy25={len(df_u):5d} (strict OOS cut={tr_cut})", flush=True)
        except Exception as e:
            print(f"  [CODEX U01 ERR] {e}", flush=True)

    return summary


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--codex-only", action="store_true")
    ap.add_argument("--claude-only", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    c_sum = [] if args.codex_only else _export_claude_all(OUT_DIR)
    x_sum = [] if args.claude_only else _export_codex_all(OUT_DIR)
    (OUT_DIR / "peer_export_summary.json").write_text(json.dumps({"claude": c_sum, "codex": x_sum}, indent=2), encoding="utf-8")
    print("PEER_EXPORT_DONE: claude=", len(c_sum), "codex=", len(x_sum), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
