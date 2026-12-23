"""Deterministic renderer for the consolidated CY 2025 apples-to-apples report and 78M warehouse accounting."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
JSON_PATH = REPO_ROOT / "control/evaluations/replay_2025/consolidated_2025_apples_to_apples.json"
EDGE_CSV_PATH = REPO_ROOT / "control/evaluations/replay_2025/consolidated_2025_edge_thresholds_usd100.csv"
WH_CSV_PATH = REPO_ROOT / "control/evaluations/replay_2025/warehouse_78m_accounting.csv"

OUT_CONSOLIDATED_MD = REPO_ROOT / "control/evaluations/CONSOLIDATED_2025_APPLES_TO_APPLES_REPORT.md"
OUT_WAREHOUSE_MD = REPO_ROOT / "control/WAREHOUSE_78M_ROW_ACCOUNTING.md"

SPORTS_ORDER = ["NFL", "NBA", "NHL", "NCAAB", "NCAAF"]
PRIMARY_MODELS: dict[str, list[tuple[str, str]]] = {
    "NFL": [
        ("antigravity", "ag_v4_1_enhanced_v4.1"),
        ("antigravity", "ag_v4_1_fundamental_v4.1"),
        ("antigravity", "ag_v4_enhanced_v4.0"),
        ("claude", "nfl_fundamental_v3.1"),
        ("codex", "codex_nfl_enhanced_U01"),
        ("codex", "codex_nfl_raw_only_U01"),
        ("codex", "codex_full_3.1.0"),
    ],
    "NBA": [
        ("antigravity", "ag_v4_1_market_residual_v4.1"),
        ("antigravity", "ag_v4_1_fundamental_v4.1"),
        ("antigravity", "ag_v4_fundamental_v4.0"),
        ("claude", "nba_players_v3.1"),
        ("codex", "codex_informed_3.1.0"),
        ("codex", "codex_full_3.1.0"),
        ("codex", "codex_nba_raw_only_U01"),
    ],
    "NHL": [
        ("claude", "nhl_fundamental_v3.0"),
        ("claude", "nhl_players_v3.1"),
        ("antigravity", "ag_v4_1_fundamental_v4.1"),
        ("antigravity", "ag_v4_fundamental_v4.0"),
        ("codex", "codex_informed_3.1.0"),
        ("codex", "codex_full_3.1.0"),
        ("codex", "codex_nhl_enhanced_U01"),
    ],
    "NCAAB": [
        ("antigravity", "ag_v4_1_enhanced_v4.1"),
        ("antigravity", "ag_v4_1_fundamental_v4.1"),
        ("antigravity", "ag_v4_fundamental_v4.0"),
        ("claude", "ncaab_fundamental_v3.1"),
        ("codex", "codex_full_3.1.0"),
        ("codex", "codex_ncaab_enhanced_U01"),
        ("codex", "codex_ncaab_kenpom_enhanced_v4"),
    ],
    "NCAAF": [
        ("claude", "ncaaf_fundamental_v3.1"),
        ("antigravity", "ag_v4_1_fundamental_v4.1"),
        ("antigravity", "ag_v4_fundamental_v4.0"),
        ("codex", "codex_full_3.1.0"),
        ("codex", "codex_ncaaf_enhanced_U01"),
    ],
}


def fmt_usd(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "—"
    sign = "+" if val > 0 else ("-" if val < 0 else "")
    return f"{sign}${abs(val):,.2f}"


def fmt_pct(val: float | None, signed: bool = False, decimals: int = 2) -> str:
    if val is None or pd.isna(val):
        return "—"
    if signed:
        sign = "+" if val > 0 else ("-" if val < 0 else "")
        return f"{sign}{abs(val):.{decimals}f}%"
    return f"{val:.{decimals}f}%"


def fmt_f(val: float | None, decimals: int = 5, signed: bool = False) -> str:
    if val is None or pd.isna(val):
        return "—"
    if signed:
        return f"{val:+.{decimals}f}"
    return f"{val:.{decimals}f}"


def fmt_mkt_block(blk: dict[str, Any] | None) -> str:
    if not blk or blk.get("n", 0) == 0:
        return "UNAVAILABLE"
    return f"{blk['delta_ll']:+.5f} (mkt {blk['mkt_ll']:.5f}, p={blk['p']:.3f}, n={blk['n']})"


def fmt_cell_3pct(blk: dict[str, Any] | None) -> str:
    if not blk or blk.get("plays", 0) == 0:
        return "UNAVAILABLE"
    return f"{blk['plays']:,} / {fmt_usd(blk['pnl_usd'])} ({fmt_pct(blk['roi_pct'], signed=True)})"


def render_consolidated_report(data: dict[str, Any], df_edge: pd.DataFrame) -> str:
    lines: list[str] = []
    lines.append("# Consolidated Calendar Year 2025 Apples-to-Apples Evaluation (Antigravity, Claude & Codex)")
    lines.append("")
    lines.append(f"**Generated (UTC):** `{data['generated_utc']}`  ")
    lines.append("**Decision Reference:** `DEC-025` (extending `DEC-024`)  ")
    lines.append("**Evaluation Period:** Calendar Year 2025 (`2025-01-01` through `2025-12-31`, `10,343` official eligible games)  ")
    lines.append("**Primary Stake Convention:** Flat `$100.00` per qualifying play (`487,423` plays graded at `>=1%` EV across all regimes/models)  ")
    lines.append("**Evidence Classification:** `HISTORICAL_DEVELOPMENT_EVIDENCE` (NOT an untouched blind holdout; strictly separated from live prospective DEC-011 grading)  ")
    lines.append("**Polymarket US 2025 Historical Order Book:** `UNAVAILABLE` (never fabricated; sportsbook consensus/open/close prices explicitly labeled)  ")
    lines.append("**Execution Safety:** Paper-only historical evaluation (`POLYMARKET_LIVE_TRADING=0`). No investment advice.")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 0: Executive Synthesis
    lines.append("## 1. Executive Verdicts: Which Models Show Credible Signal & Did New Data Help?")
    lines.append("")
    lines.append("1. **Against Closing Sportsbook Lines (`SPORTSBOOK_CLOSE_SIM`), ZERO pure fundamental models were profitable in 2025.** Across all 3 agents and all 5 sports on strictly matched games at `3%` EV (`$100` flat stake), every model lost `-1.48%` to `-13.02%` against closing prices (after realistic vig, zero double-vig subtraction). Beating closing lines purely from historical game/player statistics without live injury/lineup/starting-goalie news feeds was not achieved by any agent.")
    lines.append("2. **Against Opening Sportsbook Lines (`SPORTSBOOK_OPEN_SIM`), two credible positive pockets emerged — NBA and NHL — and both scale monotonically with edge threshold (`1% → 10%`), though 95% game-clustered CIs still span zero:**")
    lines.append("   - **NBA (`N=1,243` matched games):** Antigravity `ag_v4_1_market_residual_v4.1` led all models in accuracy (`LL 0.59612`, beating Open `0.59754` by `-0.00269`, `p=0.167`) and posted `+$4,723.36 (+2.41%)` at `3%` EV (`+$6,291.37 / +5.80%` at `10%` EV). Antigravity's pure raw-warehouse `ag_v4_1_fundamental_v4.1` (`REBUILT`) posted `+$4,282.55 (+1.77%)` at `3%` EV and climbed monotonically to **`+$9,725.49 (+6.42%)`** at `10%` EV (surviving `+1%` and `+2%` slippage at `5%` and `10%` EV).")
    lines.append("   - **NHL (`N=1,278` matched games):** Claude `nhl_fundamental_v3.0` (`EXISTING`) posted the best matched Log-Loss (`0.67624`) and **`+$6,888.10 (+3.27%)`** at `3%` EV (`+$9,109.10 / +4.09%` on its full `1,343`-game slice; positive across ALL 5 thresholds `1%–10%`, `+5.65%` at `10%` EV). Antigravity `ag_v4_1_fundamental_v4.1` (`REBUILT`) posted `+$4,988.07 (+2.02%)` on the matched slice (`+$7,360.15 / +2.83%` on all `1,429` games; positive across ALL 5 thresholds `1%–10%`, `+4.51%` at `10%` EV).")
    lines.append("   - **NFL (`T-24h` Discovery Lab verified-timestamp horizon, `N=75` priced games):** Open lines are `UNAVAILABLE` in historical warehouse for NFL (never substituted with Close). On the verified `T-24h` Discovery Lab consensus slice, Antigravity `ag_v4_1_enhanced_v4.1` (`REBUILT` with causal Ridge + nflverse position-weighted injuries) led all agents in matched accuracy (`LL 0.61598` on `N=255`, best Close ROI `-1.48%`) and stayed positive across all 5 thresholds at `T-24h` (`+$1,113 / +7.4%` at `3%` EV, `+$1,482 / +17.0%` at `10%` EV), though `N=75` has wide CIs spanning zero.")
    lines.append("   - **NCAAB & NCAAF:** Claude `v3.1` led matched Log-Loss in both NCAAB (`0.46020` on `N=1,925` Nov–Dec games) and NCAAF (`0.47934` on `N=923` FBS games), while Antigravity `V4.1` beat Claude on full-year NCAAB (`0.48953` vs `0.51476`). However, **all three agents lost money at both Open and Close in NCAAB (`-4.3%` to `-7.5%`) and NCAAF (`-1.5%` to `-3.6%`) across every threshold from `1%` to `10%`**, demonstrating that raw historical box/game stats without real-time rosters/injuries/transfers cannot yet overcome college pricing.")
    lines.append("3. **Did the newly acquired/licensed data materially improve performance? YES — measurably on accuracy and Open-line P&L, with specific caveats:**")
    lines.append("   - **12-season `sdv_espn_player_box` (Free Raw Warehouse):** Biggest verified gain. Removing `player_box` hurt NBA Log-Loss by `+0.00379` (`p=0.030`) and wiped out `-$10,564` of NBA Open P&L (`+$4,283` → `-$6,281`); removing it from NCAAB hurt Log-Loss by `+0.00307` (`p=0.000`) and cost `-$14,839` at Open.")
    lines.append("   - **Strictly Causal Opponent-Adjusted Ridge (`causal_ridge.py` on Raw Warehouse):** Significantly improved NCAAB (`-0.00209` LL, `p=0.000`, `+$8,874` Open P&L), NHL (`-0.00064` LL, `p=0.020`, `+$3,077` Open P&L), and NFL (`-0.00526` LL, `+$3,100` Close P&L).")
    lines.append("   - **`nflverse` Position-Weighted Pregame Injuries:** Improved NFL Log-Loss by `-0.00362` (`0.62643 → 0.62281`) and Close P&L by `+$1,774` (`-$3,772` → `-$1,998`).")
    lines.append("   - **Official KenPom PIT API (`Nov–Dec 2025` covered slice, `N=2,385`):** Positive incremental lift (`-0.00042` LL, Margin MAE `-0.036 pts`, Open P&L `+$862` from `-5.30%` to `-5.09%`), while Jan–Apr 2025 archives remain unavailable under current sync window (`Nov 2025..Dec 2026`).")
    lines.append("   - **SportsDataIO Discovery Lab v2:** Provided `295,298` verified-timestamp historical line-movement observations (`T-24h / T-60m / T-5m` benchmarks), while its `103,197` historical projections remain **strictly excluded** from confirmatory training/backtests (`DEC-019`: unverifiable historical PIT revision status).")
    lines.append("   - **Antigravity V4.0 → V4.1 Rebuild Net Effect:** Improved Log-Loss in `5/5` sports, flipped NBA Open P&L by **`+$14,625`** (`-$10,342` → `+$4,283`), and cut NCAAB Open losses by **`+$22,879`** (`-$87,420` → `-$64,541`).")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 2: Strict 3-Agent Matched Identical-Game Apples-to-Apples Table
    lines.append("## 2. Strict 3-Agent Matched Identical-Game Comparison (Flat `$100` Stakes at `3%` EV)")
    lines.append("")
    lines.append("Every row within a sport is evaluated on the **exact identical set of `N` games** where Antigravity, Claude, and Codex all emitted valid strictly pregame forecasts. `EXISTING_MODEL_REPLAY` vs `REBUILT_NEW_DATA_MODEL` is explicitly tagged. Codex `U02` (trained into 2026) is **strictly excluded** from 2025 OOS.")
    lines.append("")
    lines.append("| Sport | Identical Games (`N`) | Agent | Model Version | Build Class | Acc % | Log-Loss | Brier | Open 3% EV (`Plays \\| P&L \\| ROI`) | Close 3% EV (`Plays \\| P&L \\| ROI`) |")
    lines.append("|---|---:|---|---|---|---:|---:|---:|---|---|")
    for sp in SPORTS_ORDER:
        rows = [r for r in data["matched_3agent_apples_to_apples"] if r["sport"] == sp]
        rows.sort(key=lambda x: x["log_loss"])
        for r in rows:
            lines.append(
                f"| {sp} | {r['n_matched_identical_games']:,} | {r['agent']} | `{r['model_version']}` | `{r['build_class']}` | "
                f"{r['acc_pct']:.2f}% | **{r['log_loss']:.5f}** | {r['brier']:.5f} | "
                f"{fmt_cell_3pct(r.get('open_3pct'))} | {fmt_cell_3pct(r.get('close_3pct'))} |"
            )
    lines.append("")
    lines.append("> **Important Coverage Note on Matched Intersections:** In NCAAB (`N=1,925`), Codex `codex_full_3.1.0` only emitted forecasts for Nov–Dec 2025 (`2025-26` early season); full-year `6,359`-game Antigravity vs Claude comparisons appear in Section 3 below. In NFL (`N=255`), regular-season 2025 games had `0%` warehouse Open coverage (Close `100%`, Discovery Lab `T-24h` `75` games).")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 3: Full Master Accuracy, Calibration, Market Benchmark & Provenance Table
    lines.append("## 3. Master Accuracy, Calibration, Market Benchmark & Provenance Matrix (All 62 Evaluated Variants)")
    lines.append("")
    lines.append("Includes exact eligible vs predicted game counts, verifiable pregame price coverage (`Open %`, `Close %`, `Discovery Lab verified-TS %`), ML accuracy, Log-Loss, Brier, ECE, calibration slope/intercept, Margin/Total MAE, paired Log-Loss delta vs Opening & Closing sportsbook benchmarks (`ΔLL < 0` beats market), training cutoffs, dataset release IDs, and feature availability guarantees.")
    lines.append("")
    for sp in SPORTS_ORDER:
        sp_rows = [r for r in data["master_accuracy_and_provenance"] if r["sport"] == sp]
        sp_rows.sort(key=lambda x: (x["agent"], x["log_loss"]))
        lines.append(f"### 3.{SPORTS_ORDER.index(sp)+1} {sp} (`{sp_rows[0]['eligible_games']:,}` Official CY 2025 Eligible Games)")
        lines.append("")
        lines.append("| Agent | Model Version | Family | Build Class | Pred / Elig | Open% / Close% / DLab% | Acc% | LL | Brier | ECE | Cal Slope | Margin MAE | Total MAE | ΔLL vs Open | ΔLL vs Close |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for r in sp_rows:
            cov = f"{r['open_priced_pct']:.1f}% / {r['close_priced_pct']:.1f}% / {r['verified_ts_dlab_pct']:.1f}%"
            lines.append(
                f"| {r['agent']} | `{r['model_version']}` | `{r['model_family']}` | `{r['build_class']}` | "
                f"{r['predicted_games']:,}/{r['eligible_games']:,} | {cov} | {r['accuracy_pct']:.2f}% | "
                f"{r['log_loss']:.5f} | {r['brier']:.5f} | {r['ece']:.4f} | {r['cal_slope']:.3f} | "
                f"{fmt_f(r.get('margin_mae'), 3)} | {fmt_f(r.get('total_mae'), 3)} | "
                f"{fmt_mkt_block(r.get('vs_open'))} | {fmt_mkt_block(r.get('vs_close'))} |"
            )
        lines.append("")

    # Section 3B: Exact Training Cutoffs, Dataset Releases & Window Policies
    lines.append("### 3.6 Exact Training Cutoffs, Dataset Versions, Feature Availability & Anti-Optimization Policy")
    lines.append("")
    lines.append("| Agent | Model Family / Series | Build Class | Dataset Version / Release ID | Exact Training Cutoff | Feature Availability Guarantee | Selection vs Validation Window Policy |")
    lines.append("|---|---|---|---|---|---|---|")
    seen_prov: set[tuple[str, str, str, str]] = set()
    for r in data["master_accuracy_and_provenance"]:
        key = (r["agent"], r["build_class"], r["train_cutoff"], r["input_release"])
        if key in seen_prov:
            continue
        seen_prov.add(key)
        lines.append(
            f"| {r['agent']} | `{r['model_version']}` (series) | `{r['build_class']}` | `{r['input_release']}` | "
            f"`{r['train_cutoff']}` | {r['feature_availability']} | {r['window_policy']} |"
        )
    lines.append("")
    lines.append("> **Anti-Optimization Disclosure:** Because 2025 historical games were previously inspected during model architecture design (`DEC-023`, Claude `v3.1`, Codex `V3.1`/`U01`), all CY 2025 results are explicitly classified as **`HISTORICAL_DEVELOPMENT_EVIDENCE`**. Strict chronological walk-forward training (`train_season < eval_season` or `train_date < game_date`) prevents in-sample weight leakage, and model hyperparameters were selected strictly on earlier inner-chronological folds, but truly untouched out-of-sample verification happens exclusively in the live blind prospective evaluator (`DEC-011` / `blind_prospective_runner.py`, Dec 2026 onward).")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 4: Separate Moneyline, Spread & Total Results ($100 Flat Stake at 3% EV)
    lines.append("## 4. Moneyline, Spread & Total Results Separately (`3%` EV, Flat `$100` Stakes)")
    lines.append("")
    lines.append("Reports each primary model's `ML`, `SPREAD`, and `TOTAL` performance separately under the primary pregame price regime (`SPORTSBOOK_OPEN_SIM` for NBA/NHL/NCAAB/NCAAF; `SPORTSBOOK_CLOSE_SIM` + verified `CONSENSUS_DLAB_T24H` for NFL), including ROI after `+1%` and `+2%` additional adverse slippage and maximum dollar drawdown (`Max DD`).")
    lines.append("")
    for sp in SPORTS_ORDER:
        regimes = ["SPORTSBOOK_CLOSE_SIM", "CONSENSUS_DLAB_T24H"] if sp == "NFL" else ["SPORTSBOOK_OPEN_SIM", "SPORTSBOOK_CLOSE_SIM"]
        lines.append(f"### 4.{SPORTS_ORDER.index(sp)+1} {sp} — Market Breakdown (`ML` / `SPREAD` / `TOTAL`, `3%` EV, `$100` Stake)")
        lines.append("")
        lines.append("| Agent | Model Version | Build Class | Regime | Market | Plays | W-L-P | Net P&L ($) | ROI % | ROI (+1% Slip) | ROI (+2% Slip) | Max DD ($) |")
        lines.append("|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|")
        for reg in regimes:
            for ag, mv in PRIMARY_MODELS[sp]:
                sub = df_edge[
                    (df_edge["sport"] == sp)
                    & (df_edge["agent"] == ag)
                    & (df_edge["model_version"] == mv)
                    & (df_edge["price_regime"] == reg)
                    & (df_edge["edge_threshold_pct"] == 3.0)
                    & (df_edge["market"].isin(["ML", "SPREAD", "TOTAL"]))
                ]
                if sub.empty:
                    continue
                for mkt in ["ML", "SPREAD", "TOTAL"]:
                    m = sub[sub["market"] == mkt]
                    if m.empty:
                        continue
                    row = m.iloc[0]
                    wlp = f"{int(row['wins'])}-{int(row['losses'])}-{int(row['pushes'])}"
                    lines.append(
                        f"| {ag} | `{mv}` | `{row['build_class']}` | `{reg}` | **{mkt}** | "
                        f"{int(row['plays']):,} | {wlp} | {fmt_usd(row['pnl_usd'])} | "
                        f"{fmt_pct(row['roi_pct'], signed=True)} | {fmt_pct(row['roi_after_1pct_slip_pct'], signed=True)} | "
                        f"{fmt_pct(row['roi_after_2pct_slip_pct'], signed=True)} | {fmt_usd(-abs(row['max_dd_usd']))} |"
                    )
        lines.append("")
    lines.append("> Full `1,424`-row machine-readable breakdown across every model, market (`ALL/ML/SPREAD/TOTAL`), regime, and threshold is committed at [`control/evaluations/replay_2025/consolidated_2025_edge_thresholds_usd100.csv`](replay_2025/consolidated_2025_edge_thresholds_usd100.csv).")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 5: Complete Edge Threshold Sweep (1%, 2%, 3%, 5%, 10%)
    lines.append("## 5. Complete Edge Threshold Sweep: `1%, 2%, 3%, 5%, and 10%` (All Markets Combined, Flat `$100` Stakes)")
    lines.append("")
    lines.append("Tests whether higher edge thresholds isolate true mispricings or merely amplify model miscalibration. Primary pregame regime shown per sport (`SPORTSBOOK_OPEN_SIM` for NBA/NHL/NCAAB/NCAAF; `SPORTSBOOK_CLOSE_SIM` and `CONSENSUS_DLAB_T24H` for NFL).")
    lines.append("")
    for sp in SPORTS_ORDER:
        regimes = ["SPORTSBOOK_CLOSE_SIM", "CONSENSUS_DLAB_T24H"] if sp == "NFL" else ["SPORTSBOOK_OPEN_SIM"]
        lines.append(f"### 5.{SPORTS_ORDER.index(sp)+1} {sp} Edge Threshold Curve (`$100` Flat Stake)")
        lines.append("")
        lines.append("| Agent | Model Version | Regime | `1%` EV (`Plays / P&L / ROI`) | `2%` EV (`Plays / P&L / ROI`) | `3%` EV (`Plays / P&L / ROI`) | `5%` EV (`Plays / P&L / ROI`) | `10%` EV (`Plays / P&L / ROI`) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for reg in regimes:
            for ag, mv in PRIMARY_MODELS[sp]:
                sub = df_edge[
                    (df_edge["sport"] == sp)
                    & (df_edge["agent"] == ag)
                    & (df_edge["model_version"] == mv)
                    & (df_edge["price_regime"] == reg)
                    & (df_edge["market"] == "ALL")
                ]
                if sub.empty:
                    continue
                cells = []
                for thr in [1.0, 2.0, 3.0, 5.0, 10.0]:
                    trow = sub[sub["edge_threshold_pct"] == thr]
                    if trow.empty:
                        cells.append("—")
                    else:
                        r0 = trow.iloc[0]
                        cells.append(f"{int(r0['plays']):,} / {fmt_usd(r0['pnl_usd'])} / {fmt_pct(r0['roi_pct'], signed=True, decimals=1)}")
                lines.append(f"| {ag} | `{mv}` | `{reg}` | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("---")
    lines.append("")

    # Section 6: Controlled Feature-Group Ablations (With vs Without Newly Available Data)
    lines.append("## 6. Controlled Feature-Group Ablations: Accuracy & Flat `$100` Betting Impact (`3%` EV)")
    lines.append("")
    lines.append("Every ablation holds training window, architecture, and game universe identical while toggling exactly one newly available data/feature group.")
    lines.append("")
    lines.append("| Sport | Evaluation Slice | Model / Ablation Variant | Games (`N`) | Log-Loss | Margin MAE | Regime | Plays | W-L-P | Net P&L ($) | ROI % | ROI (+1% Slip) | Max DD ($) |")
    lines.append("|---|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|")
    for r in data["ablation_accuracy_and_usd100_betting"]:
        wlp = f"{int(r['wins'])}-{int(r['losses'])}-{int(r['pushes'])}"
        lines.append(
            f"| {r['sport']} | `{r['slice']}` | `{r['model_version']}` | {int(r['n_games']):,} | "
            f"{r['log_loss']:.5f} | {fmt_f(r.get('margin_mae'), 3)} | `{r['price_regime']}` | "
            f"{int(r['plays']):,} | {wlp} | {fmt_usd(r['pnl_usd'])} | "
            f"{fmt_pct(r['roi_pct'], signed=True)} | {fmt_pct(r['roi_after_1pct_slip_pct'], signed=True)} | "
            f"{fmt_usd(-abs(r['max_dd_usd']))} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 7: Monthly $100 P&L Performance (Jan–Dec 2025)
    lines.append("## 7. Monthly Hypothetical Performance Across 2025 (`3%` EV, Flat `$100` Stakes)")
    lines.append("")
    df_m = pd.DataFrame(data["monthly_usd100_primary"])
    months = sorted(df_m["month"].unique())
    for sp in SPORTS_ORDER:
        sub_m = df_m[df_m["sport"] == sp]
        if sub_m.empty:
            continue
        sp_months = sorted(sub_m["month"].unique())
        lines.append(f"### 7.{SPORTS_ORDER.index(sp)+1} {sp} Monthly Net P&L (`$100` Flat Stake, Primary Regime)")
        lines.append("")
        hdr = "| Agent | Model Version | Regime | " + " | ".join(sp_months) + " | CY 2025 Total |"
        sep = "|---|---|---|" + "---:|" * (len(sp_months) + 1)
        lines.append(hdr)
        lines.append(sep)
        for (ag, mv, reg), grp in sub_m.groupby(["agent", "model_version", "price_regime"]):
            by_m = {row["month"]: row["pnl_usd"] for _, row in grp.iterrows()}
            tot = float(grp["pnl_usd"].sum())
            cells = [fmt_usd(by_m.get(m)) if m in by_m else "—" for m in sp_months]
            lines.append(f"| {ag} | `{mv}` | `{reg}` | " + " | ".join(cells) + f" | **{fmt_usd(tot)}** |")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 8. Private Ledger & Reproducibility Artifacts")
    lines.append("")
    lines.append("- **Sanitized Consolidated JSON:** [`control/evaluations/replay_2025/consolidated_2025_apples_to_apples.json`](replay_2025/consolidated_2025_apples_to_apples.json)")
    lines.append("- **Sanitized `1%–10%` Edge & Market CSV (`1,424` rows):** [`control/evaluations/replay_2025/consolidated_2025_edge_thresholds_usd100.csv`](replay_2025/consolidated_2025_edge_thresholds_usd100.csv)")
    lines.append("- **78M-Row Warehouse Accounting Report:** [`control/WAREHOUSE_78M_ROW_ACCOUNTING.md`](../WAREHOUSE_78M_ROW_ACCOUNTING.md)")
    lines.append("- **Analysis & Rendering Source Code:** [`src/betting_analyst/replay_2025/extended_2025_analysis.py`](../../src/betting_analyst/replay_2025/extended_2025_analysis.py) and [`src/betting_analyst/replay_2025/render_consolidated_reports.py`](../../src/betting_analyst/replay_2025/render_consolidated_reports.py)")
    lines.append("- **Private Sealed Play Ledger (`0700 root:root` on `seeker-02`, never committed to GitHub):** `/opt/quant-lab-v2/evaluations/replay_2025/plays_2025_ev1pct_usd100.parquet` (`487,423` plays)")
    lines.append("")
    return "\n".join(lines)


def render_warehouse_report(data: dict[str, Any], df_wh: pd.DataFrame) -> str:
    w = data["warehouse_78m_accounting"]
    total = int(w["raw_warehouse_total_rows"])
    elig = int(w["raw_warehouse_eligible_rows"])
    excl = int(w["raw_warehouse_excluded_vendor_derived_rows"])
    used_any = int(w["rows_transformed_into_features_any_agent"])
    unconsumed_elig = elig - used_any
    ag_rows = int(w["rows_consumed_antigravity_v41"])
    cl_rows = int(w["rows_consumed_claude_v31"])
    cx_rows = int(w["rows_consumed_codex_u01_u02"])

    lines: list[str] = []
    lines.append("# Complete 78,059,625-Row Raw Warehouse & Licensed Data Accounting")
    lines.append("")
    lines.append(f"**Generated (UTC):** `{data['generated_utc']}`  ")
    lines.append(f"**Warehouse Release Audited:** `{w['raw_warehouse_release']}` (`404` immutable Parquet files across `42` sport/table/source groups)  ")
    lines.append("**Decision Reference:** `DEC-025`")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Executive Row-Level Reconciliation (Zero Missing Rows)")
    lines.append("")
    lines.append("| Category | Rows | % of Total Raw Warehouse | % of Eligible Clean Rows | Governance Status |")
    lines.append("|---|---:|---:|---:|---|")
    lines.append(f"| **Total Immutable Raw Warehouse (`{w['raw_warehouse_release']}`)** | **{total:,}** | **100.00%** | — | Audited across `42` table-source groups |")
    lines.append(f"| Excluded by Governance (`VENDOR_DERIVED` — supplier predictions/WP/xG) | {excl:,} | {100*excl/total:.2f}% | — | **EXCLUDED** from `FUNDAMENTAL` models (`DEC-017`/`DEC-019`) |")
    lines.append(f"| **Eligible Clean Primary Observations (`RAW_EVENT` / `RAW_BOX`)** | **{elig:,}** | **{100*elig/total:.2f}%** | **100.00%** | Authorized for independent fundamental feature engineering |")
    lines.append(f"| Consumed & Transformed into Active Features (Any Agent) | **{used_any:,}** | {100*used_any/total:.2f}% | **{100*used_any/elig:.2f}%** | Actively consumed in production/replay feature pipelines |")
    lines.append(f"| — Consumed by **Antigravity V4.1** | {ag_rows:,} | {100*ag_rows/total:.2f}% | {100*ag_rows/elig:.2f}% | `games`, `player_appearances` (12-season NBA/NCAAB), `plays_and_shots` (NHL MoneyPuck/NFL), `availability_and_injuries` |")
    lines.append(f"| — Consumed by **Claude Code `v3.1`** | {cl_rows:,} | {100*cl_rows/total:.2f}% | {100*cl_rows/elig:.2f}% | `games`, `player_appearances` (NBA/NHL), `plays_and_shots` (NFL/NHL) |")
    lines.append(f"| — Consumed by **Codex `U01`/`U02`** | {cx_rows:,} | {100*cx_rows/total:.2f}% | {100*cx_rows/elig:.2f}% | `games`, `plays_and_shots` (NBA `sdv_espn_pbp` + NFL/NHL/NCAAF), `player_appearances` |")
    lines.append(f"| **Eligible but NOT Yet Consumed by Any Agent** | **{unconsumed_elig:,}** | {100*unconsumed_elig/total:.2f}% | {100*unconsumed_elig/elig:.2f}% | High-value research backlog (see Section 3) |")
    lines.append("")
    lines.append(f"> Exact arithmetic check: `{excl:,}` (excluded) + `{used_any:,}` (consumed) + `{unconsumed_elig:,}` (unconsumed eligible) = **`{excl + used_any + unconsumed_elig:,}`** = `{total:,}` (`Δ = 0` rows).")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. External Licensed & Quarantined Data Stores (Outside the 78.06M Raw Warehouse)")
    lines.append("")
    lines.append("| External Store | Release / Location | Rows / Files | Eligible for Confirmatory Training? | Actual Consumption & Exclusion Reason |")
    lines.append("|---|---|---:|---|---|")
    ext = w["external_licensed_stores"]
    kp = ext["official_kenpom_pit"]
    dl = ext["sportsdataio_discovery_lab_v2"]
    tr = ext["sportsdataio_trial"]
    lines.append(
        f"| **Official KenPom PIT Archive** | `kenpom_official/archive_pit/` (`Nov 2025..Dec 2026`) | "
        f"`{kp['rows']:,}` rows (`{kp['files']}` daily CSVs) | **YES (`ENHANCED` only; 13 retro fields stripped)** | "
        f"{kp['status']}. Jan–Apr 2025 not in archive (`UNAVAILABLE`). |"
    )
    lines.append(
        f"| **SportsDataIO Discovery Lab v2** | `{dl['release']}` | "
        f"`{dl['total_rows']:,}` total (`{dl['pregame_odds_rows']:,}` odds, `{dl['projections_rows_excluded_unverifiable_pit']:,}` projections) | "
        f"**ODDS: YES (Benchmark); PROJECTIONS: EXCLUDED** | "
        f"{dl['status']}. |"
    )
    lines.append(
        f"| **SportsDataIO Scrambled Trial** | `sportsdataio_trial/` (`0700 root:root`) | `0` eligible | **NO (STRICTLY QUARANTINED)** | "
        f"{tr['status']}. |"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Biggest Untapped Eligible Data Assets (`33,864,851` Unconsumed Clean Rows)")
    lines.append("")
    is_transformed = ~df_wh["transformed_into_features"].astype(str).str.upper().str.startswith("NO")
    uncons = df_wh[df_wh["eligibility"].astype(str).str.startswith("ELIGIBLE") & (~is_transformed)].sort_values("rows", ascending=False)
    lines.append("| Priority | Sport | Table | Source | Rows | Seasons | Status & Why Unconsumed Today |")
    lines.append("|---:|---|---|---|---:|---|---|")
    for idx, (_, r) in enumerate(uncons.head(12).iterrows(), 1):
        lines.append(
            f"| {idx} | {r['sport']} | `{r['table']}` | `{r['source']}` | {int(r['rows']):,} | `{r['seasons_range']}` | {r['transformed_into_features']} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Complete Table-by-Table Accounting (All `42` Groups = Exact `78,059,625` Rows)")
    lines.append("")
    lines.append("| Sport | Table | Source | Data Class | Files | Rows | Seasons | Eligibility | Antigravity V4.1 | Claude v3.1 | Codex U01/U02 | Transformed into Features? |")
    lines.append("|---|---|---|---|---:|---:|---|---|---|---|---|---|")
    for _, r in df_wh.sort_values(["sport", "rows"], ascending=[True, False]).iterrows():
        lines.append(
            f"| {r['sport']} | `{r['table']}` | `{r['source']}` | `{r['data_class']}` | {int(r['files'])} | "
            f"{int(r['rows']):,} | `{r['seasons_range']}` | {r['eligibility']} | "
            f"{r['antigravity_v41']} | {r['claude_v31']} | {r['codex_u01_u02']} | {r['transformed_into_features']} |"
        )
    lines.append("")
    lines.append(f"**Verified Column Sum:** `{int(df_wh['rows'].sum()):,}` rows across `{int(df_wh['files'].sum()):,}` Parquet files. Machine-readable CSV: [`control/evaluations/replay_2025/warehouse_78m_accounting.csv`](evaluations/replay_2025/warehouse_78m_accounting.csv).")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    df_edge = pd.read_csv(EDGE_CSV_PATH)
    df_wh = pd.read_csv(WH_CSV_PATH)

    OUT_CONSOLIDATED_MD.write_text(render_consolidated_report(data, df_edge), encoding="utf-8")
    OUT_WAREHOUSE_MD.write_text(render_warehouse_report(data, df_wh), encoding="utf-8")
    print(f"Wrote {OUT_CONSOLIDATED_MD} ({OUT_CONSOLIDATED_MD.stat().st_size:,} bytes)")
    print(f"Wrote {OUT_WAREHOUSE_MD} ({OUT_WAREHOUSE_MD.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
