# Quant V2 Independent Forensic Audit — Executive Summary
**Generated (UTC):** `2026-12-22T18:47:33Z` | **Server:** Hetzner `seeker-02` (`4 vCPU`, `7.6 GiB RAM`) | **Mode:** Strictly Read-Only / Isolated Research Audit

## Headline Verdicts (Answering All 12 Core Questions)

### 1. Are our four current models genuinely independent?
**NO (for the previously deployed server Arena configs across NFL, NBA, NHL, NCAAF); YES (for the new Phase 4 differentiated challenger architectures).**
In the existing server deployment, `claude`, `openai`, `gemini`, and `incumbent` across NFL, NBA, NHL, and NCAAF all execute through the exact same `ConfigurableEnsemble` class with minor JSON config tweaks, yielding raw probability correlations of `0.990–0.999+`. Only NCAAB (`OpenAIKalmanNCAAB`, `ClaudeBayesRidgeNCAAB`) and the standalone Claude Desk (`ClaudeGameModel`) had genuinely separate math.
Our new Phase 4 challengers (`ClaudeBayesianHierarchicalModel`, `OpenAIStateSpaceModel`, `GeminiMicrostructureModel`) drop cross-model raw correlations substantially and introduce distinct error profiles.

### 2. Which providers are essentially duplicates?
Across the pre-audit server workspace configs:
- **NFL** (N=1062): claude-gemini=0.9993, claude-openai=0.9999, claude-antigravity=0.9999, gemini-openai=0.9991, gemini-antigravity=0.9993, openai-antigravity=0.9998
- **NBA** (N=2954): claude-gemini=0.9995, claude-openai=0.9999, claude-antigravity=0.9900, gemini-openai=0.9997, gemini-antigravity=0.9908, openai-antigravity=0.9904
- **NHL** (N=3207): claude-gemini=0.9973, claude-openai=0.9848, claude-antigravity=0.9626, gemini-openai=0.9882, gemini-antigravity=0.9684, openai-antigravity=0.9830
- **NCAAB** (N=7533): gemini-antigravity=0.9877
- **NCAAF** (N=2420): claude-gemini=0.9996, claude-openai=0.9999, claude-antigravity=0.9896, gemini-openai=0.9995, gemini-antigravity=0.9901, openai-antigravity=0.9895

### 3. Which provider is strongest for each sport (corrected whole-date OOS Log-Loss)?
| Sport | Best Model (non-market) | Best OOS LL | Close Market LL (matched) | ΔLL vs Close Market (95% CI) | Beats Close Market? |
|---|---|---:|---:|---:|---|
| **NFL** | `current_gemini` | 0.61686 | 0.60790 | +0.00896 [-0.0009, 0.0191] | **NO** |
| **NBA** | `challenger_gemini_mkt` | 0.59104 | 0.57920 | +0.01184 [0.0064, 0.0172] | **NO** |
| **NHL** | `prod_antigravity` | 0.66873 | 0.66700 | +0.00173 [-0.0017, 0.0049] | **NO** |
| **NCAAB** | `challenger_gemini_mkt` | 0.51045 | 0.52556 | +0.00364 [0.0010, 0.0066] | **NO** |
| **NCAAF** | `challenger_gemini_mkt` | 0.51404 | 0.52876 | +0.00587 [0.0000, 0.0118] | **NO** |

### 4. Does the combined ensemble improve performance?
Strictly chronological out-of-fold (OOF) stacking compared against `prod_antigravity` and `equal_all` on the **EXACT SAME post-warmup OOF games** (note: `challenger_*` architectures are Antigravity-developed research baselines, NOT independent Claude Code or Codex submissions; see `MODEL_INDEPENDENCE_REPORT.md`):
- **NFL** (Exact matched post-warmup `N_oof=732`, `2024-09-30..2026-12-21`): Antigravity alone=`0.60430` | Equal-4=`0.61385` | OOF Stacked=`0.61188` (Δ Stacked−Antigravity: `+0.00758` [0.0023, 0.0125], Δ Stacked−Equal: `-0.00198` [-0.0114, 0.0066])
- **NBA** (Exact matched post-warmup `N_oof=2072`, `2025-02-21..2026-12-21`): Antigravity alone=`0.59075` | Equal-4=`0.59612` | OOF Stacked=`0.59292` (Δ Stacked−Antigravity: `+0.00218` [0.0002, 0.0041], Δ Stacked−Equal: `-0.00320` [-0.0069, 0.0011])
- **NHL** (Exact matched post-warmup `N_oof=2270`, `2025-02-28..2026-12-21`): Antigravity alone=`0.67087` | Equal-4=`0.67506` | OOF Stacked=`0.67297` (Δ Stacked−Antigravity: `+0.00211` [0.0002, 0.0041], Δ Stacked−Equal: `-0.00208` [-0.0062, 0.0023])
- **NCAAB** (Exact matched post-warmup `N_oof=4971`, `2026-01-09..2026-12-21`): Antigravity alone=`0.54680` | Equal-4=`0.56102` | OOF Stacked=`0.54702` (Δ Stacked−Antigravity: `+0.00021` [-0.0010, 0.0012], Δ Stacked−Equal: `-0.01401` [-0.0194, -0.0093])
- **NCAAF** (Exact matched post-warmup `N_oof=1633`, `2025-01-02..2026-12-21`): Antigravity alone=`0.53742` | Equal-4=`0.56087` | OOF Stacked=`0.53728` (Δ Stacked−Antigravity: `-0.00014` [-0.0053, 0.0045], Δ Stacked−Equal: `-0.02360` [-0.0343, -0.0119])

### 5 & 6. Did any model outperform Closing or Opening market probabilities?
| Sport | Best Model vs Close (ΔLL & 95% CI) | Beats Close? | Best Model vs Open (ΔLL & 95% CI) | Beats Open? |
|---|---|---|---|---|
| **NFL** | `current_gemini` +0.00896 [-0.0009, 0.0191] | **NO** | UNAVAILABLE (no open archive) | **UNAVAILABLE** |
| **NBA** | `challenger_gemini_mkt` +0.01184 [0.0064, 0.0172] | **NO** | `challenger_gemini_mkt` +0.00071 [-0.0028, 0.0044] | **NO** |
| **NHL** | `prod_antigravity` +0.00173 [-0.0017, 0.0049] | **NO** | `prod_antigravity` -0.00134 [-0.0044, 0.0019] | **POINT ONLY (not sig)** |
| **NCAAB** | `challenger_gemini_mkt` +0.00364 [0.0010, 0.0066] | **NO** | `challenger_gemini_mkt` +0.00000 [-0.0020, 0.0024] | **NO** |
| **NCAAF** | `challenger_gemini_mkt` +0.00587 [0.0000, 0.0118] | **NO** | `challenger_gemini_mkt` +0.00188 [-0.0006, 0.0050] | **NO** |

### 7. Does any model demonstrate statistically credible profitability after realistic execution costs?
**NO.** Every historical sportsbook-based ROI table in this audit is a **MODELED SCENARIO** (NOT verified historical execution and NOT exchange order-book replay). Separating the modeled 100%-fill maker scenario, the modeled 100%/35%/0% adverse-selection maker scenario, the modeled sportsbook-price taker simulation (ask + fee), and the historical Polymarket order-book replay (`26,084` contracts), **no sport or model demonstrates statistically credible verified profitability** after realistic slippage (+1¢/+2¢/+3¢) and adverse selection. Verified live exchange fills are **`UNAVAILABLE`**.

### 8. How much of previously reported performance came from defects, leakage, or unrealistic assumptions?
- **Audit 2.1 (Vegas MAE Push Exclusion):** In NFL v6, excluding pushes inflated Vegas MAE from `9.680` (incl. `25` pushes) to `9.914`. On identical matched games INCLUDING pushes, Vegas beats our NFL model.
- **Audit 2.2 (Post-Start Contamination):** `724` of `6386` settled historical Arena records (`603` at >=15m after start) were timestamped after scheduled start.
- **Audit 2.3 (Closing-Line Placeholders):** `2707` settled Arena records had `closing_captured_utc == snapshot_utc` (`673` with fake `0.0¢` CLV). Genuine distinct pregame CLV coverage was only **`52.82%`**.
- **Audit 2.4 (Unrealistic Maker Fills):** Real Polymarket historical contract backtests (`26,084` contracts) prove that assuming 100% fills at the bid dramatically overstates maker ROI compared to fills that actually traded `through` the bid (adverse selection).
- **Audit 2.7 (Incomplete 3-LLM Consensus):** `524` of `1984` emitted `ensemble_3llm` markets lacked all 3 LLMs.

### 9–12. Features, Keep/Retire Decisions, Unverified Items & Next Priorities
- **Features that genuinely help:** Opponent-adjusted Elo/Ridge ratings and 3-signal Kalman (`k3_kalman`) consistently drive predictive power; several noisy secondary features are neutral or slightly harmful depending on sport (see `FEATURE_ABLATION_REPORT.md`).
- **Keep / Rebuild / Combine / Retire:** Keep `Antigravity` production baselines frozen for reference; **retire** the duplicate `ConfigurableEnsemble` JSON clones for Claude/OpenAI/Gemini; **adopt** the genuinely differentiated Phase 4 challengers (`ClaudeBayesianHierarchicalModel`, `OpenAIStateSpaceModel`, `GeminiMicrostructureModel`) and build **market-anchored** residual models fed by genuinely orthogonal live signals (point-in-time injuries, confirmed goalies, weather, KenPom daily snapshots, and real-time order-book microstructure).
- **Unverified:** Historical Pinnacle, Circa, ESPN FPI/BPI, Kalshi orderbooks, point-in-time historical KenPom archives, and verified live Polymarket fill receipts are all **UNAVAILABLE** and explicitly marked so throughout this audit.
- **Top Next Priorities:** (1) Capture timestamped pregame multi-book opening & T-24h/T-6h/T-1h/T-15m/close snapshots continuously going forward; (2) Accumulate clean, strictly pregame, 3/3-provider prospective forward-test data under the fixed Phase 8 integrity gates before risking live capital; (3) Focus alpha research on market-anchored injury/goalie/lineup news speed rather than trying to out-predict closing spreads from box scores alone.
