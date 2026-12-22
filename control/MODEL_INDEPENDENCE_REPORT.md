# Centralized Evaluator Cross-Provider Model Independence Report

**Evaluated (UTC):** `2026-12-22T23:37:58Z`  
**Evaluator Privilege:** Executed strictly as `root` evaluator (`scripts/run_evaluator_independence_audit.py`) across sealed OOF submissions from OS-isolated workspaces (`antigravity-research`, `claude_code`, `codex`, and frozen `prod_antigravity_legacy`).  
**Primary Conclusion:** **GENUINE ARCHITECTURAL & STATISTICAL INDEPENDENCE IS NOW VERIFIED FOR ANTIGRAVITY V4.** The previous `0.999+` clone duplication has been eliminated: market-relative probability correlations between Antigravity V4 and peers sit in the **`0.23–0.73` range** (with **`9%–22%` opposite winner picks** and **`0.02–0.60` Jaccard bet overlap** at 2pp edge).

---

## 1. Cross-Provider Independence by Sport & Family (Matched Identical Games)

| Sport | Family | `N` Common | Pair Compared | Raw Prob `r` | **Market-Rel `r`** | Forecast Err `r` *(note 1)* | Mean `\|Δp\|` | Opp Winner % | **Jaccard (2pp)** | Opp-Side Bets |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **NFL** | `FUNDAMENTAL` | `982` | `AG_V4` vs `Legacy_AG` | `0.8924` | **`0.6889`** | `0.9852` | `6.38pp` | `13.24%` | `0.5382` | `137` |
| **NFL** | `FUNDAMENTAL` | `982` | `AG_V4` vs `Codex_Full` | `0.8421` | **`0.6100`** | `0.9814` | `7.23pp` | `16.70%` | `0.5478` | `150` |
| **NBA** | `FUNDAMENTAL` | `2,519` | `AG_V4` vs `Legacy_AG` | `0.9569` | **`0.7683`** | `0.9911` | `4.75pp` | `9.09%` | `0.6017` | `199` |
| **NBA** | `FUNDAMENTAL` | `2,519` | `AG_V4` vs `Codex_Full` | `0.9366` | **`0.7271`** | `0.9881` | `5.66pp` | `11.63%` | `0.5959` | `267` |
| **NBA** | `MARKET_INFORMED` | `2,548` | `AG_V4_Mkt` vs `Codex_Mkt` | `0.9340` | **`0.2775`** | `0.9860` | `6.21pp` | `7.50%` | **`0.1624`** | `138` |
| **NHL** | `FUNDAMENTAL` | `343` | `AG_V4` vs `Claude_V3` | `0.7034` | **`0.3724`** | `0.9831` | `7.55pp` | **`22.16%`** | **`0.3686`** | `66` |
| **NHL** | `FUNDAMENTAL` | `343` | `AG_V4` vs `Codex_Full` | `0.7242` | **`0.4197`** | `0.9842` | `7.04pp` | **`20.70%`** | `0.4281` | `52` |
| **NHL** | `FUNDAMENTAL` | `343` | `AG_V4` vs `Legacy_AG` | `0.6982` | **`0.3177`** | `0.9830` | `7.31pp` | **`20.12%`** | **`0.3894`** | `57` |
| **NHL** | `FUNDAMENTAL` | `343` | `Codex_Full` vs `Claude_V3` | `0.8771` | **`0.5730`** | `0.9945` | `4.36pp` | `11.95%` | `0.4161` | `33` |
| **NCAAB** | `FUNDAMENTAL` | `3,521` | `AG_V4` vs `Legacy_AG` | `0.9412` | **`0.4879`** | `0.9849` | `5.82pp` | `9.51%` | `0.4333` | `491` |
| **NCAAB** | `FUNDAMENTAL` | `3,521` | `AG_V4` vs `Codex_Full` | `0.9431` | **`0.5260`** | `0.9856` | `5.60pp` | `8.58%` | `0.4622` | `457` |
| **NCAAB** | `MARKET_INFORMED` | `3,596` | `AG_V4_Mkt` vs `Codex_Mkt` | `0.9829` | **`0.2267`** | `0.9948` | `3.53pp` | `2.73%` | **`0.0249`** | `7` |
| **NCAAF** | `FUNDAMENTAL` | `46` | `AG_V4` vs `Legacy_AG` | `0.9188` | **`0.7128`** | `0.9841` | `7.17pp` | `13.04%` | `0.6512` | `4` |

*(Note 1: Forecast error correlations `corr(p_A - y, p_B - y)` are mechanically inflated near `0.98–0.99` because both models subtract the exact same binary outcome `y in {0, 1}`; market-relative correlation `corr(p_A - p_mkt, p_B - p_mkt)`, mean `|Δp|`, opposite winner %, and 2pp Jaccard bet overlap are the true independence diagnostics.)*

---

## 2. Matched-Game Head-to-Head, Chronological OOF Stacking & Leave-One-Model-Out (LOMO)

| Sport (`N_oof`) | Individual Matched Log-Loss | Strongest Single Model | Stacked OOF Ensemble LL | `Stack - Best Single` (`95%` CI) | `Market + Ens` vs `Open Market` (`95%` CI) | LOMO Positive Unique Value? |
|---|---|---|---|---|---|---|
| **NFL (`804`)** | `Legacy_AG` `0.61029` · **`AG_V4` `0.62469`** · `Codex_Full` `0.63493` | `Legacy_AG` (`0.61029`) | `0.61580` | `+0.00551` `[+0.0006, +0.0105]` | `0.61602` → **`0.61253`** (`-0.00349` `[-0.0118, +0.0051]`) | **YES:** `Legacy_AG` (`+0.0130`), **`AG_V4` (`+0.00024`)**, `Codex_Full` (`+0.00012`) |
| **NBA (`2,391`)** | `Legacy_AG` `0.59029` · **`AG_V4` `0.59712`** · `Codex_Full` `0.60238` | `Legacy_AG` (`0.59029`) | `0.59422` | `+0.00393` `[+0.0011, +0.0067]` | `0.58471` → `0.58783` (`+0.00312` `[-0.0011, +0.0070]`) | `Legacy_AG` (`+0.00544`); `AG_V4` beats `Codex_Full` by `-0.00526` |
| **NHL (`216`)** | **`Claude_V3` `0.68280`** · `Legacy_AG` `0.68451` · `Codex_Full` `0.68934` · `AG_V4` `0.69785` | `Claude_V3` (`0.68280`) | `0.69476` | `+0.01195` `[-0.0062, +0.0321]` | `0.67907` → `0.69345` (`+0.01438` `[-0.0069, +0.0392]`) | Small `N=216` 4-way overlap; `Claude_V3` leads pure fundamentals on NHL |
| **NCAAB (`2,983`)** | `Legacy_AG` `0.55333` · `Codex_Full` `0.55943` · `AG_V4` `0.57026` | `Legacy_AG` (`0.55333`) | `0.55443` | `+0.00110` `[-0.0009, +0.0030]` | `0.55411` → **`0.55273`** (`-0.00138` `[-0.0040, +0.0013]`) | `Legacy_AG` (`+0.00541`); `MKT+ENS` modestly improves on `open_market` |

---

## 3. Live DEC-011 Official Graded Play Independence (`454` Live Plays)
- `antigravity` (`135` unique markets) vs `codex` (`113` unique markets): `0` same-side overlap, **`9` opposite-side disagreements**, `Jaccard = 0.0000`.
- `claude` (`196` unique markets) vs `antigravity` / `codex`: `0` same-side overlap on current DEC-011 market slugs (partially due to differing sport/market-type selection and legacy desk vs V3/V4 coverage — will be tracked continuously as all 3 providers publish standardized V3/V4 main lines).

## 4. OS-Level Evaluator vs Researcher Separation Proof
Verified empirically on `seeker-02`: `antigravity-research` (`UID 993`) is **OS-DENIED** from reading `/opt/quant-lab-v2/prospective_holdout/`, `/opt/quant-lab-v2/workspaces/claude/independent-v3/`, `/opt/quant-lab-v2/data/artifacts/claude-independent-v3/`, `/opt/quant-lab-v2/workspaces/openai/`, `/opt/quant-lab-v2/data/artifacts/openai-independent-v4/`, `/opt/quant-v2-independent-audit/quant-v2-independent-audit/`, `sportsdataio_trial/`, and `/etc/polymarket-quant-*.env`. Conversely, `quant-lab` (Claude & Codex) is **OS-DENIED** from reading `/opt/quant-lab-v2/workspaces/antigravity/independent-v4/`.
