# KenPom Official API Follow-Up Exploratory Research Report (NCAAB)

- **Generated UTC:** `2026-12-22T20:28:16Z`
- **Classification:** **EXPLORATORY HYPOTHESES REQUIRING FRESH PROSPECTIVE VALIDATION.** All historical NCAAB games through `2026-12-14` have been inspected during research; none of the subgroup or dynamic-weighting gains below may be claimed as confirmed live edge until validated on untouched prospective `2026-12-22+` / `2027-28` slates.
- **Data & Leakage Discipline:** Official sanitized KenPom PIT archive (`/opt/quant-lab-v2/data/kenpom_official/archive_pit/`, `archive_date <= game_date - 1 day`, all `13` retrospective/final fields stripped & verified by `6/6` tests in `tests/test_kenpom_pit_integrity.py`).
- **Sample Panel:** `6,908` matched open+close+KenPom NCAAB games (`2025–26` & `2026–27`); `6,480` chronologically calibrated KenPom-OOF games (`2025-11-23` – `2026-12-14`); **`4,850` strict chronological expanding-window OOF blend games** (`2026-01-09` – `2026-12-14`, after `2,000`-game warmup: `3,128` in `2025–26` + `1,722` in `2026–27`). All confidence intervals use **calendar-date block bootstrapping** (`1,000` resamples).
- **Machine-Readable Artifact (server):** `/opt/quant-lab-v2/control/evaluations/kenpom_followup_exploratory.json`

---

## 1. Headline Strict OOF Summary (`N = 4,850`, `2026-01-09` – `2026-12-14`)

| Model / Combination | Strict OOF Log Loss | Delta vs Base / Market (95% Calendar-Block CI) | Key Learned OOF Parameters |
|---|---:|---|---|
| **Close Market (retrospective benchmark)** | `0.54111` | — | — |
| **Open Market** | `0.54344` | — | — |
| `open_market + KenPom + AG + Codex` (OOF) | `0.54266` | `-0.00078` `[-0.00241, +0.00075]` (NS) | Chronological L2 logit blend |
| `open_market + KenPom` (OOF) | `0.54323` | `-0.00020` `[-0.00129, +0.00079]` (NS) | Chronological L2 logit blend |
| **Dynamic `w_kp(min_gp)` + `prod_antigravity`** | **`0.54497`** | **`-0.00155` vs AG; `-0.00099` vs static** `[-0.00246, +0.00033]` | **`w0 = 0.782`, `w_floor = 0.000`, `tau = 5.83 games`** |
| Static `w_kp` + `prod_antigravity` | `0.54596` | `-0.00056` vs AG | `w_kp = 0.244` (mean) / `0.251` (last) |
| `prod_antigravity` (`ncaab_v12`, frozen) | `0.54652` | `+0.00308` vs Open | Frozen incumbent baseline |
| Dynamic `w_kp(min_gp)` + `AG/Codex Ens` | `0.54693` | `-0.00106` vs static ens (`0.54799`) | Dynamic decay |
| **Dynamic `w_kp(min_gp)` + `codex_full`** | **`0.54966`** | **`-0.00876` vs Codex** `[-0.01339, -0.00468]` (SIG) | **`w0 = 1.000`, `w_floor = 0.543`, `tau = 11.17 games`** |
| Static `w_kp` + `codex_full` | `0.55011` | `-0.00831` vs Codex `[-0.01284, -0.00442]` (SIG) | `w_kp = 0.755` (mean) / `0.767` (last) |
| Conference-Tier `w_kp(tier)` + `codex_full` | `0.55028` | `+0.00018` vs static `[-0.00092, +0.00123]` (NS) | `P5vP5=0.862`, `P5vNon=0.960`, `NonvNon=0.775` |
| `kenpom_only` (strict prior-day PIT) | `0.55125` | `+0.00473` vs AG `[+0.00102, +0.00843]`; **`-0.00717` vs Codex** `[-0.01270, -0.00198]` | Prior-day PIT AdjEM + AdjTempo |
| `codex_seq_kalman` (preserved benchmark) | `0.55403` | — | Preserved sequential Kalman |
| `codex_full` (frozen V3.1 fundamental) | `0.55842` | — | No KenPom |

**Bottom Line:** No KenPom-enhanced fundamental model beats the **opening market** with statistical significance overall (`open_all - open = -0.00078`, 95% CI straddles zero). However, KenPom delivers a **massive, statistically clear early-season structural prior** that decays monotonically with team games played.

---

## 2. Detailed Findings Across All 7 Exploratory Hypotheses

### 2.1 Dynamic Weighting by Team Games Played (`min_gp`) — Strongest Structural Signal
Using strictly chronological prior games played (`min_gp = min(home_gp, away_gp)`), the optimal KenPom weight decays monotonically from opening week to conference play:

| `min_gp` Bucket | `N` (OOF) | `KP` LL | `AG` LL | `Codex` LL | `Open` LL | Static `AG+KP` | **Dynamic `AG+KP`** | **Dynamic `CF+KP`** | In-Slice `w_kp(AG)` | In-Slice `w_kp(CF)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0–4` games** | `891` | **`0.46460`** | `0.46865` | `0.49346` | `0.45241` | `0.46450` | **`0.46094`** (`-0.00771`) | **`0.46530`** (`-0.02816`) | **`55.6%`** | **`100.0%`** |
| **`5–9` games** | `775` | `0.52654` | `0.52119` | `0.53105` | `0.51910` | `0.52039` | **`0.51993`** | `0.52531` | `27.8%` | `63.1%` |
| **`10–14` games** | `286` | `0.61203` | `0.60392` | `0.60311` | `0.59759` | `0.60630` | `0.60569` | `0.60458` | `6.7%` | `45.6%` |
| **`15–24` games** | `1,794` | `0.57770` | `0.57111` | `0.58172` | `0.56962` | `0.57137` | `0.57095` | `0.57548` | **`0.5%`** | `60.7%` |
| **`25+` games** | `1,104` | `0.57981` | `0.57233` | `0.58061` | `0.57742` | `0.57272` | `0.57242` | `0.57863` | **`2.1%`** | `56.0%` |

- Across ALL `KP`-available games (`N=6,480`), `0–4` games (`N=1,022`) shows `KP = 0.47635` vs `AG = 0.48339` (`-0.00703`) and `Codex = 0.50693` (`-0.03058`), with optimal `w_kp(AG) = 59.2%` dropping to **`0.0%`** by `15–24` games (`N=1,804`).
- **Independent Cross-Researcher Convergence:** Claude Code (`EXP-006/007/010` on `5,751` 2025–26 games) independently found the exact same decay: `kenpom_bayes - fundamental = -0.02160` (`[-0.0365, -0.0060]`) under `5` games, `-0.00780` for `5–14` games, and `-0.00112` (NS) for `15+` games!
- **Hypothesis for Fresh Validation:** Parameterizing KenPom blend weight as `w_kp(min_gp) = w_floor + (w0 - w_floor) * exp(-min_gp / tau)` avoids late-season dilution (`static_ag` actually hurt AG slightly in `15+` games by `+0.00026–0.00039`, whereas `dyn_ag` decayed `w_kp -> 0` cleanly!). Dynamic-vs-static CIs currently straddle zero overall (`[-0.00246, +0.00033]`), so prospective multi-season validation is required.

### 2.2 Early-Season Weighting & November vs December Breakdown

| Month (Strict OOF) | `N` | `KP` LL | `AG` LL | `Codex` LL | `Open` LL | `Close` LL | Static `AG+KP` | **Dyn `AG+KP`** | **Dyn `CF+KP`** | `w_kp(AG)` | `w_kp(CF)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **November** (`2026–27` OOF) | `1,199` | **`0.48439`** | `0.48741` | `0.50825` | `0.47405` | `0.47110` | `0.48341` | **`0.48063`** | **`0.48464`** | **`53.1%`** | **`95.9%`** |
| **December** (`2026–27` OOF) | `523` | `0.52471` | **`0.51489`** | `0.52268` | `0.51356` | `0.51119` | `0.51719` | `0.51672` | `0.52278` | **`0.8%`** | `43.0%` |
| **January** (`2025–26` OOF) | `1,151` | `0.58602` | `0.58074` | `0.58862` | `0.57741` | `0.57673` | `0.58065` | `0.58047` | `0.58231` | `18.0%` | `56.4%` |
| **February** (`2025–26` OOF) | `1,356` | `0.58138` | `0.57568` | `0.58308` | `0.57368` | `0.57292` | `0.57619` | `0.57592` | `0.57945` | `8.3%` | `61.5%` |
| **March** (`2025–26` OOF) | `608` | `0.57190` | `0.55946` | `0.57504` | `0.57275` | `0.56598` | `0.55992` | **`0.55886`** | `0.57167` | **`0.0%`** | `64.5%` |
| *Early (`Nov+Dec` OOF)* | `1,722` | `0.49664` | `0.49576` | `0.51263` | `0.48605` | `0.48328` | `0.49367` | **`0.49159`** | `0.49622` | `45.9%` | `87.5%` |
| *Late (`Jan–Mar` OOF)* | `3,115` | `0.58124` | `0.57438` | `0.58356` | `0.57487` | `0.57297` | `0.57466` | `0.57427` | `0.57899` | `2.8%` | `58.1%` |

- **Critical Insight (Nov vs Dec split):** KenPom's edge over `prod_antigravity` is **concentrated almost entirely in November** (`N=1,199` OOF; `N=1,559` all KP-avail where `KP=0.49680` vs `AG=0.50001`). By **December** (`N=1,408` all KP-avail), `prod_antigravity` (`0.48919`) already overtakes KenPom (`0.49832`, `+0.00914` `[+0.00068, +0.01753]`) once teams have `~8–10` current-season games.

### 2.3 Non-Conference vs Conference Games (Strict OOF)
- **Non-Conference (`N = 1,734`):** Dynamic `AG+KP` = **`0.48516`** vs `AG = 0.48967` (`-0.00451`) and `KP = 0.48984`; `w_kp(AG) = 47.7%`, `w_kp(CF) = 91.2%`. Dynamic `CF+KP` = `0.48990` vs `Codex = 0.50723` (`-0.01733`).
- **Conference (`N = 3,116`):** `prod_antigravity` (`0.57816`) beats `KP` (`0.58543`) by **`-0.00727`** (`[+0.00395, +0.01083]`) and nearly ties `open_market` (`0.57846`); optimal `w_kp(AG)` drops to **`1.1%`**.

### 2.4 Neutral-Site vs Campus Games (Strict OOF)
- **Neutral-Site (`N = 660`):** Dynamic `AG+KP` = **`0.59461`** vs `AG = 0.59971` (`-0.00510`), `KP = 0.60313`, and `Open = 0.60262` (`Close = 0.59358`). `w_kp(AG) = 27.9%`, `w_kp(CF) = 93.9%`. *(Exploratory subgroup — requires fresh multi-season tournament/MTC validation!)*
- **Campus Home/Away (`N = 4,190`):** `AG = 0.53814`, Dynamic `AG+KP = 0.53715` (`-0.00099`), `KP = 0.54308`, `Open = 0.53412`.

### 2.5 Conference-Dependent Weighting (Power-5 vs Non-Power, Strict OOF)
- **`power_vs_nonpower` (`N = 412`, cross-tier buy games):** Optimal `w_kp(AG) = 93.7%`, `w_kp(CF) = 100.0%`! Dynamic `AG+KP` improves from `0.22912` to **`0.22590`** (vs `Open = 0.22421`). KenPom's national conference-strength bridge is far superior on cross-tier non-conference matchups.
- **`power_vs_power` (`N = 928`):** `w_kp(AG) = 34.2%`, Dynamic `AG+KP = 0.55627` vs `AG = 0.55922` (`Open = 0.55513`).
- **`nonpower_vs_nonpower` (`N = 3,510`):** `AG = 0.58042` beats `KP = 0.58678` (`+0.00636` `[+0.00215, +0.01074]`), `w_kp(AG) = 19.9%`.
- **OOF Test of Separate Per-Tier Static Weights:** Fitting separate tier weights (`p_tier_cf = 0.55028`) did **not** beat pooled static (`0.55011`, `+0.00018`, NS). The continuous `min_gp` decay curve already captures the cross-tier/early-season effect with fewer parameters.

### 2.6 Disagreement Analysis (`|p_kp - p_model|` Buckets, Strict OOF)

| Pair & Disagreement Bucket | `N` (% Share) | `KP` LL | Model LL | Blend LL | `Open` LL | Head-to-Head Winner | `KP - Model` (95% CI) | `Blend - Model` (95% CI) |
|---|---:|---:|---:|---:|---:|---|---|---|
| **KP vs `prod_antigravity` `<2pp`** | `1,533` (`31.6%`) | `0.45673` | `0.45548` | `0.45639` | `0.45211` | `prod_antigravity` | `+0.00124` `[-0.00033, +0.00282]` | `+0.00090` |
| **KP vs `prod_antigravity` `5–10pp`** | `1,240` (`25.6%`) | `0.62004` | `0.60984` | **`0.60924`** | `0.60847` | `prod_antigravity` | `+0.01020` `[+0.00109, +0.01892]` | `-0.00060` (NS) |
| **KP vs `prod_antigravity` `>=10pp`** | `514` (`10.6%`) | `0.67079` | `0.65369` | **`0.65023`** | `0.64566` | `prod_antigravity` | `+0.01710` `[-0.01049, +0.04156]` | `-0.00346` (NS) |
| **KP vs `codex_full` `5–10pp`** | `1,337` (`27.6%`) | `0.60120` | `0.61071` | **`0.59920`** | `0.59290` | **KenPom** | **`-0.00950`** `[-0.01898, -0.00064]` | **`-0.01151`** `[-0.01887, -0.00494]` |
| **KP vs `codex_full` `>=10pp`** | `901` (`18.6%`) | `0.63993` | `0.66170` | **`0.63370`** | `0.62229` | **KenPom** | **`-0.02177`** `[-0.04795, -0.00127]` | **`-0.02800`** `[-0.04820, -0.01216]` |
| **KP vs `codex_seq_kalman` `>=10pp`** | `349` (`7.2%`) | `0.65395` | `0.68532` | **`0.65283`** | `0.62999` | **KenPom** | `-0.03137` `[-0.06187, +0.00116]` | **`-0.03249`** `[-0.05214, -0.01113]` |
| **KP vs `open_market` `5–10pp`** | `1,262` (`26.0%`) | `0.63965` | `0.62418` | `0.62578` | `0.62418` | **`open_market`** | **`+0.01547`** `[+0.00714, +0.02343]` | `+0.00160` |
| **KP vs `open_market` `>=10pp`** | `278` (`5.7%`) | `0.71358` | **`0.65642`** | `0.66152` | `0.65642` | **`open_market`** | **`+0.05716`** `[+0.02332, +0.09315]` | **`+0.00510`** `[+0.00067, +0.00982]` |

- **CRITICAL RISK DISCOVERY (`KP vs open_market >=10pp`):** When KenPom disagrees with the opening sportsbook line by `>=10pp` (`N = 278`), **`open_market` crushes KenPom by `+0.05716` (`[+0.02332, +0.09315]`)** and even blending KenPom with `open_market` significantly worsens accuracy (`+0.00510` `[+0.00067, +0.00982]`). Large `>=10pp` model-vs-market gaps in NCAAB overwhelmingly reflect **unmodeled injury, suspension, or roster-availability news** already priced into the market — they must be treated as a **no-bet availability red flag**, NOT as high-EV opportunities.

---

## 3. Verified Independent Researcher Uptake (Claude Code & Codex)

Both independent researchers have **already received and actively tested** the authorized sanitized KenPom PIT archive (`/opt/quant-lab-v2/data/kenpom_official/archive_pit/`):
- **Claude Code (`nshempstead1/betting-analyst-quant-claude`, `research/claude/independent-v3`):** Completed `EXP-005` (fundamental NCAAB, `0.53088` on `N=5,751`) and `EXP-006/007/010` (`kenpom_only = 0.52737`, **`kenpom_bayes = 0.52412`**, `-0.00676` `[-0.01075, -0.00293]`), independently confirming that gains concentrate under `5` games (`-0.02160`) and fade by `15+` games (`-0.00112`), while still trailing `open_market` (`+0.00582`) and `close_market` (`+0.01040`).
- **Codex (`/opt/quant-lab-v2/data/artifacts/openai-independent-v4/out/kp/`):** Completed its independent official KenPom PIT run (`official-040a84d2...`, `5,747` matched games; `naive_measure`, `tempered_measure`, `combined`, `correlated`) at `2026-12-22T20:03Z` and set `handoff.json` to `waiting_for_central_validation`. Central validation will run once Codex publishes its formal PR/branch handoff.
