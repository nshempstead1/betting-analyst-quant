# Phase 3.2 & 3.3 — Model Independence & Leave-One-Model-Out Report
**Generated (UTC):** `2026-12-22T18:47:33Z`

## Pairwise Raw Probability Correlation & Disagreement: Current Server Providers vs Phase 4 Challengers

### NFL
**Current Server Providers (Pre-Audit)** (Common matched games: `1062`)
| Pair | Raw Prob Corr | Market-Rel Corr | Mean |ΔP| (pp) | Opposite-Side Rate |
|---|---:|---:|---:|---:|
| `current_claude` vs `current_gemini` | 0.99928 | 0.9964 | 0.53 pp | 2.7% |
| `current_claude` vs `current_openai` | 0.99990 | 0.9995 | 0.18 pp | 1.0% |
| `current_claude` vs `prod_antigravity` | 0.99987 | 0.9992 | 0.29 pp | 1.8% |
| `current_gemini` vs `current_openai` | 0.99907 | 0.9954 | 0.60 pp | 3.4% |
| `current_gemini` vs `prod_antigravity` | 0.99928 | 0.9964 | 0.54 pp | 2.6% |
| `current_openai` vs `prod_antigravity` | 0.99979 | 0.9987 | 0.35 pp | 2.1% |

**Phase 4 Differentiated Challengers + Antigravity** (Common matched games: `1062`)
| Pair | Raw Prob Corr | Market-Rel Corr | Mean |ΔP| (pp) | Opposite-Side Rate |
|---|---:|---:|---:|---:|
| `challenger_claude_bayes` vs `challenger_gemini_stat` | 0.70544 | 0.6358 | 8.54 pp | 27.5% |
| `challenger_claude_bayes` vs `challenger_openai_statespace` | 0.89914 | 0.7795 | 5.74 pp | 21.7% |
| `challenger_claude_bayes` vs `prod_antigravity` | 0.81547 | 0.5242 | 8.13 pp | 33.0% |
| `challenger_gemini_stat` vs `challenger_openai_statespace` | 0.84909 | 0.7035 | 7.37 pp | 25.6% |
| `challenger_gemini_stat` vs `prod_antigravity` | 0.84651 | 0.6578 | 8.09 pp | 28.6% |
| `challenger_openai_statespace` vs `prod_antigravity` | 0.91340 | 0.6798 | 5.73 pp | 26.7% |

**Leave-One-Model-Out & Strictly-Earlier OOF Stacking (NFL, N=1062)**
| Variant | Log-Loss | Brier | ΔLL vs Equal-All (95% CI) |
|---|---:|---:|---:|
| `equal_all` (4-model equal logit avg) | 0.626440 | 0.218630 | baseline |
| `without_prod_antigravity` | 0.632596 | 0.221441 | +0.006156 [0.00351, 0.00871] |
| `without_challenger_claude_bayes` | 0.625811 | 0.218344 | -0.000630 [-0.00345, 0.00208] |
| `without_challenger_openai_statespace` | 0.626137 | 0.218386 | -0.000304 [-0.00188, 0.00145] |
| `without_challenger_gemini_stat` | 0.624488 | 0.217844 | -0.001953 [-0.00435, 0.00046] |
| `oof_regularized_stack` (N_oof=732) | 0.611877 | — | -0.001977 [-0.01145, 0.00660] |

**Incremental Value Controlling for Market (Strictly OOF Logit Stack):**
| Combination | Market-Only LL | Combined LL | ΔLL vs Market (95% CI) | p-value |
|---|---:|---:|---:|---:|
| `market_plus_full_ensemble` | 0.591913 | 0.599882 | +0.007969 [0.00212, 0.01364] | 0.0040 |
| `market_plus_prod_antigravity` | 0.591913 | 0.596853 | +0.004940 [0.00048, 0.00951] | 0.0160 |
| `market_plus_challenger_claude_bayes` | 0.591913 | 0.597968 | +0.006055 [0.00253, 0.00975] | 0.0000 |
| `market_plus_challenger_openai_statespace` | 0.591913 | 0.597449 | +0.005536 [0.00227, 0.00901] | 0.0000 |
| `market_plus_challenger_gemini_stat` | 0.591913 | 0.598146 | +0.006233 [0.00281, 0.00986] | 0.0000 |

### NBA
**Current Server Providers (Pre-Audit)** (Common matched games: `2954`)
| Pair | Raw Prob Corr | Market-Rel Corr | Mean |ΔP| (pp) | Opposite-Side Rate |
|---|---:|---:|---:|---:|
| `current_claude` vs `current_gemini` | 0.99953 | 0.9973 | 0.52 pp | 2.4% |
| `current_claude` vs `current_openai` | 0.99994 | 0.9997 | 0.19 pp | 0.8% |
| `current_claude` vs `prod_antigravity` | 0.98999 | 0.9457 | 2.37 pp | 11.7% |
| `current_gemini` vs `current_openai` | 0.99974 | 0.9986 | 0.38 pp | 1.9% |
| `current_gemini` vs `prod_antigravity` | 0.99076 | 0.9515 | 2.23 pp | 11.7% |
| `current_openai` vs `prod_antigravity` | 0.99036 | 0.9483 | 2.31 pp | 11.6% |

**Phase 4 Differentiated Challengers + Antigravity** (Common matched games: `2954`)
| Pair | Raw Prob Corr | Market-Rel Corr | Mean |ΔP| (pp) | Opposite-Side Rate |
|---|---:|---:|---:|---:|
| `challenger_claude_bayes` vs `challenger_gemini_mkt` | 0.84441 | 0.2679 | 9.32 pp | 44.2% |
| `challenger_claude_bayes` vs `challenger_gemini_stat` | 0.72667 | 0.5435 | 9.46 pp | 29.2% |
| `challenger_claude_bayes` vs `challenger_openai_statespace` | 0.87884 | 0.6289 | 7.67 pp | 29.6% |
| `challenger_claude_bayes` vs `prod_antigravity` | 0.89581 | 0.6179 | 7.52 pp | 31.5% |
| `challenger_gemini_mkt` vs `challenger_gemini_stat` | 0.82875 | 0.3284 | 10.30 pp | 42.2% |
| `challenger_gemini_mkt` vs `challenger_openai_statespace` | 0.88922 | 0.3893 | 7.78 pp | 39.0% |
| `challenger_gemini_mkt` vs `prod_antigravity` | 0.92906 | 0.4202 | 6.32 pp | 39.8% |
| `challenger_gemini_stat` vs `challenger_openai_statespace` | 0.90720 | 0.7272 | 7.37 pp | 25.4% |
| `challenger_gemini_stat` vs `prod_antigravity` | 0.86479 | 0.5811 | 8.79 pp | 32.2% |
| `challenger_openai_statespace` vs `prod_antigravity` | 0.94944 | 0.7890 | 5.20 pp | 24.2% |

**Leave-One-Model-Out & Strictly-Earlier OOF Stacking (NBA, N=2954)**
| Variant | Log-Loss | Brier | ΔLL vs Equal-All (95% CI) |
|---|---:|---:|---:|
| `equal_all` (4-model equal logit avg) | 0.601356 | 0.207225 | baseline |
| `without_prod_antigravity` | 0.605853 | 0.209114 | +0.004497 [0.00310, 0.00586] |
| `without_challenger_claude_bayes` | 0.600339 | 0.206812 | -0.001017 [-0.00281, 0.00056] |
| `without_challenger_openai_statespace` | 0.602578 | 0.207657 | +0.001222 [0.00006, 0.00249] |
| `without_challenger_gemini_stat` | 0.600389 | 0.206977 | -0.000967 [-0.00273, 0.00077] |
| `oof_regularized_stack` (N_oof=2072) | 0.592922 | — | -0.003197 [-0.00685, 0.00109] |

**Incremental Value Controlling for Market (Strictly OOF Logit Stack):**
| Combination | Market-Only LL | Combined LL | ΔLL vs Market (95% CI) | p-value |
|---|---:|---:|---:|---:|
| `market_plus_full_ensemble` | 0.582365 | 0.583690 | +0.001325 [-0.00304, 0.00535] | 0.5440 |
| `market_plus_prod_antigravity` | 0.582365 | 0.583502 | +0.001137 [-0.00238, 0.00450] | 0.5440 |
| `market_plus_challenger_claude_bayes` | 0.582365 | 0.584397 | +0.002032 [0.00064, 0.00361] | 0.0000 |
| `market_plus_challenger_openai_statespace` | 0.582365 | 0.583567 | +0.001203 [-0.00219, 0.00459] | 0.5200 |
| `market_plus_challenger_gemini_stat` | 0.582365 | 0.583035 | +0.000670 [-0.00288, 0.00385] | 0.7320 |

### NHL
**Current Server Providers (Pre-Audit)** (Common matched games: `3207`)
| Pair | Raw Prob Corr | Market-Rel Corr | Mean |ΔP| (pp) | Opposite-Side Rate |
|---|---:|---:|---:|---:|
| `current_claude` vs `current_gemini` | 0.99726 | 0.9862 | 0.57 pp | 5.4% |
| `current_claude` vs `current_openai` | 0.98477 | 0.9241 | 1.33 pp | 12.7% |
| `current_claude` vs `prod_antigravity` | 0.96257 | 0.8023 | 2.08 pp | 19.3% |
| `current_gemini` vs `current_openai` | 0.98817 | 0.9420 | 1.18 pp | 11.8% |
| `current_gemini` vs `prod_antigravity` | 0.96838 | 0.8363 | 1.94 pp | 18.4% |
| `current_openai` vs `prod_antigravity` | 0.98299 | 0.9124 | 1.42 pp | 12.8% |

**Phase 4 Differentiated Challengers + Antigravity** (Common matched games: `3207`)
| Pair | Raw Prob Corr | Market-Rel Corr | Mean |ΔP| (pp) | Opposite-Side Rate |
|---|---:|---:|---:|---:|
| `challenger_claude_bayes` vs `challenger_gemini_mkt` | 0.79941 | 0.2938 | 5.37 pp | 42.5% |
| `challenger_claude_bayes` vs `challenger_gemini_stat` | 0.57286 | 0.5169 | 5.76 pp | 32.6% |
| `challenger_claude_bayes` vs `challenger_openai_statespace` | 0.77375 | 0.3004 | 8.43 pp | 41.2% |
| `challenger_claude_bayes` vs `prod_antigravity` | 0.78234 | 0.3964 | 5.01 pp | 38.2% |
| `challenger_gemini_mkt` vs `challenger_gemini_stat` | 0.68861 | 0.2778 | 6.63 pp | 42.7% |
| `challenger_gemini_mkt` vs `challenger_openai_statespace` | 0.68261 | -0.0226 | 9.27 pp | 52.3% |
| `challenger_gemini_mkt` vs `prod_antigravity` | 0.88594 | 0.2806 | 4.65 pp | 46.0% |
| `challenger_gemini_stat` vs `challenger_openai_statespace` | 0.77224 | 0.3173 | 8.69 pp | 40.3% |
| `challenger_gemini_stat` vs `prod_antigravity` | 0.63387 | 0.3444 | 6.07 pp | 37.7% |
| `challenger_openai_statespace` vs `prod_antigravity` | 0.71644 | 0.0899 | 8.75 pp | 47.4% |

**Leave-One-Model-Out & Strictly-Earlier OOF Stacking (NHL, N=3207)**
| Variant | Log-Loss | Brier | ΔLL vs Equal-All (95% CI) |
|---|---:|---:|---:|
| `equal_all` (4-model equal logit avg) | 0.673630 | 0.240495 | baseline |
| `without_prod_antigravity` | 0.677421 | 0.242309 | +0.003791 [0.00262, 0.00487] |
| `without_challenger_claude_bayes` | 0.674229 | 0.240801 | +0.000599 [-0.00046, 0.00157] |
| `without_challenger_openai_statespace` | 0.671812 | 0.239582 | -0.001818 [-0.00369, -0.00005] |
| `without_challenger_gemini_stat` | 0.674162 | 0.240729 | +0.000532 [-0.00058, 0.00174] |
| `oof_regularized_stack` (N_oof=2270) | 0.672975 | — | -0.002084 [-0.00618, 0.00234] |

**Incremental Value Controlling for Market (Strictly OOF Logit Stack):**
| Combination | Market-Only LL | Combined LL | ΔLL vs Market (95% CI) | p-value |
|---|---:|---:|---:|---:|
| `market_plus_full_ensemble` | 0.671251 | 0.672168 | +0.000918 [-0.00301, 0.00460] | 0.6560 |
| `market_plus_prod_antigravity` | 0.671251 | 0.671121 | -0.000129 [-0.00291, 0.00283] | 0.9560 |
| `market_plus_challenger_claude_bayes` | 0.671251 | 0.672891 | +0.001640 [0.00020, 0.00316] | 0.0280 |
| `market_plus_challenger_openai_statespace` | 0.671251 | 0.672547 | +0.001296 [-0.00009, 0.00265] | 0.0760 |
| `market_plus_challenger_gemini_stat` | 0.671251 | 0.672549 | +0.001299 [-0.00079, 0.00333] | 0.2360 |

### NCAAB
**Current Server Providers (Pre-Audit)** (Common matched games: `7533`)
| Pair | Raw Prob Corr | Market-Rel Corr | Mean |ΔP| (pp) | Opposite-Side Rate |
|---|---:|---:|---:|---:|
| `current_gemini` vs `prod_antigravity` | 0.98766 | 0.8227 | 2.65 pp | 20.6% |

**Phase 4 Differentiated Challengers + Antigravity** (Common matched games: `7533`)
| Pair | Raw Prob Corr | Market-Rel Corr | Mean |ΔP| (pp) | Opposite-Side Rate |
|---|---:|---:|---:|---:|
| `challenger_claude_bayes` vs `challenger_gemini_mkt` | 0.79667 | -0.0490 | 12.24 pp | 55.0% |
| `challenger_claude_bayes` vs `challenger_gemini_stat` | 0.77030 | 0.6793 | 8.55 pp | 21.3% |
| `challenger_claude_bayes` vs `challenger_openai_statespace` | 0.88690 | 0.6162 | 9.64 pp | 32.1% |
| `challenger_claude_bayes` vs `prod_antigravity` | 0.80786 | 0.1806 | 11.82 pp | 46.5% |
| `challenger_gemini_mkt` vs `challenger_gemini_stat` | 0.82676 | 0.1145 | 10.00 pp | 51.3% |
| `challenger_gemini_mkt` vs `challenger_openai_statespace` | 0.92370 | 0.2426 | 6.84 pp | 43.7% |
| `challenger_gemini_mkt` vs `prod_antigravity` | 0.96525 | 0.3367 | 4.39 pp | 37.4% |
| `challenger_gemini_stat` vs `challenger_openai_statespace` | 0.87988 | 0.6395 | 8.04 pp | 29.0% |
| `challenger_gemini_stat` vs `prod_antigravity` | 0.83326 | 0.3088 | 9.92 pp | 43.4% |
| `challenger_openai_statespace` vs `prod_antigravity` | 0.93962 | 0.4676 | 6.05 pp | 37.7% |

**Leave-One-Model-Out & Strictly-Earlier OOF Stacking (NCAAB, N=7049)**
| Variant | Log-Loss | Brier | ΔLL vs Equal-All (95% CI) |
|---|---:|---:|---:|
| `equal_all` (4-model equal logit avg) | 0.548874 | 0.186369 | baseline |
| `without_prod_antigravity` | 0.562449 | 0.191369 | +0.013575 [0.01148, 0.01608] |
| `without_challenger_claude_bayes` | 0.543627 | 0.184702 | -0.005248 [-0.00670, -0.00373] |
| `without_challenger_openai_statespace` | 0.550996 | 0.187071 | +0.002122 [0.00104, 0.00311] |
| `without_challenger_gemini_stat` | 0.544937 | 0.185116 | -0.003937 [-0.00530, -0.00283] |
| `oof_regularized_stack` (N_oof=4971) | 0.547016 | — | -0.014006 [-0.01944, -0.00928] |

**Incremental Value Controlling for Market (Strictly OOF Logit Stack):**
| Combination | Market-Only LL | Combined LL | ΔLL vs Market (95% CI) | p-value |
|---|---:|---:|---:|---:|
| `market_plus_full_ensemble` | 0.543159 | 0.542689 | -0.000470 [-0.00193, 0.00101] | 0.5040 |
| `market_plus_prod_antigravity` | 0.543159 | 0.542634 | -0.000525 [-0.00196, 0.00087] | 0.5040 |
| `market_plus_challenger_claude_bayes` | 0.543159 | 0.543058 | -0.000101 [-0.00144, 0.00110] | 0.8360 |
| `market_plus_challenger_openai_statespace` | 0.543159 | 0.542984 | -0.000175 [-0.00142, 0.00092] | 0.7640 |
| `market_plus_challenger_gemini_stat` | 0.543159 | 0.543103 | -0.000056 [-0.00133, 0.00117] | 0.9360 |

### NCAAF
**Current Server Providers (Pre-Audit)** (Common matched games: `2420`)
| Pair | Raw Prob Corr | Market-Rel Corr | Mean |ΔP| (pp) | Opposite-Side Rate |
|---|---:|---:|---:|---:|
| `current_claude` vs `current_gemini` | 0.99958 | 0.9971 | 0.55 pp | 2.6% |
| `current_claude` vs `current_openai` | 0.99986 | 0.9979 | 0.56 pp | 3.4% |
| `current_claude` vs `prod_antigravity` | 0.98962 | 0.9249 | 2.72 pp | 13.3% |
| `current_gemini` vs `current_openai` | 0.99947 | 0.9946 | 0.80 pp | 4.7% |
| `current_gemini` vs `prod_antigravity` | 0.99006 | 0.9274 | 2.65 pp | 12.6% |
| `current_openai` vs `prod_antigravity` | 0.98948 | 0.9198 | 2.81 pp | 14.5% |

**Phase 4 Differentiated Challengers + Antigravity** (Common matched games: `2420`)
| Pair | Raw Prob Corr | Market-Rel Corr | Mean |ΔP| (pp) | Opposite-Side Rate |
|---|---:|---:|---:|---:|
| `challenger_claude_bayes` vs `challenger_gemini_mkt` | 0.70568 | 0.0887 | 15.90 pp | 48.4% |
| `challenger_claude_bayes` vs `challenger_gemini_stat` | 0.72743 | 0.7928 | 9.66 pp | 18.1% |
| `challenger_claude_bayes` vs `challenger_openai_statespace` | 0.86960 | 0.8400 | 8.88 pp | 17.1% |
| `challenger_claude_bayes` vs `prod_antigravity` | 0.73896 | 0.2876 | 15.73 pp | 42.4% |
| `challenger_gemini_mkt` vs `challenger_gemini_stat` | 0.80384 | 0.1397 | 11.70 pp | 46.6% |
| `challenger_gemini_mkt` vs `challenger_openai_statespace` | 0.87208 | 0.1363 | 9.94 pp | 46.5% |
| `challenger_gemini_mkt` vs `prod_antigravity` | 0.93115 | 0.3245 | 6.83 pp | 37.5% |
| `challenger_gemini_stat` vs `challenger_openai_statespace` | 0.89312 | 0.8212 | 7.08 pp | 21.3% |
| `challenger_gemini_stat` vs `prod_antigravity` | 0.84041 | 0.3876 | 11.62 pp | 40.4% |
| `challenger_openai_statespace` vs `prod_antigravity` | 0.91013 | 0.4779 | 9.06 pp | 38.4% |

**Leave-One-Model-Out & Strictly-Earlier OOF Stacking (NCAAF, N=2270)**
| Variant | Log-Loss | Brier | ΔLL vs Equal-All (95% CI) |
|---|---:|---:|---:|
| `equal_all` (4-model equal logit avg) | 0.564939 | 0.191915 | baseline |
| `without_prod_antigravity` | 0.584719 | 0.200386 | +0.019780 [0.01605, 0.02429] |
| `without_challenger_claude_bayes` | 0.556440 | 0.188366 | -0.008499 [-0.01116, -0.00607] |
| `without_challenger_openai_statespace` | 0.566898 | 0.192722 | +0.001959 [0.00066, 0.00325] |
| `without_challenger_gemini_stat` | 0.559884 | 0.190029 | -0.005055 [-0.00730, -0.00321] |
| `oof_regularized_stack` (N_oof=1633) | 0.537277 | — | -0.023597 [-0.03426, -0.01190] |

**Incremental Value Controlling for Market (Strictly OOF Logit Stack):**
| Combination | Market-Only LL | Combined LL | ΔLL vs Market (95% CI) | p-value |
|---|---:|---:|---:|---:|
| `market_plus_full_ensemble` | 0.522669 | 0.522314 | -0.000355 [-0.00436, 0.00364] | 0.8640 |
| `market_plus_prod_antigravity` | 0.522669 | 0.522507 | -0.000162 [-0.00349, 0.00382] | 0.9120 |
| `market_plus_challenger_claude_bayes` | 0.522669 | 0.523359 | +0.000691 [-0.00244, 0.00402] | 0.7200 |
| `market_plus_challenger_openai_statespace` | 0.522669 | 0.522977 | +0.000309 [-0.00347, 0.00424] | 0.8920 |
| `market_plus_challenger_gemini_stat` | 0.522669 | 0.522994 | +0.000326 [-0.00201, 0.00277] | 0.7920 |

