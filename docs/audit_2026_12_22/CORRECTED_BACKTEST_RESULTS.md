# Phase 6 — Corrected Historical Backtest Results (Whole-Date Expanding Walk-Forward, Pushes Included)
**Generated (UTC):** `2026-12-22T18:15:58Z`

All models evaluated on strictly whole-date chronological walk-forward splits with zero same-day overlap and exact matched game-ID benchmark comparisons (pushes included in MAE/RMSE, separated for ATS/OU settlement).

### Explicitly Unavailable Benchmarks (Never Fabricated)
- **Historical Pinnacle (timestamped):** `UNAVAILABLE` (no paid Odds API historical archive)
- **Historical Circa (timestamped):** `UNAVAILABLE`
- **Historical ESPN FPI / BPI (timestamped):** `UNAVAILABLE`
- **Historical KenPom (point-in-time archive):** `UNAVAILABLE`
- **Historical Kalshi orderbooks:** `UNAVAILABLE`

## NFL (Dataset rows=1917, Open Odds=0, Close Odds=1917)
| Model | N | Log-Loss (95% CI) | Brier | BSS | ECE | ROC-AUC | ΔLL vs Close Market (95% CI) | ΔLL vs Open Market | Spread MAE (Mod vs Vegas incl. pushes) | ATS% | Total MAE (Mod vs Vegas) | O/U% |
|---|---:|---|---:|---:|---:|---:|---|---|---|---:|---|---:|
| `prod_antigravity` | 1062 | 0.61759 [0.5979, 0.6382] | 0.21467 | 0.1348 | 0.0419 | 0.7121 | +0.00969 [-0.0002, 0.0197] | UNAVAILABLE | 9.892 vs 9.680 | 51.30% | 10.451 vs 10.196 | 51.47% |
| `current_claude` | 1062 | 0.61740 [0.5981, 0.6376] | 0.21458 | 0.1352 | 0.0332 | 0.7125 | +0.00950 [-0.0005, 0.0192] | UNAVAILABLE | 9.905 vs 9.680 | 51.59% | 10.451 vs 10.196 | 51.19% |
| `current_openai` | 1062 | 0.61760 [0.5983, 0.6380] | 0.21467 | 0.1348 | 0.0383 | 0.7120 | +0.00970 [-0.0003, 0.0194] | UNAVAILABLE | 9.907 vs 9.680 | 51.11% | 10.452 vs 10.196 | 51.56% |
| `current_gemini` | 1062 | 0.61686 [0.5976, 0.6373] | 0.21430 | 0.1363 | 0.0373 | 0.7133 | +0.00896 [-0.0009, 0.0191] | UNAVAILABLE | 9.896 vs 9.680 | 50.72% | 10.454 vs 10.196 | 51.28% |
| `challenger_claude_bayes` | 1062 | 0.63944 [0.6213, 0.6580] | 0.22467 | 0.0945 | 0.0285 | 0.6782 | +0.03154 [0.0185, 0.0450] | UNAVAILABLE | 10.220 vs 9.680 | 47.83% | 10.558 vs 10.196 | 51.56% |
| `challenger_openai_statespace` | 1062 | 0.63269 [0.6132, 0.6525] | 0.22150 | 0.1073 | 0.0397 | 0.6908 | +0.02479 [0.0130, 0.0354] | UNAVAILABLE | 10.234 vs 9.680 | 48.22% | 10.786 vs 10.196 | 51.28% |
| `challenger_gemini_stat` | 1062 | 0.64560 [0.6311, 0.6597] | 0.22732 | 0.0838 | 0.0473 | 0.6682 | +0.03770 [0.0228, 0.0501] | UNAVAILABLE | 10.302 vs 9.680 | 49.57% | 10.688 vs 10.196 | 51.28% |
| `baseline_home_rate` | 1062 | 0.69013 [0.6858, 0.6944] | 0.24849 | -0.0015 | 0.0087 | 0.4562 | +0.08223 [0.0619, 0.1001] | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |
| `baseline_elo` | 1062 | 0.64335 [0.6231, 0.6670] | 0.22575 | 0.0902 | 0.0404 | 0.6793 | +0.03546 [0.0183, 0.0521] | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |
| `baseline_logistic` | 1062 | 0.63171 [0.6131, 0.6518] | 0.22084 | 0.1100 | 0.0329 | 0.6923 | +0.02382 [0.0105, 0.0357] | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |

## NBA (Dataset rows=5358, Open Odds=4126, Close Odds=5358)
| Model | N | Log-Loss (95% CI) | Brier | BSS | ECE | ROC-AUC | ΔLL vs Close Market (95% CI) | ΔLL vs Open Market | Spread MAE (Mod vs Vegas incl. pushes) | ATS% | Total MAE (Mod vs Vegas) | O/U% |
|---|---:|---|---:|---:|---:|---:|---|---|---|---:|---|---:|
| `prod_antigravity` | 2954 | 0.59628 [0.5820, 0.6114] | 0.20530 | 0.1727 | 0.0129 | 0.7391 | +0.01708 [0.0113, 0.0230] | +0.00595 | 11.022 vs 10.707 | 50.46% | 14.767 vs 14.310 | 48.81% |
| `current_claude` | 2954 | 0.59921 [0.5855, 0.6145] | 0.20647 | 0.1680 | 0.0292 | 0.7360 | +0.02001 [0.0135, 0.0265] | +0.00888 | 11.105 vs 10.707 | 50.15% | 14.776 vs 14.310 | 49.39% |
| `current_openai` | 2954 | 0.59896 [0.5852, 0.6143] | 0.20636 | 0.1684 | 0.0279 | 0.7364 | +0.01976 [0.0132, 0.0261] | +0.00863 | 11.090 vs 10.707 | 49.98% | 14.775 vs 14.310 | 48.78% |
| `current_gemini` | 2954 | 0.59848 [0.5843, 0.6139] | 0.20615 | 0.1693 | 0.0216 | 0.7370 | +0.01927 [0.0128, 0.0259] | +0.00815 | 11.070 vs 10.707 | 50.66% | 14.770 vs 14.310 | 49.05% |
| `challenger_claude_bayes` | 2954 | 0.61851 [0.6061, 0.6302] | 0.21490 | 0.1340 | 0.0136 | 0.7112 | +0.03930 [0.0314, 0.0474] | +0.02818 | 11.436 vs 10.707 | 49.20% | 15.206 vs 14.310 | 48.37% |
| `challenger_openai_statespace` | 2954 | 0.60437 [0.5912, 0.6197] | 0.20862 | 0.1593 | 0.0270 | 0.7290 | +0.02517 [0.0170, 0.0327] | +0.01405 | 11.248 vs 10.707 | 50.56% | 14.861 vs 14.310 | 49.05% |
| `challenger_gemini_stat` | 2954 | 0.62016 [0.6097, 0.6317] | 0.21525 | 0.1326 | 0.0246 | 0.7134 | +0.04095 [0.0314, 0.0509] | +0.02983 | 11.479 vs 10.707 | 50.56% | 15.029 vs 14.310 | 49.32% |
| `challenger_gemini_mkt` | 2954 | 0.59104 [0.5752, 0.6074] | 0.20272 | 0.1831 | 0.0188 | 0.7472 | +0.01184 [0.0064, 0.0172] | +0.00071 | 10.931 vs 10.707 | 49.91% | 14.743 vs 14.310 | 47.53% |
| `baseline_home_rate` | 2954 | 0.68994 [0.6864, 0.6939] | 0.24840 | -0.0010 | 0.0140 | 0.4926 | +0.11074 [0.0967, 0.1251] | +0.09961 | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |
| `baseline_elo` | 2954 | 0.62509 [0.6089, 0.6422] | 0.21700 | 0.1255 | 0.0416 | 0.7096 | +0.04588 [0.0370, 0.0546] | +0.03476 | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |
| `baseline_logistic` | 2954 | 0.61139 [0.5966, 0.6264] | 0.21150 | 0.1477 | 0.0187 | 0.7219 | +0.03218 [0.0245, 0.0396] | +0.02106 | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |

## NHL (Dataset rows=5837, Open Odds=4516, Close Odds=5837)
| Model | N | Log-Loss (95% CI) | Brier | BSS | ECE | ROC-AUC | ΔLL vs Close Market (95% CI) | ΔLL vs Open Market | Spread MAE (Mod vs Vegas incl. pushes) | ATS% | Total MAE (Mod vs Vegas) | O/U% |
|---|---:|---|---:|---:|---:|---:|---|---|---|---:|---|---:|
| `prod_antigravity` | 3207 | 0.66873 [0.6616, 0.6764] | 0.23816 | 0.0418 | 0.0137 | 0.6156 | +0.00173 [-0.0017, 0.0049] | -0.00134 | 2.077 vs 2.198 | 63.89% | 1.851 vs 1.870 | 52.95% |
| `current_claude` | 3207 | 0.66951 [0.6628, 0.6769] | 0.23856 | 0.0401 | 0.0183 | 0.6117 | +0.00251 [-0.0008, 0.0056] | -0.00056 | 2.080 vs 2.198 | 63.89% | 1.849 vs 1.870 | 52.95% |
| `current_openai` | 3207 | 0.66969 [0.6625, 0.6773] | 0.23864 | 0.0398 | 0.0153 | 0.6116 | +0.00268 [-0.0007, 0.0060] | -0.00038 | 2.081 vs 2.198 | 63.83% | 1.850 vs 1.870 | 52.73% |
| `current_gemini` | 3207 | 0.66968 [0.6628, 0.6771] | 0.23864 | 0.0398 | 0.0194 | 0.6110 | +0.00267 [-0.0007, 0.0059] | -0.00040 | 2.081 vs 2.198 | 63.83% | 1.849 vs 1.870 | 53.01% |
| `challenger_claude_bayes` | 3207 | 0.67740 [0.6719, 0.6835] | 0.24226 | 0.0253 | 0.0073 | 0.5918 | +0.01039 [0.0059, 0.0150] | +0.00733 | 2.104 vs 2.198 | 63.77% | 1.865 vs 1.870 | 52.82% |
| `challenger_openai_statespace` | 3207 | 0.69598 [0.6855, 0.7065] | 0.25022 | -0.0067 | 0.0698 | 0.5803 | +0.02898 [0.0215, 0.0366] | +0.02591 | 2.116 vs 2.198 | 63.17% | 1.892 vs 1.870 | 50.61% |
| `challenger_gemini_stat` | 3207 | 0.67965 [0.6740, 0.6854] | 0.24339 | 0.0207 | 0.0102 | 0.5796 | +0.01265 [0.0073, 0.0178] | +0.00958 | 2.117 vs 2.198 | 63.77% | 1.858 vs 1.870 | 53.29% |
| `challenger_gemini_mkt` | 3207 | 0.66954 [0.6622, 0.6774] | 0.23848 | 0.0405 | 0.0242 | 0.6178 | +0.00254 [-0.0008, 0.0057] | -0.00053 | 2.085 vs 2.198 | 63.74% | 1.858 vs 1.870 | 53.23% |
| `baseline_home_rate` | 3207 | 0.69038 [0.6879, 0.6928] | 0.24862 | -0.0003 | 0.0008 | 0.4866 | +0.02337 [0.0161, 0.0298] | +0.02031 | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |
| `baseline_elo` | 3207 | 0.68203 [0.6733, 0.6905] | 0.24435 | 0.0168 | 0.0398 | 0.5865 | +0.01502 [0.0103, 0.0197] | +0.01196 | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |
| `baseline_logistic` | 3207 | 0.67945 [0.6719, 0.6869] | 0.24321 | 0.0215 | 0.0234 | 0.5856 | +0.01245 [0.0082, 0.0166] | +0.00938 | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |

## NCAAB (Dataset rows=13781, Open Odds=13118, Close Odds=13047)
| Model | N | Log-Loss (95% CI) | Brier | BSS | ECE | ROC-AUC | ΔLL vs Close Market (95% CI) | ΔLL vs Open Market | Spread MAE (Mod vs Vegas incl. pushes) | ATS% | Total MAE (Mod vs Vegas) | O/U% |
|---|---:|---|---:|---:|---:|---:|---|---|---|---:|---|---:|
| `prod_antigravity` | 7533 | 0.51050 [0.4938, 0.5255] | 0.17318 | 0.2409 | 0.0195 | 0.7946 | +0.00808 [0.0052, 0.0119] | +0.00445 | 9.168 vs 9.020 | 51.47% | 13.614 vs 13.273 | 49.53% |
| `current_gemini` | 7533 | 0.51684 [0.5003, 0.5318] | 0.17554 | 0.2306 | 0.0204 | 0.7875 | +0.01488 [0.0113, 0.0194] | +0.01125 | 9.317 vs 9.020 | 51.02% | 13.632 vs 13.273 | 49.94% |
| `challenger_claude_bayes` | 7533 | 0.57273 [0.5609, 0.5837] | 0.19532 | 0.1439 | 0.0637 | 0.7425 | +0.06487 [0.0561, 0.0744] | +0.06144 | 10.494 vs 9.020 | 50.80% | 13.972 vs 13.273 | 50.06% |
| `challenger_openai_statespace` | 7533 | 0.52847 [0.5141, 0.5419] | 0.17955 | 0.2130 | 0.0182 | 0.7762 | +0.02652 [0.0216, 0.0332] | +0.02292 | 9.601 vs 9.020 | 50.01% | 13.712 vs 13.273 | 49.93% |
| `challenger_gemini_stat` | 7533 | 0.55717 [0.5450, 0.5697] | 0.18951 | 0.1694 | 0.0276 | 0.7495 | +0.05349 [0.0454, 0.0635] | +0.04994 | 10.272 vs 9.020 | 50.80% | 13.922 vs 13.273 | 49.76% |
| `challenger_gemini_mkt` | 7533 | 0.51045 [0.4935, 0.5259] | 0.17234 | 0.2446 | 0.0120 | 0.7954 | +0.00364 [0.0010, 0.0066] | +0.00000 | 9.164 vs 9.020 | 50.38% | 13.539 vs 13.273 | 48.56% |
| `baseline_home_rate` | 7533 | 0.64894 [0.6383, 0.6595] | 0.22822 | -0.0003 | 0.0035 | 0.4986 | +0.13346 [0.1231, 0.1440] | +0.13018 | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |
| `baseline_elo` | 7533 | 0.57435 [0.5625, 0.5845] | 0.19604 | 0.1408 | 0.0274 | 0.7260 | +0.06667 [0.0581, 0.0765] | +0.06326 | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |
| `baseline_logistic` | 7533 | 0.55025 [0.5370, 0.5642] | 0.18727 | 0.1792 | 0.0299 | 0.7551 | +0.04891 [0.0406, 0.0603] | +0.04531 | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |

## NCAAF (Dataset rows=4573, Open Odds=2989, Close Odds=4251)
| Model | N | Log-Loss (95% CI) | Brier | BSS | ECE | ROC-AUC | ΔLL vs Close Market (95% CI) | ΔLL vs Open Market | Spread MAE (Mod vs Vegas incl. pushes) | ATS% | Total MAE (Mod vs Vegas) | O/U% |
|---|---:|---|---:|---:|---:|---:|---|---|---|---:|---|---:|
| `prod_antigravity` | 2420 | 0.51706 [0.4888, 0.5433] | 0.17436 | 0.2601 | 0.0158 | 0.8024 | +0.01863 [0.0098, 0.0281] | +0.01476 | 12.379 vs 11.809 | 49.94% | 12.789 vs 12.483 | 51.07% |
| `current_claude` | 2420 | 0.51811 [0.4897, 0.5433] | 0.17486 | 0.2580 | 0.0152 | 0.8013 | +0.01956 [0.0114, 0.0279] | +0.01569 | 12.695 vs 11.809 | 49.77% | 12.787 vs 12.483 | 51.32% |
| `current_openai` | 2420 | 0.51812 [0.4905, 0.5431] | 0.17482 | 0.2581 | 0.0125 | 0.8014 | +0.01938 [0.0116, 0.0274] | +0.01551 | 12.668 vs 11.809 | 50.10% | 12.784 vs 12.483 | 51.12% |
| `current_gemini` | 2420 | 0.51768 [0.4894, 0.5432] | 0.17468 | 0.2587 | 0.0115 | 0.8017 | +0.01909 [0.0110, 0.0275] | +0.01522 | 12.663 vs 11.809 | 49.65% | 12.787 vs 12.483 | 51.36% |
| `challenger_claude_bayes` | 2420 | 0.60060 [0.5775, 0.6217] | 0.20794 | 0.1176 | 0.0773 | 0.7320 | +0.09299 [0.0753, 0.1133] | +0.08936 | 15.262 vs 11.809 | 50.23% | 12.902 vs 12.483 | 49.96% |
| `challenger_openai_statespace` | 2420 | 0.54005 [0.5190, 0.5602] | 0.18217 | 0.2269 | 0.0477 | 0.7887 | +0.03685 [0.0246, 0.0505] | +0.03307 | 13.252 vs 11.809 | 50.60% | 12.969 vs 12.483 | 50.08% |
| `challenger_gemini_stat` | 2420 | 0.57159 [0.5530, 0.5887] | 0.19503 | 0.1723 | 0.0371 | 0.7518 | +0.06695 [0.0516, 0.0840] | +0.06323 | 14.010 vs 11.809 | 50.56% | 12.839 vs 12.483 | 50.58% |
| `challenger_gemini_mkt` | 2420 | 0.51404 [0.4880, 0.5401] | 0.17213 | 0.2695 | 0.0276 | 0.8094 | +0.00587 [0.0000, 0.0118] | +0.00188 | 12.043 vs 11.809 | 50.06% | 12.717 vs 12.483 | 50.12% |
| `baseline_home_rate` | 2420 | 0.66512 [0.6492, 0.6796] | 0.23609 | -0.0019 | 0.0182 | 0.4844 | +0.14941 [0.1292, 0.1697] | +0.14574 | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |
| `baseline_elo` | 2420 | 0.58622 [0.5686, 0.6016] | 0.20044 | 0.1494 | 0.0422 | 0.7350 | +0.07633 [0.0598, 0.0943] | +0.07260 | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |
| `baseline_logistic` | 2420 | 0.55088 [0.5294, 0.5697] | 0.18696 | 0.2066 | 0.0246 | 0.7702 | +0.04993 [0.0360, 0.0655] | +0.04612 | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE | UNAVAILABLE vs UNAVAILABLE | UNAVAILABLE |

