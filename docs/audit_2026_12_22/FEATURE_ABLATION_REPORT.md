# Phase 7 — Feature Ablation Report (Strict Whole-Date Walk-Forward)
**Generated (UTC):** `2026-12-22T18:47:33Z`

Positive `ΔLL when dropped` means removing the feature group **worsened** OOS Log-Loss (`HELPS`). Negative `ΔLL` means removing it **improved** Log-Loss (`HURTS`).

## NFL (`nfl_v6`, N=1062, Full LL=`0.61794`, Full Brier=`0.21484`)
| Ablation (Dropped Group) | # Dropped | LL Without | ΔLL When Dropped | Brier Δ | Verdict |
|---|---:|---:|---:|---:|---|
| `no_k3_kalman` | 0 | — | — | — | N/A |
| `no_score_luck_fade` | 0 | — | — | — | N/A |
| `no_past_close_odds` | 0 | — | — | — | N/A |
| `no_elo_ridge` | 9 | 0.61945 | +0.00151 | +0.00062 | **HELPS** |
| `no_four_factors_eff` | 8 | 0.61845 | +0.00051 | +0.00029 | **HELPS** |
| `no_rest_fatigue_b2b` | 1 | 0.61813 | +0.00019 | +0.00004 | **NEUTRAL** |
| `no_hca_venue` | 2 | 0.61788 | -0.00006 | -0.00002 | **NEUTRAL** |
| `no_sport_specific_qb_goalie_weather` | 8 | 0.61920 | +0.00126 | +0.00070 | **HELPS** |
| `no_mc_blend_pure_analytical` | MC blend | 0.61730 | -0.00064 | — | HURTS |

## NBA (`nba_v8`, N=2954, Full LL=`0.59609`, Full Brier=`0.20515`)
| Ablation (Dropped Group) | # Dropped | LL Without | ΔLL When Dropped | Brier Δ | Verdict |
|---|---:|---:|---:|---:|---|
| `no_k3_kalman` | 10 | 0.59836 | +0.00227 | +0.00087 | **HELPS** |
| `no_score_luck_fade` | 2 | 0.59622 | +0.00013 | +0.00004 | **NEUTRAL** |
| `no_past_close_odds` | 0 | — | — | — | N/A |
| `no_elo_ridge` | 14 | 0.59624 | +0.00015 | +0.00007 | **NEUTRAL** |
| `no_four_factors_eff` | 21 | 0.59670 | +0.00061 | +0.00027 | **HELPS** |
| `no_rest_fatigue_b2b` | 4 | 0.59698 | +0.00089 | +0.00029 | **HELPS** |
| `no_hca_venue` | 1 | 0.59578 | -0.00031 | -0.00012 | **NEUTRAL** |
| `no_sport_specific_qb_goalie_weather` | 0 | — | — | — | N/A |
| `no_mc_blend_pure_analytical` | MC blend | 0.59687 | +0.00078 | — | HELPS |

## NHL (`nhl_v8`, N=3207, Full LL=`0.66833`, Full Brier=`0.23795`)
| Ablation (Dropped Group) | # Dropped | LL Without | ΔLL When Dropped | Brier Δ | Verdict |
|---|---:|---:|---:|---:|---|
| `no_k3_kalman` | 10 | 0.66909 | +0.00076 | +0.00038 | **HELPS** |
| `no_score_luck_fade` | 4 | 0.66885 | +0.00052 | +0.00024 | **HELPS** |
| `no_past_close_odds` | 1 | 0.66828 | -0.00005 | -0.00003 | **NEUTRAL** |
| `no_elo_ridge` | 15 | 0.66795 | -0.00038 | -0.00019 | **NEUTRAL** |
| `no_four_factors_eff` | 19 | 0.66941 | +0.00108 | +0.00049 | **HELPS** |
| `no_rest_fatigue_b2b` | 5 | 0.67015 | +0.00182 | +0.00085 | **HELPS** |
| `no_hca_venue` | 0 | — | — | — | N/A |
| `no_sport_specific_qb_goalie_weather` | 3 | 0.66871 | +0.00038 | +0.00016 | **NEUTRAL** |
| `no_mc_blend_pure_analytical` | MC blend | 0.66889 | +0.00056 | — | HELPS |

## NCAAB (`ncaab_v12`, N=7533, Full LL=`0.50981`, Full Brier=`0.17321`)
| Ablation (Dropped Group) | # Dropped | LL Without | ΔLL When Dropped | Brier Δ | Verdict |
|---|---:|---:|---:|---:|---|
| `no_k3_kalman` | 10 | 0.51594 | +0.00613 | +0.00226 | **HELPS** |
| `no_score_luck_fade` | 5 | 0.50992 | +0.00011 | +0.00001 | **NEUTRAL** |
| `no_past_close_odds` | 2 | 0.50976 | -0.00005 | +0.00000 | **NEUTRAL** |
| `no_elo_ridge` | 25 | 0.50994 | +0.00013 | +0.00014 | **NEUTRAL** |
| `no_four_factors_eff` | 35 | 0.50987 | +0.00006 | +0.00009 | **NEUTRAL** |
| `no_rest_fatigue_b2b` | 4 | 0.50968 | -0.00013 | -0.00005 | **NEUTRAL** |
| `no_hca_venue` | 4 | 0.50973 | -0.00008 | -0.00004 | **NEUTRAL** |
| `no_sport_specific_qb_goalie_weather` | 0 | — | — | — | N/A |
| `no_mc_blend_pure_analytical` | MC blend | 0.51105 | +0.00124 | — | HELPS |

## NCAAF (`ncaaf_v4`, N=2420, Full LL=`0.51727`, Full Brier=`0.17427`)
| Ablation (Dropped Group) | # Dropped | LL Without | ΔLL When Dropped | Brier Δ | Verdict |
|---|---:|---:|---:|---:|---|
| `no_k3_kalman` | 10 | 0.51765 | +0.00038 | +0.00038 | **NEUTRAL** |
| `no_score_luck_fade` | 2 | 0.51689 | -0.00038 | -0.00015 | **NEUTRAL** |
| `no_past_close_odds` | 0 | — | — | — | N/A |
| `no_elo_ridge` | 20 | 0.52018 | +0.00291 | +0.00116 | **HELPS** |
| `no_four_factors_eff` | 0 | — | — | — | N/A |
| `no_rest_fatigue_b2b` | 3 | 0.51744 | +0.00017 | +0.00001 | **NEUTRAL** |
| `no_hca_venue` | 1 | 0.51730 | +0.00003 | -0.00004 | **NEUTRAL** |
| `no_sport_specific_qb_goalie_weather` | 0 | — | — | — | N/A |
| `no_mc_blend_pure_analytical` | MC blend | 0.51711 | -0.00016 | — | NEUTRAL |

