## Main grid (complete-metadata subset, 5-fold patient-grouped CV; mean ± SD over folds)


### Training fraction 10%
| Method | BACC | macro-AUC | Cancer AUC | ECE |
|---|---|---|---|---|
| MetaBlock | 0.409 ± 0.062 | 0.723 | 0.769 | 0.185 |
| FiLM | 0.394 ± 0.083 | 0.722 | 0.719 | 0.119 |
| Clinical only (LogReg) | 0.386 ± 0.068 | 0.777 | 0.792 | 0.100 |
| CAG-spatial (fixed) | 0.385 ± 0.059 | 0.700 | 0.666 | 0.105 |
| CAG (as in manuscript) | 0.385 ± 0.057 | 0.698 | 0.664 | 0.104 |
| Channel gate σ(Wg) | 0.382 ± 0.086 | 0.698 | 0.656 | 0.123 |
| Clinical only (MLP) | 0.382 ± 0.047 | 0.708 | 0.723 | 0.152 |
| Clinical only (XGBoost) | 0.377 ± 0.038 | 0.758 | 0.796 | 0.177 |
| Late concat | 0.360 ± 0.057 | 0.707 | 0.659 | 0.140 |
| Token cross-attention | 0.338 ± 0.057 | 0.663 | 0.614 | 0.103 |
| Image only | 0.333 ± 0.024 | 0.663 | 0.606 | 0.093 |

### Training fraction 25%
| Method | BACC | macro-AUC | Cancer AUC | ECE |
|---|---|---|---|---|
| Clinical only (MLP) | 0.465 ± 0.046 | 0.759 | 0.777 | 0.116 |
| FiLM | 0.449 ± 0.056 | 0.779 | 0.775 | 0.077 |
| CAG-spatial (fixed) | 0.445 ± 0.054 | 0.755 | 0.736 | 0.111 |
| Clinical only (LogReg) | 0.438 ± 0.067 | 0.783 | 0.799 | 0.142 |
| CAG (as in manuscript) | 0.436 ± 0.036 | 0.749 | 0.721 | 0.102 |
| Late concat | 0.433 ± 0.040 | 0.739 | 0.739 | 0.126 |
| MetaBlock | 0.431 ± 0.039 | 0.764 | 0.810 | 0.174 |
| Channel gate σ(Wg) | 0.410 ± 0.060 | 0.740 | 0.728 | 0.117 |
| Clinical only (XGBoost) | 0.375 ± 0.032 | 0.796 | 0.818 | 0.178 |
| Image only | 0.365 ± 0.030 | 0.687 | 0.639 | 0.096 |
| Token cross-attention | 0.358 ± 0.025 | 0.709 | 0.654 | 0.102 |

### Training fraction 100%
| Method | BACC | macro-AUC | Cancer AUC | ECE |
|---|---|---|---|---|
| MetaBlock | 0.617 ± 0.046 | 0.844 | 0.855 | 0.107 |
| CAG (as in manuscript) | 0.614 ± 0.060 | 0.860 | 0.859 | 0.111 |
| CAG-spatial (fixed) | 0.612 ± 0.056 | 0.852 | 0.847 | 0.112 |
| FiLM | 0.611 ± 0.044 | 0.853 | 0.853 | 0.114 |
| Late concat | 0.596 ± 0.066 | 0.854 | 0.852 | 0.119 |
| Channel gate σ(Wg) | 0.587 ± 0.044 | 0.855 | 0.856 | 0.103 |
| Clinical only (LogReg) | 0.584 ± 0.066 | 0.854 | 0.840 | 0.111 |
| Clinical only (MLP) | 0.573 ± 0.012 | 0.834 | 0.831 | 0.099 |
| Token cross-attention | 0.536 ± 0.033 | 0.820 | 0.803 | 0.088 |
| Clinical only (XGBoost) | 0.518 ± 0.030 | 0.853 | 0.856 | 0.108 |
| Image only | 0.461 ± 0.060 | 0.797 | 0.728 | 0.099 |

## Paired bootstrap (pooled out-of-fold predictions, resampled over samples)
| Comparison | ΔBACC [95% CI] | ΔCancer-AUC [95% CI] |
|---|---|---|
| [100%] Late concat − Image only | +0.137 [+0.101, +0.176] | +0.125 [+0.100, +0.150] |
| [100%] FiLM − Image only | +0.152 [+0.108, +0.195] | +0.130 [+0.100, +0.158] |
| [100%] MetaBlock − Image only | +0.157 [+0.111, +0.203] | +0.127 [+0.094, +0.159] |
| [100%] Channel gate σ(Wg) − Image only | +0.127 [+0.084, +0.168] | +0.128 [+0.100, +0.155] |
| [100%] CAG (as in manuscript) − Image only | +0.155 [+0.113, +0.196] | +0.135 [+0.106, +0.162] |
| [100%] CAG-spatial (fixed) − Image only | +0.152 [+0.109, +0.193] | +0.127 [+0.098, +0.154] |
| [100%] Token cross-attention − Image only | +0.077 [+0.039, +0.112] | +0.087 [+0.065, +0.110] |
| [100%] Late concat − Clinical only (MLP) | +0.024 [-0.019, +0.066] | +0.019 [-0.001, +0.040] |
| [100%] FiLM − Clinical only (MLP) | +0.039 [-0.000, +0.079] | +0.023 [+0.003, +0.044] |
| [100%] MetaBlock − Clinical only (MLP) | +0.044 [+0.009, +0.079] | +0.020 [+0.006, +0.037] |
| [100%] Channel gate σ(Wg) − Clinical only (MLP) | +0.014 [-0.025, +0.053] | +0.021 [+0.001, +0.042] |
| [100%] CAG (as in manuscript) − Clinical only (MLP) | +0.042 [+0.003, +0.081] | +0.029 [+0.009, +0.049] |
| [100%] CAG-spatial (fixed) − Clinical only (MLP) | +0.039 [-0.001, +0.075] | +0.020 [-0.001, +0.042] |
| [100%] Token cross-attention − Clinical only (MLP) | -0.037 [-0.085, +0.008] | -0.020 [-0.047, +0.008] |
| [100%] FiLM − Late concat | +0.015 [-0.021, +0.047] | +0.004 [-0.013, +0.020] |
| [100%] MetaBlock − Late concat | +0.020 [-0.021, +0.060] | +0.002 [-0.020, +0.023] |
| [100%] CAG (as in manuscript) − Late concat | +0.018 [-0.013, +0.047] | +0.010 [-0.006, +0.025] |
| [100%] CAG-spatial (fixed) − Late concat | +0.015 [-0.021, +0.049] | +0.002 [-0.015, +0.018] |
| [100%] Token cross-attention − Late concat | -0.061 [-0.102, -0.024] | -0.039 [-0.061, -0.019] |
| [10%] Late concat − Image only | +0.027 [+0.000, +0.054] | +0.052 [+0.033, +0.068] |
| [10%] FiLM − Image only | +0.060 [+0.026, +0.094] | +0.111 [+0.089, +0.135] |
| [10%] MetaBlock − Image only | +0.075 [+0.033, +0.118] | +0.163 [+0.124, +0.201] |
| [10%] Channel gate σ(Wg) − Image only | +0.049 [+0.020, +0.078] | +0.047 [+0.031, +0.063] |
| [10%] CAG (as in manuscript) − Image only | +0.052 [+0.022, +0.082] | +0.052 [+0.035, +0.068] |
| [10%] CAG-spatial (fixed) − Image only | +0.053 [+0.024, +0.083] | +0.054 [+0.038, +0.071] |
| [10%] Token cross-attention − Image only | +0.004 [-0.027, +0.035] | +0.008 [-0.007, +0.022] |
| [10%] Late concat − Clinical only (MLP) | -0.022 [-0.075, +0.035] | -0.075 [-0.116, -0.034] |
| [10%] FiLM − Clinical only (MLP) | +0.011 [-0.040, +0.065] | -0.015 [-0.050, +0.026] |
| [10%] MetaBlock − Clinical only (MLP) | +0.026 [-0.019, +0.076] | +0.037 [+0.005, +0.070] |
| [10%] Channel gate σ(Wg) − Clinical only (MLP) | +0.000 [-0.053, +0.052] | -0.079 [-0.122, -0.035] |
| [10%] CAG (as in manuscript) − Clinical only (MLP) | +0.003 [-0.051, +0.056] | -0.074 [-0.116, -0.032] |
| [10%] CAG-spatial (fixed) − Clinical only (MLP) | +0.004 [-0.049, +0.055] | -0.072 [-0.113, -0.029] |
| [10%] Token cross-attention − Clinical only (MLP) | -0.045 [-0.094, +0.006] | -0.118 [-0.161, -0.074] |
| [10%] FiLM − Late concat | +0.033 [+0.002, +0.067] | +0.060 [+0.040, +0.079] |
| [10%] MetaBlock − Late concat | +0.048 [+0.006, +0.087] | +0.111 [+0.078, +0.145] |
| [10%] CAG (as in manuscript) − Late concat | +0.025 [-0.004, +0.056] | +0.000 [-0.017, +0.018] |
| [10%] CAG-spatial (fixed) − Late concat | +0.026 [-0.003, +0.059] | +0.003 [-0.014, +0.020] |
| [10%] Token cross-attention − Late concat | -0.023 [-0.055, +0.012] | -0.043 [-0.063, -0.025] |

## Shuffled-guide control (clinical rows permuted across patients; 100%)
| Method | BACC true guide | BACC shuffled | Cancer-AUC true | Cancer-AUC shuffled |
|---|---|---|---|---|
| Image only (reference) | 0.461 | — | 0.728 | — |
| CAG-spatial (fixed) | 0.612 | 0.462 | 0.847 | 0.731 |
| Late concat | 0.596 | 0.488 | 0.852 | 0.746 |
| FiLM | 0.611 | 0.454 | 0.853 | 0.718 |
| Token cross-attention | 0.536 | 0.469 | 0.803 | 0.741 |

## Missingness confound (all 2,298 rows, 100%)
| Model | BACC | Cancer AUC |
|---|---|---|
| clin_logreg | 0.655 | 0.945 |
| clin_logreg_missingonly | 0.331 | 0.877 |
| clin_xgb | 0.619 | 0.953 |
| clin_xgb_missingonly | 0.334 | 0.875 |
| CAG-spatial (fixed) (all rows, missing flags included) | 0.715 | 0.949 |
| Late concat (all rows, missing flags included) | 0.714 | 0.956 |
| Image only (all rows, missing flags included) | 0.586 | 0.870 |