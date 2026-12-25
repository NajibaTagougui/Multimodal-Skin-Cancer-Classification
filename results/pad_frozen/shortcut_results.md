## A. Shortcut audit — natural PAD-UFES-20 (2,298 images, 5-fold patient-grouped CV, mean ± SD)

| Method | Training | Cancer AUC natural | complete-case | label-indep. masking | all history hidden | Flip rate | ΔP(cancer) cancer / benign when history hidden |
|---|---|---|---|---|---|---|---|
| Image only | standard | 0.878 ± 0.018 | 0.791 ± 0.039 | 0.791 ± 0.039 | 0.791 ± 0.039 | 0.000 ± 0.000 | +0.000 / +0.000 |
| Clinical only | standard | 0.947 ± 0.013 | 0.838 ± 0.045 | 0.682 ± 0.071 | 0.772 ± 0.047 | 0.983 ± 0.015 | -0.607 / -0.462 |
| Clinical only | LBMA | 0.891 ± 0.017 | 0.833 ± 0.038 | 0.828 ± 0.040 | 0.830 ± 0.040 | 0.046 ± 0.028 | +0.054 / +0.025 |
| Late concat | standard | 0.959 ± 0.010 | 0.880 ± 0.034 | 0.768 ± 0.054 | 0.842 ± 0.038 | 0.732 ± 0.104 | -0.453 / -0.328 |
| Late concat | LBMA | 0.936 ± 0.016 | 0.876 ± 0.038 | 0.872 ± 0.048 | 0.875 ± 0.048 | 0.013 ± 0.009 | +0.050 / +0.040 |
| FiLM | standard | 0.951 ± 0.016 | 0.857 ± 0.050 | 0.751 ± 0.059 | 0.804 ± 0.041 | 0.852 ± 0.109 | -0.507 / -0.323 |
| FiLM | LBMA | 0.938 ± 0.015 | 0.863 ± 0.051 | 0.863 ± 0.052 | 0.865 ± 0.055 | 0.044 ± 0.021 | +0.018 / -0.010 |
| MetaBlock | standard | 0.954 ± 0.010 | 0.866 ± 0.022 | 0.745 ± 0.038 | 0.794 ± 0.023 | 0.843 ± 0.085 | -0.517 / -0.354 |
| MetaBlock | LBMA | 0.925 ± 0.017 | 0.846 ± 0.044 | 0.847 ± 0.050 | 0.855 ± 0.045 | 0.048 ± 0.016 | +0.021 / -0.024 |

| Method | Training | BACC natural | BACC complete-case | BACC label-indep. masking |
|---|---|---|---|---|
| Image only | standard | 0.609 ± 0.052 | 0.568 ± 0.062 | 0.568 ± 0.062 |
| Clinical only | standard | 0.643 ± 0.028 | 0.501 ± 0.048 | 0.459 ± 0.014 |
| Clinical only | LBMA | 0.633 ± 0.045 | 0.590 ± 0.044 | 0.581 ± 0.020 |
| Late concat | standard | 0.709 ± 0.023 | 0.598 ± 0.036 | 0.551 ± 0.039 |
| Late concat | LBMA | 0.677 ± 0.031 | 0.627 ± 0.054 | 0.633 ± 0.042 |
| FiLM | standard | 0.725 ± 0.021 | 0.598 ± 0.019 | 0.534 ± 0.040 |
| FiLM | LBMA | 0.679 ± 0.030 | 0.622 ± 0.055 | 0.633 ± 0.045 |
| MetaBlock | standard | 0.700 ± 0.021 | 0.575 ± 0.033 | 0.523 ± 0.064 |
| MetaBlock | LBMA | 0.645 ± 0.050 | 0.573 ± 0.050 | 0.590 ± 0.044 |

**Fold-paired difference LBMA − standard (mean [95% t-CI], n=5 folds)**

| Method | Δ natural AUC | Δ complete AUC | Δ label-indep. AUC | Δ flip rate |
|---|---|---|---|---|
| Clinical only | -0.056 [-0.062, -0.049] | -0.005 [-0.022, +0.011] | +0.146 [+0.069, +0.222] | -0.937 [-0.979, -0.895] |
| Late concat | -0.023 [-0.032, -0.015] | -0.003 [-0.014, +0.007] | +0.104 [+0.030, +0.178] | -0.719 [-0.859, -0.579] |
| FiLM | -0.014 [-0.020, -0.007] | +0.006 [-0.010, +0.023] | +0.113 [+0.043, +0.182] | -0.809 [-0.942, -0.675] |
| MetaBlock | -0.029 [-0.039, -0.018] | -0.020 [-0.052, +0.012] | +0.102 [+0.011, +0.193] | -0.795 [-0.909, -0.681] |

## B. Controlled label-dependent missingness (complete subset; benign rows' history hidden with prob s in training only; FiLM)

| s | Training | Cancer AUC complete test | label-indep. masking | all history hidden | Flip rate | BACC complete |
|---|---|---|---|---|---|---|
| 0.00 | LBMA | 0.866 | 0.848 | 0.823 | 0.148 | 0.607 |
| 0.00 | standard | 0.859 | 0.856 | 0.841 | 0.081 | 0.602 |
| 0.25 | LBMA | 0.850 | 0.839 | 0.841 | 0.095 | 0.600 |
| 0.25 | standard | 0.857 | 0.756 | 0.840 | 0.920 | 0.608 |
| 0.50 | LBMA | 0.852 | 0.850 | 0.852 | 0.111 | 0.595 |
| 0.50 | standard | 0.846 | 0.723 | 0.837 | 0.978 | 0.600 |
| 0.75 | LBMA | 0.851 | 0.853 | 0.865 | 0.098 | 0.574 |
| 0.75 | standard | 0.813 | 0.658 | 0.773 | 0.996 | 0.535 |
| 1.00 | LBMA | 0.790 | 0.799 | 0.836 | 0.127 | 0.478 |
| 1.00 | standard | 0.452 | 0.520 | 0.626 | 1.000 | 0.362 |