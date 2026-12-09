# paired bootstrap primary comparisons: paired bootstrap 95% CI + Holm within family

## vis (8 tests in the family)

| A vs B | seeds | endpoint | A | B | Δ | 95% CI (hierarchical) | p | p_Holm | 95% CI (image only) |
|---|---|---|---|---|---|---|---|---|---|
| y26s_dshp_nop5_w vs y26s | 3/3 | AP | 20.87 | 18.38 | +2.49 | [+2.11, +2.88] | 0.000 | 0.000 | [+2.22, +2.78] |
| y26s_dshp_nop5_w vs y26s | 3/3 | NA_AP_tiny | 9.23 | 6.45 | +2.78 | [+1.91, +3.76] | 0.000 | 0.000 | [+2.06, +3.57] |
| y26s_dshp_nop5_w vs y26s_dshp_nop5_w_rand | 3/3 | AP | 20.87 | 19.95 | +0.92 | [+0.60, +1.24] | 0.000 | 0.000 | [+0.72, +1.12] |
| y26s_dshp_nop5_w vs y26s_dshp_nop5_w_rand | 3/3 | NA_AP_tiny | 9.23 | 7.67 | +1.56 | [+0.89, +2.34] | 0.000 | 0.000 | [+1.11, +2.11] |
| y26s_dshp_nop5_w vs y26s_p2nop5 | 3/3 | AP | 20.87 | 19.99 | +0.88 | [+0.60, +1.18] | 0.000 | 0.000 | [+0.70, +1.08] |
| y26s_dshp_nop5_w vs y26s_p2nop5 | 3/3 | NA_AP_tiny | 9.23 | 7.96 | +1.27 | [+0.43, +2.15] | 0.004 | 0.012 | [+0.77, +1.83] |
| y26s_dshp_nop5_w vs y26s_dshp_nop5_w_dense | 3/3 | AP | 20.87 | 21.04 | -0.17 | [-0.49, +0.13] | 0.230 | 0.460 | [-0.34, -0.00] |
| y26s_dshp_nop5_w vs y26s_dshp_nop5_w_dense | 3/3 | NA_AP_tiny | 9.23 | 9.12 | +0.11 | [-0.53, +0.85] | 0.688 | 0.688 | [-0.25, +0.58] |

## aitod (2 tests in the family)

| A vs B | seeds | endpoint | A | B | Δ | 95% CI (hierarchical) | p | p_Holm | 95% CI (image only) |
|---|---|---|---|---|---|---|---|---|---|
| y26s_dshp_nop5_w vs y26s | 3/3 | AP | 27.72 | 28.02 | -0.30 | [-1.02, +0.33] | 0.392 | 0.784 | [-0.65, +0.04] |
| y26s_dshp_nop5_w vs y26s | 3/3 | NA_AP_tiny | 36.51 | 36.45 | +0.07 | [-1.20, +1.33] | 0.858 | 0.858 | [-0.68, +0.94] |

## tt100k (4 tests in the family)

| A vs B | seeds | endpoint | A | B | Δ | 95% CI (hierarchical) | p | p_Holm | 95% CI (image only) |
|---|---|---|---|---|---|---|---|---|---|
| y26s_dshp_nop5_w vs y26s | 3/3 | AP | 68.27 | 66.04 | +2.23 | [+1.36, +3.15] | 0.000 | 0.000 | [+1.68, +2.80] |
| y26s_dshp_nop5_w vs y26s | 3/3 | NA_AP_tiny | 67.43 | 66.97 | +0.46 | [-2.74, +3.93] | 0.733 | 0.733 | [-1.61, +2.84] |
| y26s_dshp_nop5_w vs y26s_p2nop5 | 3/3 | AP | 68.27 | 66.38 | +1.89 | [+1.14, +2.71] | 0.000 | 0.000 | [+1.39, +2.39] |
| y26s_dshp_nop5_w vs y26s_p2nop5 | 3/3 | NA_AP_tiny | 67.43 | 61.57 | +5.86 | [+2.85, +7.98] | 0.000 | 0.000 | [+3.49, +7.41] |
