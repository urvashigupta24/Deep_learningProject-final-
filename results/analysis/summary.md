# Results summary

Config selection: best mean validation accuracy over seeds. Test numbers are mean +/- std (ddof=1) over 3 seeds.

| Fraction | Method | n_train | lr | wd | Test acc (%) | Macro-F1 (%) |
|---|---|---|---|---|---|---|
| 10% | Full fine-tuning | 295 | 3.63e-04 | 3.28e-04 | 71.99 +/- 0.90 | 71.44 +/- 0.91 |
| 10% | Linear probe | 295 | 1.75e-02 | 9.75e-02 | 83.70 +/- 1.29 | 83.44 +/- 1.31 |
| 25% | Full fine-tuning | 735 | 1.75e-04 | 3.66e-03 | 83.26 +/- 0.18 | 82.95 +/- 0.19 |
| 25% | Linear probe | 735 | 1.75e-02 | 9.75e-02 | 87.45 +/- 0.77 | 87.23 +/- 0.73 |
| 100% | Full fine-tuning | 2944 | 1.75e-04 | 3.66e-03 | 89.61 +/- 0.16 | 89.44 +/- 0.16 |
| 100% | Linear probe | 2944 | 4.02e-02 | 1.51e+00 | 89.62 +/- 0.21 | 89.53 +/- 0.19 |

## Paired difference (fine-tuning minus probe), per-seed, 95% t-interval

| Fraction | Mean diff (pts) | 95% interval (pts) | Excludes 0? |
|---|---|---|---|
| 10% | -11.71 | [-14.70, -8.73] | yes |
| 25% | -4.20 | [-5.82, -2.58] | yes |
| 100% | -0.02 | [-0.19, +0.15] | no |

## Compute (sum of per-run wall-clock)

- Full fine-tuning: 0.72 GPU-hours
- Linear probe: 0.01 GPU-hours
- Total: 0.73 GPU-hours
