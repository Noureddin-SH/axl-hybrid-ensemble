# Phase 3 arm 3A: control ensemble (pIC50 track)

Hero model rebuilt in `code/tam-chemberta/` with full determinism, 3 seeds x 2 regimes. Master `axl_master_isomeric_clean.csv`. Wall time 720.5 minutes.

Every later arm is measured against this, on the same splits and seeds.

## Per regime, mean +/- population std over seeds

| regime | R2 | RMSE | MAE | ROC AUC | w XGB | w GAT |
|---|---|---|---|---|---|---|
| random | 0.8101 +/- 0.0361 | 0.4741 +/- 0.0466 | 0.3263 | 0.939 +/- 0.002 | 0.701 | 0.300 |
| scaffold | 0.7722 +/- 0.0390 | 0.5237 +/- 0.0447 | 0.3807 | 0.940 +/- 0.013 | 0.652 | 0.349 |

## Per seed

| regime | seed | R2 | RMSE | ROC AUC | w XGB | w GAT | GAT epochs | minutes |
|---|---|---|---|---|---|---|---|---|
| random | 42 | 0.8255 | 0.4519 | 0.938 | 0.703 | 0.298 | 129 | 125.3 |
| random | 79 | 0.8446 | 0.4316 | 0.939 | 0.749 | 0.251 | 105 | 121.7 |
| random | 137 | 0.7602 | 0.5389 | 0.941 | 0.651 | 0.351 | 112 | 124.5 |
| scaffold | 42 | 0.7401 | 0.5217 | 0.935 | 0.632 | 0.369 | 98 | 123.0 |
| scaffold | 79 | 0.8271 | 0.4700 | 0.958 | 0.632 | 0.369 | 119 | 123.7 |
| scaffold | 137 | 0.7493 | 0.5794 | 0.928 | 0.691 | 0.310 | 89 | 102.3 |

## Determinism

`torch.use_deterministic_algorithms(True)` with `warn_only=False`, plus `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Verified 2026-08-25 on real GAT training: it neither raises nor needs the warn-only escape, and two identical runs gave bit-identical losses (max abs difference 0.0e+00).

This closes the reproducibility defect the project notes, where the GAT branch moved predictions by up to 1.04 at a fixed seed. Re-running this script should now reproduce the table above exactly.

