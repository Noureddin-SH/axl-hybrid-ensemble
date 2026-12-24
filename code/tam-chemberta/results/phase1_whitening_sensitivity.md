# Phase 1: whitening sensitivity, adjudicating the gate-1 conflict

Step 03 found gate 1 failing on raw and centred cosine but passing under full PCA whitening. PCA whitening divides each component by sqrt(eigenvalue), so with 384 dimensions estimated from 3,320 samples it can amplify noise directions enormously. This sweeps the number of retained components to separate a real effect from that artifact.

## Variance spectrum

- components for 95% of variance: **52** of 384
- components for 99% of variance: **103** of 384
- largest eigenvalue 3.797, smallest 6.935e-17, condition number 5.48e+16

Morgan baseline percentiles: B-series 0.27, f-series 0.50.

## Gate 1 versus components retained

| k | whitened B pct | whitened gate | projected-only B pct |
|---|---|---|---|
| 2 | 6.13 | FAIL | 3.61 |
| 4 | 22.35 | PASS | 20.14 |
| 8 | 18.98 | PASS | 21.10 |
| 16 | 1.27 | FAIL | 10.02 |
| 32 | 0.75 | FAIL | 6.04 |
| 52 | 0.42 | FAIL | 3.99 |
| 64 | 0.23 | FAIL | 3.36 |
| 96 | 0.47 | FAIL | 2.98 |
| 103 | 0.71 | FAIL | 2.92 |
| 128 | 0.57 | FAIL | 2.74 |
| 192 | 10.24 | FAIL | 2.59 |
| 256 | 23.63 | PASS | 2.52 |
| 320 | 31.27 | PASS | 2.50 |
| 384 | 32.76 | PASS | 2.50 |

## Verdict

Whitened gate 1 passes at k = [4, 8, 256, 320, 384]. Decisive regime: k95=52, k99=103.

The effect is an **artifact**. Gate 1 fails throughout the well-conditioned regime; the passes sit at the two extremes. At k <= 8 almost all structure is discarded and the f-series lifts too, so nothing B-specific is happening. At k >= 256 whitening is dividing by eigenvalues near 1e-17, which is numerical noise, not chemistry. Gate 1 stands as a **FAIL** and phase 2 carries the weight.

