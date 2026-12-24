# Phase 5b: the 30 novel compounds through the TAM-family model (pIC50)

Arm 3D's six final models, **loaded not retrained**, scoring the 30 compounds phase 5 scored with the AXL-only ensemble. Every number is mean +/- population std over three seeds within a regime; the two regimes are never pooled.

## Read this first

**None of these 30 compounds has ever been synthesized or measured.** Nothing here can be scored for accuracy. The table is a prioritization, not a result, and the same applies to phase 5's AXL-only version.

**The ranking is the deliverable, the active/inactive call is not.** Arm 3C measured MCC 0.000 out of domain, so the pIC50 >= 7.0 threshold carries no signal for compounds like these.

## Controls

| control | result |
|---|---|
| rebuilt augmented training set matches arm 3D's recorded `n_train` | pass, all 6 |
| **loaded GAT reproduces arm 3D's cached test predictions** | pass, all 6 |
| end-to-end blend reproduces arm 3D's recorded R2 | pass, all 6 |
| all 30 novel SMILES build graphs | pass, 30 of 30 |

The second is load-bearing: it shows the model scoring these compounds is the one arm 3D trained, not a lookalike.

## Did the extra data bring the compounds any closer?

| | max Tanimoto to training |
|---|---|
| against AXL-only (4902 rows minus TAM) | median 0.2644 |
| against augmented | median 0.2767 |
| **shift** | **mean +0.0111, max +0.0989** |

Out of domain against the augmented training set: **44 of 44**. This is gate 2 restated at the level of the actual training split, and it agrees: adding the two most closely related kinases does not reach this chemistry.

## The shortlist

scaffold regime, the one arm 3C showed is the honest one. `rank AXL` is the position the same compound held in phase 5's AXL-only shortlist.

| rank | rank AXL | compound | series | TAM pIC50 | AXL pIC50 | shift | maxT |
|---|---|---|---|---|---|---|---|
| 1 | 3 | Br-10 | R | 6.865 +/- 0.003 | 6.455 | +0.410 | 0.219 |
| 2 | 7 | Br-11 | R | 6.662 +/- 0.163 | 6.334 | +0.328 | 0.214 |
| 3 | 2 | Br-7 | R | 6.619 +/- 0.098 | 6.486 | +0.133 | 0.260 |
| 4 | 4 | Br-9 | R | 6.594 +/- 0.117 | 6.417 | +0.177 | 0.245 |
| 5 | 6 | Br-8 | R | 6.578 +/- 0.153 | 6.344 | +0.234 | 0.238 |
| 6 | 1 | Br-12 | R | 6.574 +/- 0.122 | 6.620 | -0.046 | 0.222 |
| 7 | 13 | Br-5 | R | 6.486 +/- 0.086 | 6.049 | +0.437 | 0.223 |
| 8 | 10 | Br-6 | R | 6.432 +/- 0.068 | 6.112 | +0.321 | 0.235 |
| 9 | 8 | Br-3 | R | 6.387 +/- 0.035 | 6.210 | +0.177 | 0.220 |
| 10 | 5 | Br-4 | R | 6.363 +/- 0.126 | 6.383 | -0.021 | 0.228 |
| 11 | 15 | Br-2 | R | 6.121 +/- 0.147 | 5.916 | +0.205 | 0.204 |
| 12 | 12 | B4 | B | 6.116 +/- 0.163 | 6.061 | +0.055 | 0.297 |
| 13 | 18 | 21f | f | 6.081 +/- 0.061 | 5.780 | +0.301 | 0.289 |
| 14 | 11 | Start 0 (B-series) | S | 5.993 +/- 0.073 | 6.087 | -0.094 | 0.253 |
| 15 | 17 | Start 1 (B-series) | S | 5.990 +/- 0.176 | 5.864 | +0.127 | 0.213 |
| 16 | 26 | 12f | f | 5.857 +/- 0.074 | 5.492 | +0.365 | 0.324 |
| 17 | 19 | B8 | B | 5.829 +/- 0.118 | 5.730 | +0.100 | 0.263 |
| 18 | 24 | 22f | f | 5.816 +/- 0.073 | 5.585 | +0.231 | 0.329 |
| 19 | 23 | B6 | B | 5.769 +/- 0.117 | 5.643 | +0.126 | 0.255 |
| 20 | 9 | B3 | B | 5.733 +/- 0.132 | 6.127 | -0.394 | 0.254 |
| 21 | 22 | 13f | f | 5.731 +/- 0.072 | 5.673 | +0.059 | 0.364 |
| 22 | 14 | B2 | B | 5.702 +/- 0.145 | 5.944 | -0.242 | 0.240 |
| 23 | 20 | 4f | f | 5.656 +/- 0.095 | 5.721 | -0.065 | 0.296 |
| 24 | 21 | B5 | B | 5.651 +/- 0.132 | 5.673 | -0.022 | 0.238 |
| 25 | 25 | B7 | B | 5.634 +/- 0.113 | 5.525 | +0.109 | 0.255 |
| 26 | 27 | 3f | f | 5.539 +/- 0.120 | 5.491 | +0.049 | 0.306 |
| 27 | 16 | B1 | B | 5.501 +/- 0.112 | 5.909 | -0.408 | 0.260 |
| 28 | 28 | 17f | f | 5.468 +/- 0.100 | 5.363 | +0.105 | 0.342 |
| 29 | 29 | Br-1 | R | 5.430 +/- 0.196 | 5.137 | +0.293 | 0.175 |
| 30 | 30 | 5f | f | 5.308 +/- 0.067 | 5.114 | +0.194 | 0.378 |
| 31 | 38 | 14f | f | 5.272 +/- 0.103 | 4.921 | +0.351 | 0.298 |
| 32 | 31 | 16f | f | 5.204 +/- 0.055 | 5.110 | +0.094 | 0.273 |
| 33 | 33 | 15f | f | 5.168 +/- 0.034 | 5.050 | +0.118 | 0.319 |
| 34 | 34 | 19f | f | 5.139 +/- 0.040 | 4.989 | +0.151 | 0.287 |
| 35 | 37 | 20f | f | 5.138 +/- 0.052 | 4.940 | +0.198 | 0.295 |
| 36 | 32 | 1f | f | 5.066 +/- 0.048 | 5.055 | +0.011 | 0.310 |
| 37 | 41 | 6f | f | 5.056 +/- 0.100 | 4.762 | +0.294 | 0.339 |
| 38 | 39 | 7f | f | 5.018 +/- 0.077 | 4.852 | +0.166 | 0.297 |
| 39 | 35 | 18f | f | 4.976 +/- 0.071 | 4.979 | -0.003 | 0.280 |
| 40 | 43 | 11f | f | 4.947 +/- 0.125 | 4.714 | +0.233 | 0.357 |
| 41 | 44 | 8f | f | 4.930 +/- 0.140 | 4.615 | +0.315 | 0.338 |
| 42 | 42 | 2f | f | 4.911 +/- 0.149 | 4.749 | +0.162 | 0.382 |
| 43 | 40 | 9f | f | 4.905 +/- 0.090 | 4.808 | +0.096 | 0.321 |
| 44 | 36 | 10f | f | 4.895 +/- 0.164 | 4.970 | -0.075 | 0.310 |

## Does family training change what the model says?

- prediction shift, TAM minus AXL: **mean +0.122**, range -0.408 to +0.437
- rank agreement with the AXL-only shortlist: **Spearman rho +0.940**
- predicted active: **2 of 264** compound-seed-regime cases

Read alongside arm 3D, which found family training changes AXL accuracy by less than seed noise (scaffold -0.0094 +/- 0.0200, random -0.0050 +/- 0.0095), and gate 2, which found it moves these compounds' similarity by 0.0002. A large change here would have been surprising rather than encouraging.

## What this does and does not support

Supported: that the conclusion about these compounds is **not an artifact of the training set being AXL-only**. Two differently trained ensembles, one with 1.64x the data from the two most closely related kinases, place them in the same position.

Not supported: any claim that a specific compound is active or inactive, any quoted potency, or any distinction between compounds whose intervals overlap. Arm 3B's honest interval at the documented 0.40 boundary is about +/- 1.66, roughly a factor of 2,000 in IC50.

## Files

- `results/phase5b_tam_novel_predictions_pIC50_br.csv` one row per compound per configuration
- `results/phase5b_tam_novel_shortlist_pIC50_br.csv` the ranked shortlist with the AXL-only comparison
- `figures/phase5b_tam_novel_pIC50_br.png` shortlist, prediction agreement, domain shift

