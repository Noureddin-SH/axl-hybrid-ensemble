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
| against AXL-only (4902 rows minus TAM) | median 0.2889 |
| against augmented | median 0.3019 |
| **shift** | **mean +0.0188, max +0.0989** |

Out of domain against the augmented training set: **30 of 30**. This is gate 2 restated at the level of the actual training split, and it agrees: adding the two most closely related kinases does not reach this chemistry.

## The shortlist

scaffold regime, the one arm 3C showed is the honest one. `rank AXL` is the position the same compound held in phase 5's AXL-only shortlist.

| rank | rank AXL | compound | series | TAM pIC50 | AXL pIC50 | shift | maxT |
|---|---|---|---|---|---|---|---|
| 1 | 2 | B4 | B | 6.116 +/- 0.163 | 6.061 | +0.055 | 0.297 |
| 2 | 5 | 21f | f | 6.081 +/- 0.061 | 5.780 | +0.301 | 0.289 |
| 3 | 13 | 12f | f | 5.857 +/- 0.074 | 5.492 | +0.365 | 0.324 |
| 4 | 17 | 14f | f | 5.849 +/- 0.139 | 5.277 | +0.572 | 0.370 |
| 5 | 6 | B8 | B | 5.829 +/- 0.118 | 5.730 | +0.100 | 0.263 |
| 6 | 11 | 22f | f | 5.816 +/- 0.073 | 5.585 | +0.231 | 0.329 |
| 7 | 10 | B6 | B | 5.769 +/- 0.117 | 5.643 | +0.126 | 0.255 |
| 8 | 1 | B3 | B | 5.733 +/- 0.132 | 6.127 | -0.394 | 0.254 |
| 9 | 9 | 13f | f | 5.731 +/- 0.072 | 5.673 | +0.059 | 0.364 |
| 10 | 3 | B2 | B | 5.702 +/- 0.145 | 5.944 | -0.242 | 0.240 |
| 11 | 7 | 4f | f | 5.656 +/- 0.095 | 5.721 | -0.065 | 0.296 |
| 12 | 8 | B5 | B | 5.651 +/- 0.132 | 5.673 | -0.022 | 0.238 |
| 13 | 12 | B7 | B | 5.634 +/- 0.113 | 5.525 | +0.109 | 0.255 |
| 14 | 16 | 16f | f | 5.626 +/- 0.046 | 5.300 | +0.326 | 0.295 |
| 15 | 14 | 3f | f | 5.539 +/- 0.120 | 5.491 | +0.049 | 0.306 |
| 16 | 4 | B1 | B | 5.501 +/- 0.112 | 5.909 | -0.408 | 0.260 |
| 17 | 15 | 17f | f | 5.468 +/- 0.100 | 5.363 | +0.105 | 0.342 |
| 18 | 18 | 5f | f | 5.308 +/- 0.067 | 5.114 | +0.194 | 0.378 |
| 19 | 20 | 15f | f | 5.168 +/- 0.034 | 5.050 | +0.118 | 0.319 |
| 20 | 21 | 19f | f | 5.139 +/- 0.040 | 4.989 | +0.151 | 0.287 |
| 21 | 24 | 20f | f | 5.138 +/- 0.052 | 4.940 | +0.198 | 0.295 |
| 22 | 19 | 1f | f | 5.066 +/- 0.048 | 5.055 | +0.011 | 0.310 |
| 23 | 27 | 6f | f | 5.056 +/- 0.100 | 4.762 | +0.294 | 0.339 |
| 24 | 25 | 7f | f | 5.018 +/- 0.077 | 4.852 | +0.166 | 0.297 |
| 25 | 22 | 18f | f | 4.976 +/- 0.071 | 4.979 | -0.003 | 0.280 |
| 26 | 29 | 11f | f | 4.947 +/- 0.125 | 4.714 | +0.233 | 0.357 |
| 27 | 30 | 8f | f | 4.930 +/- 0.140 | 4.615 | +0.315 | 0.338 |
| 28 | 28 | 2f | f | 4.911 +/- 0.149 | 4.749 | +0.162 | 0.382 |
| 29 | 26 | 9f | f | 4.905 +/- 0.090 | 4.808 | +0.096 | 0.321 |
| 30 | 23 | 10f | f | 4.895 +/- 0.164 | 4.970 | -0.075 | 0.310 |

## Does family training change what the model says?

- prediction shift, TAM minus AXL: **mean +0.104**, range -0.408 to +0.572
- rank agreement with the AXL-only shortlist: **Spearman rho +0.840**
- predicted active: **0 of 180** compound-seed-regime cases

Read alongside arm 3D, which found family training changes AXL accuracy by less than seed noise (scaffold -0.0094 +/- 0.0200, random -0.0050 +/- 0.0095), and gate 2, which found it moves these compounds' similarity by 0.0002. A large change here would have been surprising rather than encouraging.

## What this does and does not support

Supported: that the conclusion about these compounds is **not an artifact of the training set being AXL-only**. Two differently trained ensembles, one with 1.64x the data from the two most closely related kinases, place them in the same position.

Not supported: any claim that a specific compound is active or inactive, any quoted potency, or any distinction between compounds whose intervals overlap. Arm 3B's honest interval at the documented 0.40 boundary is about +/- 1.66, roughly a factor of 2,000 in IC50.

## Files

- `results/phase5b_tam_novel_predictions_pIC50.csv` one row per compound per configuration
- `results/phase5b_tam_novel_shortlist_pIC50.csv` the ranked shortlist with the AXL-only comparison
- `figures/phase5b_tam_novel_pIC50.png` shortlist, prediction agreement, domain shift

