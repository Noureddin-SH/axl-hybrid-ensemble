# Novel compound ranking for docking review (pIC50)

One row per compound. Seeds aggregated by **mean** over three seeds, population std reported alongside. The scaffold regime is the headline because arm 3C showed it is the honest one; the random regime is carried in its own columns rather than averaged in.

`consensus_pIC50` is the mean of the two models' scaffold predictions. Arm 3D measured the AXL-only and TAM-family ensembles as indistinguishable in accuracy (scaffold -0.0094 +/- 0.0200), so preferring either would be arbitrary.

## Read this before using the order

- **All 30 compounds are outside both models' applicability domain.** Max Tanimoto runs 0.238 to 0.382 against a 0.40 boundary and a training internal median of 0.853.
- **The active/inactive call carries no signal here.** Arm 3C measured MCC 0.000 out of domain. No compound is predicted active and that fact means nothing.
- **Every interval is +/- 1.63.** The whole consensus range across all 30 compounds is 1.32 pIC50, which is smaller than one compound's uncertainty. **The gaps between neighbouring ranks are not real.**
- **The order is a weak prior, not a screen.** Use it to sequence a queue, never to exclude a compound from docking.

## The ranking

| rank | compound | series | consensus pIC50 | 90% interval | AXL rank | TAM rank | spread | maxT |
|---|---|---|---|---|---|---|---|---|
| 1 | B4 | B | 6.089 | [4.46, 7.72] | 2 | 1 | 1 | 0.297 |
| 2 | 21f | f | 5.930 | [4.30, 7.56] | 5 | 2 | 3 | 0.289 |
| 3 | B3 | B | 5.930 | [4.30, 7.56] | 1 | 8 | 7 | 0.255 |
| 4 | B2 | B | 5.823 | [4.19, 7.46] | 3 | 10 | 7 | 0.240 |
| 5 | B8 | B | 5.780 | [4.15, 7.41] | 6 | 5 | 1 | 0.263 |
| 6 | B6 | B | 5.706 | [4.07, 7.34] | 10 | 7 | 3 | 0.255 |
| 7 | B1 | B | 5.705 | [4.07, 7.34] | 4 | 16 | 12 | 0.260 |
| 8 | 13f | f | 5.702 | [4.07, 7.33] | 9 | 9 | 0 | 0.364 |
| 9 | 22f | f | 5.701 | [4.07, 7.33] | 11 | 6 | 5 | 0.329 |
| 10 | 4f | f | 5.689 | [4.06, 7.32] | 7 | 11 | 4 | 0.291 |
| 11 | 12f | f | 5.675 | [4.04, 7.31] | 13 | 3 | 10 | 0.324 |
| 12 | B5 | B | 5.662 | [4.03, 7.29] | 8 | 12 | 4 | 0.238 |
| 13 | B7 | B | 5.580 | [3.95, 7.21] | 12 | 13 | 1 | 0.255 |
| 14 | 14f | f | 5.563 | [3.93, 7.20] | 17 | 4 | 13 | 0.370 |
| 15 | 3f | f | 5.515 | [3.88, 7.15] | 14 | 15 | 1 | 0.306 |
| 16 | 16f | f | 5.463 | [3.83, 7.10] | 16 | 14 | 2 | 0.295 |
| 17 | 17f | f | 5.415 | [3.78, 7.05] | 15 | 17 | 2 | 0.342 |
| 18 | 5f | f | 5.211 | [3.58, 6.84] | 18 | 18 | 0 | 0.378 |
| 19 | 15f | f | 5.109 | [3.48, 6.74] | 20 | 19 | 1 | 0.319 |
| 20 | 19f | f | 5.064 | [3.43, 6.70] | 21 | 20 | 1 | 0.284 |
| 21 | 1f | f | 5.060 | [3.43, 6.69] | 19 | 22 | 3 | 0.310 |
| 22 | 20f | f | 5.039 | [3.41, 6.67] | 24 | 21 | 3 | 0.295 |
| 23 | 18f | f | 4.977 | [3.34, 6.61] | 22 | 25 | 3 | 0.280 |
| 24 | 7f | f | 4.935 | [3.30, 6.57] | 25 | 24 | 1 | 0.297 |
| 25 | 10f | f | 4.932 | [3.30, 6.56] | 23 | 30 | 7 | 0.310 |
| 26 | 6f | f | 4.909 | [3.28, 6.54] | 27 | 23 | 4 | 0.339 |
| 27 | 9f | f | 4.856 | [3.22, 6.49] | 26 | 29 | 3 | 0.321 |
| 28 | 11f | f | 4.831 | [3.20, 6.46] | 29 | 26 | 3 | 0.357 |
| 29 | 2f | f | 4.830 | [3.20, 6.46] | 28 | 28 | 0 | 0.382 |
| 30 | 8f | f | 4.773 | [3.14, 6.41] | 30 | 27 | 3 | 0.338 |

## Where the two models disagree

`rank_spread` is how many positions apart the two models place a compound. A large spread marks an unstable rank, which is information a review list should carry.

| compound | AXL rank | TAM rank | spread | disagreement (pIC50) |
|---|---|---|---|---|
| 14f | 17 | 4 | 13 | +0.572 |
| B1 | 4 | 16 | 12 | -0.408 |
| 12f | 13 | 3 | 10 | +0.365 |

Overall rank agreement between the two models is high but not complete. Both are extrapolating with no demonstrated out-of-domain skill, so a disagreement is not evidence that either is right.

## Columns

| column | meaning |
|---|---|
| `consensus_pIC50` | mean of both models, scaffold regime. **The sort key.** |
| `lower_90`, `upper_90` | arm 3B conformal interval at 90% |
| `rank_axl`, `rank_tam` | position under each model separately |
| `rank_spread` | how far apart the two models place it |
| `model_disagreement` | TAM minus AXL prediction, signed |
| `scaffold_axl_mean`, `scaffold_axl_std` | AXL-only model, scaffold, mean +/- population std over 3 seeds |
| `scaffold_tam_mean`, `scaffold_tam_std` | TAM-family model, same |
| `random_*` | the same four numbers under the random regime |
| `maxT` | max Tanimoto to the TAM-family training set |
| `scaffold_maxT_axl` | max Tanimoto to the AXL-only training set |
| `in_domain` | maxT >= 0.40. False for all 30 |
| `predicted_active` | consensus >= 7.0. False for all 30, and uninformative |

