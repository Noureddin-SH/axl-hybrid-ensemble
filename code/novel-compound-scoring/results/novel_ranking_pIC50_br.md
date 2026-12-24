# Novel compound ranking for docking review (pIC50)

One row per compound. Seeds aggregated by **mean** over three seeds, population std reported alongside. The scaffold regime is the headline because arm 3C showed it is the honest one; the random regime is carried in its own columns rather than averaged in.

`consensus_pIC50` is the mean of the two models' scaffold predictions. Arm 3D measured the AXL-only and TAM-family ensembles as indistinguishable in accuracy (scaffold -0.0094 +/- 0.0200), so preferring either would be arbitrary.

## Read this before using the order

- **All 44 compounds are outside both models' applicability domain.** Max Tanimoto runs 0.174 to 0.382 against a 0.40 boundary and a training internal median of 0.853.
- **The active/inactive call carries no signal here.** Arm 3C measured MCC 0.000 out of domain. No compound is predicted active and that fact means nothing.
- **Every interval is +/- 1.63.** The whole consensus range across all 30 compounds is 1.89 pIC50, which is smaller than one compound's uncertainty. **The gaps between neighbouring ranks are not real.**
- **The order is a weak prior, not a screen.** Use it to sequence a queue, never to exclude a compound from docking.

## The ranking

| rank | compound | series | consensus pIC50 | 90% interval | AXL rank | TAM rank | spread | maxT |
|---|---|---|---|---|---|---|---|---|
| 1 | Br-10 | R | 6.660 | [5.03, 8.29] | 3 | 1 | 2 | 0.219 |
| 2 | Br-12 | R | 6.597 | [4.96, 8.23] | 1 | 6 | 5 | 0.222 |
| 3 | Br-7 | R | 6.552 | [4.92, 8.18] | 2 | 3 | 1 | 0.260 |
| 4 | Br-9 | R | 6.505 | [4.87, 8.14] | 4 | 4 | 0 | 0.245 |
| 5 | Br-11 | R | 6.498 | [4.87, 8.13] | 7 | 2 | 5 | 0.214 |
| 6 | Br-8 | R | 6.461 | [4.83, 8.09] | 6 | 5 | 1 | 0.238 |
| 7 | Br-4 | R | 6.373 | [4.74, 8.01] | 5 | 10 | 5 | 0.228 |
| 8 | Br-3 | R | 6.299 | [4.67, 7.93] | 8 | 9 | 1 | 0.220 |
| 9 | Br-6 | R | 6.272 | [4.64, 7.90] | 10 | 8 | 2 | 0.235 |
| 10 | Br-5 | R | 6.268 | [4.64, 7.90] | 13 | 7 | 6 | 0.223 |
| 11 | B4 | B | 6.089 | [4.46, 7.72] | 12 | 12 | 0 | 0.297 |
| 12 | Start 0 (B-series) | S | 6.040 | [4.41, 7.67] | 11 | 14 | 3 | 0.253 |
| 13 | Br-2 | R | 6.018 | [4.39, 7.65] | 15 | 11 | 4 | 0.204 |
| 14 | 21f | f | 5.930 | [4.30, 7.56] | 18 | 13 | 5 | 0.289 |
| 15 | B3 | B | 5.930 | [4.30, 7.56] | 9 | 20 | 11 | 0.255 |
| 16 | Start 1 (B-series) | S | 5.927 | [4.29, 7.56] | 17 | 15 | 2 | 0.213 |
| 17 | B2 | B | 5.823 | [4.19, 7.46] | 14 | 22 | 8 | 0.240 |
| 18 | B8 | B | 5.780 | [4.15, 7.41] | 19 | 17 | 2 | 0.263 |
| 19 | B6 | B | 5.706 | [4.07, 7.34] | 23 | 19 | 4 | 0.255 |
| 20 | B1 | B | 5.705 | [4.07, 7.34] | 16 | 27 | 11 | 0.260 |
| 21 | 13f | f | 5.702 | [4.07, 7.33] | 22 | 21 | 1 | 0.364 |
| 22 | 22f | f | 5.701 | [4.07, 7.33] | 24 | 18 | 6 | 0.329 |
| 23 | 4f | f | 5.689 | [4.06, 7.32] | 20 | 23 | 3 | 0.291 |
| 24 | 12f | f | 5.675 | [4.04, 7.31] | 26 | 16 | 10 | 0.324 |
| 25 | B5 | B | 5.662 | [4.03, 7.29] | 21 | 24 | 3 | 0.238 |
| 26 | B7 | B | 5.580 | [3.95, 7.21] | 25 | 25 | 0 | 0.255 |
| 27 | 3f | f | 5.515 | [3.88, 7.15] | 27 | 26 | 1 | 0.306 |
| 28 | 17f | f | 5.415 | [3.78, 7.05] | 28 | 28 | 0 | 0.342 |
| 29 | Br-1 | R | 5.283 | [3.65, 6.92] | 29 | 29 | 0 | 0.174 |
| 30 | 5f | f | 5.211 | [3.58, 6.84] | 30 | 30 | 0 | 0.378 |
| 31 | 16f | f | 5.157 | [3.52, 6.79] | 31 | 32 | 1 | 0.271 |
| 32 | 15f | f | 5.109 | [3.48, 6.74] | 33 | 33 | 0 | 0.319 |
| 33 | 14f | f | 5.097 | [3.46, 6.73] | 38 | 31 | 7 | 0.303 |
| 34 | 19f | f | 5.064 | [3.43, 6.70] | 34 | 34 | 0 | 0.284 |
| 35 | 1f | f | 5.060 | [3.43, 6.69] | 32 | 36 | 4 | 0.310 |
| 36 | 20f | f | 5.039 | [3.41, 6.67] | 37 | 35 | 2 | 0.295 |
| 37 | 18f | f | 4.977 | [3.34, 6.61] | 35 | 39 | 4 | 0.280 |
| 38 | 7f | f | 4.935 | [3.30, 6.57] | 39 | 38 | 1 | 0.297 |
| 39 | 10f | f | 4.932 | [3.30, 6.56] | 36 | 44 | 8 | 0.310 |
| 40 | 6f | f | 4.909 | [3.28, 6.54] | 41 | 37 | 4 | 0.339 |
| 41 | 9f | f | 4.856 | [3.22, 6.49] | 40 | 43 | 3 | 0.321 |
| 42 | 11f | f | 4.831 | [3.20, 6.46] | 43 | 40 | 3 | 0.357 |
| 43 | 2f | f | 4.830 | [3.20, 6.46] | 42 | 42 | 0 | 0.382 |
| 44 | 8f | f | 4.773 | [3.14, 6.41] | 44 | 41 | 3 | 0.338 |

## Where the two models disagree

`rank_spread` is how many positions apart the two models place a compound. A large spread marks an unstable rank, which is information a review list should carry.

| compound | AXL rank | TAM rank | spread | disagreement (pIC50) |
|---|---|---|---|---|
| B3 | 9 | 20 | 11 | -0.394 |
| B1 | 16 | 27 | 11 | -0.408 |
| 12f | 26 | 16 | 10 | +0.365 |
| B2 | 14 | 22 | 8 | -0.242 |
| 10f | 36 | 44 | 8 | -0.075 |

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

