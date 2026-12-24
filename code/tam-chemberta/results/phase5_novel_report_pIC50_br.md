# Phase 5: the 30 novel compounds (pIC50 track)

Scored once, at the end, through the arm 3A ensemble. 3 seeds x 2 regimes, wall time 6.9 minutes. Every number is mean +/- population std over the three seeds of one regime; the two regimes are never pooled.

## Read this before the table

**None of these 30 compounds has ever been synthesized or measured.** There is no ground truth and there will not be one inside this work, so nothing below can be scored for accuracy. The table is a prioritization, not a result.

**The ranking is the deliverable. The active/inactive call is not.** Arm 3C measured MCC 0.000 out of domain: the pIC50 >= 7.0 threshold carries no signal for compounds like these. Arm 3C also measured Spearman rho, which degrades but survives. So rank order is the only part of this output with evidence behind it, and even that was measured on compounds far more familiar than these.

**The scaffold regime is quoted** because arm 3C showed it is the honest one: its trustworthy depth is 12.7 +/- 6.3 compounds against 57.7 under random splitting.

## Controls, passed before any prediction was believed

| control | result |
|---|---|
| cached `y_full` matches the split's labels by value | pass, all 6 |
| refit XGBoost reproduces arm 3A's stored OOF predictions | pass, all 6 |
| refit Ridge reproduces arm 3A's stored blend weights | pass, all 6 |
| all 30 novel SMILES build graphs | pass, 30 of 30 |
| rebuilt graph labels match cached `y_full` | pass, all 6 |

The XGBoost control is the load-bearing one. It shows the tabular branch scoring these compounds is the same model arm 3A used, not a lookalike refit, so the predictions belong to the recorded ensemble.

## The shortlist

| rank | compound | series | predicted pIC50 (scaffold) | interval | maxT | in domain |
|---|---|---|---|---|---|---|
| 1 | Br-12 | R | 6.620 +/- 0.377 | +/- 1.63 | 0.222 | **no** |
| 2 | Br-7 | R | 6.486 +/- 0.316 | +/- 1.63 | 0.260 | **no** |
| 3 | Br-10 | R | 6.455 +/- 0.418 | +/- 1.63 | 0.219 | **no** |
| 4 | Br-9 | R | 6.417 +/- 0.365 | +/- 1.63 | 0.245 | **no** |
| 5 | Br-4 | R | 6.383 +/- 0.474 | +/- 1.63 | 0.206 | **no** |
| 6 | Br-8 | R | 6.344 +/- 0.405 | +/- 1.63 | 0.238 | **no** |
| 7 | Br-11 | R | 6.334 +/- 0.470 | +/- 1.63 | 0.214 | **no** |
| 8 | Br-3 | R | 6.210 +/- 0.294 | +/- 1.63 | 0.220 | **no** |
| 9 | B3 | B | 6.127 +/- 0.103 | +/- 1.63 | 0.254 | **no** |
| 10 | Br-6 | R | 6.112 +/- 0.346 | +/- 1.63 | 0.235 | **no** |
| 11 | Start 0 (B-series) | S | 6.087 +/- 0.277 | +/- 1.63 | 0.253 | **no** |
| 12 | B4 | B | 6.061 +/- 0.054 | +/- 1.63 | 0.297 | **no** |
| 13 | Br-5 | R | 6.049 +/- 0.262 | +/- 1.63 | 0.216 | **no** |
| 14 | B2 | B | 5.944 +/- 0.143 | +/- 1.63 | 0.240 | **no** |
| 15 | Br-2 | R | 5.916 +/- 0.434 | +/- 1.63 | 0.204 | **no** |
| 16 | B1 | B | 5.909 +/- 0.148 | +/- 1.63 | 0.260 | **no** |
| 17 | Start 1 (B-series) | S | 5.864 +/- 0.230 | +/- 1.63 | 0.213 | **no** |
| 18 | 21f | f | 5.780 +/- 0.048 | +/- 1.63 | 0.275 | **no** |
| 19 | B8 | B | 5.730 +/- 0.122 | +/- 1.63 | 0.250 | **no** |
| 20 | 4f | f | 5.721 +/- 0.188 | +/- 1.63 | 0.296 | **no** |
| 21 | B5 | B | 5.673 +/- 0.142 | +/- 1.63 | 0.238 | **no** |
| 22 | 13f | f | 5.673 +/- 0.047 | +/- 1.63 | 0.265 | **no** |
| 23 | B6 | B | 5.643 +/- 0.154 | +/- 1.63 | 0.255 | **no** |
| 24 | 22f | f | 5.585 +/- 0.070 | +/- 1.63 | 0.301 | **no** |
| 25 | B7 | B | 5.525 +/- 0.105 | +/- 1.63 | 0.255 | **no** |
| 26 | 12f | f | 5.492 +/- 0.055 | +/- 1.63 | 0.292 | **no** |
| 27 | 3f | f | 5.491 +/- 0.122 | +/- 1.63 | 0.283 | **no** |
| 28 | 17f | f | 5.363 +/- 0.185 | +/- 1.63 | 0.305 | **no** |
| 29 | Br-1 | R | 5.137 +/- 0.444 | +/- 1.63 | 0.175 | **no** |
| 30 | 5f | f | 5.114 +/- 0.104 | +/- 1.63 | 0.333 | **no** |
| 31 | 16f | f | 5.110 +/- 0.113 | +/- 1.63 | 0.272 | **no** |
| 32 | 1f | f | 5.055 +/- 0.015 | +/- 1.63 | 0.310 | **no** |
| 33 | 15f | f | 5.050 +/- 0.118 | +/- 1.63 | 0.313 | **no** |
| 34 | 19f | f | 4.989 +/- 0.050 | +/- 1.63 | 0.286 | **no** |
| 35 | 18f | f | 4.979 +/- 0.145 | +/- 1.63 | 0.264 | **no** |
| 36 | 10f | f | 4.970 +/- 0.100 | +/- 1.63 | 0.310 | **no** |
| 37 | 20f | f | 4.940 +/- 0.131 | +/- 1.63 | 0.279 | **no** |
| 38 | 14f | f | 4.921 +/- 0.075 | +/- 1.63 | 0.292 | **no** |
| 39 | 7f | f | 4.852 +/- 0.031 | +/- 1.63 | 0.297 | **no** |
| 40 | 9f | f | 4.808 +/- 0.102 | +/- 1.63 | 0.274 | **no** |
| 41 | 6f | f | 4.762 +/- 0.125 | +/- 1.63 | 0.309 | **no** |
| 42 | 2f | f | 4.749 +/- 0.049 | +/- 1.63 | 0.382 | **no** |
| 43 | 11f | f | 4.714 +/- 0.132 | +/- 1.63 | 0.348 | **no** |
| 44 | 8f | f | 4.615 +/- 0.053 | +/- 1.63 | 0.301 | **no** |

**44 of 44 are outside the applicability domain**, and not one is predicted active in any of the 264 compound-seed-regime cases.

### How many intervals actually reach the threshold

| regime | upper bound reaches 7.0 | upper bound range | lower bound range |
|---|---|---|---|
| random | **29 of 44** | 6.188 to 8.628 | 2.827 to 5.267 |
| scaffold | **27 of 44** | 6.247 to 8.252 | 2.982 to 4.987 |

So the intervals are not uniformly uninformative: for roughly half the set the 90% interval does not reach the active threshold even at its upper bound. **Resist reading that as evidence of inactivity.** Arm 3B measured this bucket's quantile from only about 36 calibration compounds, none of them as unfamiliar as these, and arm 3C measured MCC 0.000 out of domain. An interval whose calibration does not extend to the query cannot support a negative claim about it.

### The rank order runs against domain proximity, which is a warning

Spearman rho between max Tanimoto and predicted pIC50 across the 30 compounds is **-0.725** (p = 0.0000) under scaffold and -0.784 (p = 0.0000) under random. **The less a compound resembles the training set, the higher this model scores it.**

- **f-series** (n=22): mean maxT 0.300, predicted 5.124, mean rank 32.7
- **B-series** (n=8): mean maxT 0.256, predicted 5.827, mean rank 17.4
- **R-series** (n=12): mean maxT 0.221, predicted 6.205, mean rank 8.6
- **S-series** (n=2): mean maxT 0.233, predicted 5.975, mean rank 14.0

The **R-series** is the least familiar set on average, and the top 6 ranks are 6 R-series. Out of domain the model has no demonstrated skill, so a systematic relationship between unfamiliarity and score is far more likely to be the model responding to some gross structural property than to activity-relevant chemistry. It is the signature of an artifact, not a discovery.

**Practical consequence: do not tell the chemists the R-series looks more promising.** The defensible statement is that the ranking is internally consistent and externally unvalidated, and that its correlation with familiarity is a reason to distrust it.

One genuine positive: the two split regimes agree on the ordering at rho +0.980, with a mean absolute difference of 0.174 pIC50 units. The ranking is reproducible across splits and seeds. Reproducible is not the same as correct.

## Both regimes, for completeness

| compound | random | scaffold | difference |
|---|---|---|---|
| Br-12 | 6.947 +/- 0.112 | 6.620 +/- 0.377 | -0.327 |
| Br-7 | 6.794 +/- 0.258 | 6.486 +/- 0.316 | -0.309 |
| Br-10 | 6.793 +/- 0.332 | 6.455 +/- 0.418 | -0.338 |
| Br-9 | 6.844 +/- 0.198 | 6.417 +/- 0.365 | -0.428 |
| Br-4 | 6.914 +/- 0.157 | 6.383 +/- 0.474 | -0.531 |
| Br-8 | 6.710 +/- 0.144 | 6.344 +/- 0.405 | -0.366 |
| Br-11 | 6.744 +/- 0.068 | 6.334 +/- 0.470 | -0.410 |
| Br-3 | 6.694 +/- 0.176 | 6.210 +/- 0.294 | -0.484 |
| B3 | 6.111 +/- 0.018 | 6.127 +/- 0.103 | +0.016 |
| Br-6 | 6.408 +/- 0.289 | 6.112 +/- 0.346 | -0.296 |
| Start 0 (B-series) | 6.165 +/- 0.027 | 6.087 +/- 0.277 | -0.078 |
| B4 | 6.191 +/- 0.150 | 6.061 +/- 0.054 | -0.129 |
| Br-5 | 6.479 +/- 0.110 | 6.049 +/- 0.262 | -0.430 |
| B2 | 6.075 +/- 0.058 | 5.944 +/- 0.143 | -0.131 |
| Br-2 | 6.407 +/- 0.158 | 5.916 +/- 0.434 | -0.491 |
| B1 | 6.019 +/- 0.086 | 5.909 +/- 0.148 | -0.110 |
| Start 1 (B-series) | 6.080 +/- 0.104 | 5.864 +/- 0.230 | -0.217 |
| 21f | 5.794 +/- 0.148 | 5.780 +/- 0.048 | -0.014 |
| B8 | 5.683 +/- 0.034 | 5.730 +/- 0.122 | +0.047 |
| 4f | 5.822 +/- 0.165 | 5.721 +/- 0.188 | -0.101 |
| B5 | 5.751 +/- 0.046 | 5.673 +/- 0.142 | -0.078 |
| 13f | 5.656 +/- 0.212 | 5.673 +/- 0.047 | +0.017 |
| B6 | 5.786 +/- 0.049 | 5.643 +/- 0.154 | -0.142 |
| 22f | 5.434 +/- 0.096 | 5.585 +/- 0.070 | +0.151 |
| B7 | 5.493 +/- 0.035 | 5.525 +/- 0.105 | +0.033 |
| 12f | 5.390 +/- 0.144 | 5.492 +/- 0.055 | +0.102 |
| 3f | 5.381 +/- 0.125 | 5.491 +/- 0.122 | +0.109 |
| 17f | 5.343 +/- 0.057 | 5.363 +/- 0.185 | +0.020 |
| Br-1 | 5.759 +/- 0.161 | 5.137 +/- 0.444 | -0.622 |
| 5f | 5.007 +/- 0.024 | 5.114 +/- 0.104 | +0.107 |
| 16f | 5.192 +/- 0.055 | 5.110 +/- 0.113 | -0.082 |
| 1f | 5.061 +/- 0.086 | 5.055 +/- 0.015 | -0.007 |
| 15f | 5.093 +/- 0.053 | 5.050 +/- 0.118 | -0.043 |
| 19f | 5.052 +/- 0.159 | 4.989 +/- 0.050 | -0.063 |
| 18f | 5.007 +/- 0.105 | 4.979 +/- 0.145 | -0.028 |
| 10f | 4.779 +/- 0.067 | 4.970 +/- 0.100 | +0.190 |
| 20f | 5.063 +/- 0.128 | 4.940 +/- 0.131 | -0.124 |
| 14f | 5.005 +/- 0.135 | 4.921 +/- 0.075 | -0.083 |
| 7f | 4.890 +/- 0.142 | 4.852 +/- 0.031 | -0.038 |
| 9f | 4.776 +/- 0.071 | 4.808 +/- 0.102 | +0.033 |
| 6f | 4.815 +/- 0.103 | 4.762 +/- 0.125 | -0.052 |
| 2f | 4.643 +/- 0.089 | 4.749 +/- 0.049 | +0.106 |
| 11f | 4.652 +/- 0.031 | 4.714 +/- 0.132 | +0.062 |
| 8f | 4.508 +/- 0.114 | 4.615 +/- 0.053 | +0.107 |

## What this does and does not support

Supported: a **priority order** for synthesis, and an explicit statement that every compound is out of domain with an interval wide enough to admit that.

Not supported: any claim that a specific compound is active or inactive, any quoted potency, and any comparison of these predictions against each other at a resolution finer than the interval. Two compounds whose intervals overlap are not distinguishable by this model.

The honest recommendation to the chemistry supervisors is that this ranking is a weak prior, not a screen. The strongest statement the evidence carries is that nothing in the public AXL or TAM activity space resembles this chemistry closely enough for a ligand-based model to judge it. A structure-based approach, docking against an AXL crystal structure, does not depend on ligand similarity and is the honest answer to how anyone would predict these.

## Files

- `results/phase5_novel_predictions_pIC50_br.csv` one row per compound per configuration
- `results/phase5_novel_shortlist_pIC50_br.csv` the ranked shortlist
- `figures/phase5_novel_pIC50_br.png` shortlist with intervals, and domain position
- `cache/phase5_gat_final_*.pt` the six final GAT models

