# Phase 5: the 30 novel compounds (pIC50 track)

Scored once, at the end, through the arm 3A ensemble. 3 seeds x 2 regimes, wall time 6.3 minutes. Every number is mean +/- population std over the three seeds of one regime; the two regimes are never pooled.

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
| 1 | B3 | B | 6.127 +/- 0.103 | +/- 1.63 | 0.254 | **no** |
| 2 | B4 | B | 6.061 +/- 0.054 | +/- 1.63 | 0.297 | **no** |
| 3 | B2 | B | 5.944 +/- 0.143 | +/- 1.63 | 0.240 | **no** |
| 4 | B1 | B | 5.909 +/- 0.148 | +/- 1.63 | 0.260 | **no** |
| 5 | 21f | f | 5.780 +/- 0.048 | +/- 1.63 | 0.275 | **no** |
| 6 | B8 | B | 5.730 +/- 0.122 | +/- 1.63 | 0.250 | **no** |
| 7 | 4f | f | 5.721 +/- 0.188 | +/- 1.63 | 0.296 | **no** |
| 8 | B5 | B | 5.673 +/- 0.142 | +/- 1.63 | 0.238 | **no** |
| 9 | 13f | f | 5.673 +/- 0.047 | +/- 1.63 | 0.265 | **no** |
| 10 | B6 | B | 5.643 +/- 0.154 | +/- 1.63 | 0.255 | **no** |
| 11 | 22f | f | 5.585 +/- 0.070 | +/- 1.63 | 0.301 | **no** |
| 12 | B7 | B | 5.525 +/- 0.105 | +/- 1.63 | 0.255 | **no** |
| 13 | 12f | f | 5.492 +/- 0.055 | +/- 1.63 | 0.292 | **no** |
| 14 | 3f | f | 5.491 +/- 0.122 | +/- 1.63 | 0.283 | **no** |
| 15 | 17f | f | 5.363 +/- 0.185 | +/- 1.63 | 0.305 | **no** |
| 16 | 16f | f | 5.300 +/- 0.146 | +/- 1.63 | 0.262 | **no** |
| 17 | 14f | f | 5.277 +/- 0.067 | +/- 1.63 | 0.292 | **no** |
| 18 | 5f | f | 5.114 +/- 0.104 | +/- 1.63 | 0.333 | **no** |
| 19 | 1f | f | 5.055 +/- 0.015 | +/- 1.63 | 0.310 | **no** |
| 20 | 15f | f | 5.050 +/- 0.118 | +/- 1.63 | 0.313 | **no** |
| 21 | 19f | f | 4.989 +/- 0.050 | +/- 1.63 | 0.286 | **no** |
| 22 | 18f | f | 4.979 +/- 0.145 | +/- 1.63 | 0.264 | **no** |
| 23 | 10f | f | 4.970 +/- 0.100 | +/- 1.63 | 0.310 | **no** |
| 24 | 20f | f | 4.940 +/- 0.131 | +/- 1.63 | 0.279 | **no** |
| 25 | 7f | f | 4.852 +/- 0.031 | +/- 1.63 | 0.297 | **no** |
| 26 | 9f | f | 4.808 +/- 0.102 | +/- 1.63 | 0.274 | **no** |
| 27 | 6f | f | 4.762 +/- 0.125 | +/- 1.63 | 0.309 | **no** |
| 28 | 2f | f | 4.749 +/- 0.049 | +/- 1.63 | 0.382 | **no** |
| 29 | 11f | f | 4.714 +/- 0.132 | +/- 1.63 | 0.348 | **no** |
| 30 | 8f | f | 4.615 +/- 0.053 | +/- 1.63 | 0.301 | **no** |

**30 of 30 are outside the applicability domain**, and not one is predicted active in any of the 180 compound-seed-regime cases.

### How many intervals actually reach the threshold

| regime | upper bound reaches 7.0 | upper bound range | lower bound range |
|---|---|---|---|
| random | **17 of 30** | 6.188 to 7.872 | 2.827 to 4.510 |
| scaffold | **14 of 30** | 6.247 to 7.759 | 2.982 to 4.494 |

So the intervals are not uniformly uninformative: for roughly half the set the 90% interval does not reach the active threshold even at its upper bound. **Resist reading that as evidence of inactivity.** Arm 3B measured this bucket's quantile from only about 36 calibration compounds, none of them as unfamiliar as these, and arm 3C measured MCC 0.000 out of domain. An interval whose calibration does not extend to the query cannot support a negative claim about it.

### The rank order runs against domain proximity, which is a warning

Spearman rho between max Tanimoto and predicted pIC50 across the 30 compounds is **-0.619** (p = 0.0003) under scaffold and -0.638 (p = 0.0001) under random. **The less a compound resembles the training set, the higher this model scores it.**

- **B-series** (n=8): mean maxT 0.256, predicted 5.827, mean rank 5.8
- **f-series** (n=22): mean maxT 0.299, predicted 5.149, mean rank 19.0

The B-series is the **least** familiar of the two sets and takes 5 of the top 6 ranks. That is not good news for the B-series. Out of domain the model has no demonstrated skill, so a systematic relationship between unfamiliarity and score is far more likely to be the model responding to some gross structural property than to activity-relevant chemistry. It is the signature of an artifact, not a discovery.

**Practical consequence: do not tell the chemists the B-series looks more promising.** The defensible statement is that the ranking is internally consistent and externally unvalidated, and that its correlation with familiarity is a reason to distrust it.

One genuine positive: the two split regimes agree on the ordering at rho +0.976, with a mean absolute difference of 0.079 pIC50 units. The ranking is reproducible across splits and seeds. Reproducible is not the same as correct.

## Both regimes, for completeness

| compound | random | scaffold | difference |
|---|---|---|---|
| B3 | 6.111 +/- 0.018 | 6.127 +/- 0.103 | +0.016 |
| B4 | 6.191 +/- 0.150 | 6.061 +/- 0.054 | -0.129 |
| B2 | 6.075 +/- 0.058 | 5.944 +/- 0.143 | -0.131 |
| B1 | 6.019 +/- 0.086 | 5.909 +/- 0.148 | -0.110 |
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
| 16f | 5.388 +/- 0.079 | 5.300 +/- 0.146 | -0.088 |
| 14f | 5.388 +/- 0.171 | 5.277 +/- 0.067 | -0.111 |
| 5f | 5.007 +/- 0.024 | 5.114 +/- 0.104 | +0.107 |
| 1f | 5.061 +/- 0.086 | 5.055 +/- 0.015 | -0.007 |
| 15f | 5.093 +/- 0.053 | 5.050 +/- 0.118 | -0.043 |
| 19f | 5.052 +/- 0.159 | 4.989 +/- 0.050 | -0.063 |
| 18f | 5.007 +/- 0.105 | 4.979 +/- 0.145 | -0.028 |
| 10f | 4.779 +/- 0.067 | 4.970 +/- 0.100 | +0.190 |
| 20f | 5.063 +/- 0.128 | 4.940 +/- 0.131 | -0.124 |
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

- `results/phase5_novel_predictions_pIC50_cachecheck.csv` one row per compound per configuration
- `results/phase5_novel_shortlist_pIC50_cachecheck.csv` the ranked shortlist
- `figures/phase5_novel_pIC50_cachecheck.png` shortlist with intervals, and domain position
- `cache/phase5_gat_final_*.pt` the six final GAT models

