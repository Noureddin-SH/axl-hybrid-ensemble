# Phase 3 arm 3B: conformal intervals (pIC50 track)

Built from the six `cache/arm3a_oof_*.npz` bundles. 3 seeds x 2 regimes, CPU only, no retraining. Every figure below is mean +/- population std over the three seeds.

## What this is, and what it is not

The plan specifies CV+. **CV+ is not available from the saved artifacts.** It needs each fold model's prediction on the test point, and `axl_ensemble.gat_oof_and_final` caches only the fold models' out-of-fold predictions plus the FINAL model's test predictions. The fold models were never applied to the test set.

What is implemented is **cross-conformal calibration**: the out-of-fold absolute residuals are the calibration scores, and the finite-sample-corrected quantile is applied to the final model's predictions. Each residual comes from a model that never saw its own compound, which is what makes it usable.

The guarantee is **approximate, not exact**. The residuals are exchangeable with a test residual from a model trained on 4/5 of the rows, while the final model saw all of them, so the intervals should err wide rather than narrow. That is an argument, not a proof, which is why the coverage below is measured.

## Measured coverage at the headline level

Nominal 90%. Slices are terciles of the calibration max Tanimoto, identical for all three schemes so they are directly comparable. T1 is the least familiar third, T3 the most familiar. Edges sit at maxT 0.8133 +/- 0.0020 (T1/T2) and 0.8794 +/- 0.0015 (T2/T3). They shift slightly per seed, which is why the slice label is ordinal and the edge is reported here instead: folding the edge into the label would split one slice into single-seed groups and every mean +/- std below would quietly become n=1.

| regime | scheme | slice | n test | coverage | mean half-width |
|---|---|---|---|---|---|
| random | global | overall | 332 | 0.894 +/- 0.016 | 0.767 +/- 0.013 |
| random | global | T1 | 112 | 0.871 +/- 0.022 | 0.767 +/- 0.013 |
| random | global | T2 | 107 | 0.878 +/- 0.025 | 0.767 +/- 0.013 |
| random | global | T3 | 112 | 0.929 +/- 0.019 | 0.767 +/- 0.013 |
| random | tercile | overall | 332 | 0.898 +/- 0.017 | 0.766 +/- 0.016 |
| random | tercile | T1 | 112 | 0.916 +/- 0.022 | 0.930 +/- 0.019 |
| random | tercile | T2 | 107 | 0.859 +/- 0.026 | 0.716 +/- 0.007 |
| random | tercile | T3 | 112 | 0.914 +/- 0.021 | 0.650 +/- 0.022 |
| random | fixed | overall | 332 | 0.891 +/- 0.020 | 0.762 +/- 0.020 |
| random | fixed | T1 | 112 | 0.871 +/- 0.029 | 0.780 +/- 0.029 |
| random | fixed | T2 | 107 | 0.868 +/- 0.033 | 0.752 +/- 0.015 |
| random | fixed | T3 | 112 | 0.929 +/- 0.019 | 0.752 +/- 0.015 |
| scaffold | global | overall | 332 | 0.887 +/- 0.022 | 0.777 +/- 0.013 |
| scaffold | global | T1 | 223 | 0.860 +/- 0.036 | 0.777 +/- 0.013 |
| scaffold | global | T2 | 75 | 0.970 +/- 0.025 | 0.777 +/- 0.013 |
| scaffold | global | T3 | 32 | 0.897 +/- 0.037 | 0.777 +/- 0.013 |
| scaffold | tercile | overall | 332 | 0.916 +/- 0.020 | 0.874 +/- 0.035 |
| scaffold | tercile | T1 | 223 | 0.915 +/- 0.038 | 0.956 +/- 0.031 |
| scaffold | tercile | T2 | 75 | 0.953 +/- 0.027 | 0.730 +/- 0.016 |
| scaffold | tercile | T3 | 32 | 0.858 +/- 0.089 | 0.640 +/- 0.027 |
| scaffold | fixed | overall | 332 | 0.890 +/- 0.016 | 0.774 +/- 0.007 |
| scaffold | fixed | T1 | 223 | 0.866 +/- 0.029 | 0.781 +/- 0.008 |
| scaffold | fixed | T2 | 75 | 0.970 +/- 0.025 | 0.758 +/- 0.011 |
| scaffold | fixed | T3 | 32 | 0.888 +/- 0.049 | 0.758 +/- 0.011 |

## Coverage across nominal levels

| regime | scheme | 50% | 80% | 90% | 95% |
|---|---|---|---|---|---|
| random | global | 0.499 +/- 0.034 | 0.807 +/- 0.023 | 0.894 +/- 0.016 | 0.953 +/- 0.015 |
| random | tercile | 0.504 +/- 0.041 | 0.811 +/- 0.025 | 0.898 +/- 0.017 | 0.951 +/- 0.009 |
| random | fixed | 0.498 +/- 0.035 | 0.809 +/- 0.022 | 0.891 +/- 0.020 | 0.946 +/- 0.014 |
| scaffold | global | 0.391 +/- 0.033 | 0.758 +/- 0.017 | 0.887 +/- 0.022 | 0.939 +/- 0.021 |
| scaffold | tercile | 0.449 +/- 0.021 | 0.804 +/- 0.025 | 0.916 +/- 0.020 | 0.970 +/- 0.005 |
| scaffold | fixed | 0.391 +/- 0.033 | 0.754 +/- 0.014 | 0.890 +/- 0.016 | 0.941 +/- 0.016 |

## Bucket populations and half-widths

Every bucket's calibration population is reported beside its quantile, so a thin bucket is visible rather than hidden. An infinite half-width means the bucket holds too few calibration points to certify the level at all, which is the honest answer rather than a comfortable one.

| regime | scheme | bucket | n calibration | half-width at 90% |
|---|---|---|---|---|
| random | global | all | 2988 +/- 0 | 0.767 +/- 0.013 |
| random | tercile | T1 | 992 +/- 1 | 0.930 +/- 0.019 |
| random | tercile | T2 | 999 +/- 1 | 0.716 +/- 0.007 |
| random | tercile | T3 | 997 +/- 0 | 0.650 +/- 0.022 |
| random | fixed | far | 37 +/- 2 | 1.681 +/- 0.083 |
| random | fixed | near | 2951 +/- 2 | 0.752 +/- 0.015 |
| scaffold | global | all | 2988 +/- 0 | 0.777 +/- 0.013 |
| scaffold | tercile | T1 | 990 +/- 5 | 0.956 +/- 0.031 |
| scaffold | tercile | T2 | 1001 +/- 6 | 0.730 +/- 0.016 |
| scaffold | tercile | T3 | 997 +/- 1 | 0.640 +/- 0.027 |
| scaffold | fixed | far | 36 +/- 1 | 1.633 +/- 0.110 |
| scaffold | fixed | near | 2952 +/- 1 | 0.758 +/- 0.011 |

## The thin-bucket risk, measured

The plan flagged this before the run: the training set's internal median max Tanimoto is high, so a bucket defined below 0.40 may be nearly empty, and a quantile from a handful of residuals is not trustworthy.

| regime | seed | calibration maxT median | below 0.40 | test below 0.40 | novel max maxT | calibration rows at or below it |
|---|---|---|---|---|---|---|
| random | 42 | 0.8481 | 39 of 2988 | 2 of 332 | 0.3818 | 39 |
| random | 79 | 0.8493 | 35 of 2988 | 6 of 332 | 0.3818 | 32 |
| random | 137 | 0.8493 | 37 of 2988 | 2 of 332 | 0.3818 | 37 |
| scaffold | 42 | 0.8519 | 37 of 2988 | 2 of 332 | 0.3818 | 35 |
| scaffold | 79 | 0.8514 | 36 of 2988 | 6 of 332 | 0.3818 | 34 |
| scaffold | 137 | 0.8514 | 34 of 2988 | 9 of 332 | 0.3818 | 32 |

### Whole-corpus versus fold-restricted bucketing

A calibration compound is bucketed by its similarity to the whole 2,988-row training corpus, which is the reference set the test and novel compounds face. The model that produced its residual saw only 4/5 of those rows. Measured rather than assumed: restricting each compound to its own fold's training rows lowers its max Tanimoto by a median of 0.0000 and leaves 92.5% of calibration rows in the same tercile.

## The 30 novel compounds

**No point prediction is reported, because none exists.** Arm 3A saved predictions, not models, so nothing here can predict a compound the ensemble has not already seen. The centre of each interval requires a GPU run and belongs to phase 5. What arm 3B can supply now is the domain coordinate, the bucket, and the half-width each compound would receive, averaged over the six configurations.

`cal rows below` is the number of calibration compounds whose own max Tanimoto is at or below that compound's. It is the amount of evidence standing behind the quoted half-width at that similarity level.

| compound | series | maxT to training | bucket (tercile) | half-width at 90% | cal rows below | in domain |
|---|---|---|---|---|---|---|
| 2f | f | 0.3818 | T1 | 0.943 | 35 | **no** |
| 11f | f | 0.3485 | T1 | 0.943 | 30 | **no** |
| 5f | f | 0.3333 | T1 | 0.943 | 27 | **no** |
| 15f | f | 0.3134 | T1 | 0.943 | 22 | **no** |
| 1f | f | 0.3103 | T1 | 0.943 | 22 | **no** |
| 10f | f | 0.3099 | T1 | 0.943 | 22 | **no** |
| 6f | f | 0.3088 | T1 | 0.943 | 22 | **no** |
| 17f | f | 0.3053 | T1 | 0.943 | 20 | **no** |
| 8f | f | 0.3014 | T1 | 0.943 | 17 | **no** |
| 22f | f | 0.3014 | T1 | 0.943 | 17 | **no** |
| 7f | f | 0.2973 | T1 | 0.943 | 16 | **no** |
| B4 | B | 0.2970 | T1 | 0.943 | 16 | **no** |
| 4f | f | 0.2957 | T1 | 0.943 | 16 | **no** |
| 14f | f | 0.2921 | T1 | 0.943 | 16 | **no** |
| 12f | f | 0.2918 | T1 | 0.943 | 16 | **no** |
| 19f | f | 0.2859 | T1 | 0.943 | 15 | **no** |
| 3f | f | 0.2833 | T1 | 0.943 | 14 | **no** |
| 20f | f | 0.2789 | T1 | 0.943 | 13 | **no** |
| 21f | f | 0.2754 | T1 | 0.943 | 13 | **no** |
| 9f | f | 0.2740 | T1 | 0.943 | 13 | **no** |
| 13f | f | 0.2647 | T1 | 0.943 | 12 | **no** |
| 18f | f | 0.2640 | T1 | 0.943 | 12 | **no** |
| 16f | f | 0.2619 | T1 | 0.943 | 11 | **no** |
| B1 | B | 0.2596 | T1 | 0.943 | 10 | **no** |
| B7 | B | 0.2549 | T1 | 0.943 | 10 | **no** |
| B6 | B | 0.2549 | T1 | 0.943 | 10 | **no** |
| B3 | B | 0.2536 | T1 | 0.943 | 10 | **no** |
| B8 | B | 0.2500 | T1 | 0.943 | 9 | **no** |
| B2 | B | 0.2396 | T1 | 0.943 | 6 | **no** |
| B5 | B | 0.2381 | T1 | 0.943 | 6 | **no** |

In domain at maxT >= 0.40: 0 of 180 compound-configurations.

## Files

- `results/phase3_arm3b_conformal_pIC50.csv` per regime / seed / scheme / level / bucket
- `results/phase3_arm3b_novel_pIC50.csv` the 30 compounds, one row per configuration
- `figures/phase3_arm3b_conformal_pIC50.png` coverage, half-width by slice, calibration support
- `cache/arm3b_maxt_pIC50.npz` max Tanimoto arrays, reused by arm 3C

