# External validation: 74 recently published AXL inhibitors

Scored with the **pre-modification** AXL-only ensemble: the six frozen `phase5_gat_final_*.pt` checkpoints in `code/tam-chemberta/cache/`, arm 3A's stored Ridge weights, no retraining and no settings change. 3 seeds x 2 regimes, wall time 6.2 minutes.

The model was blind to IC50, pIC50 and the activity class: the scoring frame held the label and the SMILES only, with pIC50 set to the 0.0 placeholder. The measured values were joined after every prediction was made. See the docstring of `34_external_score.py`.

73 of 74 compounds carry a measured pIC50 and enter the metrics.

## Controls, passed before any prediction was believed

| control | result |
|---|---|
| cached `y_full` matches the split's labels by value | pass, all 6 |
| refit XGBoost reproduces arm 3A's stored OOF predictions | pass, all 6 |
| refit Ridge reproduces arm 3A's stored blend weights | pass, all 6 |
| rebuilt graph labels match cached `y_full` | pass, all 6 |
| every external SMILES builds a graph | pass, 74 of 74 |
| no external compound is in the training master, by InChIKey | pass |

## Accuracy

| basis | regime | n | RMSE | MAE | Spearman rho | Kendall tau | Pearson r | bias |
|---|---|---|---|---|---|---|---|---|
| mean+/-std over 3 seeds | random | 73 | 0.966 +/- 0.034 | 0.829 +/- 0.043 | 0.352 +/- 0.039 | 0.244 +/- 0.031 | 0.484 +/- 0.020 | -0.825 +/- 0.048 |
| mean+/-std over 3 seeds | scaffold | 73 | 0.971 +/- 0.050 | 0.833 +/- 0.055 | 0.381 +/- 0.039 | 0.258 +/- 0.034 | 0.497 +/- 0.011 | -0.829 +/- 0.056 |
| 3-seed mean prediction | scaffold | 73 | 0.965 | 0.831 | 0.396 | 0.268 | 0.507 | -0.829 |
| 3-seed mean prediction | random | 73 | 0.961 | 0.826 | 0.354 | 0.242 | 0.492 | -0.825 |
| 3-seed mean prediction | both regimes pooled | 73 | 0.962 | 0.829 | 0.384 | 0.260 | 0.502 | -0.827 |

`predicted_pIC50` in `external_axl_combined_scored.csv` is the **scaffold** regime's mean over the three seeds, and it is the only prediction column in that file. Scaffold-disjoint is the honest regime and an external set is by construction unfamiliar, so quoting the random split would flatter the model. The random regime, the pooled mean, the per-seed values and the conformal half-widths are all above or in `results/external_axl_predictions_pIC50.csv`.

### The columns in `external_axl_combined_scored.csv`

| column | what it is |
|---|---|
| `predicted_pIC50` | the prediction: scaffold regime, mean of 3 seeds |
| `predicted_pIC50_sd` | population std across those seeds, i.e. seed sensitivity, NOT an error bar |
| `maxT` | Tanimoto to the most similar training compound, averaged over the 6 configurations |
| `nn_pIC50` | that neighbour's own measured pIC50 |
| `in_domain` | maxT >= 0.4 in every configuration |

The nine original columns are carried through unchanged.

## Why the predictions run low

These compounds are on average **+0.449 log units more potent than the nearest compound in the master**. They are the optimized end-products of published campaigns, and the master holds their earlier, weaker analogues. A ligand-based model cannot see a potency gain that is not in its training labels.

- Copying the nearest neighbour's activity would already carry a bias of -0.449.
- The model adds -0.380 of shrinkage toward the training mean on top of that.
- The two together are the whole of the observed bias. Neither is a defect in the featurization: every compound here sits inside the training range of all six descriptors, and only 0.19% of its Morgan bits are ones the master never sets.

## Applicability domain

- **4 of 74** sit below the maxT 0.4 boundary in every configuration.
- maxT to the training set runs 0.270 to 0.846, median 0.660.
- **Do not read that as 'familiar'.** The model's own held-out test compounds sit at median maxT 0.752; this set sits at the 17th percentile of that distribution. The 0.4 boundary is a floor for the novel-compound work, not a statement that a compound above it is as well covered as an internal test row.
- The arm 3B 90% interval covers the measured value for **49.1%** of compound-regime-seed cases. That interval's guarantee is approximate and was calibrated on compounds more familiar than these; this is the first time it has been checked against measured activity it did not see.

## Per configuration

| regime | seed | RMSE | MAE | Spearman rho |
|---|---|---|---|---|
| random | 42 | 0.922 | 0.773 | +0.301 |
| random | 79 | 0.971 | 0.839 | +0.361 |
| random | 137 | 1.005 | 0.877 | +0.395 |
| scaffold | 42 | 1.041 | 0.910 | +0.416 |
| scaffold | 79 | 0.943 | 0.799 | +0.327 |
| scaffold | 137 | 0.928 | 0.789 | +0.400 |

