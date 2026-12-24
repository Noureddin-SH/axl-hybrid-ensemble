# Arm 3D: family-trained versus AXL-only (pIC50 track)

Wall time nan minutes. Every number is mean +/- population std over three seeds, measured on the **held-out AXL test set only**. Nothing is pooled across targets.

## The question

Are multi-target models more or less accurate than single-target ones? Arm 3A trained the identical ensemble on 2,988 AXL compounds; arm 3D trains it on those plus 1,949 MERTK and TYRO3 structures, 1.65x the data, and both are evaluated on the same 332 AXL compounds. Only the training data differs: same architecture, hyperparameters, splits, seeds and stacking.

## Result

| regime | arm 3A, AXL only | arm 3D, TAM family | change |
|---|---|---|---|
| scaffold | 0.7722 +/- 0.0390 | 0.7628 +/- 0.0421 | **-0.0094 +/- 0.0200** |
| random | 0.8101 +/- 0.0361 | 0.8051 +/- 0.0287 | **-0.0050 +/- 0.0095** |

| regime | metric | arm 3A | arm 3D |
|---|---|---|---|
| scaffold | RMSE | 0.5237 +/- 0.0447 | 0.5335 +/- 0.0311 |
| scaffold | ROC_AUC | 0.9401 +/- 0.0129 | 0.9369 +/- 0.0108 |
| random | RMSE | 0.4741 +/- 0.0466 | 0.4810 +/- 0.0370 |
| random | ROC_AUC | 0.9392 +/- 0.0016 | 0.9309 +/- 0.0104 |

### Per seed, paired on the same split

| regime | seed | arm 3A R2 | arm 3D R2 | change | GAT epochs | minutes |
|---|---|---|---|---|---|---|
| scaffold | 42 | 0.7401 | 0.7094 | -0.0307 | 130 | 168.2 |
| scaffold | 79 | 0.8271 | 0.8123 | -0.0148 | 125 | 183.1 |
| scaffold | 137 | 0.7493 | 0.7666 | +0.0173 | 118 | 188.3 |
| random | 42 | 0.8255 | 0.8100 | -0.0154 | 121 | 184.6 |
| random | 79 | 0.8446 | 0.8375 | -0.0071 | 111 | 158.3 |
| random | 137 | 0.7602 | 0.7678 | +0.0076 | 112 | 188.9 |

Per-seed R2 swings by roughly 0.09 in this project, so read the three-seed mean and never a single seed. Two seeds moving the same way is not a signal; arm 3A recorded that trap twice.

### Sensitivity: where the meta-learner is fitted

The stacking Ridge is fitted on out-of-fold predictions. With TAM rows in the training set those predictions include TAM compounds, so the meta-learner is partly calibrated on a different target. Refitting it on the AXL rows alone separates 'the branches learned something' from 'the meta-learner got confused'.

| regime | Ridge on AXL OOF (headline) | Ridge on all OOF (check) |
|---|---|---|
| scaffold | 0.7628 +/- 0.0421 | 0.7629 +/- 0.0427 |
| random | 0.8051 +/- 0.0287 | 0.8053 +/- 0.0281 |

## Controls

| control | result |
|---|---|
| TAM structures in the AXL test set | 0, asserted per configuration |
| TAM structures duplicating AXL training rows | 0, asserted |
| augmented rows surviving graph construction | all, asserted |
| graph labels match the augmented frame | asserted |
| AXL test set identical to arm 3A's | same `get_split(regime, seed)` |

## Artifacts

- `results/phase3_arm3d_tam_pIC50.csv` per regime and seed
- `figures/phase3_arm3d_tam_pIC50.png` the comparison and the per-seed change
- `cache/arm3d_gat_*_fold*.pt` the 30 fold models
- `cache/arm3d_gat_*_final.pt` the 6 final models
- `cache/arm3d_gat_*.npz` carries `fold_test`, each fold model's predictions on the AXL test set. **This is what true CV+ needs**, and it is the artifact arm 3A did not save.

