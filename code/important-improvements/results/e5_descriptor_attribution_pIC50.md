# E5: descriptor attribution inside the GAT branch

Integrated gradients at the **head input**, the one place where the graph pathway and the descriptor pathway meet as peers: both are slices of the same vector entering the same linear layer, and both take the same baseline, the mean head input over the model's own training pool. E3's node-versus-descriptor magnitudes are not comparable this way, which is why E5 exists as a separate arm.

3 seeds x 2 regimes, frozen checkpoints, nothing retrained. 256-step midpoint rule.

## Controls

| control | result |
|---|---|
| head(z) reproduces model(data) | max abs 1.91e-06 over all 6 |
| completeness: attributions sum to head(z) - head(baseline) | max abs error 0.0111, tolerance 0.05 |
| checkpoint ndim, config, regime, seed | verified, all 6 |
| trap 8: graph count against row count | pass, all 6 |

## The answer

| regime | descriptor share of absolute attribution | graph pathway | descriptor pathway |
|---|---|---|---|
| random | **0.0234 +/- 0.0079** | 6.814 | 0.170 |
| scaffold | **0.0266 +/- 0.0104** | 7.485 | 0.216 |

For contrast, in the **tabular** branch the same six descriptors carry **0.1574** of the mean-absolute-SHAP mass over all 2,054 features (E1's reproduced artefact). The two branches are not doing the same thing.

Per-unit, which is the fairer comparison because the graph pathway has 512 units against the descriptors' 6:

| regime | per graph unit | per descriptor |
|---|---|---|
| random | 0.01331 | 0.02836 |
| scaffold | 0.01462 | 0.03592 |

## The six descriptors

| descriptor | mean absolute attribution | +/- |
|---|---|---|
| MolWt | 0.0470 | 0.0153 |
| MolLogP | 0.0421 | 0.0183 |
| TPSA | 0.0284 | 0.0113 |
| NumHDonors | 0.0368 | 0.0151 |
| NumHAcceptors | 0.0224 | 0.0105 |
| NumRotatableBonds | 0.0161 | 0.0040 |

## What this licenses, and what it does not

**It is a statement about pathways, not about importance in the everyday sense.** A small attribution means the head's output moves little along that slice between the baseline and this molecule. It does not mean the quantity is irrelevant to the chemistry, and it does not mean removing it is free: the graph pathway may already carry the same information, which is exactly what ablation arm 6 tests by removing the descriptors and retraining.

**The baseline is the training-mean molecule, not emptiness.** Every number here is an attribution against an average compound, so a descriptor that matters uniformly across the corpus contributes little by construction. State that before quoting the share.

**Arm 6 is the test.** If the descriptor pathway is negligible here, arm 6 should cost little; if arm 6 costs a lot anyway, the descriptors are reaching the prediction through a route this attribution does not see, and that is a finding in itself.

