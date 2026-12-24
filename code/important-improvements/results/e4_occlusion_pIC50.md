# E4: fragment occlusion

**The reservation first, because it is not optional.** Deleting a fragment produces a molecule that may be chemically implausible and in most cases was never synthesized. This measures the MODEL'S SENSITIVITY, not a structure-activity relationship. An occlusion delta is a statement about the model.

Delete an atom, a fused ring system or a BRICS fragment, keep the largest remaining piece, re-sanitize, and re-predict with the XGBoost branch, the GAT branch and the Ridge blend. The GAT is the cached `phase5_gat_final_*.pt`; the XGBoost branch is refitted with the hero recipe and checked against the `test_tab` recorded in `arm3a_oof_*.npz` before any delta is computed. Blend weights are read from the same bundle, not refitted.

1118 of 6135 occlusions (18.2%) could not be sanitized and are reported rather than hidden; pulling one atom out of an aromatic ring usually fails.

## The common scale

Mean absolute change in predicted pIC50 when a piece is removed, over the sampled test molecules, mean +/- population std across the six regime-seed models. **This is the comparison E1 and E3 could not make**: same unit, same molecules, both branches.

| occlusion | rows | XGBoost branch | GAT branch | blend | branch agreement |
|---|---|---|---|---|---|
| brics | 2879 | 1.1259 +/- 0.0717 | 1.0032 +/- 0.0699 | 1.0637 +/- 0.0633 | +0.728 +/- 0.057 |
| ring_system | 1454 | 1.1859 +/- 0.0408 | 1.0575 +/- 0.0806 | 1.1224 +/- 0.0405 | +0.722 +/- 0.062 |

`branch agreement` is the correlation between the two branches' deltas over the same occlusions. It is the seed of arm E6: a low value means the branches respond to different chemistry, which is the argument for stacking them at all.

## Per-atom occlusion, case studies

Directly comparable to E2's attention and E3's integrated gradients, since all three are now per atom on the same six molecules. Mean delta over the six models; negative means removing the atom LOWERS the prediction.

| molecule | atoms the GAT misses most | atoms XGBoost misses most |
|---|---|---|
| B4 | O8 (-0.38), Br13 (-0.31), N25 (-0.14) | C7 (-1.66), O8 (-1.45), C2 (-1.34) |
| Br-1 | C6 (-0.91), C4 (-0.76), N3 (-0.68) | C6 (-1.30), Br11 (-1.16), N3 (-0.29) |
| Br-8 | N7 (-1.64), C4 (-1.52), N3 (-1.15) | C4 (-1.45), N3 (-1.27), N7 (-1.08) |
| Br-9 | C4 (-1.84), N7 (-1.77), N3 (-1.40) | C4 (-1.39), N3 (-1.22), N7 (-1.18) |
| Start 0 (B-series) | N1 (-1.07), C2 (-0.92), N0 (-0.86) | C9 (-0.92), C4 (-0.89), O10 (-0.82) |
| oxindole-control | C17 (-3.64), N16 (-3.27), C18 (-2.76) | C17 (-3.97), N16 (-3.77), C18 (-2.83) |

## What this settles and what it does not

- It puts both branches in pIC50 units on the same molecules, which is what E3 could not do.
- It is not SAR and not causal.
- An occluded molecule is off the training distribution, so part of any delta is the model meeting chemistry it has not seen. That is the same applicability-domain effect the paper reports elsewhere, arriving from the inside.
