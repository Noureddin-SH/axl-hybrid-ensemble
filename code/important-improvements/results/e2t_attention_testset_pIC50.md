# E2 on the held-out test split (N1)

E2's two headline statistics re-measured over each model's own held-out test split instead of the six case studies, five of which are out of domain. Same six cached GATs, same attention forward imported from `06_e2_attention.py`, nothing retrained. Spread is population std (ddof=0) over molecule maps.

## Head specialization, own test split

Mean pairwise correlation between the eight heads' atom maps, per molecule, then averaged over the 332 held-out molecules and the three seeds. The case-study column is E2's value over its six molecules, read from E2's CSV.

| regime | layer | test split | n | case studies |
|---|---|---|---|---|
| random | 1 | 0.047 +/- 0.080 | 996 | 0.028 |
| random | 2 | 0.198 +/- 0.102 | 996 | 0.178 |
| random | 3 | 0.121 +/- 0.066 | 996 | 0.100 |
| scaffold | 1 | 0.076 +/- 0.090 | 996 | 0.059 |
| scaffold | 2 | 0.290 +/- 0.112 | 996 | 0.286 |
| scaffold | 3 | 0.150 +/- 0.123 | 996 | 0.137 |

## Self-attention by layer, own test split

| layer | mean | spread |
|---|---|---|
| 1 | 0.298 | 0.019 |
| 2 | 0.263 | 0.023 |
| 3 | 0.197 | 0.028 |

## Seed agreement, strict: molecules held out by both models

Correlation between head-averaged atom maps from two models that share a regime and differ only in seed, over the pairwise intersections of their test splits, pooled per regime. These are the only molecules neither model trained on.

| regime | layer | test split, both held out | n | case studies |
|---|---|---|---|---|
| random | 1 | 0.835 +/- 0.128 | 98 | 0.718 |
| random | 2 | 0.835 +/- 0.077 | 98 | 0.834 |
| random | 3 | 0.637 +/- 0.121 | 98 | 0.712 |
| scaffold | 1 | 0.705 +/- 0.158 | 71 | 0.437 |
| scaffold | 2 | 0.690 +/- 0.090 | 71 | 0.677 |
| scaffold | 3 | 0.610 +/- 0.231 | 71 | 0.493 |

## Seed agreement, stratified over the union of the test splits

Every molecule held out by at least one seed, scored by all three models. `one_held_out` means the other model of the pair trained on the molecule.

| regime | layer | both held out | n | one held out | n |
|---|---|---|---|---|---|
| random | 1 | 0.835 | 98 | 0.822 | 2602 |
| random | 2 | 0.835 | 98 | 0.826 | 2602 |
| random | 3 | 0.637 | 98 | 0.638 | 2602 |
| scaffold | 1 | 0.705 | 71 | 0.608 | 2704 |
| scaffold | 2 | 0.690 | 71 | 0.682 | 2704 |
| scaffold | 3 | 0.610 | 71 | 0.498 | 2704 |

## Seed agreement against familiarity, layer 3

Familiarity is the min over the pair of each model's max Tanimoto (Morgan r=2, 2048 bits) from the molecule to that model's train+val pool. Spearman rho is over all union molecules and, separately, over the strict stratum only.

| regime | stratum | Spearman rho | p | n |
|---|---|---|---|---|
| random | all_union | -0.000 | 9.99e-01 | 2700 |
| scaffold | all_union | -0.023 | 2.23e-01 | 2775 |
| random | both_held_out | -0.026 | 8.01e-01 | 98 |
| scaffold | both_held_out | -0.377 | 1.20e-03 | 71 |

| regime | familiarity bin | agreement | n |
|---|---|---|---|
| random | <0.50 | 0.630 | 30 |
| random | 0.50-0.70 | 0.647 | 99 |
| random | 0.70-0.85 | 0.633 | 856 |
| random | >=0.85 | 0.640 | 1715 |
| scaffold | <0.50 | 0.481 | 42 |
| scaffold | 0.50-0.70 | 0.526 | 365 |
| scaffold | 0.70-0.85 | 0.501 | 1118 |
| scaffold | >=0.85 | 0.495 | 1250 |

## Sanity check, not a result

GAT-branch RMSE of each reloaded checkpoint on its own test split, to confirm the checkpoint and the rebuilt descriptor scaler pair correctly. Compare with the published GAT-only test RMSE in `code/training/results/`; do not quote these.

| regime | seed | test RMSE | n | RMSE on trained-on molecules | n |
|---|---|---|---|---|---|
| random | 42 | 0.481 | 332 | 0.260 | 568 |
| random | 79 | 0.460 | 332 | 0.275 | 568 |
| random | 137 | 0.578 | 332 | 0.313 | 568 |
| scaffold | 42 | 0.633 | 332 | 0.290 | 593 |
| scaffold | 79 | 0.561 | 332 | 0.293 | 593 |
| scaffold | 137 | 0.529 | 332 | 0.314 | 593 |

## What this does and does not settle

It settles what E2's two statistics are on in-domain, held-out chemistry, which is what a limitation quoted in the paper should rest on; the case studies are illustrations from here on. It does not change what attention is: a within-layer weighting, not an attribution to the output. E3 and E4 remain the evidence for what moves the prediction.

## Figure

- `figures\e2t_seed_agreement_vs_familiarity.png`
