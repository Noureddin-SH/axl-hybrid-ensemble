# The nine configurations against the measured assay

Computed by `code/pretrain-finetune/41_assay_comparison.py`, read-only. Nothing was trained.

**The assay is a single concentration at 10 uM, reported as per cent inhibition. It is not an IC50**, so it is never placed on a pIC50 axis here; it is used only to ORDER the compounds and to split them into active and inactive.

**14 of the 44 were tested**: Br-10, Br-11, Br-12, 21f, Br-4, Br-8, Br-7, Br-1, Br-2, Br-6, Br-9, Br-3, Br-5, 13f.

| compound | % inhibition | called |
|---|---|---|
| Br-10 | 76.26 | **ACTIVE** |
| Br-11 | 75.62 | **ACTIVE** |
| Br-12 | 71.66 | **ACTIVE** |
| 21f | 71.08 | **ACTIVE** |
| Br-4 | 54.70 | inactive |
| Br-8 | 49.14 | inactive |
| Br-7 | 48.43 | inactive |
| Br-1 | 45.94 | inactive |
| Br-2 | 39.03 | inactive |
| Br-6 | 33.21 | inactive |
| Br-9 | 28.15 | inactive |
| Br-3 | 26.30 | inactive |
| Br-5 | 22.01 | inactive |
| 13f | 9.40 | inactive |

The lowest active is 71.08% and the highest inactive 54.70%, a gap of **16.4 points**, so the binary call is not borderline.

## How each configuration ordered the 14

Spearman is against per cent inhibition over all 14, so it uses the graded readout. AUC is the 4 actives against the 10 inactives, with an exact permutation p over all 1,001 labellings; **at this size an AUC below about 0.90 cannot reach p < 0.05**.

| configuration | models | Spearman | AUC | p | top-4 hits | mean rank of the 4 | worst |
|---|---|---|---|---|---|---|---|
| accuracy | post-correction | -0.042 | 0.700 | 0.152 | 2/4 | 5.50 | 12 |
| accuracy | pre-correction | -0.042 | 0.675 | 0.187 | 2/4 | 5.75 | 12 |
| accuracy | six-partition | +0.108 | 0.650 | 0.227 | 2/4 | 6.00 | 11 |
| balanced | post-correction | +0.226 | 0.500 | 0.527 | 1/4 | 7.50 | 13 |
| balanced | pre-correction | +0.305 | 0.525 | 0.472 | 1/4 | 7.25 | 13 |
| balanced | six-partition | +0.503 | 0.700 | 0.152 | 2/4 | 5.50 | 10 |
| docking | affinity | +0.363 | 0.550 | 0.420 | 1/4 | 7.00 | 12 |
| ranking | post-correction | +0.007 | 0.450 | 0.633 | 0/4 | 8.00 | 12 |
| ranking | pre-correction | +0.235 | 0.500 | 0.527 | 1/4 | 7.50 | 14 |
| ranking | six-partition | +0.429 | 0.900 | 0.012 | 3/4 | 3.50 | 6 |

Ordered by AUC, then by Spearman:

1. **ranking / six-partition** AUC 0.900, Spearman +0.429, top-4 3/4, ranks Br-10:6 Br-11:4 Br-12:1 21f:3
2. **balanced / six-partition** AUC 0.700, Spearman +0.503, top-4 2/4, ranks Br-10:6 Br-11:4 Br-12:2 21f:10
3. **accuracy / post-correction** AUC 0.700, Spearman -0.042, top-4 2/4, ranks Br-10:7 Br-11:12 Br-12:2 21f:1
4. **accuracy / pre-correction** AUC 0.675, Spearman -0.042, top-4 2/4, ranks Br-10:3 Br-11:12 Br-12:7 21f:1
5. **accuracy / six-partition** AUC 0.650, Spearman +0.108, top-4 2/4, ranks Br-10:10 Br-11:11 Br-12:2 21f:1
6. **docking / affinity** AUC 0.550, Spearman +0.363, top-4 1/4, ranks Br-10:6 Br-11:8 Br-12:2 21f:12
7. **balanced / pre-correction** AUC 0.525, Spearman +0.305, top-4 1/4, ranks Br-10:5 Br-11:7 Br-12:4 21f:13
8. **ranking / pre-correction** AUC 0.500, Spearman +0.235, top-4 1/4, ranks Br-10:7 Br-11:8 Br-12:1 21f:14
9. **balanced / post-correction** AUC 0.500, Spearman +0.226, top-4 1/4, ranks Br-10:3 Br-11:8 Br-12:6 21f:13
10. **ranking / post-correction** AUC 0.450, Spearman +0.007, top-4 0/4, ranks Br-10:7 Br-11:5 Br-12:8 21f:12

## Where each model put the four actives

Rank within the 14 tested, 1 being the highest prediction.

| configuration | models | Br-10 | Br-11 | Br-12 | 21f |
|---|---|---|---|---|---|
| accuracy | post-correction | 7 | 12 | 2 | 1 |
| accuracy | pre-correction | 3 | 12 | 7 | 1 |
| accuracy | six-partition | 10 | 11 | 2 | 1 |
| balanced | post-correction | 3 | 8 | 6 | 13 |
| balanced | pre-correction | 5 | 7 | 4 | 13 |
| balanced | six-partition | 6 | 4 | 2 | 10 |
| docking | affinity | 6 | 8 | 2 | 12 |
| ranking | post-correction | 7 | 5 | 8 | 12 |
| ranking | pre-correction | 7 | 8 | 1 | 14 |
| ranking | six-partition | 6 | 4 | 1 | 3 |

