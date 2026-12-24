# E1: the SHAP baseline, its provenance and its reproduction

## Provenance

**The published SHAP figure is `code/training/figures/shap_global.png`, from `code/training/run_shap_ensemble.py`.** Established by checking every number the conference paper's SHAP subsection quotes against both candidate artefacts:

| feature | paper | `training/figures/` | `code/SHAP/` |
|---|---|---|---|
| MolWt | 0.225 | 0.2250 **match** | 0.2274 |
| Bit 1342 | 0.163 | 0.1633 **match** | 0.1658 |
| TPSA | 0.060 | 0.0597 **match** | 0.0612 |
| LogP | 0.047 | 0.0473 **match** | 0.0470 **match** |
| Bit 1833 | -- | 0.0940 **match** | 0.0923 |
| Bit 865 | -- | 0.0352 **match** | 0.0336 **match** |
| Bit 1852 | -- | 0.0243 **match** | 0.0261 |
| Bit 2004 | -- | 0.0231 **match** | 0.0222 **match** |

`code/SHAP/` is the April paper-proposal version, confirmed by us 2026-09-14. It is superseded, not deleted; do not cite it and do not compare an arm against it.

**Configuration of the published run**, read from the script that produced it:

| | |
|---|---|
| model | hero, parallel GAT + XGBoost, 5-fold stacked |
| regime | random |
| seed | 42 |
| split SHAP is computed on | the 10% test split |
| branch | XGBoost only |
| GAT column | `code/training/cache/gat_ensemble_random_seed42.npz`, read, never retrained |
| SHAP method | exact TreeSHAP, XGBoost native `pred_contribs` |
| features | 2,048 Morgan bits + 6 descriptors |

Attributing only the XGBoost branch is valid because the Ridge meta-model is linear with no intercept, so the ensemble's attribution through the fingerprint/descriptor pathway is the XGBoost-branch attribution scaled by the XGBoost meta-weight. That weight reproduces here as 0.704 against 0.297 for the GAT.

## Reproduction

Re-run in `code/important-improvements/`, from the same locked master and the same cached GAT column. **`code/training/` was not run**: running its own script there would overwrite the published figures and CSV.

| | |
|---|---|
| features compared | 2054 |
| max abs difference, all features | 0.00000 |
| median abs difference | 0.00000 |
| max abs difference, top 50 | 0.00000 |
| Spearman rho, top 50 | 1.0000 |
| top 10 in the same order | True |
| reconstructed ensemble R2 | 0.8268 |
| reconstructed ensemble ROC-AUC | 0.938 |

## The ranking, decoded

Top 30 features with their substructures from plan item 1.4. `dominance` is the share of that bit's occurrences belonging to the named environment; below 0.50 the bit must not be given a single name.

| rank | feature | mean abs SHAP | r(value, SHAP) | substructure | dominance | nameable |
|---|---|---|---|---|---|---|
| 1 | MolWt | 0.2250 | +0.850 | _physicochemical_ | -- | n/a |
| 2 | Bit 1342 | 0.1633 | +0.969 | `c(c(c)O)c(n)N` (r=2) | 0.61 | dominant only |
| 3 | Bit 1833 | 0.0940 | -0.994 | `n(nc)c(c)N` (r=2) | 0.99 | yes |
| 4 | TPSA | 0.0597 | +0.543 | _physicochemical_ | -- | n/a |
| 5 | LogP | 0.0473 | +0.416 | _physicochemical_ | -- | n/a |
| 6 | Bit 233 | 0.0409 | +0.912 | `c(cc)c(c)-n` (r=2) | 0.62 | dominant only |
| 7 | Bit 1582 | 0.0408 | -0.842 | `c(n)(n)N` (r=1) | 0.99 | yes |
| 8 | Bit 865 | 0.0352 | -0.984 | `c(cc)(Oc)c(c)c` (r=2) | 0.94 | yes |
| 9 | Bit 690 | 0.0263 | -0.964 | `N(C)c` (r=1) | 0.67 | dominant only |
| 10 | NumHAcceptors | 0.0252 | +0.051 | _physicochemical_ | -- | n/a |
| 11 | Bit 352 | 0.0250 | +0.934 | `c(c)(c)-c` (r=1) | 0.95 | yes |
| 12 | Bit 1852 | 0.0243 | -0.951 | `n(c)(-c)n` (r=1) | 0.76 | with share |
| 13 | Bit 2004 | 0.0231 | -0.974 | `n(c)n` (r=1) | 0.97 | yes |
| 14 | Bit 1453 | 0.0201 | -0.929 | `FC` (r=1) | 0.94 | yes |
| 15 | Bit 908 | 0.0183 | +0.962 | `C(C)n` (r=1) | 0.81 | with share |
| 16 | NumRotatableBonds | 0.0168 | +0.051 | _physicochemical_ | -- | n/a |
| 17 | Bit 743 | 0.0156 | -0.935 | `c(nc)c(c)-c` (r=2) | 0.82 | with share |
| 18 | Bit 1171 | 0.0145 | +0.717 | `N` (r=0) | 0.91 | yes |
| 19 | Bit 486 | 0.0139 | +0.923 | `C(c)(N)=O` (r=1) | 0.94 | yes |
| 20 | Bit 45 | 0.0136 | -0.843 | `c(c)(c)n` (r=1) | 0.99 | yes |
| 21 | NumHDonors | 0.0129 | +0.865 | _physicochemical_ | -- | n/a |
| 22 | Bit 260 | 0.0127 | +0.743 | `c(nc)c(c)c` (r=2) | 0.99 | yes |
| 23 | Bit 314 | 0.0120 | +0.774 | `O=c` (r=1) | 0.63 | dominant only |
| 24 | Bit 214 | 0.0113 | +0.959 | `C(CC)(CC)Cn` (r=2) | 0.71 | dominant only |
| 25 | Bit 1855 | 0.0112 | -0.893 | `n(c)c` (r=1) | 0.96 | yes |
| 26 | Bit 1088 | 0.0111 | -0.897 | `c(c)c` (r=1) | 0.93 | yes |
| 27 | Bit 1670 | 0.0110 | +0.728 | `c(c)(c)F` (r=1) | 0.99 | yes |
| 28 | Bit 993 | 0.0108 | +0.945 | `n(cc)c(c)N` (r=2) | 0.57 | dominant only |
| 29 | Bit 262 | 0.0106 | -0.634 | `C(F)(F)(F)c(c)c` (r=2) | 0.77 | with share |
| 30 | Bit 319 | 0.0104 | -0.822 | `c(c)(c)S` (r=1) | 0.88 | with share |

Of the top 30: 6 descriptors and 24 Morgan bits. 13 of the bits are nameable unambiguously; 0 must be reported by index and environment list rather than by a name.
