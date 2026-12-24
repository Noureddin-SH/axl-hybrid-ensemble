# E3: integrated gradients

An attribution to the OUTPUT, unlike attention. Over the node feature matrix and the six scaled descriptors, with `edge_index` and `edge_attr` held fixed: the topology and bond features are the molecule's identity, not a continuous quantity a straight-line path runs through. **The baseline is this molecule's skeleton with featureless atoms, not an empty system**, and every number below is an attribution against that. Say so in the chapter rather than letting "baseline" sound like emptiness.

256-step midpoint Riemann sum. Two baselines: `zero` node features, and the `train-mean` node vector over the model's own training pool. The descriptor baseline is zero in both, which is not an oversight: descriptors are standardized on the training pool, so zero in scaled space is the training-mean molecule. The two baselines therefore isolate the node-feature choice.

## 1. The correctness check

Integrated gradients must satisfy completeness: the attributions sum to `f(x) - f(baseline)`. This is the control that says the implementation is right.

| baseline | scope | worst absolute error | worst relative |
|---|---|---|---|
| zero | case studies | 0.0123 | 1.19e-02 |
| zero | full test split | 0.0327 | 1.71e-02 |
| train-mean | case studies | 0.0188 | 8.65e-03 |
| train-mean | full test split | 0.0270 | 2.13e-02 |

**PASSES**: worst absolute error 0.0327 pIC50 against a 0.05 tolerance, which is about a tenth of the test RMSE. The relative column is computed only over molecules with |f(x) - f(baseline)| >= 0.5: a molecule the model scores at its own baseline divides a small absolute error by a smaller number, and the ratio says nothing about the implementation.

The residual is quadrature, not error. The midpoint Riemann sum converges, re-measured on the case studies every run:

| steps | max abs completeness error | mean |
|---|---|---|
| 64 | 0.0540 | 0.0196 |
| 256 | 0.0123 | 0.0043 |
| 1024 | 0.0024 | 0.0012 |

The error falls roughly as 1/steps rather than 1/steps^2 because ELU and ReLU put kinks on the path, which is what a midpoint rule over a piecewise-smooth function does. The production run uses 256 steps.

## 2. Where the attribution sits

Over each model's own test split, mean +/- population std over the six regime-seed models. **Two columns, and the second is the fair one.** A block's raw sum scales with how many values it holds: 31 features on every atom against six descriptors on the molecule, so a 35-atom compound offers the graph side hundreds of values and the descriptor side six. Comparing raw sums across that gap measures dimensionality. The per-active-value column divides by the number of values that actually move off the baseline.

### baseline: zero

| group | kind | sum per molecule | share of sum | active values | per active value |
|---|---|---|---|---|---|
| element | node | 2.4815 +/- 0.4116 | 33.8% | 39.0 | 0.0638 |
| degree | node | 2.1941 +/- 0.2596 | 29.9% | 39.0 | 0.0563 |
| hydrogens | node | 1.7765 +/- 0.1866 | 24.2% | 39.0 | 0.0455 |
| MolWt | descriptor | 0.0339 +/- 0.0050 | 0.5% | 1.0 | 0.0339 |
| NumHDonors | descriptor | 0.0246 +/- 0.0070 | 0.3% | 1.0 | 0.0246 |
| TPSA | descriptor | 0.0237 +/- 0.0070 | 0.3% | 1.0 | 0.0237 |
| aromatic | node | 0.4878 +/- 0.1869 | 6.6% | 22.1 | 0.0221 |
| MolLogP | descriptor | 0.0206 +/- 0.0069 | 0.3% | 1.0 | 0.0206 |
| NumHAcceptors | descriptor | 0.0158 +/- 0.0040 | 0.2% | 1.0 | 0.0158 |
| NumRotatableBonds | descriptor | 0.0153 +/- 0.0055 | 0.2% | 1.0 | 0.0153 |
| formal_charge | node | 0.2699 +/- 0.0341 | 3.7% | 39.0 | 0.0069 |

By raw sum: 98.2% graph, 1.8% descriptors. Per active value: graph 0.0389, descriptors 0.0223, a ratio of 1.75x.

### baseline: train-mean

| group | kind | sum per molecule | share of sum | active values | per active value |
|---|---|---|---|---|---|
| MolWt | descriptor | 0.0363 +/- 0.0076 | 0.4% | 1.0 | 0.0363 |
| MolLogP | descriptor | 0.0242 +/- 0.0086 | 0.3% | 1.0 | 0.0242 |
| NumHDonors | descriptor | 0.0242 +/- 0.0067 | 0.3% | 1.0 | 0.0242 |
| TPSA | descriptor | 0.0241 +/- 0.0082 | 0.3% | 1.0 | 0.0241 |
| degree | node | 2.9328 +/- 0.5203 | 34.5% | 156.1 | 0.0188 |
| NumRotatableBonds | descriptor | 0.0173 +/- 0.0058 | 0.2% | 1.0 | 0.0173 |
| NumHAcceptors | descriptor | 0.0160 +/- 0.0041 | 0.2% | 1.0 | 0.0160 |
| hydrogens | node | 2.2430 +/- 0.2260 | 26.4% | 156.1 | 0.0144 |
| aromatic | node | 0.5432 +/- 0.2026 | 6.4% | 39.0 | 0.0140 |
| element | node | 2.6313 +/- 0.3084 | 31.0% | 351.1 | 0.0075 |
| formal_charge | node | 0.0019 +/- 0.0007 | 0.0% | 117.0 | 0.0000 |

By raw sum: 98.3% graph, 1.7% descriptors. Per active value: graph 0.0109, descriptors 0.0237, a ratio of 0.46x.

## 3. What E3 cannot settle: graph against descriptors

**The graph-against-descriptor balance is not baseline-robust, so E3 does not answer it.** The raw split is 98% graph either way, but that is dimensionality: hundreds of node values against six descriptors. Normalizing per active value does not rescue the comparison, because the denominator means different things under the two baselines. Against a zero baseline one bit per atom per one-hot block moves, so about 39 values are active per block on a 39-atom molecule; against the train-mean baseline the mean node vector is dense, so nearly every one of the 31 features on every atom moves and the element block alone counts about 351. The two normalizations disagree in DIRECTION: the graph leads 1.75x against the zero baseline and trails at 0.46x against the train-mean one.

Report that disagreement rather than picking the flattering number. **E5 is the arm that settles this particular question**: it attributes the GAT branch to its six descriptor inputs directly. E4 answers the neighbouring and also-open question, how the two BRANCHES compare, by measuring both in pIC50 units on the same molecules. They are not the same question and neither substitutes for the other: E4 compares XGBoost against GAT, E3 and E5 look inside the GAT.

## 4. What IS robust in E3

The ranking of the five node blocks by raw sum, which is a fair comparison because all five are per-atom features of the same node vector. Element identity, degree and hydrogen count carry the attribution under BOTH baselines; aromaticity is far behind and formal charge is last. Formal charge collapses from 3.7% to 0.0% when the baseline moves from zero to the training mean, which is the sensitivity check earning its place: almost every atom carries the neutral one-hot, so against a zero baseline its attribution is mostly the cost of switching on a near-universal bit rather than chemistry.

Block sizes still differ (10, 7, 7, 1, 6 dimensions), so the single aromatic bit at 6.6% of the sum is doing more per dimension than its rank suggests.

## 5. The 44 named features (N2)

The block table above broken into its columns: the 31 node features by name (10 element types, 7 degrees, 7 hydrogen counts, aromatic, 6 formal charges) plus the six descriptors, over each model's own test split, mean +/- population std over the six models. These 44 features are fixed-length and shared across every molecule, which is the closest thing the GAT admits to a SHAP-style global ranking. `share` is of the total over all 44, so the node rows sum to the block shares in section 2. `atoms set` is how many atoms per molecule carry the bit; a column can rank high because it is common (`element=C`) or because it matters per atom, and the per-active-value column separates the two. The signed column is the direction: positive raises the predicted pIC50 relative to the baseline.

**Read the two baselines together.** Against the zero baseline only the bit an atom carries moves, so a column's attribution is the cost of that bit being on. Against the train-mean baseline every column moves on every atom, and a near-universal bit (`charge=0`, `element=C`) is attributed relative to its own prevalence. A feature that ranks high under both is robust; one that ranks high under zero only is largely prevalence.

### baseline: zero

| rank | feature | block | abs per molecule | share | signed per molecule | atoms set | per active value |
|---|---|---|---|---|---|---|---|
| 1 | `element=C` | element | 1.2712 +/- 0.2761 | 17.3% | +0.7380 +/- 0.4272 | 28.36 | 0.0450 |
| 2 | `degree=3` | degree | 1.1060 +/- 0.2377 | 15.1% | +0.8020 +/- 0.3296 | 13.22 | 0.0837 |
| 3 | `H_count=0` | hydrogens | 0.8421 +/- 0.1527 | 11.5% | +0.2378 +/- 0.2022 | 19.33 | 0.0435 |
| 4 | `element=N` | element | 0.7365 +/- 0.1306 | 10.0% | +0.2621 +/- 0.1423 | 6.13 | 0.1199 |
| 5 | `degree=2` | degree | 0.7255 +/- 0.1481 | 9.9% | +0.1324 +/- 0.3998 | 19.95 | 0.0364 |
| 6 | `H_count=1` | hydrogens | 0.5442 +/- 0.0796 | 7.4% | +0.2226 +/- 0.1393 | 12.48 | 0.0436 |
| 7 | `aromatic` | aromatic | 0.4878 +/- 0.1706 | 6.6% | -0.0871 +/- 0.2799 | 22.06 | 0.0221 |
| 8 | `element=O` | element | 0.3146 +/- 0.0881 | 4.3% | +0.2728 +/- 0.0722 | 3.12 | 0.1014 |
| 9 | `degree=1` | degree | 0.3123 +/- 0.0690 | 4.3% | +0.1442 +/- 0.0639 | 5.50 | 0.0563 |
| 10 | `charge=0` | formal_charge | 0.2691 +/- 0.0314 | 3.7% | -0.0666 +/- 0.1060 | 38.99 | 0.0069 |
| 11 | `H_count=2` | hydrogens | 0.2151 +/- 0.0615 | 2.9% | +0.1397 +/- 0.1130 | 5.22 | 0.0419 |
| 12 | `H_count=3` | hydrogens | 0.1751 +/- 0.0312 | 2.4% | +0.1344 +/- 0.0483 | 1.98 | 0.0891 |
| 13 | `element=F` | element | 0.1155 +/- 0.0462 | 1.6% | +0.0216 +/- 0.0514 | 1.11 | 0.1050 |
| 14 | `degree=4` | degree | 0.0503 +/- 0.0193 | 0.7% | +0.0264 +/- 0.0214 | 0.34 | 0.1475 |
| 15 | `MolWt` | descriptor | 0.0339 +/- 0.0045 | 0.5% | +0.0058 +/- 0.0082 |  | 0.0339 |
| 16 | `NumHDonors` | descriptor | 0.0246 +/- 0.0063 | 0.3% | +0.0025 +/- 0.0038 |  | 0.0246 |
| 17 | `TPSA` | descriptor | 0.0237 +/- 0.0064 | 0.3% | +0.0022 +/- 0.0053 |  | 0.0237 |
| 18 | `element=Cl` | element | 0.0225 +/- 0.0076 | 0.3% | +0.0177 +/- 0.0083 | 0.11 | 0.2055 |
| 19 | `MolLogP` | descriptor | 0.0206 +/- 0.0063 | 0.3% | +0.0033 +/- 0.0029 |  | 0.0206 |
| 20 | `element=S` | element | 0.0172 +/- 0.0091 | 0.2% | +0.0023 +/- 0.0084 | 0.15 | 0.1069 |
| 21 | `NumHAcceptors` | descriptor | 0.0158 +/- 0.0037 | 0.2% | +0.0006 +/- 0.0021 |  | 0.0158 |
| 22 | `NumRotatableBonds` | descriptor | 0.0153 +/- 0.0050 | 0.2% | +0.0014 +/- 0.0017 |  | 0.0153 |
| 23 | `element=Br` | element | 0.0040 +/- 0.0021 | 0.1% | +0.0018 +/- 0.0018 | 0.02 | 0.2472 |
| 24 | `charge=1` | formal_charge | 0.0008 +/- 0.0006 | 0.0% | -0.0005 +/- 0.0007 | 0.02 | 0.0403 |
| 25 | `charge=-1` | formal_charge | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0024 |
| 26 | `element=P` | element | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 27 | `element=I` | element | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 28 | `degree=0` | degree | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 29 | `element=Unknown` | element | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 30 | `degree=5` | degree | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 31 | `degree=Other` | degree | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 32 | `H_count=5` | hydrogens | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 33 | `H_count=Other` | hydrogens | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 34 | `charge=-2` | formal_charge | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 35 | `H_count=4` | hydrogens | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 36 | `charge=2` | formal_charge | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 37 | `charge=Other` | formal_charge | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |

### baseline: train-mean

| rank | feature | block | abs per molecule | share | signed per molecule | atoms set | per active value |
|---|---|---|---|---|---|---|---|
| 1 | `degree=3` | degree | 1.4321 +/- 0.3189 | 16.9% | +0.5212 +/- 0.1328 | 13.22 | 0.0367 |
| 2 | `element=N` | element | 1.0165 +/- 0.1521 | 12.0% | +0.3912 +/- 0.1307 | 6.13 | 0.0261 |
| 3 | `degree=2` | degree | 0.9306 +/- 0.1437 | 11.0% | +0.4386 +/- 0.0516 | 19.95 | 0.0239 |
| 4 | `element=C` | element | 0.9221 +/- 0.1388 | 10.9% | +0.2953 +/- 0.0488 | 28.36 | 0.0236 |
| 5 | `H_count=0` | hydrogens | 0.8602 +/- 0.1166 | 10.1% | +0.2375 +/- 0.0509 | 19.33 | 0.0220 |
| 6 | `H_count=1` | hydrogens | 0.7249 +/- 0.0993 | 8.5% | +0.2300 +/- 0.0780 | 12.48 | 0.0185 |
| 7 | `aromatic` | aromatic | 0.5432 +/- 0.1849 | 6.4% | +0.1223 +/- 0.0932 | 22.06 | 0.0140 |
| 8 | `degree=1` | degree | 0.5015 +/- 0.1074 | 5.9% | +0.1807 +/- 0.0407 | 5.50 | 0.0128 |
| 9 | `element=O` | element | 0.4536 +/- 0.0952 | 5.3% | +0.2640 +/- 0.0451 | 3.12 | 0.0116 |
| 10 | `H_count=2` | hydrogens | 0.3903 +/- 0.0554 | 4.6% | +0.1647 +/- 0.0476 | 5.22 | 0.0100 |
| 11 | `H_count=3` | hydrogens | 0.2677 +/- 0.0217 | 3.2% | +0.1530 +/- 0.0287 | 1.98 | 0.0069 |
| 12 | `element=F` | element | 0.1773 +/- 0.0389 | 2.1% | +0.0591 +/- 0.0498 | 1.11 | 0.0045 |
| 13 | `degree=4` | degree | 0.0686 +/- 0.0181 | 0.8% | +0.0356 +/- 0.0184 | 0.34 | 0.0018 |
| 14 | `MolWt` | descriptor | 0.0363 +/- 0.0069 | 0.4% | +0.0057 +/- 0.0091 |  | 0.0363 |
| 15 | `element=Cl` | element | 0.0292 +/- 0.0101 | 0.3% | +0.0191 +/- 0.0103 | 0.11 | 0.0008 |
| 16 | `element=S` | element | 0.0271 +/- 0.0121 | 0.3% | +0.0047 +/- 0.0086 | 0.15 | 0.0007 |
| 17 | `MolLogP` | descriptor | 0.0242 +/- 0.0078 | 0.3% | +0.0024 +/- 0.0042 |  | 0.0242 |
| 18 | `NumHDonors` | descriptor | 0.0242 +/- 0.0061 | 0.3% | +0.0024 +/- 0.0040 |  | 0.0242 |
| 19 | `TPSA` | descriptor | 0.0241 +/- 0.0075 | 0.3% | +0.0037 +/- 0.0039 |  | 0.0241 |
| 20 | `NumRotatableBonds` | descriptor | 0.0173 +/- 0.0053 | 0.2% | +0.0020 +/- 0.0024 |  | 0.0173 |
| 21 | `NumHAcceptors` | descriptor | 0.0160 +/- 0.0038 | 0.2% | +0.0017 +/- 0.0018 |  | 0.0160 |
| 22 | `element=Br` | element | 0.0054 +/- 0.0025 | 0.1% | +0.0022 +/- 0.0021 | 0.02 | 0.0001 |
| 23 | `charge=1` | formal_charge | 0.0016 +/- 0.0006 | 0.0% | -0.0002 +/- 0.0003 | 0.02 | 0.0000 |
| 24 | `charge=0` | formal_charge | 0.0003 +/- 0.0001 | 0.0% | -0.0000 +/- 0.0001 | 38.99 | 0.0000 |
| 25 | `charge=-1` | formal_charge | 0.0001 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 26 | `element=P` | element | 0.0000 +/- 0.0000 | 0.0% | -0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 27 | `element=I` | element | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 28 | `degree=0` | degree | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 29 | `element=Unknown` | element | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 30 | `degree=5` | degree | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 31 | `degree=Other` | degree | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 32 | `H_count=5` | hydrogens | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 33 | `H_count=Other` | hydrogens | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 34 | `charge=-2` | formal_charge | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 35 | `H_count=4` | hydrogens | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 36 | `charge=2` | formal_charge | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |
| 37 | `charge=Other` | formal_charge | 0.0000 +/- 0.0000 | 0.0% | +0.0000 +/- 0.0000 | 0.00 | 0.0000 |

Figure: `figures\e3_columns_testset.png`.

## What this does and does not say

- It is an attribution to the model's output, so unlike attention it can bear weight under questioning.
- It is not causal and not a statement about binding.
- The zero baseline is the method's honest weak point: a featureless atom is not a molecule. The train-mean baseline is the sensitivity check, and both are reported above.
- Bond features and topology are not attributed, so a conclusion of the form "the model ignores connectivity" is not available from this arm; the degree and aromatic blocks are what connectivity reaches the attribution through.
