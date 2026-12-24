# Does the phase 5 anti-correlation undermine the ranking? (pIC50)

## The conflation this resolves

Two different correlations were being compared as if they were one:

| quantity | what it measures | where it came from |
|---|---|---|
| `rho(true, predicted)` | ranking **skill** | size experiment, **0.513** on 75 labelled out-of-domain compounds |
| `rho(maxT, predicted)` | how prediction varies with **familiarity** | phase 5, **-0.619**, on 30 compounds with no labels |

Phase 5 involves no true values, so it could not have measured ranking ability and does not bear on the 0.513. Nothing about the size experiment changed.

## Test 1: on labelled compounds, do the two coexist?

Pooled across all six configurations, which mixes six models and is therefore a weaker estimate than a within-model one. It is used because the tightest band holds only 2 to 9 compounds per configuration.

| band | n | rho(true, pred) | rho(maxT, pred) | R2 | MCC |
|---|---|---|---|---|---|
| <0.40 | 27 | +0.346 | +0.468 | +0.131 | +0.029 |
| 0.40-0.55 | 38 | +0.868 | +0.053 | +0.766 | +0.773 |
| 0.55-0.70 | 218 | +0.718 | -0.007 | +0.580 | +0.681 |
| >=0.70 | 1709 | +0.906 | +0.085 | +0.818 | +0.766 |

Per regime, mean +/- population std over three seeds:

| regime | band | n | rho(true, pred) | rho(maxT, pred) |
|---|---|---|---|---|
| random | <0.40 | 3.3 | not quoted | not quoted |
| random | 0.40-0.55 | 4.7 | not quoted | not quoted |
| random | 0.55-0.70 | 14.7 | not quoted | not quoted |
| random | >=0.70 | 309.3 | +0.901 +/- 0.017 | -0.074 +/- 0.016 |
| scaffold | <0.40 | 5.7 | not quoted | not quoted |
| scaffold | 0.40-0.55 | 8.0 | not quoted | not quoted |
| scaffold | 0.55-0.70 | 58.0 | +0.688 +/- 0.148 | +0.015 +/- 0.066 |
| scaffold | >=0.70 | 260.3 | +0.900 +/- 0.022 | +0.290 +/- 0.033 |

## Test 2: trend, or two groups?

| subset | n | rho(maxT, predicted) |
|---|---|---|
| all 30 | 30 | -0.609 |
| f-series | 22 | -0.389 |
| B-series | 8 | +0.323 |

The two series differ by **+0.716 pIC50 units** in mean prediction. If the within-series correlations are weak while the all-30 figure is strong, the -0.619 is a between-group difference, not a trend: the model scores triazole-thiones above quinolinones, and the triazole-thiones happen to sit at slightly lower max Tanimoto.

## Test 3: confounders

| subset | feature | rho with prediction |
|---|---|---|
| novel 30 | heavy atoms | +0.727 |
| novel 30 | MolWt | +0.739 |
| novel 30 | set bits | +0.649 |
| test random, vs prediction | heavy atoms | +0.528 |
| test random, vs TRUE | heavy atoms | +0.445 |
| test random, vs prediction | MolWt | +0.514 |
| test random, vs TRUE | MolWt | +0.432 |
| test random, vs prediction | set bits | +0.416 |
| test random, vs TRUE | set bits | +0.358 |
| test scaffold, vs prediction | heavy atoms | +0.534 |
| test scaffold, vs TRUE | heavy atoms | +0.472 |
| test scaffold, vs prediction | MolWt | +0.526 |
| test scaffold, vs TRUE | MolWt | +0.455 |
| test scaffold, vs prediction | set bits | +0.403 |
| test scaffold, vs TRUE | set bits | +0.362 |
| f-series mean | heavy atoms | +22.591 |
| B-series mean | heavy atoms | +30.625 |

A confounder that appears on the labelled test sets as well as on the novel compounds is a property of the model, not something peculiar to the novel set. the project notes already records that size is not the domain failure axis; this extends that test to the predictions themselves.

## Files

- `results/phase3_domain_rank_check_pIC50.csv` every number above
- `figures/phase3_domain_rank_check_pIC50.png` skill against the pattern, and the two series

