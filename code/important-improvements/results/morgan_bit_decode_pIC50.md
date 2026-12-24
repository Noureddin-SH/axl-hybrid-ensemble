# Morgan bits decoded to substructures

Morgan r=2, 2048 bits, over the 3320-compound locked master. Produced by `04_morgan_bit_decode.py`; no model is loaded, so this describes the featurization and holds for every model in the roster that uses it.

## Summary

| | count | of |
|---|---|---|
| bits ever set | 1968 | 2048 |
| bits never set in this master | 80 | 2048 |
| bits mapping to exactly one environment | 210 | 1968 used |
| bits with a hash collision | 1758 | 1968 used |

The binary collision flag over-penalizes a bit that is 99.5% one environment, so the number an attribution figure actually needs is the dominance of the commonest environment:

| dominance of commonest environment | bits | of used bits |
|---|---|---|
| >= 0.90 | 539 | 27.4% |
| >= 0.75 | 911 | 46.3% |
| >= 0.50 | 1613 | 82.0% |

**How to use this in an attribution figure.** A bit in the `collision = False` set can be named by its substructure unambiguously. A bit in the collision set cannot: quote `top_env_smiles` with `top_env_share` beside it, or list the competing environments from `morgan_bit_environments_pIC50.csv`. A bit with `n_molecules = 0` carries no information in this dataset and any attribution mass on it is an artefact of the model, not chemistry.

## The 40 bits set by the most compounds

| bit | % of master | commonest environment | radius | share | distinct envs |
|---|---|---|---|---|---|
| 1873 | 100.0 | `c` | 0 | 0.99 | 3 |
| 1380 | 100.0 | `c` | 0 | 0.97 | 6 |
| 378 | 99.0 | `n` | 0 | 1.00 | 4 |
| 1152 | 94.8 | `N` | 0 | 0.90 | 5 |
| 1750 | 94.5 | `c(c)c` | 1 | 1.00 | 4 |
| 1452 | 89.8 | `n(c)c` | 1 | 0.94 | 5 |
| 935 | 87.8 | `n` | 0 | 0.57 | 7 |
| 1057 | 86.6 | `C` | 0 | 0.99 | 2 |
| 875 | 80.6 | `c(c)c` | 1 | 0.99 | 3 |
| 926 | 80.5 | `C` | 0 | 0.96 | 9 |
| 807 | 75.5 | `C` | 0 | 0.73 | 5 |
| 650 | 74.2 | `O` | 0 | 0.98 | 6 |
| 1019 | 66.2 | `C` | 0 | 1.00 | 7 |
| 695 | 64.9 | `O` | 0 | 0.99 | 5 |
| 80 | 63.7 | `C` | 0 | 0.99 | 5 |
| 1917 | 62.7 | `O=C` | 1 | 1.00 | 4 |
| 1535 | 61.5 | `c(c)n` | 1 | 0.99 | 6 |
| 191 | 56.5 | `c(c)(c)N` | 1 | 1.00 | 7 |
| 1325 | 54.8 | `C(C)C` | 1 | 1.00 | 3 |
| 843 | 53.2 | `c(cc)c(c)N` | 2 | 0.99 | 6 |
| 1928 | 51.9 | `F` | 0 | 1.00 | 2 |
| 1160 | 50.2 | `c(c)(c)-c` | 1 | 0.99 | 3 |
| 464 | 48.9 | `c(c)n` | 1 | 1.00 | 2 |
| 699 | 46.1 | `Fc` | 1 | 1.00 | 5 |
| 1866 | 45.1 | `c(c)n` | 1 | 0.91 | 8 |
| 486 | 44.9 | `C(c)(N)=O` | 1 | 0.94 | 7 |
| 314 | 43.6 | `O=c` | 1 | 0.63 | 5 |
| 1816 | 42.2 | `N(C)c` | 1 | 0.56 | 3 |
| 1970 | 40.9 | `c(c)(c)O` | 1 | 1.00 | 3 |
| 1145 | 40.0 | `Cn` | 1 | 0.54 | 6 |
| 1991 | 39.6 | `c(c)(c)C` | 1 | 0.83 | 5 |
| 1617 | 36.5 | `O(c)c` | 1 | 1.00 | 2 |
| 1480 | 36.3 | `C(C)N` | 1 | 0.98 | 2 |
| 1357 | 36.0 | `c(c)(c)c` | 1 | 1.00 | 4 |
| 1855 | 34.7 | `n(c)c` | 1 | 0.96 | 4 |
| 1840 | 34.7 | `c(c)(c)F` | 1 | 0.97 | 7 |
| 1088 | 34.6 | `c(c)c` | 1 | 0.93 | 4 |
| 1410 | 34.3 | `c(cc)c(c)F` | 2 | 0.92 | 5 |
| 94 | 32.8 | `c(cc)c(c)O` | 2 | 0.98 | 6 |
| 1670 | 32.6 | `c(c)(c)F` | 1 | 0.99 | 4 |

## Next

Explainability arm E1 joins this table to the SHAP ranking so the ranking reads as substructures rather than bit indices. The `n_molecules` column is also the frequency term plan item 3.2 needs for the frequency-confound check.
