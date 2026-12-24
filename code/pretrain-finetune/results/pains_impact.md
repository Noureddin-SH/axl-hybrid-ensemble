# PAINS impact, measured

Computed by `code/pretrain-finetune/37_pains_impact.py`, read-only, from predictions already on disk. Nothing was trained.

- master: `axl_master_expanded.csv`
- fingerprint: Morgan radius 2, 2048 bits, chirality on

## 1. The flag, re-derived

- master compounds: 3,797
- PAINS-flagged in the locked first 3,320: **0**
- PAINS-flagged among the 477 additions: **60**
- total flagged: **60** (1.58% of the master)

This reproduces the audit exactly (0 and 60), so the flag used below is the audit's flag.

Of the 60 flagged compounds, 24 are labelled active (pIC50 >= 7.0) and 36 inactive; their pIC50 runs 4.15 to 9.31 (median 6.26, master median 6.96).

## 2. The held-out test splits

Flagged compounds per test split:

| regime | seed | test compounds | flagged | share |
|---|---|---|---|---|
| random | 42 | 380 | 8 | 2.11% |
| random | 79 | 380 | 6 | 1.58% |
| random | 137 | 380 | 11 | 2.89% |
| scaffold | 42 | 380 | 5 | 1.32% |
| scaffold | 79 | 380 | 6 | 1.58% |
| scaffold | 137 | 380 | 3 | 0.79% |

Each configuration at its reported blend. Mean +/- population std over seeds 42, 79 and 137. The scaffold regime leads, per the standing rule; the two regimes are never averaged together.

**scaffold regime**

| configuration | n | R2 all | R2 PAINS-free | delta | RMSE all | RMSE PAINS-free | delta |
|---|---|---|---|---|---|---|---|
| ranking (w000) | 375 | 0.7060 +/- 0.0672 | 0.7183 +/- 0.0692 | +0.0123 | 0.5746 +/- 0.0422 | 0.5613 +/- 0.0456 | -0.0133 |
| accuracy (w025) | 375 | 0.7517 +/- 0.0288 | 0.7584 +/- 0.0288 | +0.0068 | 0.5317 +/- 0.0180 | 0.5238 +/- 0.0159 | -0.0078 |
| balanced (w050) | 375 | 0.7367 +/- 0.0331 | 0.7450 +/- 0.0381 | +0.0083 | 0.5473 +/- 0.0259 | 0.5375 +/- 0.0292 | -0.0098 |

**random regime**

| configuration | n | R2 all | R2 PAINS-free | delta | RMSE all | RMSE PAINS-free | delta |
|---|---|---|---|---|---|---|---|
| ranking (w000) | 371 | 0.7797 +/- 0.0227 | 0.7932 +/- 0.0078 | +0.0135 | 0.5166 +/- 0.0242 | 0.5004 +/- 0.0057 | -0.0162 |
| accuracy (w025) | 371 | 0.8141 +/- 0.0241 | 0.8278 +/- 0.0111 | +0.0137 | 0.4741 +/- 0.0287 | 0.4564 +/- 0.0118 | -0.0177 |
| balanced (w050) | 371 | 0.8174 +/- 0.0216 | 0.8320 +/- 0.0085 | +0.0146 | 0.4701 +/- 0.0256 | 0.4510 +/- 0.0095 | -0.0191 |

Largest movement anywhere in the grid of three configurations x two regimes x seven blends:

- R2: **+0.0157** at balanced, random, w100
- RMSE: **-0.0204** at balanced, random, w100
- Spearman: **+0.0073** at ranking, scaffold, w025

The project's stated noise threshold is 0.02, and three replicates of one configuration's ranking spread 0.019. Every movement above is to be read against that.

## 3. Are the flagged compounds near the evaluation sets?

| set | compounds | nearest master compound is flagged | a flagged compound within 0.50 | highest Tanimoto to a flagged compound |
|---|---|---|---|---|
| external_74 | 74 | 1 | 1 | 0.667 |
| novel_44 | 44 | 0 | 0 | 0.282 |

A flagged compound inside the similarity cut of an evaluation compound is the case where its presence in training could have shaped that compound's prediction directly.

Of the 60 flagged compounds, 30 appear in at least one of the six test splits; the rest were in training or validation throughout.
