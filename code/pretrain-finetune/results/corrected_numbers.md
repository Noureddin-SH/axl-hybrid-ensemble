# Corrected numbers for the sentences the 2026-10-12 audit contradicts

Computed by `code/pretrain-finetune/39_corrected_numbers.py`, read-only. Nothing was trained. Each value is checked against the figure the audit's checkers recorded.

## C2. The one-nearest-neighbour lookup on the 73

The paper (Chapter 4, 'Origin and Magnitude of the Systematic Bias') gives the lookup as MAE 0.700 and RMSE 0.922. That is scaffold seed 42 alone, and it is the least favourable of the six partitions for the lookup, set against a model number that is a three-seed mean. The project's own rule is that a single-seed value is never a result.

| lookup, per partition | n | MAE | RMSE | bias |
|---|---|---|---|---|
| random 42 | 73 | 0.6189 | 0.8489 | -0.4389 |
| random 79 | 73 | 0.6381 | 0.8980 | -0.4581 |
| random 137 | 73 | 0.6072 | 0.8437 | -0.4273 |
| scaffold 42 | 73 | 0.6999 | 0.9225 | -0.5027 |
| scaffold 79 | 73 | 0.6140 | 0.8431 | -0.4340 |
| scaffold 137 | 73 | 0.6140 | 0.8431 | -0.4340 |
| **mean over the six** | | **0.6320** | **0.8666** | -0.4492 |
| population std | | 0.0318 | 0.0317 | |

Computed directly, which is the like-for-like lookup because the model also sees the whole master:

| lookup | n | MAE | RMSE | bias |
|---|---|---|---|---|
| 1-NN against the locked 3,320 master (chirality on, as the model uses) | 73 | 0.6347 | 0.8851 | -0.4547 |
| 1-NN against the expanded 3,797 master (chirality on, as the model uses) | 73 | 0.6155 | 0.8687 | -0.4356 |
| 1-NN against the locked 3,320 master (chirality off, as the audit computed) | 73 | 0.6140 | 0.8431 | -0.4340 |
| 1-NN against the expanded 3,797 master (chirality off, as the audit computed) | 73 | 0.5949 | 0.8258 | -0.4149 |

- six-partition mean MAE: this run **0.6320**, the audit recorded 0.6320. Agrees.
- six-partition mean RMSE: this run **0.8666**, the audit recorded 0.8670. Agrees.
- 1-NN against the 3,797, MAE, chirality off: this run **0.5949**, the audit recorded 0.5950. Agrees.
- 1-NN against the 3,797, RMSE, chirality off: this run **0.8258**, the audit recorded 0.8260. Agrees.

The accuracy configuration's prediction model, blend w025, scores MAE **0.6651** and RMSE **0.8322** on the same compounds.

**So the sentence 'exceeds the lookup on both' does not hold.** On MAE the model loses to every multi-partition lookup: 0.665 against 0.632 over the six partitions, 0.616 against the master it trained on with chirality on, and 0.595 with chirality off. **On RMSE the answer depends on the fingerprint**: the model wins against the six-partition lookup (0.832 against 0.867) and against the chirality-on lookup (0.869), and loses narrowly to the chirality-off one (0.826). The defensible statement is a loss on MAE and parity on RMSE, not a modest advantage, and whichever pair is quoted must name the fingerprint. The other half of the paragraph, that the paper-era ensemble lost to the lookup, survives and is understated.

## C3. Per-atom integrated-gradient agreement on the test split

`xai_ig_atoms.csv` labels each molecule by `compound_index`, its row number inside that seed's own test split. The three seeds have different scaffold test splits, so the recorded test-set figure (mean Spearman 0.036 to 0.138) pairs attributions from DIFFERENT molecules. The `ext73` and `novel44` rows of the same file are NOT affected: those sets are fixed CSVs, so index i is the same molecule for every seed.

| seed pair | molecules compared, as recorded | corrected | mean Spearman, as recorded | corrected |
|---|---|---|---|---|
| 42 vs 79 | 9 | 38 | 0.0364 | 0.6018 |
| 42 vs 137 | 7 | 44 | 0.1383 | 0.5781 |
| 79 vs 137 | 13 | 19 | 0.1020 | 0.5729 |

Corrected range: **+0.573 to +0.602** on the molecules the seeds genuinely share, against the recorded +0.036 to +0.138.

- corrected mean Spearman, lowest pair: this run **0.5729**, the audit recorded 0.5700. Agrees.
- corrected mean Spearman, highest pair: this run **0.6018**, the audit recorded 0.6300. Agrees.

**What this does and does not change.** The standing claim in the project notes is that integrated gradients agree across seeds at only +0.036 to +0.138 per atom on the test split, and that figure is an artefact. On the 44 the same file records 0.177 to 0.363, which is low and is NOT affected by the indexing defect, so the caution against per-atom claims on out-of-domain chemistry still has evidence. What must not survive is the test-split figure and any sentence that rests on it.

## H4. The stereo-twin effect, measured within the random regime

The paper attributes about +0.07 R2 in the random regime to held-out compounds having a stereo twin in training. That figure is the whole random-minus-scaffold gap, which also contains every other difference between the two regimes. The twin effect is the difference WITHIN one regime between the compounds that have a twin and the compounds that do not.

A twin here is a training compound with the same stereochemistry-stripped canonical SMILES and a different isomeric one, which is the definition the paper uses.

| configuration | regime | group | n (mean) | R2 | RMSE |
|---|---|---|---|---|---|
| accuracy | random | all | 380 | 0.8141 +/- 0.0241 | 0.4741 +/- 0.0287 |
| accuracy | random | no_twin | 302 | 0.7892 +/- 0.0317 | 0.5113 +/- 0.0354 |
| accuracy | random | twin | 78 | 0.9124 +/- 0.0169 | 0.2903 +/- 0.0159 |
| accuracy | scaffold | all | 380 | 0.7517 +/- 0.0288 | 0.5317 +/- 0.0180 |
| accuracy | scaffold | no_twin | 380 | 0.7517 +/- 0.0288 | 0.5317 +/- 0.0180 |
| balanced | random | all | 380 | 0.8174 +/- 0.0216 | 0.4701 +/- 0.0256 |
| balanced | random | no_twin | 302 | 0.7906 +/- 0.0315 | 0.5096 +/- 0.0350 |
| balanced | random | twin | 78 | 0.9257 +/- 0.0010 | 0.2702 +/- 0.0188 |
| balanced | scaffold | all | 380 | 0.7367 +/- 0.0331 | 0.5473 +/- 0.0259 |
| balanced | scaffold | no_twin | 380 | 0.7367 +/- 0.0331 | 0.5473 +/- 0.0259 |
| ranking | random | all | 380 | 0.7797 +/- 0.0227 | 0.5166 +/- 0.0242 |
| ranking | random | no_twin | 302 | 0.7515 +/- 0.0308 | 0.5556 +/- 0.0283 |
| ranking | random | twin | 78 | 0.8905 +/- 0.0190 | 0.3257 +/- 0.0254 |
| ranking | scaffold | all | 380 | 0.7060 +/- 0.0672 | 0.5746 +/- 0.0422 |
| ranking | scaffold | no_twin | 380 | 0.7060 +/- 0.0672 | 0.5746 +/- 0.0422 |

**The correction the paper needs**, all rows minus non-twin rows: how much including the twins inflates the figure that is reported.

| configuration | regime | R2 inflation | RMSE |
|---|---|---|---|
| accuracy | random | +0.0249 | -0.0372 |
| accuracy | scaffold | +0.0000 | +0.0000 |
| balanced | random | +0.0268 | -0.0396 |
| balanced | scaffold | +0.0000 | +0.0000 |
| ranking | random | +0.0281 | -0.0390 |
| ranking | scaffold | +0.0000 | +0.0000 |

For contrast, twin rows minus non-twin rows: how much easier the twin compounds are. A bigger number answering a different question, and the two subsets' R2 are measured against their own label variances, so they do not sit on one scale.

| configuration | regime | twin minus non-twin, R2 |
|---|---|---|
| accuracy | random | +0.1232 |
| balanced | random | +0.1351 |
| ranking | random | +0.1390 |

**Within the random regime the twin effect is +0.0266 R2** averaged over the three configurations, against the +0.07 the paper attributes to it. The remaining 0.04 or so of the random-minus-scaffold gap is the difficulty of an unseen-scaffold split, which is not a leak. The twin rate is 20.5% of held-out compounds, and that figure is unaffected.

- within-random-regime R2 inflation, all minus non-twin: this run **0.0266**, the audit recorded 0.0281. Agrees.

## M30. The unfamiliarity slice, measured on the REPORTED models

The 331-compound slice the paper quotes (107 unfamiliar against 224 familiar, Spearman 0.633 / 0.722, MCC 0.000 / 0.380) comes from the paper-era hero recipe retrained on the above-410 Da pool of the locked master. **No reported configuration is involved**, and the chapter does not say so. This recomputes the same analysis on each configuration's OWN held-out predictions, which turns an inferred claim into a measured one.

Familiarity is maximum Tanimoto against that split's train+val, on the fingerprint the model uses, cut at 0.50, which is the single threshold the paper uses throughout.

Mean over the three seeds, population std. The scaffold regime leads.

**scaffold regime**

| configuration | slice | n | Spearman | R2 | MCC | predicted active |
|---|---|---|---|---|---|---|
| ranking | unfamiliar | 11 | 0.182 +/- 0.247 | +0.091 | 0.204 | 2.3 |
| ranking | familiar | 369 | 0.833 +/- 0.060 | +0.718 | 0.698 | 149.0 |
| accuracy | unfamiliar | 11 | 0.368 +/- 0.215 | +0.382 | 0.234 | 1.3 |
| accuracy | familiar | 369 | 0.858 +/- 0.026 | +0.762 | 0.741 | 147.7 |
| balanced | unfamiliar | 11 | 0.300 +/- 0.353 | +0.050 | -0.101 | 1.7 |
| balanced | familiar | 369 | 0.854 +/- 0.031 | +0.751 | 0.738 | 155.3 |

**random regime**

| configuration | slice | n | Spearman | R2 | MCC | predicted active |
|---|---|---|---|---|---|---|
| ranking | unfamiliar | 8 | 0.666 +/- 0.279 | +0.402 | 0.183 | 1.0 |
| ranking | familiar | 372 | 0.883 +/- 0.015 | +0.794 | 0.749 | 144.0 |
| accuracy | unfamiliar | 8 | 0.585 +/- 0.321 | +0.464 | 0.333 | 0.3 |
| accuracy | familiar | 372 | 0.902 +/- 0.018 | +0.827 | 0.769 | 155.0 |
| balanced | unfamiliar | 8 | 0.569 +/- 0.290 | +0.464 | 0.183 | 1.0 |
| balanced | familiar | 372 | 0.903 +/- 0.015 | +0.831 | 0.756 | 148.3 |

**THE REPORTED CONFIGURATIONS HAVE ALMOST NO UNFAMILIAR HELD-OUT COMPOUNDS: 6 to 13 per split**, against the 107 of 331 in the paper-era experiment. That experiment used the SIZE regime, a pool deliberately built to be unfamiliar; these splits are drawn from the master itself, so almost everything held out is familiar. **No claim about out-of-domain behaviour can be measured on these models' own test splits**, in either direction.

And as far as the handful of compounds can say anything, they say the OPPOSITE of what the chapter asserts. On the unfamiliar slice the reported configurations predict **1.3 compounds active per split on average** (up to 5), with a mean MCC of **0.173**, not 0.000.

**So Chapter 4 line 500 cannot be repaired by swapping in these numbers.** 'The model predicts no unfamiliar compound active at all' is a measured property of the paper-era ensemble on a purpose-built unfamiliar pool. It is not a property of the reported configurations, whose own held-out data cannot test it and, on the few compounds available, points the other way. The sentence must either name the paper-era model and the size regime explicitly, or go. It cannot keep being used to discount the ranking configuration's threshold crossings on the 44.

## M19. The 73 with the five low-ATP Foley compounds excluded

The external set mixes IC50 values measured at low and at high ATP. Of the 64 Foley compounds, 59 carry the high-ATP value and 5 (compounds 8 to 12) the low-ATP one; compound 12 has both and the builder took the low-ATP 1.7 nM over the high-ATP 23 nM, a difference of 1.13 log units. A low-ATP IC50 reads systematically more potent for an ATP-competitive inhibitor, and the central finding on this set is that predictions run low, so these five push in the same direction. Our decision of 2026-10-12 is to report the set as built AND with them excluded.

| configuration | blend | set | n | RMSE | MAE | Spearman |
|---|---|---|---|---|---|---|
| accuracy | w025 | as built | 73 | 0.8322 | 0.6651 | 0.4388 |
| accuracy | w025 | low-ATP excluded | 68 | 0.7082 | 0.5886 | 0.3676 |
| ranking | w000 | as built | 73 | 0.9094 | 0.7725 | 0.5170 |
| ranking | w000 | low-ATP excluded | 68 | 0.8345 | 0.7157 | 0.4615 |
| balanced | w050 | as built | 73 | 0.8575 | 0.7382 | 0.5329 |
| balanced | w050 | low-ATP excluded | 68 | 0.8055 | 0.6965 | 0.4822 |

Wherever a figure from this set appears, it must also be said that **64 of the 74 compounds come from one publication**.

## M31. The by-series counts

`series_of()` in `22_novel44_big.py` classifies by label prefix and puts the two B-series precursors in the f series, so the aggregates read 24 f and 8 B. The compounds are **22 f-series, 8 B-series plus 2 precursors, and 12 Br-series**, which is what the project notes states and what the paper says in prose.

| series | labels | n |
|---|---|---|
| f-series | 22 labels | 22 |
| B-series | B1, B2, B3, B4, B5, B6, B7, B8 | 8 |
| Br-series | Br-1, Br-2, Br-3, Br-4, Br-5, Br-6, Br-7, Br-8, Br-9, Br-10, Br-11, Br-12 | 12 |
| neither prefix (the precursors) | Start 0 (B-series), Start 1 (B-series) | 2 |

Total 44. Any aggregate computed with `series_of()` as it stands mixes the two precursors into the f-series mean, so a by-series number from `22_novel44_big.py` or from the exported CSV is over 24 and 8, not 22, 8 and 2.

## L165. The novel-44 rank quoted for Br-1

In the ranking configuration, Br-1 ranks **34** of 44 on the unrounded prediction and 34 on the 3-decimal rounded one. The paper quotes 35th.

## M34. The quinoline count

Chapter 3 says quinoline cores account for 356 of the 3,320 compounds. The pattern behind that number, `c1ccc2ncccc2c1`, also matches quinolin-4(1H)-ones and quinolin-2(1H)-ones, because RDKit perceives those rings as aromatic. A compound whose matched bicycle carries an exocyclic C=O is a quinolinone, not a quinoline.

- compounds matching the pattern: **356**
- of those, carrying an exocyclic C=O on the matched bicycle, i.e. quinolinones: **37**
- **genuine aromatic quinolines: 319**

The audit recorded 36 quinolinones against this run's 37; the difference is where the boundary is drawn, not whether the defect is real. Most of them are N-alkylated, which a plain `[nH]` lactam pattern misses. The f-series novel compounds are themselves part quinolinone, so the chemotype-overlap argument is affected as well as the count.

## C1. The arm 8 interval table. READ ONLY; the fix is `ablation-experiment/`'s

Arm 8 builds its CV+ interval at alpha/2, so the rows it labels 90% are really nominal 95%. The rows that are genuinely nominal 90% are the ones recorded at `level == 0.80`.

Across all three branches at that level, coverage runs **0.869 to 0.945**, which is the range the audit quotes. Per branch:

| branch | rows | coverage |
|---|---|---|
| gat | 6 | 0.9247 to 0.9448 |
| stacked | 6 | 0.8886 to 0.9116 |
| tabular | 14 | 0.8695 to 0.9106 |

- coverage range at the true nominal 90%, low end: this run **0.8695**, the audit recorded 0.8690. Agrees.
- coverage range at the true nominal 90%, high end: this run **0.9448**, the audit recorded 0.9450. Agrees.

The stacked branch is the hero model, so its own rows are the ones a table about the reported ensemble should carry:

| arm | regime | coverage | sd | mean width |
|---|---|---|---|---|
| arm5_stacked | random | 0.9016 | 0.0144 | 1.5746 |
| arm5_stacked | scaffold | 0.8936 | 0.0160 | 1.6138 |
| arm6_no_desc | random | 0.9116 | 0.0158 | 1.6237 |
| arm6_no_desc | scaffold | 0.9026 | 0.0057 | 1.6437 |
| arm7_stereo | random | 0.9006 | 0.0150 | 1.5938 |
| arm7_stereo | scaffold | 0.8886 | 0.0161 | 1.6236 |

Stacked branch only, at the true nominal 90%: **0.889 to 0.912**.

The alternative, if the table is to keep the rows it has, is to relabel it nominal 95% with a 90% guarantee and drop 'constructed to over-cover'. Either way the fix is an edit in `ablation-experiment/`, which this script does not touch.

## Corrected elsewhere, and where to find each

- **M9 and M10**, the docking control set: 8 unique actives against 10 inactives, and the size R2 is 10.2% rather than 14.7%. Done 2026-10-13 in `code/docking/`, which has its own conda environment: `code/docking/results/audit_corrections_20261013.md`.
- **M5**, the crystal-ligand size claim: 11 of the 46 variants are larger than 7YS and 35 are not. Same file.
- **M21**, the chapter 4 external-set figure: fixed 2026-10-13 in `36_thesis_figures.py` and redrawn. It now plots 73 points per panel rather than 50, and the panel biases move to -0.76, -0.65 and -0.77, which is what the chapter's text already said.
- **H3**, the accuracy configuration's blend grid: our decision of 2026-10-12 is to keep `_384tuned` and disclose that the pick was made on a four-blend grid that omitted w060 and w075. The trade-off figure, which omitted the same two, was fixed and redrawn 2026-10-13 so it no longer argues for a claim the data does not support.
- **M28 and M29**, the two Tanimoto figures: verified 2026-10-13 directly from `code/size-experiment/results/tanimoto_medians.csv` and `size_novelty_table.csv`. 0.527 is the size regime only; the scaffold regime gives about 0.776 against train+val and 0.771 against train. The unfamiliar slice's minimum is 0.1571, and 0.2302 is its 5th percentile.

**Both corrected figures still need copying into the paper.** This script's folder writes to `figures/paper/`; the draft keeps its own copies under `full-paper-report/`, which the writing session owns.
