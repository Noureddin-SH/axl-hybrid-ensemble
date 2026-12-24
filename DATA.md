# Data

Everything here is derived from public bioactivity databases. The target is
the human AXL receptor tyrosine kinase, UniProt P30530 and ChEMBL CHEMBL4895;
records against non-human orthologs were excluded.

## The datasets

| File | Compounds | What it is |
|---|---|---|
| `code/data-collection/axl_master_isomeric_clean.csv` | **3,320** | The locked master. The twenty-model benchmark trains on it, and a copy sits in every folder that reads it |
| `code/data-expansion/axl_master_expanded.csv` | **3,797** | The expanded master. All three reported configurations train on this one |
| `code/data-expansion/axl_master_expanded_clean.csv` | **3,704** | The same corpus rebuilt to the stated protocol. A sensitivity analysis, never a reported result |
| `code/novel-compound-scoring/external_axl_combined_for_scoring.csv` | **74** | AXL inhibitors published after curation, 73 with a measured pIC50. The blind test |
| `code/novel-compound-scoring/tam_master_mertk_tyro3_clean_pIC50.csv` | 4,197 | MERTK and TYRO3 records, for the sibling-kinase diagnostic |

Name the dataset whenever you quote a number from it. The 3,320 and the 3,797
are different corpora with different partitions, so their held-out figures are
not comparable, and only the two external sets permit comparison across the
two stages.

## How the 3,320 was built

Five sources: ChEMBL, PubChem, BindingDB, Papyrus and the Guide to
PHARMACOLOGY. They import from one another, so a compound found in several is
evidence of retrieval coverage and not of independent corroboration.

Curation was single-metric by design, preferring endpoint consistency to
dataset size. Only IC50 measurements were kept, Ki and Kd quantifying
different physical processes. Only exact relations were kept, a censored
record mapping to no point value. Where a compound carried several qualifying
measurements the median was taken. Structures were standardized in RDKit by
salt stripping and conversion to canonical isomeric SMILES, preserving
stereochemistry, and pan-assay interference compounds were removed.
Deduplication followed canonicalization and preceded partitioning.

The funnel, per stage and per source, is
`code/data-collection/curation_counts.csv`:

```
18,548  raw records retrieved
 9,053  after keeping exact IC50 values only
 3,384  unique structures after median deduplication
 3,322  after the interference filters
 3,320  after re-deduplicating the salt-stripped structures
```

pIC50 is 9 - log10(IC50 in nM). About 35% of the labels are patent activity-bin
midpoints recorded as exact figures, kept because excluding them would discard
the patent literature that distinguishes this corpus from one assembled out of
journal articles alone. That is a deliberate asymmetry against excluding
censored records, and not a claim that a midpoint is exact: a bin is bounded
on both sides, so its midpoint carries a known worst-case error, where a
censored relation is bounded on one side only.

The dataset was then frozen. Only the partitioning seed varies.

## The expansion, and a disclosed defect

Repeating the retrieval against a later BindingDB release and the current
PubChem added 477 compounds, giving the 3,797 the reported configurations
train on. An audit later found two departures from the protocol above: the
interference filters were not applied to the added compounds, and
deduplication against the frozen set compared structures by exact string
rather than by hashed identifier.

Rebuilding to the stated protocol leaves 3,704: 60 compounds the protocol
excludes and 33 re-spellings of structures already held. Every removed row is
listed with its reason in
`code/data-expansion/axl_expansion_clean_removed.csv`. All three
configurations were retrained on the rebuilt corpus, and that retraining is
reported in the article as a sensitivity analysis rather than as a result. The
frozen 3,320 contains no flagged compound.

Gilteritinib and SGI-7079 are quarantined from training, listed in
`axl_expansion_quarantine.csv`. They belong to the external validation set and
were indexed by the databases in the intervening period, so adding either
would destroy that set.

## The external set of 74

Published after the retrieval that produced the training data, assembled by
hand from the primary literature, using each publisher's machine-readable
compound table where one exists and otherwise name-to-structure parsing
reconciled against the molecular formula and mass spectrometric value the same
paper reports. It supplies the ground truth the designed compounds lack.

Its composition is uneven and that is the main limit on every figure drawn
from it: **64 of the 74 come from one publication**, so they share a core and
the effective number of structural observations is smaller than 73. That
series also mixes assay conditions, five compounds carrying a value measured
at low ATP concentration, which for an ATP-competitive inhibitor reads
systematically more potent; those five are identified and the set is reported
both as assembled and with them excluded.

Both external sets were audited against the training data under canonical
isomeric structure, the stereochemistry-stripped structure and the hashed
structural identifier. Neither appears in training.
`code/novel-compound-scoring/35_candidate_leak_check.py` is that audit; run it
before adding anything to the set.

## What is withheld

The 44 compounds designed at the University of Sharjah are unpublished
chemistry belonging to the Department of Chemistry, and the enzyme assays run
on them are unpublished too. The article's data availability statement offers
both from the corresponding author on reasonable request. Withheld here:

| | |
|---|---|
| the 44 structures | every SMILES, and every file carrying one |
| their docked ligands and poses | `code/docking/ligands/` and the pose files derived from it |
| the assay readings | the single-concentration screen and the two concentration series |
| per-compound predictions for the 44 | they are derived from the structures |

What that costs you. The article's Table 4 and Table 5, and the per-compound
columns for the designed compounds, cannot be recomputed from this repository.
The scripts that produce them are included and documented, so the method is
readable, and every aggregate the article draws from them is printed in the
article itself.

Both training masters were checked against the designed set and contain none
of it, which is why the datasets above can be published when the chemistry
cannot.

## What the data does not support

Compounds are stored as canonical isomeric SMILES, which is a constitutional
and not a geometric notation: it encodes neither conformation, protonation
state nor tautomer preference. That bounds every ligand-based method built on
it, this one included.

The deduplication key is the canonical isomeric string without tautomer
standardization, so a small share of held-out compounds have a near-identical
counterpart in training under a different spelling. `code/checks/tautomer-keys/`
measures what that is worth.
