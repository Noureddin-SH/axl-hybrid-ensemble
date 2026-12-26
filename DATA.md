# Data

Everything here is derived from public bioactivity databases. The target is
the human AXL receptor tyrosine kinase, UniProt P30530 and ChEMBL CHEMBL4895;
records against non-human orthologs were excluded.

## The datasets

**If you only want the data, start at `code/datasets/`.** It holds the five
files the article rests on, named for what they are, with a short README: the
three masters, the 44 designed compounds and the 74 published ones. Those are
copies. The paths in the table below are where the code reads them from, and
they are the ones the scripts resolve by relative path.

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

## The 44 designed compounds

The 44 compounds designed at the University of Sharjah are here in full,
structures included, together with every prediction, ranking, domain and
docking table derived from them.

| | |
|---|---|
| `code/novel-compound-scoring/Novel_compounds_corrected_br.csv` | the 44 structures: the label used throughout the article and the canonical isomeric SMILES |
| `code/pretrain-finetune/results/novel_compound_ranking.csv` | the carried ordering, all three configurations, as six-partition means |
| `code/pretrain-finetune/results/prediction_novel44_*.csv` | per-compound predictions from the three prediction models |
| `code/pretrain-finetune/results/cvplus_novel44_*.csv` | the interval construction for those predictions |
| `code/novel-compound-scoring/results/` | the ranking, shortlist and domain tables, the Br series included |
| `code/docking/ligands/` | the prepared ligands, 46 variants as SDF and PDBQT |
| `code/docking/results/selected_poses/` | the pose selected for each compound by the interaction rule |
| `code/docking/results/docking_novel_44*.csv` | the Vina scores, with `ligand_manifest_44.csv` as the variant audit trail |

Two things to know before reading those tables.

The prediction columns are named `ranking`, `accuracy` and `general`.
**`general` is the configuration the article calls balanced**, renamed after
these files were written; the committed results are left as they were
produced rather than edited to match the article.

The scoring pipeline's default input filename is an earlier revision of the
structure file, which is not shipped. Point it at the one that is:
`TAM_NOVEL_CSV=Novel_compounds_corrected_br.csv`.

All 44 fall outside the applicability domain of every configuration, which is
a reported finding rather than a flaw in the tables, and no measured pIC50
exists for any of them except Br-12 and 21f. Read them as a queue order.

## What is withheld

The enzyme assay workbooks: the replicate-level readings behind the
single-concentration screen, and the six-point concentration series measured
for Br-12 and 21f. These are unpublished measurements belonging to the
Department of Chemistry and are available from the corresponding author on
reasonable request.

Less rests on that than it sounds. The screen's per-compound mean inhibition,
for all fourteen compounds tested, is in
`code/pretrain-finetune/results/assay_per_compound.csv` beside what each
configuration predicted, so the article's assay table rebuilds from committed
results. What does not rebuild is the concentration-series table and its
figure, which need the six-point readings.

Three further things are absent, for reasons that are not permission: trained
model weights, which are deposited nowhere; the partition indices as
standalone files, since the seeds and the code reproduce them exactly; and
the raw docking pose sweeps, of which the selected poses are the part the
article uses.

## What the data does not support

Compounds are stored as canonical isomeric SMILES, which is a constitutional
and not a geometric notation: it encodes neither conformation, protonation
state nor tautomer preference. That bounds every ligand-based method built on
it, this one included.

The deduplication key is the canonical isomeric string without tautomer
standardization, so a small share of held-out compounds have a near-identical
counterpart in training under a different spelling. `code/checks/tautomer-keys/`
measures what that is worth.
