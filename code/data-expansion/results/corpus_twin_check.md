# Corpus twin check

Computed 2026-10-12 17:49 by `code/data-expansion/13_corpus_twin_check.py`. Read-only.

## Inputs

  locked_3320      3,320 rows ->  3,320 keyed
  expanded_3797    3,797 rows ->  3,797 keyed
  external_74         74 rows ->     74 keyed
  novel_44            44 rows ->     44 keyed
  corpus          397,394 rows, 262,444 compounds, 406 kinases [merged4_ic50_from_alltypes_decontam3797.csv]

## Reference compounds with a twin in the corpus

A compound is counted once per key. The keys nest: an isomeric match is also a flat and a skeleton match, and a flat match is also a skeleton match. 'Any key' is therefore the skeleton column.

| reference set | compounds | isomeric | flat | skeleton (any key) |
|---|---|---|---|---|
| locked_3320 | 3,320 | 0 | 45 | 50 |
| expanded_3797 | 3,797 | 0 | 47 | 53 |
| external_74 | 74 | 0 | 0 | 0 |
| novel_44 | 44 | 0 | 0 | 0 |

## What a three-key ban over all four sets would remove

- corpus compounds: **44** of 262,444 (0.017%)
- corpus rows: **130** of 397,394 (0.033%)
- kinases that would lose every row: 0
- kinases the removed rows were measured on, most frequent first: TYRO3 15, MERTK 12, MET 10, KDR 6, FLT3 5, EGFR 4, PDGFRA 3, AURKA 3, ERBB2 3, ALK 2

**external_74:** no twin under any key.
**novel_44:** no twin under any key.

Runtime 2.6 min.
