# Domain gate: does the kinase corpus make the 44 and the 74 more familiar?

Computed 2026-09-22 01:19 by `code/data-expansion/04_similarity.py`. Morgan radius 2, 2048 bits. Every number here was computed in this run; none is recalled.

**VERDICT: PARTIAL** against the criterion pre-registered in `expansion_config.py` before any number was computed: pass needs more than 50% of the 44 above maxT 0.4 and a median shift above 0.1. Best corpus for the 44 was **4-source all-types**: 39% above threshold, median shift +0.128.

## Corpus sizes

| corpus | unique compounds |
|---|---|
| all-kinase IC50 | 171,429 |
| RTK-only IC50 | 47,600 |
| all-kinase all-types | 195,460 |
| 4-source IC50 | 259,680 |
| 4-source all-types | 302,947 |
| 4-source pIC50 (run corpus) | 262,444 |
| 3,320 master (baseline) | 3,320 |

## Max Tanimoto, exact structural self-matches excluded

| query set | reference corpus | n | median | p25 | p75 | max | share > 0.4 | exact matches in corpus |
|---|---|---|---|---|---|---|---|---|
| 44 novel | all-kinase IC50 | 44 | 0.364 | 0.320 | 0.391 | 0.473 | 16% | 0 |
| 44 novel | RTK-only IC50 | 44 | 0.338 | 0.309 | 0.367 | 0.455 | 7% | 0 |
| 44 novel | all-kinase all-types | 44 | 0.390 | 0.358 | 0.425 | 0.524 | 34% | 0 |
| 44 novel | 4-source IC50 | 44 | 0.373 | 0.330 | 0.394 | 0.473 | 20% | 0 |
| 44 novel | 4-source all-types | 44 | 0.395 | 0.360 | 0.425 | 0.524 | 39% | 0 |
| 44 novel | 4-source pIC50 (run corpus) | 44 | 0.373 | 0.330 | 0.394 | 0.473 | 20% | 0 |
| 44 novel | 3,320 master | 44 | 0.266 | 0.238 | 0.300 | 0.382 | 0% | 0 |
| 74 external | all-kinase IC50 | 74 | 0.437 | 0.422 | 0.486 | 0.812 | 89% | 0 |
| 74 external | RTK-only IC50 | 74 | 0.353 | 0.326 | 0.422 | 0.812 | 35% | 0 |
| 74 external | all-kinase all-types | 74 | 0.437 | 0.422 | 0.486 | 0.812 | 89% | 0 |
| 74 external | 4-source IC50 | 74 | 0.437 | 0.422 | 0.486 | 0.750 | 89% | 0 |
| 74 external | 4-source all-types | 74 | 0.437 | 0.423 | 0.486 | 0.750 | 91% | 0 |
| 74 external | 4-source pIC50 (run corpus) | 74 | 0.437 | 0.422 | 0.475 | 0.726 | 89% | 0 |
| 74 external | 3,320 master | 74 | 0.660 | 0.537 | 0.712 | 0.846 | 97% | 0 |

## The self-match count, and why it matters

AXL records are excluded from the corpus, so no AXL label can leak. A compound can still appear under another kinase. The `exact matches in corpus` column counts query compounds whose standardized structure is present in the corpus; for those, the maximum is taken over non-identical structures only. The including-self figures are in the per-compound CSV.

## Per-compound data

`expansion_domain_per_compound.csv`, 118 rows.
