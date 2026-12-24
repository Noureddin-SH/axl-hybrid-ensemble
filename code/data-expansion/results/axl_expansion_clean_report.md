# AXL expansion, re-cleaned

Computed 2026-10-12 18:55 by `code/data-expansion/14_reclean_expanded.py`. The locked master and `axl_master_expanded.csv` are read, never written.

- locked master md5 `5570629a8a2ee27b21c3261134fd6a67` (3,320 rows; columns Clean_Isomeric_SMILES, IC50_nM, pIC50, Source)
- `axl_master_expanded.csv` md5 `c56d1a2e9deabedb7e5e0787cec28428`

## Raw pulls

  PubChem     : 5,931 AXL IC50 rows -> 3,407 exact (of which 2,129 carry a blank qualifier, kept as '=' as for the 3,320)
                3,407 -> 3,396 with a value and a CID
  CIDs: 2,995 unique; 2,425 in 08b's cache, 570 to fetch from PubChem
        fetched 570; PubChem returned no structure for 0
                3,396 -> 3,396 rows after CID -> SMILES
  BindingDB   : 6,660 raw AXL IC50 rows
  Papyrus 05.6: 1,826 WT AXL rows -> 625 (unambiguous IC50 type, '=')

## The funnel

- raw rows, all sources: 10,681
- with a positive numeric IC50 (exact relations): **7,496**
- standardized (unparseable dropped): 7,496 -> 7,490 rows, 3,746 structures
- grouped by full InChIKey, median per compound: 3,746 structures -> **3,674** compounds (72 compounds had more than one spelling)
- already in the locked 3,320, every spelling identical: 3,195
- already in the locked 3,320 under a DIFFERENT spelling (tautomer or other re-spelling, same full InChIKey; 09 let these in): **33**
- candidate new compounds: **446**
- PAINS-flagged, removed (09 kept them): **62** -> 384 remain
- colliding with the 74 or the 44 under any of the three keys, quarantined: **0**
- **clean new compounds: 384**

## Result

| set | compounds |
|---|---|
| locked master (unchanged) | 3,320 |
| clean new compounds | 384 |
| **axl_master_expanded_clean.csv** | **3,704** |

Compounds in the cleaned master that are NOT in the 3,797, by exact string: **0**. The cleaning only removes, so this should be 0, and the one variable between the two masters is the 93 compounds dropped. Every cleaned-master compound is also absent from the pre-training corpus, checked above.

New compounds by source:

- BindingDB + PubChem: 237
- PubChem: 111
- BindingDB: 34
- Papyrus: 2

pIC50 of the clean new compounds: min 4.72, median 6.32, max 8.89 (locked master median 6.96)

**Patent bin midpoints, kept and disclosed** (author 2026-10-12): 237 of the 384 clean new compounds (61.7%) carry a median IC50 of exactly 55, 550 or 5,500 nM. Most frequent label values among the new compounds:

- 550 nM: 162
- 55 nM: 75
- 11 nM: 6
- 130 nM: 5
- 14 nM: 5
- 150 nM: 4
- 180 nM: 4
- 140 nM: 4

## Against the 3,797 that the reported configurations train on

| the 477 compounds 09 added | n |
|---|---|
| kept, same label | 384 |
| removed | 93 |
| removed: pains | 60 |
| removed: duplicate_of_locked_by_inchikey | 33 |

Clean compounds that were NOT among the 477: **0**

PubChem CIDs PubChem could not resolve: 0.

Locked master md5 after the run: `5570629a8a2ee27b21c3261134fd6a67`, unchanged. `axl_master_expanded.csv` unchanged.
Runtime 6.1 min.
