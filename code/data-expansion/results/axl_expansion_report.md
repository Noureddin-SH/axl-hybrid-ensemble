# AXL expansion report

Computed 2026-09-21 17:59 by `code/data-expansion/09_axl_expansion.py`. The locked master is NOT modified.

## Raw pulls, per source

  BindingDB   : 6,660 raw AXL IC50 rows
  Papyrus 05.6: 625 AXL IC50 rows (unambiguous type, '=')
  PubChem     : fetching accession P30530 ...
  PubChem     : 1,278 AXL IC50 rows, 1,094 unique CIDs
                1,278 rows after CID -> SMILES resolution

Combined raw AXL IC50 rows with a positive value: **5,378**
Unique raw SMILES: **4,679**, standardizing ...
After median aggregation per structure: **3,379** compounds

Already in the locked 3,320 master: **2,900**
NOT in the master, i.e. candidate new compounds: **479**

## The leakage check

- new compounds colliding with the **74 external**: **2**
- new compounds colliding with the **44 novel**: **0**

**These are QUARANTINED, not added and not discarded.** Adding a compound from the 74 to the training master would destroy the external validation set and every number measured on it. The decision is ours; see `axl_expansion_quarantine.csv`.

## Result

| set | compounds |
|---|---|
| locked master (unchanged) | 3,320 |
| new, clean, added | 477 |
| new, quarantined | 2 |
| **axl_master_expanded.csv** | **3,797** |

New compounds by source:

- BindingDB: 294
- PubChem: 148
- BindingDB + PubChem: 18
- BindingDB + Papyrus + PubChem: 10
- Papyrus: 6
- BindingDB + Papyrus: 1

pIC50 of the new compounds: min 4.15, median 6.47, max 9.31 (master median 6.96)
