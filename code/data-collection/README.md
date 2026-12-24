# data-collection

Builds the locked 3,320-compound master from five public bioactivity sources.
This is the dataset the twenty-model benchmark trains on.

Run the five source pulls in any order, then combine and clean in order:

```
1-chembl.py  2-bindingdb.py  3-pubchem.py  4-papyrus.py  5-gtopdb.py
6-combine.py        pool and deduplicate once, by canonical structure
7-clean.py          salts, interference filters, re-deduplicate
build_curation_table.py
```

Each pull keeps only human AXL, only IC50, and only exact relations, and
writes one row per measurement. Deduplication happens once, in `6-combine.py`,
taking the median across all measurements of a compound rather than a median
of per-source medians.

`curation_log.py` is the small logger the pipeline writes its counts through;
`build_curation_table.py` renders them as the funnel the article quotes.
`source_agreement_check.py` tests the one assumption the pull makes that the
data does not state, which is that the PubChem export is in micromolar, and
reports how much of the apparent cross-source agreement is re-export rather
than independent measurement. `scaffold_census.py` lists every Bemis-Murcko
framework with its compound count.

Outputs: `axl_master_isomeric_clean.csv`, `curation_counts.csv`,
`source_agreement_check.csv`, `scaffold_census_*.csv`.
