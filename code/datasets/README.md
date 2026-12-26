# datasets

The five datasets the article rests on, in one place. Every one of them also
sits under the folder whose code reads it, and those are the copies the scripts
actually load; these are convenience copies for a reader who wants the data
without reading the pipeline.

| file | rows | what it is |
|---|---|---|
| `axl_master_3320_locked.csv` | 3,320 | the locked AXL master, exact IC50 values only. The twenty-model benchmark trains on this |
| `axl_master_3797_reported.csv` | 3,797 | the expanded master. **The three reported configurations train on this one** |
| `axl_master_3704_rebuilt.csv` | 3,704 | the same corpus rebuilt to the stated curation protocol. A sensitivity analysis, never a reported result |
| `designed_compounds_44.csv` | 44 | the newly designed compounds, with canonical isomeric SMILES |
| `external_published_74.csv` | 74 | AXL inhibitors published after curation. 73 carry a measured value and are the external evaluation set |

Columns are the same in all three masters: the compound identifier, the
canonical isomeric SMILES, the pIC50 and its source.

## Four things to know before using them

**The three masters are not three versions of one file.** The 3,320 is the
locked set behind the benchmark. The 3,797 adds 477 further AXL compounds and is
what the three reported configurations were trained on. A number taken from one
does not compare with a number taken from the other, because the partitions
differ.

**The 3,704 is the 3,797 rebuilt to the stated curation protocol**, which
removes 60 compounds the protocol excludes and 33 re-spellings of structures
already held. Name which of the two you mean whenever you quote a figure: they
are kept side by side and neither is retired. The article reports the 3,797 and
carries the rebuild as a sensitivity analysis, because retraining on it leaves
error on the published compounds unchanged or slightly improved while lowering
rank correlation by about 0.03, and places no designed compound above the
activity threshold. That is stated in the limitations rather than buried.

**The 74 are an evaluation set and must not be trained on.** Sixty-four of them
come from a single publication, which bounds what performance on them shows.
Two further compounds are quarantined, in `../data-expansion/`, because the
public databases have since indexed members of this set; adding either would
destroy it as an external test.

**The 44 have no measured pIC50 column, and that is not an omission.** Two of
them have since been measured over a concentration series and fourteen were
screened at a single concentration; those results are in the article. The file
holds structures, not activities.

## Reproducing the hashes

```
axl_master_3320_locked.csv      md5 5570629a...
axl_master_3797_reported.csv    md5 c56d1a2e...
axl_master_3704_rebuilt.csv     md5 718beb87...
designed_compounds_44.csv       md5 b17de569...
external_published_74.csv       md5 4bdcff94...
```

The first eight hex digits are what the run manifests under each folder's
`results/` record, so a file here can be matched to the run that read it.
