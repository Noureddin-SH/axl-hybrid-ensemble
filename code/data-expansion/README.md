# data-expansion

Two jobs. It expands the AXL master from 3,320 to 3,797 compounds, which is
what the three reported configurations train on, and it builds the
decontaminated pan-kinase corpus the graph encoder is pre-trained on.

Run in numeric order. Stages A to E build the corpus from ChEMBL, F to H add
BindingDB, Papyrus and PubChem, and the last four handle the AXL master
itself.

```
01_targets.py          resolve the human kinome to database targets
02_pull.py             pull the activity records. 02b_pull_sqlite.py is the
                       offline route, from a dated ChEMBL release file
03_curate.py           curate to the same protocol as the AXL master
04_similarity.py       the domain gate: does the corpus make the external
                       compounds more familiar? It does not
05_decontaminate.py    remove every compound that is also in the AXL master
06_bindingdb.py  07_papyrus.py  08a_pubchem_pull.py  08b_pubchem_curate.py
09_axl_expansion.py    the 477 new AXL compounds, giving the 3,797
10_clip_implausible.py
11_ic50_only.py        the IC50 subset, which is what the run trains on
12_tam_master.py       MERTK and TYRO3, for the sibling-kinase diagnostic
13_corpus_twin_check.py
14_reclean_expanded.py the rebuild to the stated protocol, giving 3,704
```

Decontamination matters more than it looks. AXL activity records are excluded
from the corpus, but more than half the AXL master's compounds also appear in
it under other kinases, so their structures would be seen during pre-training
and the held-out splits would stop being structures the model has never seen.

The corpus files run to tens of gigabytes and are not committed. The curated
AXL masters and the small reports are.
