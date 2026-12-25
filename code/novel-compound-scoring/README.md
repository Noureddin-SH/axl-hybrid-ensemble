# novel-compound-scoring

The two external compound sets: the 74 published after curation, and the 44
designed in the chemistry laboratory.

**The designed compounds' structures are in this repository**, as
`Novel_compounds_corrected_br.csv`, so the scripts that score them can be run
as well as read. Point the pipeline at that file with
`TAM_NOVEL_CSV=Novel_compounds_corrected_br.csv`; its own default names an
earlier revision that is not shipped.

```
33_external_set_build.py        assemble the 74 from the primary literature
34_external_score.py            score them, and decompose the error
35_candidate_leak_check.py      three-key overlap audit against training
14_phase5_novel.py              score the designed set
19_novel_ranking.py             the carried-forward ordering
15_domain_rank_check.py         the domain verdict beside the ranking
22_br_domain_analysis.py
23_prediction_ranges.py         the per-compound intervals
32_consensus_weight_sensitivity.py
26_docking_rank_accuracy.py     the ordering against the docking tiers
40_pains_novel44.py
```

`34_external_score.py` is where the article's central finding is measured. The
error on the 74 is almost all in one direction, and the strongest correlate of
the signed error is how far each compound improves on its nearest training
neighbor, not how familiar it looks. Three other explanations are tested there
and ruled out.

Run `35_candidate_leak_check.py` before adding anything to the external set.
It checks canonical isomeric structure, the stereochemistry-stripped structure
and the hashed identifier, and two compounds are quarantined from training
because the databases indexed them after curation.

This folder reads `../tam-chemberta/cache/` and never writes to it. It is not
a no-op on training, though: it refits the tabular and ridge pieces as
reproduction controls that stop the run on a tolerance breach, and it will
train a graph branch when the cached checkpoint does not match the requested
configuration.
