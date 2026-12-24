# training

Stage one: twenty architectures under one protocol, which is how the parallel
hybrid was selected. This folder produced the article's benchmark table.

```
python run_all.py                 # the whole roster, hours, GPU
python build_results_tables.py    # results/results_tables.tex
```

One dataset, the locked 3,320-compound master. Two partitioning regimes,
random stratified and Murcko scaffold-disjoint. Three seeds, 80/10/10. Every
reported figure is a mean with a population standard deviation.

The twenty models fall into six groups, each excluding one alternative
explanation for the final design: classical learners on the fingerprint,
two dense networks differing in whether descriptors accompany it, a graph
convolutional network beside the graph attention network, two models reading
the SMILES string directly, sequential hybrids that append the graph
embedding, and the parallel hybrids with a fixed equal-weight control.

`run_ensemble_parallel.py` is the expensive one and the one the article
selects. It caches the graph branch, so `run_parallel_gat_svr.py` and the
sequential runners reuse it instead of retraining.

The three helpers, `axl_common.py`, `axl_gat.py` and `axl_ensemble.py`, hold
the split, the featurization, the graph branch and the stacking. Every
`run_*.py` imports them, which is what makes the twenty rows comparable.

`run_yrandom_ensemble.py` is the target-scrambling control. It covers this
architecture in its fixed equal-weight form, and was not repeated on the three
reported configurations.
