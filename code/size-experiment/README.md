# size-experiment

Establishing what falling outside the applicability domain costs needs
compounds that are unfamiliar, absent from training, and carrying measured
activity. The designed compounds and the ordinary held-out partitions each
fail one of those, so this folder builds a partition that produces
unfamiliarity deliberately.

Every compound above 410 daltons forms the training pool and those at or below
it the test set. Weight is the splitting variable because it is not the
variable under study. Those compounds are then regrouped by familiarity
instead of by weight: nothing is retrained and no prediction changes.

```
run_ensemble_parallel.py        fit the hybrid on the weight partition
run_size_novelty_slice.py       regroup by familiarity and score each slice
run_size_extrapolation.py
run_variance_matched.py
verify_split_composition.py     checks, read-only, seconds each
verify_tanimoto_medians.py
verify_familiarity_partials.py
```

`verify_familiarity_partials.py` is the one that separates the two effects.
Size and familiarity answer different questions and the partial correlations
say which drives what: on the raw prediction familiarity dominates and size is
invisible, on absolute error the two are equal within any reasonable reading,
and on signed bias it inverts.

Those partial correlations are over the model's own held-out compounds, which
are a different population from the designed set. Do not substitute one for
the other.

`axl_size_split.py` is the only helper not shared with `training/`.
