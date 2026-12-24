# Notes on the code

Two things a reader of this repository will want: the limitations left in the
code deliberately, and the shorthand the comments use.

---

## Limitations left in place on purpose

Each of these is annotated where it occurs. None is fixed here, because
correcting it would stop this code reproducing the published numbers, which
is the one thing a reproduction repository has to do. Where a correction has
been measured, the measurement is given.

**The graph featurizer's hydrogen channel.** `get_node_features` computes the
implicit hydrogen count, so a hydrogen written inside brackets reads zero:
pyrrole's `[nH]` gives 0 where the true count is 1. `atom.GetTotalNumHs()` is
the correct call. It affects 44.6% of the 3,320-compound master and 91.9% of
the 74 published compounds, and none of the designed compounds, so the
prospective ordering is clean. Correcting it without re-searching the
hyperparameters, which were searched on the featurizer as it stands, makes the
model worse: on the scaffold regime over three seeds the graph branch loses
0.0425 ± 0.0044 in R² and the stacked model 0.0140 ± 0.0101, while
classification does not move. State the measurement; the cause is not
separable without a re-tune.
`code/*/axl_gat.py`.

**The inner folds are random even under scaffold partitioning.** Both branches
build their five inner folds with a plain shuffle, so under the
scaffold-disjoint outer split about 69% of inner out-of-fold rows sit in a
fold whose training half holds their own Murcko framework. The ridge
meta-learner is therefore fitted on in-scaffold predictions. This changes the
fitted blend weights under that regime, which is why the article does not read
them as branch contributions; it does not touch the held-out test metrics,
because the test split takes part in no fold.
`code/*/axl_ensemble.py`.

**The graph branch's refit is not quite its own out-of-fold estimator.** With
no validation loader the refit returns the last epoch's weights rather than
the best checkpoint, its scheduler follows training loss, and its pool is the
whole training set. Matching the epoch count, which is what the code does, is
enough for the tabular branch and not for this one. Measured on a
single-branch proxy, the penalty is at the noise floor: 0.0083 ± 0.0061 in
RMSE under random partitioning and 0.0011 ± 0.0003 under scaffold, against a
measured run-to-run floor of 0.008.
`code/*/axl_ensemble.py`.

**The graph branch is not bit-reproducible at a fixed seed** on this hardware,
at a median per-compound disagreement of 0.312, while the tabular branch is
bit-identical. Per-compound estimates therefore come only from the prediction
models, which are trained with deterministic computation enforced, and the
spread across partitions is never presented as a confidence interval.

**XGBoost's thread count is not pinned.** `tree_method="hist"` with
`n_jobs=-1` is thread-count dependent, so two machines with different core
counts fit slightly different models. The reported metrics do not move: across
a six-fold change in thread count, R² moves by 1.06e-03 and Spearman by
1.74e-03, one to two orders of magnitude inside the run-to-run floor. A single
prediction can move by up to 0.198 pIC50, and the per-feature attribution
*order* is not reproducible across thread counts even though its membership
nearly is. To reproduce the fits exactly, set `OMP_NUM_THREADS=12`.

**Target scrambling covers the benchmark architecture only.** It was run in
the fixed equal-weight form rather than the stacked one, and was never
repeated on the three reported configurations.

---

## Shorthand the comments use

**Traps.** Several comments say "trap 3" or similar. They refer to this list,
which is the set of mistakes that cost this project time and that the guards
in the code exist to catch.

| | |
|---|---|
| 1 | Module namespace. `MASTER_CSV` lives on `axl_common`, `SEEDS` on `axl_ensemble`. A bare local assignment in a runner does nothing |
| 2 | Cache keys encode regime and seed, not dataset. A foreign cache cannot be spotted by length; only comparing labels finds it |
| 3 | `SHOW_FIGURES` is module level. Setting it inside a function has no effect |
| 4 | Silent record loss. Print counts before and after every dropna, filter, merge and deduplication |
| 5 | The ridge is `alpha=1, fit_intercept=False`. The reported blend weights depend on it |
| 6 | Cache invalidation. Any change to the split, the featurizer, the graph builder or the search space invalidates that folder's cache |
| 7 | `record_result` upserts on (model, regime), so partial re-runs are safe |
| 8 | The two branches disagree about unparseable SMILES, and the training side corrupts silently. Compare labels, never row counts |
| 9 | Line endings differ per file. Check the bytes before rewriting one |
| 10 | Exit 127 with no traceback is a dead process, not a finished one. Usually the environment was not really activated |

`code/ablation-experiment/descriptor_blocks.py` numbers three traps of its
own, which are RDKit descriptor pitfalls and have nothing to do with this
list. Its own docstring defines them.

**Experiment labels.** Result files and some comments carry internal labels:
arms numbered 1 to 36 in the ablation folder, arms 3A to 3D and phases 1 to 5
in `tam-chemberta/`, and E1 to E7 for the attribution experiments. They are
run identifiers, not published names, and they appear here because the result
filenames use them. Each folder's own header says what its arms were.

**Run tags.** Three tags appear in the second-stage result filenames and map
onto the article's three configurations:

| tag | configuration |
|---|---|
| `big` | ranking |
| `384tuned` | accuracy |
| `warmfix2` | balanced |

The article never prints a tag. Use the configuration names.

**`maxT`** is the maximum Tanimoto similarity of a compound to any training
compound, on the fingerprint the model uses. It is the applicability-domain
measure throughout, at one threshold, 0.50.

---

## Rules the code follows

- Every reported number is a mean over three seeds with a **population**
  standard deviation, matching `record_result`. No single-seed value is a
  result.
- The two partitioning regimes are reported separately and never pooled. A
  pooled figure would average across regimes, which measure different things.
- Descriptor scaling is fitted per fold, on that fold's training rows only.
- The validation tenth is an early-stopping monitor. The test tenth is touched
  once, at final evaluation.
- Deduplication happens once, before splitting.
- Two interval constructions exist and are never quoted interchangeably: CV+,
  whose worst-case guarantee is 1 − 2α and so 80% for a nominal 90% interval,
  and a constant band from the ninetieth percentile of out-of-fold residuals,
  which is symmetric about the point prediction where CV+ is not.
