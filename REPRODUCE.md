# Reproducing the article

Two ways to use this repository. Re-derive a number from the committed result
files, which takes seconds and needs no GPU, or retrain from the datasets,
which takes hours and does. Both are listed below, table by table.

Every folder is self-contained. **`cd` into it before running anything**: the
scripts write their results beside themselves and key their caches by
partitioning regime and seed, not by dataset, so running from the wrong
directory silently mixes outputs.

```bash
conda env create -f environment.yml
conda activate axl
```

Python 3.10, PyTorch 2.5.1 with CUDA 12.1, PyTorch Geometric, XGBoost, RDKit,
Optuna, scikit-learn. Developed on an RTX A5000 with 16 GB. Docking needs a
separate environment; see [code/docking/PROTOCOL.md](code/docking/PROTOCOL.md).

On Windows, `torch-scatter`, `torch-sparse` and `torch-cluster` emit
`WinError 127` warnings at import and PyTorch Geometric disables them. That is
expected and nothing here depends on them.

---

## Cheap first: the checks

These read committed files and compute. No GPU, no training, seconds each.
They are the quickest confirmation that the environment is sound.

| | |
|---|---|
| `cd code/checks/blend-sweep && python 01_tradeoff_points.py` | Appendix B. Re-derives the 126 sweep points and the undominated count |
| `cd code/checks/docking-control && python 01_control_auc_unique.py` | Appendix A. The control-set AUC, 0.639 raw and 0.694 size-corrected |
| `cd code/checks/tautomer-keys && python 01_tautomer_random.py` | Limitation 1. The random-regime tautomer deduplication delta |
| `cd code/size-experiment && python verify_familiarity_partials.py` | The size-against-familiarity partial correlations, about 20 seconds |
| `cd code/size-experiment && python verify_tanimoto_medians.py` | The per-regime similarity medians |
| `cd code/docking && python 14_size_regression.py` | How much of the docking score is molecular bulk: 92.6% and 68% |

---

## The datasets

Only run these if you want to rebuild the data from the sources. The outputs
are committed, so everything downstream works without them. They download
several gigabytes and depend on the databases being reachable and unchanged,
which they will not be: later releases hold more compounds than the frozen
masters do.

```bash
cd code/data-collection
python 1-chembl.py        # one per source, any order among the first five
python 2-bindingdb.py
python 3-pubchem.py
python 4-papyrus.py
python 5-gtopdb.py
python 6-combine.py       # pool and deduplicate once, by canonical structure
python 7-clean.py         # salts, interference filters, re-deduplicate
python build_curation_table.py
```

That gives `axl_master_isomeric_clean.csv`, the locked 3,320-compound master,
and the curation funnel the methods section quotes.

```bash
cd code/data-expansion
python 01_targets.py ... python 14_reclean_expanded.py   # in numeric order
```

That gives the expanded 3,797-compound master the three reported
configurations train on, the rebuilt 3,704 used as a sensitivity analysis, and
the decontaminated pan-kinase corpus the graph encoder is pre-trained on. The
corpus files run to tens of gigabytes and are not committed; the scripts that
build them are.

---

## Table 1: the twenty-model benchmark

```bash
cd code/training
python run_all.py                 # the whole roster, hours, GPU
python build_results_tables.py    # results/results_tables.tex
```

`run_all.py` skips a script that fails and carries on. To run one model
instead, call its script directly: `run_xgboost.py`, `run_gat.py`,
`run_ensemble_parallel.py` and so on. The parallel ensemble is the expensive
one, and it caches the graph branch so the later rows reuse it.

Target scrambling, which is the control for the benchmark architecture, is
`python run_yrandom_ensemble.py`.

Read the committed numbers instead from `results/model_results.csv`: 20 models
by 2 regimes, three-seed means with population standard deviations.

## Table 2: component ablation

```bash
cd code/ablation-experiment
python 20_run_arm_tabular.py        # tabular-only arms
python 21_run_arm_stacked.py        # stacked arms
python 23_run_arm_descriptors.py    # the descriptor block
python 24_run_gat_feature_arms.py   # graph featurization arms
python 26_run_fingerprint_sweep.py  # fingerprint width and type
python 22_arm8_intervals.py         # the interval constructions
python 25_make_ablation_figures.py
```

Select the arm before importing, as each script's header explains. Arms share
a partition and differ only in featurization, so each caches into its own
directory and every cached file carries a signature; that signature is what
tells two arms' caches apart, because the labels cannot.

Committed results are in `results/abl_summary_arm*.csv`.

## Table 3: the three reported configurations

```bash
cd code/pretrain-finetune
python 16_preflight.py            # checks the inputs before the long runs
python 01_build_graphs.py         # graph cache for the pre-training corpus
python 02_pretrain.py             # the encoder. Overnight on a GPU
python 02b_embed.py
python 03_finetune.py             # the six-partition models. Every held-out metric comes from here
python 04_prediction_model.py     # the per-compound models, deterministic
python 15_blend_sweep.py          # the branch-weight sweep
python 26_final_report.py         # assembles the reported table
python 36_figures.py              # all result figures, into figures/paper/
```

`36_figures.py` recomputes nothing. It reads `results/` and takes about a
minute, so it is the cheap way to redraw every figure in the article. Pass a
figure name to draw one: `python 36_figures.py tradeoff`. Its `novel44` panel
is the one exception and will fail here: it reads a working export that is not
shipped, and the panel is not one of the article's figures.

Committed results: `results/FINAL_report_metrics.csv` for the table, and
`results/blend_sweep_*.csv` for the per-partition rows behind every mean and
every spread.

## Explainability

```bash
cd code/pretrain-finetune
python 30_xai_shap_beeswarm.py          # Shapley values, tabular branch
python 32_xai_gat_integrated_gradients.py
python 31_xai_gat_substructures.py      # fragment occlusion
python 33_xai_prediction_models.py

cd ../important-improvements
python 04_morgan_bit_decode.py          # which bits can be named as substructures
python 05_e1_shap_provenance.py
python 07_e3_integrated_gradients.py
python 14_e7_gnnexplainer.py
```

This folder trains no graph network. It reads the cached graph predictions and
fits only the tabular and ridge pieces, which is why it is cheap.

## Applicability domain and the external sets

```bash
cd code/important-improvements
python 02_ad_threshold.py               # both published domain criteria

cd ../novel-compound-scoring
python 34_external_score.py             # the 73 published compounds
python 35_candidate_leak_check.py       # three-key overlap against training

cd ../size-experiment
python run_size_novelty_slice.py        # the deliberately unfamiliar partition
```

`33_external_set_build.py` assembles the 74-compound set from the primary
literature and needs the source papers, which are not redistributable. The
assembled set is committed as
`novel-compound-scoring/external_axl_combined_for_scoring.csv`.

## Appendix A: docking

Runs in its own conda environment, not `axl`. The receptor, the control set,
the designed compounds' ligand files and every derived table are here, so
`03_prepare_novel.py` and `04_dock_novel.py` can be re-run as well as read.
The second docks 46 ligands at exhaustiveness 100 and takes hours.

```bash
cd code/docking
python 01_split_structure.py      # chain B of 5U6B, prepared
python 02_redock_validate.py      # redock the crystal ligand: 0.213 A
python 13_control_set.py          # build and dock the size-matched control set
python 14_size_regression.py      # size against affinity over the 44

cd ../checks/docking-control
python 01_control_auc_unique.py   # the AUC the article quotes
```

Full protocol, settings and what the scores may be used for:
[code/docking/PROTOCOL.md](code/docking/PROTOCOL.md).

## Appendix B: the branch-weight sweep

```bash
cd code/checks/blend-sweep
python 01_tradeoff_points.py
```

The figure itself is `figures/paper/ch4_tradeoff.png`, drawn by
`pretrain-finetune/36_figures.py`.

---

## What cannot be reproduced here

The enzyme assay workbooks are withheld, so the concentration-series table
and its figure cannot be recomputed. Everything else can: the designed
compounds' structures, their selected poses, every table drawn from them, and
the screen's per-compound inhibition, are all here. [DATA.md](DATA.md) is the
full list.
