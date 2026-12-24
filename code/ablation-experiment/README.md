# ablation-experiment

Controlled removal: what each component of the hybrid is worth. The article's
ablation table comes from here, and so do the two interval constructions.

```
20_run_arm_tabular.py        tabular-only arms
21_run_arm_stacked.py        stacked arms
23_run_arm_descriptors.py    the descriptor block
24_run_gat_feature_arms.py   graph featurization, including stereochemistry
26_run_fingerprint_sweep.py  fingerprint width and type
22_arm8_intervals.py         CV+ and the constant band
34_third_branch.py           a third branch, and its residual correlation
25_make_ablation_figures.py
```

Select the arm before importing the helpers; each script's header says how.
Arms share a partition and differ only in featurization, so the label guard
cannot tell their caches apart. Each arm caches into its own directory and
every cached file carries a signature, and the signature is what does that
job.

`19_folder_control.py` is the reproduction control: it refits the published
tabular rows from the same locked master in this folder and compares, so a
difference here is a defect in one of the two rather than a result.

This folder keeps its own copies of the three helpers and its own
`descriptor_blocks.py`. They are deliberately not kept in step with any other
folder's.
