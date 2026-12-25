# docking

AutoDock Vina against the AXL kinase domain, used as a structural cross-check
on the model's ordering rather than as independent evidence of activity.

**Runs in its own conda environment**, not the one the model code uses. The
designed compounds' ligand files, the receptor, the control set and every
derived table are all present, so the preparation and docking scripts can be
re-run as well as read.

Read [PROTOCOL.md](PROTOCOL.md) first. It has the receptor, the box, the
search settings, the validation redock, the pose-selection rule, the control
set and, at the end, what none of it establishes.

```
01_split_structure.py        chain B of 5U6B, prepared
02_redock_validate.py        redock the crystal ligand: 0.213 A
03_prepare_novel.py          prepare the designed compounds as ligands
04_dock_novel.py             dock them, exhaustiveness 100
05_interactions.py           score every pose against the three key residues
21_full_interaction_profile.py   every residue, not just the three
22_best_interaction_pose.py  select each compound's pose by interaction
23_selected_pose_package.py
13_control_set.py            build and dock the size-matched control set
14_size_regression.py        how much of the score is molecular bulk
11_exhaustiveness_probe.py   is the search setting sensitive? It is not
17_box_probe.py              is the box the constraint? It is not
26_audit_corrections.py
```

Two readings travel with every number here. A docking score is a queue
position and a structural cross-check, never a quantitative ranking: over the
designed compounds, heavy-atom count and rotatable bonds together account for
92.6% of the variation in affinity. And poses are selected by interaction
rather than by score, under one rule applied uniformly to all 46 structures,
with the rank selected and the affinity given up reported for every compound.
