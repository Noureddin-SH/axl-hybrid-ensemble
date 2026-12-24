"""Both standalone graph attention rows. Needs axl_common.py and axl_gat.py.

Same GATv2 branch in both; they differ only in hyperparameters. Tuned is hidden
256, 8 heads, 3 layers, dropout 0.207, learning rate 0.002, 150 epochs.
Baseline is hidden 128, 3 heads, 3 layers, dropout 0.3, learning rate 0.002,
100 epochs.

The tuned run caches its 64-dimensional embeddings to cache/gat_optuna_*.npz,
which is what the sequential hybrids read instead of retraining the branch.

Use a GPU. Three seeds across both regimes, one figure per regime.
"""
from axl_gat import *

run_standalone_gat("GAT (Optuna)",   GAT_OPTUNA,   cache_tag="gat_optuna")
run_standalone_gat("GAT (Baseline)", GAT_BASELINE, cache_tag=None)

print("\nGAT runs complete. See results/model_results.csv, figures/, and cache/.")
