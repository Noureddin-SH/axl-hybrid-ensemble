"""The parallel GAT + XGBoost ensemble: the architecture the paper selects.

One run produces both reported rows, the stacked one whose weights the ridge
fits and the fixed 0.5/0.5 control. It covers three seeds across both regimes
and saves a figure per regime.

This is the most expensive script here. The graph branch trains six times per
split and seed the first time through, after which it comes from
cache/gat_ensemble_*.npz and run_parallel_gat_svr reuses the same cache. Use a
GPU.

Needs axl_common.py, axl_gat.py and axl_ensemble.py beside it.
"""
from axl_ensemble import *

run_parallel_ensemble(
    hero_name="Parallel GAT + XGBoost (5-fold stacked)",
    branch="xgb",
    also_5050=True,
    fname_5050="Parallel GAT + XGBoost (5-fold, 50-50)",
)

print("\nParallel GAT+XGBoost complete. See results/ and figures/. "
      "GAT branch cached in cache/ for the GAT+SVR ensemble.")
