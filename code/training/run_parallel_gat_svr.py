"""The parallel GAT + SVR ensemble: the same stack with SVR in the tabular branch.

The graph branch is identical to run_ensemble_parallel.py's, so if that has
already run this script reads cache/gat_ensemble_*.npz and fits only the SVR
branch, which takes minutes. Without the cache it builds the graph branch
itself.

Three seeds across both regimes, one figure per regime.

Needs axl_common.py, axl_gat.py and axl_ensemble.py beside it.
"""
from axl_ensemble import *

run_parallel_ensemble(
    hero_name="Parallel GAT + SVR (5-fold stacked)",
    branch="svr",
)

print("\nParallel GAT+SVR complete. See results/ and figures/.")
