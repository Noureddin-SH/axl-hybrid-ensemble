"""
================================================================================
run_ensemble_parallel.py  --  Parallel GAT + XGBoost (5-fold stacked) [HERO]
                              + Parallel GAT + XGBoost (5-fold, 50-50)
================================================================================
Requires axl_common.py, axl_gat.py, axl_ensemble.py in the same folder.
  As a script:  python run_ensemble_parallel.py
  In Jupyter:   keep the three helpers in the working dir, paste this into a cell.

This is the headline model. One run produces both reported rows:
  * "(5-fold stacked)": Ridge meta-learner weights (the hero).
  * "(5-fold, 50-50)": fixed 0.5/0.5 blend of the same two branches.
The GAT branch (5-fold OOF + final) is cached to cache/gat_ensemble_*.npz on the
first regime/seed it is needed, then reused -- including by run_parallel_gat_svr.

GPU strongly recommended; this is the most expensive script in the roster
(it trains the GAT 6x per split/seed the first time). Runs 3 seeds x
{random, scaffold}; records mean+/-std; saves a figure (with the meta-weights
panel) per regime.
================================================================================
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
