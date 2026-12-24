"""
19_folder_control.py  --  does THIS folder reproduce a published number?

The gate that must pass before any GPU time is spent here. It reproduces the
two standalone XGBoost rows of `code/training/results/model_results.csv` using
this folder's own master, splits and featurizer, and compares.

  Run:  cd code/ablation-experiment
        python -u 19_folder_control.py          (CPU, about two minutes)

WHY THIS EXISTS, AND WHY ARM 3 IS NOT THIS CHECK
-------------------------------------------------
the project notes says arm 3 "reproduces the standalone XGBoost row" and
the project notes schedules it as the check that the new folder
agrees with known numbers before anything expensive runs. **That is wrong, and
it was found  by running arm 3 and watching it disagree.**

The two are different models:

  standalone "XGBoost (Optuna)"  XGB_OPTUNA in `code/training/run_xgboost.py`:
                                 n_estimators 1100, lr 0.0420, subsample 0.792,
                                 colsample 0.560, reg_alpha 0.0457,
                                 reg_lambda 0.136, no gamma. Fitted on the 80%
                                 train split with early stopping on the 10% val
                                 split, predicted on test.
  arm 3                          XGB_ENS_PARAMS in `axl_ensemble.py`:
                                 n_estimators 2000, lr 0.0160, subsample 0.8,
                                 colsample 0.8, reg_alpha 8.65e-07,
                                 reg_lambda 5.79, gamma 0.025, early stopping
                                 20. Fitted 5-fold over train+val, then refitted
                                 on all of train+val at the median best
                                 iteration.

Different hyperparameters AND a different protocol over a different number of
rows. Arm 3 is the ENSEMBLE's tabular branch, which is the right thing for an
ablation whose other arms are ensembles, and it is not the published standalone
row. Expecting it to match was a documentation error, not a folder fault.

So the folder needs its own control, and this is it: same parameters, same
protocol, same published row. If these two rows reproduce, the master, the
splits, the featurizer and the metrics in this folder agree with the paper, and
the arms can be believed. If they do not, stop.

TOLERANCE. The published row is a mean over three seeds with its own spread.
This reproduces the same computation from the same locked master, so agreement
should be tight; the check is stated against R2 because that is what the plan
and the tables lead with.
"""
import os

import numpy as np
import pandas as pd

import ablation_config as A

# Any arm will do: this control does not depend on arm features and uses the
# published defaults. arm3_xgb_both is chosen because it is the published
# tabular configuration, so nothing here is arm-specific.
A.set_arm("arm3_xgb_both")
A.features_banner()

import axl_common
axl_common.MASTER_CSV = A.MASTER_CSV           # trap 1: set it ON the module
from axl_common import (get_split, set_seed, featurize_tabular,      # noqa: E402
                        compute_metrics, REGIMES, SEEDS, RESULTS_DIR)

import xgboost as xgb                                                # noqa: E402

PUBLISHED = os.path.join("..", "training", "results", "model_results.csv")
OUT = os.path.join(RESULTS_DIR, "folder_control.csv")
TOL = 0.02          # absolute R2, against a published seed spread of 0.012 to 0.126

XGB_OPTUNA = dict(
    n_estimators=1100, learning_rate=0.041958898606267336, max_depth=10,
    subsample=0.7921781965033161, colsample_bytree=0.5599115848164621,
    min_child_weight=2, reg_alpha=0.04570921773170047,
    reg_lambda=0.13639661839865505, tree_method="hist", eval_metric="mae",
    n_jobs=-1, verbosity=0)

XGB_BASELINE = dict(
    n_estimators=100, learning_rate=0.3, max_depth=6,
    tree_method="hist", eval_metric="mae", n_jobs=-1, verbosity=0)

MODELS = [("XGBoost (Optuna)", XGB_OPTUNA), ("XGBoost (Baseline)", XGB_BASELINE)]


def main():
    print("\n" + "=" * 78)
    print("  Folder control: reproduce the published standalone XGBoost rows")
    print("=" * 78)
    pub = pd.read_csv(PUBLISHED)
    print(f"  published table: {PUBLISHED}")

    rows = []
    for name, params in MODELS:
        for regime in REGIMES:
            per_seed = []
            for seed in SEEDS:
                set_seed(seed)
                tr, va, te = get_split(regime, seed)
                Xtr, _ = featurize_tabular(tr["Isomeric_SMILES"])
                Xva, _ = featurize_tabular(va["Isomeric_SMILES"])
                Xte, _ = featurize_tabular(te["Isomeric_SMILES"])
                p = dict(params)
                p["early_stopping_rounds"] = 30
                m = xgb.XGBRegressor(random_state=seed, **p)
                m.fit(Xtr, tr["pIC50"], eval_set=[(Xva, va["pIC50"])],
                      verbose=False)
                met = compute_metrics(te["pIC50"], m.predict(Xte))
                per_seed.append(met)
            r2 = np.array([m["R2"] for m in per_seed])
            rmse = np.array([m["RMSE"] for m in per_seed])
            ref = pub[(pub.Model == name) & (pub.Regime == regime)]
            pr2 = float(ref.R2_mean.iloc[0]) if len(ref) else np.nan
            prmse = float(ref.RMSE_mean.iloc[0]) if len(ref) else np.nan
            rows.append(dict(model=name, regime=regime,
                             R2_here=r2.mean(), R2_here_std=r2.std(ddof=0),
                             R2_published=pr2, R2_diff=r2.mean() - pr2,
                             RMSE_here=rmse.mean(), RMSE_published=prmse,
                             RMSE_diff=rmse.mean() - prmse))
            print(f"  {name:<20s} {regime:>8s}  "
                  f"R2 here {r2.mean():.4f} +/- {r2.std(ddof=0):.4f}   "
                  f"published {pr2:.4f}   diff {r2.mean() - pr2:+.4f}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, lineterminator="\n")
    print(f"\n  -> {OUT}")

    worst = out.R2_diff.abs().max()
    print(f"\n  largest absolute R2 difference: {worst:.4f} "
          f"(tolerance {TOL})")
    if worst > TOL:
        raise SystemExit(
            f"FOLDER CONTROL FAILED. This folder does not reproduce the "
            f"published standalone XGBoost rows (worst R2 difference "
            f"{worst:.4f} against a tolerance of {TOL}). The master, the "
            f"splits, the featurizer or the metrics disagree with the paper. "
            f"Do not run any GPU arm until this is understood.")
    print("  FOLDER CONTROL PASSED. The master, splits, featurizer and metrics")
    print("  in this folder agree with the published tables.")


if __name__ == "__main__":
    main()
