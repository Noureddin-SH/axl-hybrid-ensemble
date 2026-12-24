"""Both XGBoost rows of the benchmark. Needs axl_common.py beside it.

Baseline is the untuned configuration, round numbers fixed before any
experiment: 100 trees, learning rate 0.3, depth 6. Optuna is the tuned one,
1,100 trees at learning rate 0.042 on mean absolute error. Both monitor early
stopping on the validation tenth.

Three seeds across both regimes, one figure per regime.
"""
from axl_common import *
import xgboost as xgb

# --- tuned hyperparameters (XGB.ipynb, "Optimized parameters" / Optuna) ---
XGB_OPTUNA = dict(
    n_estimators=1100,
    learning_rate=0.041958898606267336,
    max_depth=10,
    subsample=0.7921781965033161,
    colsample_bytree=0.5599115848164621,
    min_child_weight=2,
    reg_alpha=0.04570921773170047,
    reg_lambda=0.13639661839865505,
    tree_method="hist",
    eval_metric="mae",
    n_jobs=-1,
    verbosity=0,
)

# --- baseline hyperparameters (XGB.ipynb, "Default parameters") ---
XGB_BASELINE = dict(
    n_estimators=100,
    learning_rate=0.3,
    max_depth=6,
    subsample=1.0,
    colsample_bytree=1.0,
    min_child_weight=1,
    reg_alpha=0,
    reg_lambda=1,
    tree_method="hist",
    eval_metric="rmse",
    n_jobs=-1,
    verbosity=0,
)


def make_xgb_fit(params, early_stop):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_te, seed, fn):
        p = dict(params, random_state=seed)
        if early_stop:
            p["early_stopping_rounds"] = 30
            model = xgb.XGBRegressor(**p)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        else:
            model = xgb.XGBRegressor(**p)
            model.fit(X_tr, y_tr)
        return model.predict(X_te)
    return fit_predict


evaluate_tabular_model("XGBoost (Baseline)", make_xgb_fit(XGB_BASELINE, early_stop=True))
evaluate_tabular_model("XGBoost (Optuna)",   make_xgb_fit(XGB_OPTUNA,   early_stop=True))

print("\nXGBoost runs complete. See results/model_results.csv and figures/.")
