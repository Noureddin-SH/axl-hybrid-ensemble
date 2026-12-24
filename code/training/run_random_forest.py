"""The random forest row. Needs axl_common.py beside it.

500 trees, depth unbounded. Three seeds across both regimes, one figure per
regime.
"""
from axl_common import *
from sklearn.ensemble import RandomForestRegressor

RF_BASELINE = dict(
    n_estimators=500,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    n_jobs=-1,
)


def rf_fit(X_tr, y_tr, X_va, y_va, X_te, seed, fn):
    model = RandomForestRegressor(random_state=seed, **RF_BASELINE)
    model.fit(X_tr, y_tr)                               # RF ignores the val split
    return model.predict(X_te)


evaluate_tabular_model("Random Forest (Baseline)", rf_fit)

print("\nRandom Forest run complete. See results/model_results.csv and figures/.")
