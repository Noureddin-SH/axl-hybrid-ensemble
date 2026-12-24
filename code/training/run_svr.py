"""Both support vector regression rows. Needs axl_common.py beside it.

Baseline is C=10, epsilon=0.1; the tuned row is C=3.687, epsilon=0.0181. SVR is
scale-sensitive, so the features are standardized with a scaler fitted on the
training rows only.

Three seeds across both regimes, one figure per regime.
"""
from axl_common import *
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler


def make_svr_fit(C, epsilon):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_te, seed, fn):
        scaler = StandardScaler().fit(X_tr)            # fit on train only (no leakage)
        model = SVR(kernel="rbf", C=C, epsilon=epsilon, gamma="scale")
        model.fit(scaler.transform(X_tr), y_tr)
        return model.predict(scaler.transform(X_te))
    return fit_predict


evaluate_tabular_model("SVR (Baseline)", make_svr_fit(C=10.0, epsilon=0.1))
evaluate_tabular_model("SVR (Optuna)",
                       make_svr_fit(C=3.6866300392405655, epsilon=0.0181224844400594))

print("\nSVR runs complete. See results/model_results.csv and figures/.")
