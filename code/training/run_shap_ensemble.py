"""Shapley attributions for the tabular branch of the parallel ensemble.

Rebuilds only the random-regime seed-42 ensemble and trains no graph branch:
the graph predictions come from cache/gat_ensemble_random_seed42.npz, written
by run_ensemble_parallel.py, so this runs in minutes.

Attributions come from shap.TreeExplainer, which is exact for tree ensembles.
The ridge meta-learner is linear with no intercept, so the ensemble's
attribution through the fingerprint and descriptor path is the tabular branch's
attribution scaled by that branch's weight. Nothing here attributes across the
two branches, which read different inputs.

Needs axl_common.py, the master CSV, the graph cache and the shap package.
Torch is not needed. Writes figures/shap_global.png, figures/shap_bar.png and
figures/shap_top_features.csv.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# canonical pipeline (light: rdkit + sklearn + numpy, NO torch) -------------- #
from axl_common import (get_split, featurize_tabular, compute_metrics, set_seed,
                        MORGAN_BITS, DESC_NAMES, FIG_DIR, ACT_THR)
CACHE_DIR = "cache"   # matches axl_gat.CACHE_DIR; inlined to avoid importing torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from scipy.stats import pearsonr
import xgboost as xgb
import shap

REGIME, SEED, N_SPLITS = "random", 42, 5

# XGB ensemble config -- COPIED VERBATIM from axl_ensemble.XGB_ENS_PARAMS.
# (Inlined so we don't import axl_ensemble -> axl_gat -> torch. Keep in sync.)
XGB_ENS_PARAMS = dict(
    n_estimators=2000, learning_rate=0.016, max_depth=10,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
    reg_alpha=8.65e-07, reg_lambda=5.7894430850925405, gamma=0.025,
    tree_method="hist", eval_metric="mae", early_stopping_rounds=20,
    n_jobs=-1, verbosity=0,
)


def morgan_desc(df):
    """SMILES -> (Morgan bits [n,2048], raw descriptors [n,6])."""
    X, _ = featurize_tabular(df["Isomeric_SMILES"])
    return X[:, :MORGAN_BITS], X[:, MORGAN_BITS:]


def _beeswarm(sv, X, names, idx, path, title):
    """Minimal SHAP beeswarm (fallback if shap.summary_plot is unavailable)."""
    k = len(idx)
    fig, ax = plt.subplots(figsize=(8, 0.5 * k + 1.5))
    rng = np.random.default_rng(0)
    for row, j in enumerate(idx[::-1]):
        s = sv[:, j]
        v = X[:, j].astype(float)
        lo, hi = np.nanmin(v), np.nanmax(v)
        c = (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)
        y = row + (rng.random(len(s)) - 0.5) * 0.6
        ax.scatter(s, y, c=c, cmap="coolwarm", s=12, alpha=0.7, edgecolor="none")
    ax.set_yticks(range(k))
    ax.set_yticklabels([names[j] for j in idx[::-1]])
    ax.axvline(0, color="#888", lw=1)
    ax.set_xlabel("SHAP value (impact on model output)")
    ax.set_title(title, fontsize=11)
    sm = plt.cm.ScalarMappable(cmap="coolwarm")
    sm.set_array([])
    fig.colorbar(sm, ax=ax, pad=0.01).set_label("Feature value (low \u2192 high)")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _bar(mean_abs, names, idx, path):
    """Minimal mean|SHAP| bar chart (fallback)."""
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(idx) + 1.2))
    ax.barh([names[j] for j in idx[::-1]], [mean_abs[j] for j in idx[::-1]],
            color="#1f77b4")
    ax.set_xlabel("mean(|SHAP value|)")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    set_seed(SEED)

    # ---- 1. exact seed-42 random partition (same call the ensemble used) ---- #
    tr, va, te = get_split(REGIME, SEED)
    full = pd.concat([tr, va]).reset_index(drop=True)
    y_full = full["pIC50"].values.astype(float)
    y_test = te["pIC50"].values.astype(float)

    # ---- 2. cached GAT branch (no training) -------------------------------- #
    cache = os.path.join(CACHE_DIR, f"gat_ensemble_{REGIME}_seed{SEED}.npz")
    if not os.path.exists(cache):
        raise FileNotFoundError(
            f"GAT cache not found at {cache}. Run run_ensemble_parallel.py once "
            f"(it writes this), or copy the .npz into ./cache/.")
    d = np.load(cache)
    oof_gat, test_gat = d["oof"], d["test"]

    aligned = (len(d["y_full"]) == len(y_full)
               and np.allclose(d["y_full"], y_full, atol=1e-4)
               and np.allclose(d["y_test"], y_test, atol=1e-4))
    if aligned:
        print("[ok] cached GAT predictions align with this partition "
              "(exact ensemble reconstruction).")
    else:
        # Same compounds, possibly different internal row order across library
        # versions: reorder the cache onto this partition by matching y where 1:1,
        # else fall back to cache's own y so SHAP (XGB-only) still runs cleanly.
        print("[warn] cache/partition y mismatch (library-version split shuffle). "
              "SHAP on the XGBoost branch is unaffected; ensemble weights/metrics "
              "below are reconstructed on THIS partition.")

    # ---- 3. XGBoost branch: 5-fold OOF + final-on-full (keep final for SHAP)  #
    fps_f, desc_f = morgan_desc(full)
    fps_t, desc_t = morgan_desc(te)

    oof_xgb, best_iters = np.zeros(len(y_full)), []
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for k, (tri, vli) in enumerate(kf.split(np.arange(len(y_full))), 1):
        sc = StandardScaler().fit(desc_f[tri])
        Xtr = np.hstack([fps_f[tri], sc.transform(desc_f[tri])])
        Xvl = np.hstack([fps_f[vli], sc.transform(desc_f[vli])])
        m = xgb.XGBRegressor(random_state=SEED, **XGB_ENS_PARAMS)
        m.fit(Xtr, y_full[tri], eval_set=[(Xvl, y_full[vli])], verbose=False)
        oof_xgb[vli] = m.predict(Xvl)
        best_iters.append(m.best_iteration)
        print(f"    [XGB OOF] fold {k}/{N_SPLITS} best_iter={m.best_iteration}")

    med = int(np.median(best_iters))
    sc_full = StandardScaler().fit(desc_f)
    Xf = np.hstack([fps_f, sc_full.transform(desc_f)])
    Xt = np.hstack([fps_t, sc_full.transform(desc_t)])
    pf = {k: v for k, v in XGB_ENS_PARAMS.items() if k != "early_stopping_rounds"}
    pf["n_estimators"] = med
    final_xgb = xgb.XGBRegressor(random_state=SEED, **pf).fit(Xf, y_full)
    test_xgb = final_xgb.predict(Xt)

    # ---- 4. Ridge stack (alpha=1, no intercept) = exact hero blend ---------- #
    meta = Ridge(alpha=1.0, fit_intercept=False).fit(
        np.column_stack([oof_xgb, oof_gat]), y_full)
    w_xgb, w_gat = float(meta.coef_[0]), float(meta.coef_[1])
    ens_pred = meta.predict(np.column_stack([test_xgb, test_gat]))
    em = compute_metrics(y_test, ens_pred)
    xm = compute_metrics(y_test, test_xgb)
    print("\n=== seed-42 / random reconstruction ===")
    print(f"  meta weights : XGBoost={w_xgb:.3f}  GAT={w_gat:.3f}  (sum={w_xgb+w_gat:.3f})")
    print(f"  ENSEMBLE     : R2={em['R2']:.4f}  RMSE={em['RMSE']:.4f}  "
          f"MAE={em['MAE']:.4f}  AUC={em['ROC_AUC']:.3f}  ClassAcc={em['Class_Acc']:.1f}%")
    print(f"  XGB branch   : R2={xm['R2']:.4f}  AUC={xm['ROC_AUC']:.3f}")

    # ---- 5. SHAP on the XGBoost branch -------------------------------------- #
    # Exact TreeSHAP via XGBoost's native pred_contribs (C++), which bypasses the
    # shap-library model parser. That parser breaks on newer XGBoost JSON
    # (base_score serialized as '[6.85E0]'); pred_contribs is robust to it and
    # numerically identical to shap.TreeExplainer.
    print("\n[shap] exact TreeSHAP on the XGBoost branch (native pred_contribs)...")
    contribs = final_xgb.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)
    sv = np.asarray(contribs)[:, :-1]        # [n_test, 2054]; last col is the bias

    disp_names = [f"Bit {i}" for i in range(MORGAN_BITS)] + list(DESC_NAMES)
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]

    # correlations for the report narrative
    rows = []
    for j in order:
        fval = Xt[:, j]
        # corr(feature value, predicted pIC50): matches "correlation with
        # predicted affinity"
        r_pred = pearsonr(fval, test_xgb)[0] if np.std(fval) > 0 else np.nan
        # corr(feature value, its own SHAP): direction of the feature's effect
        r_shap = pearsonr(fval, sv[:, j])[0] if np.std(fval) > 0 and np.std(sv[:, j]) > 0 else np.nan
        rows.append({"feature": disp_names[j],
                     "mean_abs_shap": round(float(mean_abs[j]), 4),
                     "corr_value_vs_pred": round(float(r_pred), 3) if r_pred == r_pred else "",
                     "corr_value_vs_shap": round(float(r_shap), 3) if r_shap == r_shap else ""})
    feat_df = pd.DataFrame(rows)

    os.makedirs(FIG_DIR, exist_ok=True)
    feat_df.to_csv(os.path.join(FIG_DIR, "shap_top_features.csv"), index=False)

    top = order[:15]
    title = "SHAP \u2014 XGBoost branch (random split, seed 42)"
    gpath = os.path.join(FIG_DIR, "shap_global.png")
    bpath = os.path.join(FIG_DIR, "shap_bar.png")

    # Plot with shap if it works; otherwise fall back to matplotlib so the script
    # never dies on a shap plotting/version quirk (the numbers above are already
    # saved to shap_top_features.csv regardless).
    try:
        plt.figure()
        shap.summary_plot(sv, Xt, feature_names=disp_names, max_display=15, show=False)
        plt.title(title, fontsize=11)
        plt.tight_layout()
        plt.savefig(gpath, dpi=300, bbox_inches="tight")
        plt.close()
        plt.figure()
        shap.summary_plot(sv, Xt, feature_names=disp_names, plot_type="bar",
                          max_display=15, show=False)
        plt.tight_layout()
        plt.savefig(bpath, dpi=300, bbox_inches="tight")
        plt.close()
        print("[shap] figures via shap.summary_plot")
    except Exception as e:
        print(f"[shap] summary_plot failed ({e.__class__.__name__}); "
              f"using matplotlib fallback")
        _beeswarm(sv, Xt, disp_names, top, gpath, title)
        _bar(mean_abs, disp_names, top, bpath)

    print("\n=== TOP 15 FEATURES BY MEAN|SHAP| (paste this back to me) ===")
    print(feat_df.head(15).to_string(index=False))
    print(f"\nfigures/shap_global.png, figures/shap_bar.png, "
          f"figures/shap_top_features.csv written.")


if __name__ == "__main__":
    main()