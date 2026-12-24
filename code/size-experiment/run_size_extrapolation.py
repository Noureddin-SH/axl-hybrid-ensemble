"""
================================================================================
run_size_extrapolation.py  --  can the ensemble predict compounds smaller than
                               anything it trained on?
================================================================================
Requires axl_common.py, axl_gat.py, axl_ensemble.py, axl_size_split.py in the
same folder, plus axl_master_isomeric_clean.csv.
  As a script:  python run_size_extrapolation.py
  In Jupyter:   keep the four helpers in the working dir, paste this into a cell.

WHAT IT DOES
    Trains on the 2,989 compounds with MolWt > 410 and tests on the 331 with
    MolWt <= 410 -- the size band the 22 novel compounds (259-407 Da) live in.
    Uses the EXACT hero recipe: the same gat_oof_and_final / xgb_oof_and_final
    primitives and the same Ridge(alpha=1, fit_intercept=False) meta-learner as
    run_ensemble_parallel.py. Nothing about the model changes; only the split.

    One GAT training pass yields FIVE rows for free, because the branches are
    already computed on the way to the stack:
        Parallel GAT + XGBoost (5-fold stacked)   <- the hero
        Parallel GAT + XGBoost (5-fold, 50-50)
        XGBoost branch (ensemble config)
        GAT branch (ensemble config)
        Null: train-mean constant                 <- the bar to clear

    NOTE the two branch rows use the ENSEMBLE configs (XGB_ENS_PARAMS /
    GAT_OPTUNA as wired in axl_ensemble.py), NOT the standalone Optuna configs
    from run_xgboost.py / run_gat.py. They are named accordingly so they cannot
    be confused with the 'XGBoost (Optuna)' and 'GAT (Optuna)' rows in your
    random/scaffold tables. See the footer for how to add those too.

OUTPUT
    results/model_results.csv              <- standard 8 metrics, Regime='size'
    results/model_results_raw.csv          <- per-seed
    results/results_formatted.csv          <- paste-ready
    results/size_extrapolation_metrics.csv <- Spearman / PR-AUC / bias / MCC
    figures/fig_parallel_gat_xgboost_5_fold_stacked_size.png
    figures/fig_size_extrap_*.png          <- the diagnostic panels

HOW TO READ IT  (do not skip this)
    R2 will be bad for everything. That is expected and is not the finding --
    the train/test pIC50 means differ by 1.2 log units, so R2 is measuring
    offset, not skill. THE HEADLINE IS SPEARMAN on the 331. Any MolWt-only
    model is forced to output a constant here (the whole test set sits below
    the training MolWt range), so rho = 0 is exactly what "nothing but a size
    prior" looks like, and any rho reliably above 0 is real SAR.

COST
    18 GAT fits (5 folds + 1 final) x 3 seeds. Roughly an hour on the A5000.
    Cached to cache/gat_ensemble_size_seed{42,79,137}.npz -- delete those to
    force a rebuild.
================================================================================
"""
from axl_ensemble import *

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import axl_common
import axl_ensemble
import axl_size_split

# --------------------------------------------------------------------------- #
#  WIRING  --  patch get_split into every namespace, then restrict the regime.
#  Both steps are required: the modules star-import, so each holds its own
#  binding, and run_parallel_ensemble reads axl_ensemble's REGIMES directly.
# --------------------------------------------------------------------------- #
axl_size_split.install(extra_namespaces=(globals(),))
axl_ensemble.REGIMES = (axl_size_split.SIZE_REGIME,)
axl_common.REGIMES   = (axl_size_split.SIZE_REGIME,)

REGIME = axl_size_split.SIZE_REGIME
PLOT_SEED = 42

print_header("Size-extrapolation regime")
axl_size_split.describe()


# --------------------------------------------------------------------------- #
#  RUN
# --------------------------------------------------------------------------- #
HERO  = "Parallel GAT + XGBoost (5-fold stacked)"
F5050 = "Parallel GAT + XGBoost (5-fold, 50-50)"
XGB_B = "XGBoost branch (ensemble config)"
GAT_B = "GAT branch (ensemble config)"
NULL  = "Null: train-mean constant"
ORDER = [HERO, F5050, XGB_B, GAT_B, NULL]

std_metrics    = {k: [] for k in ORDER}
extrap_metrics = {k: [] for k in ORDER}
weights_log    = []
ref            = {}

print_header(f"{HERO}  [size]")

for seed in SEEDS:
    set_seed(seed)
    tr, va, te = get_split(REGIME, seed)
    full = pd.concat([tr, va]).reset_index(drop=True)

    # GAT branch: 5-fold OOF + final-on-full. Cached per (regime, seed).
    oof_gat, test_gat, y_full, y_test, med_ep = gat_oof_and_final(REGIME, seed)

    # Cache-poisoning guard. The.npz key encodes regime+seed but NOT the
    # dataset, so a stale file from another master would load silently.
    assert len(y_full) == len(full), \
        f"y_full {len(y_full)} != full {len(full)} -- stale cache/gat_ensemble_{REGIME}_seed{seed}.npz?"
    assert np.allclose(y_full, full["pIC50"].values), \
        f"y_full labels disagree with the split -- stale cache for {REGIME}/seed{seed}."
    assert np.allclose(y_test, te["pIC50"].values), \
        f"y_test labels disagree with the split -- stale cache for {REGIME}/seed{seed}."

    # XGBoost branch: matching 5-fold OOF + final-on-full.
    oof_xgb, test_xgb = xgb_oof_and_final(full, te, y_full, seed)

    # Ridge meta-learner, identical to the hero recipe.
    meta = Ridge(alpha=1.0, fit_intercept=False).fit(
        np.column_stack([oof_xgb, oof_gat]), y_full)
    w = meta.coef_
    weights_log.append({"seed": seed, "XGBoost": float(w[0]), "GAT": float(w[1])})

    train_mean = float(y_full.mean())
    preds = {
        HERO:  meta.predict(np.column_stack([test_xgb, test_gat])),
        F5050: 0.5 * test_xgb + 0.5 * test_gat,
        XGB_B: test_xgb,
        GAT_B: test_gat,
        NULL:  np.full(len(y_test), train_mean),
    }

    for name in ORDER:
        p = np.asarray(preds[name], float)
        std_metrics[name].append(compute_metrics(y_test, p))
        extrap_metrics[name].append(
            axl_size_split.extrapolation_metrics(y_test, p, y_train_mean=train_mean))

    hm = std_metrics[HERO][-1]
    hx = extrap_metrics[HERO][-1]
    print(f"  [size] seed {seed}: R2={hm['R2']:+.4f}  MAE={hm['MAE']:.4f}  "
          f"rho={hx['Spearman']:+.3f}  bias={hx['Bias']:+.2f}  "
          f"| weights XGBoost={w[0]:.3f} GAT={w[1]:.3f}  (GAT median epoch {med_ep})")

    if seed == PLOT_SEED:
        ref = {"y": y_test, "preds": preds, "w": {"XGBoost": float(w[0]), "GAT": float(w[1])},
               "mw": axl_size_split.mw_of(te["Isomeric_SMILES"]), "train_mean": train_mean}


# --------------------------------------------------------------------------- #
#  RECORD
# --------------------------------------------------------------------------- #
print()
for name in ORDER:
    record_result(name, REGIME, std_metrics[name])
    axl_size_split.record_extrapolation(name, REGIME, extrap_metrics[name])

# House-style 2x2, so the size row has a figure matching random/scaffold.
if ref:
    plot_model_panels(ref["y"], ref["preds"][HERO], HERO, REGIME, weights=ref["w"])
    for name in (HERO, XGB_B, GAT_B):
        axl_size_split.plot_size_diagnostic(
            ref["y"], ref["preds"][name], ref["mw"], name,
            train_mean=ref["train_mean"])


# --------------------------------------------------------------------------- #
#  SUMMARY
# --------------------------------------------------------------------------- #
print_header("Size-extrapolation summary  (headline = Spearman)")
rows = []
for name in ORDER:
    s = {k: np.nanmean([d[k] for d in std_metrics[name]]) for k in ("R2", "RMSE", "MAE", "Class_Acc", "ROC_AUC")}
    e = {k: np.nanmean([d[k] for d in extrap_metrics[name]]) for k in ("Spearman", "Spearman_p", "Bias", "PR_AUC", "MCC", "Pred_std")}
    rows.append({"Model": name, "rho": f"{e['Spearman']:+.3f}", "p": f"{e['Spearman_p']:.2g}",
                 "PR-AUC": f"{e['PR_AUC']:.3f}", "MCC": f"{e['MCC']:+.3f}",
                 "Bias": f"{e['Bias']:+.2f}", "PredStd": f"{e['Pred_std']:.2f}",
                 "R2": f"{s['R2']:+.3f}", "MAE": f"{s['MAE']:.3f}",
                 "ClassAcc": f"{s['Class_Acc']:.1f}", "AUC": f"{s['ROC_AUC']:.3f}"})
print(pd.DataFrame(rows).to_string(index=False))

base = np.nanmean([d["PR_AUC_base"] for d in extrap_metrics[HERO]])
tstd = np.nanmean([d["True_std"] for d in extrap_metrics[HERO]])
print(f"\n  PR-AUC baseline (positive rate) = {base:.3f}   |   test-set true std = {tstd:.2f}")
print("  Meta-weights per seed:", ", ".join(
    f"s{d['seed']}: XGB={d['XGBoost']:.3f}/GAT={d['GAT']:.3f}" for d in weights_log))
print("""
  READING IT
    rho ~ 0 for the hero   -> the ensemble carries no SAR below 410 Da; its
                              output on small compounds is a size prior, which
                              is the OOD result for the 22 novel compounds.
    rho > 0, p < 0.05      -> it does retain real signal on small chemistry, and
                              the failure on the 22 is narrower than 'the model
                              cannot see small molecules'.
    Compare rho against the NULL row: the null is constant, so its rho is nan by
    construction -- that is the point. Zero is the floor, not the null's score.
    Bias tells you the direction; Pred_std vs true std (%.2f) tells you how far
    the prediction range collapsed.
""" % tstd)

print("Size-extrapolation complete. See results/ and figures/.\n"
      "GAT branch cached in cache/gat_ensemble_size_seed*.npz.\n"
      "\nTo add the STANDALONE Optuna rows for a like-for-like comparison against\n"
      "your random/scaffold tables, run this in the same session afterwards:\n"
      "    import run_xgboost   # re-runs its two rows; pass regimes=('size',)\n"
      "  -- but note evaluate_tabular_model binds regimes=REGIMES as a DEFAULT\n"
      "     ARGUMENT at def time, so patching axl_common.REGIMES is not enough.\n"
      "     Edit the two calls in run_xgboost.py to pass regimes=('size',)\n"
      "     explicitly, or call evaluate_tabular_model(...) yourself.")
