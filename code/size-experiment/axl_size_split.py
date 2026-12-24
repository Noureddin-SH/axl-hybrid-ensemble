"""
================================================================================
axl_size_split.py  --  size-extrapolation regime for the AXL harness
================================================================================
Adds a THIRD partitioning regime, "size", alongside 'random' and 'scaffold':

    TEST  = every compound with MolWt <= MW_CUT (410 Da)   ->  n = 331
    TRAIN = every compound with MolWt >  MW_CUT            ->  n = 2989 (90/10 tr/val)

This asks the one question 'random' and 'scaffold' cannot: can the model predict
compounds SMALLER than anything it trained on? That is the regime the 22 novel
compounds (259-407 Da) actually live in.

WHY 410 Da
    It is the top of the first MolWt decile of the master, so the test set is 331
    -- the same size as the 10% test sets of the other two regimes, and the row
    drops straight into results/model_results.csv next to them. The subset has
    pIC50 std = 1.00 (real variance to explain) and 27 actives / 8.2% (a real,
    if imbalanced, classification task).

    MolWt is computed with Descriptors.MolWt -- the SAME call axl_common's
    featurize_tabular() uses for its descriptor block. The cut is therefore
    defined on exactly the quantity the model reads.

DOES NOT MODIFY ANY LOCKED FILE.
    install() monkeypatches get_split into every namespace that holds a binding
    (axl_common, axl_gat, axl_ensemble). This is necessary, not paranoia: those
    modules star-import, so each keeps its OWN reference. Patching only
    axl_common would silently leave axl_ensemble on the old function.

>>> READ THE METRIC WARNING IN extrapolation_metrics() BEFORE INTERPRETING <<<
================================================================================
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, matthews_corrcoef, precision_recall_curve
from scipy.stats import spearmanr

import axl_common

# --------------------------------------------------------------------------- #
#  CONFIG
# --------------------------------------------------------------------------- #
MW_CUT      = 410.0            # top of the master's first MolWt decile
SIZE_REGIME = "size"
VAL_FRAC    = 0.1              # of the >410 pool; only matters for standalone models
EXTRAP_CSV  = os.path.join(axl_common.RESULTS_DIR, "size_extrapolation_metrics.csv")

# Captured BEFORE any patching so the fallback path can never recurse.
_ORIG_GET_SPLIT = axl_common.get_split

_MW_CACHE = None


# --------------------------------------------------------------------------- #
#  MOLWT
# --------------------------------------------------------------------------- #
def mw_of(smiles_iterable):
    """SMILES -> MolWt array. Same Descriptors.MolWt call featurize_tabular uses."""
    out = []
    for smi in smiles_iterable:
        mol = Chem.MolFromSmiles(str(smi))
        out.append(Descriptors.MolWt(mol) if mol is not None else np.nan)
    return np.asarray(out, dtype=float)


def master_mw():
    """MolWt for every row of the locked master, in master order. Cached."""
    global _MW_CACHE
    if _MW_CACHE is None:
        df = axl_common._load_master()
        _MW_CACHE = mw_of(df["Isomeric_SMILES"])
    return _MW_CACHE


# --------------------------------------------------------------------------- #
#  THE SPLIT
# --------------------------------------------------------------------------- #
def size_indices(seed, cut=MW_CUT, val_frac=VAL_FRAC):
    """-> (train_idx, val_idx, test_idx) into the master. Test is seed-INDEPENDENT."""
    df = axl_common._load_master()
    mw = master_mw()
    te_idx = np.where(mw <= cut)[0]
    pool   = np.where(mw > cut)[0]
    tr_idx, va_idx = train_test_split(
        pool, test_size=val_frac, random_state=seed,
        stratify=df["Activity"].values[pool])
    return list(tr_idx), list(va_idx), list(te_idx)


def _get_split(regime, seed, fracs=axl_common.SPLIT_FRACS):
    """Drop-in replacement for axl_common.get_split that also knows 'size'."""
    if regime != SIZE_REGIME:
        return _ORIG_GET_SPLIT(regime, seed, fracs)
    df = axl_common._load_master()
    tri, vai, tei = size_indices(seed)
    cols = axl_common._SPLIT_COLS
    take = lambda ii: df.iloc[ii][cols].reset_index(drop=True)
    return take(tri), take(vai), take(tei)


_TARGET_MODULES = ("axl_common", "axl_gat", "axl_ensemble")


def install(extra_namespaces=(), verbose=True):
    """
    Patch get_split into every loaded harness namespace.

    Call this AFTER `from axl_ensemble import *` (or whichever harness modules
    you imported), and pass globals() so the calling script's own star-imported
    binding is patched too:

        import axl_size_split
        axl_size_split.install(extra_namespaces=(globals(),))
    """
    hit = []
    for name in _TARGET_MODULES:
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "get_split"):
            mod.get_split = _get_split
            hit.append(name)
    for ns in extra_namespaces:
        ns["get_split"] = _get_split
        hit.append("<caller globals>")
    if verbose:
        print(f"[axl_size_split] patched get_split in: {', '.join(hit)}")
        if "axl_ensemble" not in hit and "axl_ensemble" in sys.modules:
            print("[axl_size_split] WARNING: axl_ensemble loaded but not patched.")
    return hit


def describe(cut=MW_CUT):
    """Print the split composition. Cheap sanity check before a long run."""
    df = axl_common._load_master()
    mw = master_mw()
    te, tr = df[mw <= cut], df[mw > cut]
    thr = axl_common.ACT_THR
    print(f"[axl_size_split] MW cut = {cut:.0f} Da")
    print(f"  TEST  (MW <= {cut:.0f}): n={len(te):4d}  pIC50 {te.pIC50.mean():.2f} "
          f"+/- {te.pIC50.std():.2f}  range {te.pIC50.min():.2f}-{te.pIC50.max():.2f}  "
          f"actives {(te.pIC50 >= thr).sum()} ({(te.pIC50 >= thr).mean()*100:.1f}%)")
    print(f"  TRAIN (MW >  {cut:.0f}): n={len(tr):4d}  pIC50 {tr.pIC50.mean():.2f} "
          f"+/- {tr.pIC50.std():.2f}  actives {(tr.pIC50 >= thr).mean()*100:.1f}%")
    print(f"  train/test pIC50 mean gap = {tr.pIC50.mean() - te.pIC50.mean():+.2f} log units")
    return len(tr), len(te)


# --------------------------------------------------------------------------- #
#  METRICS
# --------------------------------------------------------------------------- #
def extrapolation_metrics(y_true, y_pred, y_train_mean=None, thr=None):
    """
    Extrapolation-appropriate metrics. These do NOT replace compute_metrics()
    -- they answer a different question.

    WHY THE STANDARD METRICS MISLEAD HERE
      * R2 is dominated by BIAS, not by skill. The test mean is 5.76; the train
        mean is 6.98. Any model carrying the training prior is ~1.2 log units
        high before it does anything, so R2 lands near -1.5 on pure offset.
        A model predicting a flat 4.87 scores ~-0.8. Both are terrible, and R2
        cannot tell you which one actually ranks compounds. Report it for
        completeness; do not lead with it.
      * ROC-AUC at 8.2% positives is optimistic and hard to read. PR-AUC against
        its 0.082 baseline is the honest classification summary.

    THE HEADLINE IS SPEARMAN.
        Every MolWt-only model is mathematically forced to output a CONSTANT on
        this test set, because the entire test set lies below the training MolWt
        range -- there is nothing to interpolate between, so any monotone
        function of MolWt clamps to its boundary value and Spearman = 0 exactly.
        Therefore ANY Spearman significantly above 0 is signal the model has
        beyond molecular weight. That is the whole experiment:

            rho ~ 0        -> the ensemble is emitting a size prior, nothing more
            rho > 0 (p<.05) -> it retains real SAR on chemistry smaller than
                               anything it trained on, despite the size bias
    """
    thr = axl_common.ACT_THR if thr is None else thr
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    yt = (y_true >= thr).astype(int)

    # spearmanr on a constant vector returns nan + a warning; short-circuit it.
    if np.std(y_pred) < 1e-12:
        rho, p = float("nan"), float("nan")
    else:
        r = spearmanr(y_true, y_pred)
        rho, p = float(r.statistic), float(r.pvalue)

    out = {
        "Spearman":     rho,
        "Spearman_p":   p,
        "Bias":         float(np.mean(y_pred - y_true)),      # + = over-predicts
        "PR_AUC":       (float(average_precision_score(yt, y_pred))
                         if yt.sum() and np.std(y_pred) > 1e-12 else float("nan")),
        "PR_AUC_base":  float(yt.mean()),
        "MCC":          float(matthews_corrcoef(yt, (y_pred >= thr).astype(int))),
        "Pred_std":     float(np.std(y_pred)),
        "True_std":     float(np.std(y_true)),
    }
    if y_train_mean is not None:
        ss_res = float(np.sum((y_true - y_train_mean) ** 2))
        ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
        out["R2_null_trainmean"] = 1.0 - ss_res / ss_tot
    return out


_EXTRAP_KEYS = ["Spearman", "Spearman_p", "Bias", "PR_AUC", "PR_AUC_base",
                "MCC", "Pred_std", "True_std"]


def record_extrapolation(model_name, regime, seed_dicts):
    """mean +/- std of the extrapolation metrics -> results/size_extrapolation_metrics.csv"""
    row = {"Model": model_name, "Regime": regime, "n_seeds": len(seed_dicts)}
    for k in _EXTRAP_KEYS:
        vals = np.array([d[k] for d in seed_dicts], dtype=float)
        row[f"{k}_mean"] = round(float(np.nanmean(vals)), 4)
        row[f"{k}_std"]  = round(float(np.nanstd(vals)), 4)
    axl_common._upsert(EXTRAP_CSV, row, key_cols=("Model", "Regime"))
    print(f"  >> EXTRAP    {model_name:42s}  rho={row['Spearman_mean']:+.3f}"
          f"+/-{row['Spearman_std']:.3f}  p={row['Spearman_p_mean']:.2g}  "
          f"bias={row['Bias_mean']:+.2f}  PR-AUC={row['PR_AUC_mean']:.3f}"
          f" (base {row['PR_AUC_base_mean']:.3f})")
    return row


# --------------------------------------------------------------------------- #
#  DIAGNOSTIC FIGURE
# --------------------------------------------------------------------------- #
def plot_size_diagnostic(y_true, y_pred, mw, model_name, train_mean=None,
                         regime=SIZE_REGIME, save=True, show=None):
    """
    4 panels, each making one point the standard 2x2 cannot:
      1. actual vs predicted, coloured by MolWt  -> is there ANY rank signal?
      2. residual vs MolWt                       -> is the error a size bias?
      3. precision-recall vs its 0.082 baseline  -> the honest classification view
      4. predicted vs actual distributions       -> variance compression
    """
    show = axl_common.SHOW_FIGURES if show is None else show
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    mw     = np.asarray(mw, float)
    thr    = axl_common.ACT_THR
    m      = extrapolation_metrics(y_true, y_pred, y_train_mean=train_mean)

    TIT, LAB, TICK, SUP, LEG = 15, 13, 11, 18, 11
    fig, ax = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(f"{model_name}  -  size-extrapolation (train MW > {MW_CUT:.0f}, "
                 f"test MW <= {MW_CUT:.0f})", fontsize=SUP, fontweight="bold")

    # 1: actual vs predicted
    a = ax[0, 0]
    sc = a.scatter(y_true, y_pred, c=mw, cmap="viridis", s=42,
                   edgecolor="k", linewidth=0.4, alpha=0.85)
    lo = min(y_true.min(), y_pred.min()) - 0.3
    hi = max(y_true.max(), y_pred.max()) + 0.3
    a.plot([lo, hi], [lo, hi], "r--", lw=2, label="Perfect (1:1)")
    if train_mean is not None:
        a.axhline(train_mean, color="purple", ls=":", lw=2,
                  label=f"Train mean ({train_mean:.2f})")
    a.axvline(thr, color="grey", ls="-", lw=1, alpha=0.6)
    a.axhline(thr, color="grey", ls="-", lw=1, alpha=0.6)
    ptxt = "n.s." if not np.isfinite(m["Spearman_p"]) or m["Spearman_p"] > 0.05 \
        else f"p={m['Spearman_p']:.1e}"
    a.set_title(f"Actual vs Predicted\nSpearman rho = {m['Spearman']:+.3f} ({ptxt})  |  "
                f"bias = {m['Bias']:+.2f}", fontsize=TIT)
    a.set_xlabel("Actual pIC50", fontsize=LAB)
    a.set_ylabel("Predicted pIC50", fontsize=LAB)
    a.legend(fontsize=LEG, loc="upper left")
    a.tick_params(labelsize=TICK)
    a.grid(alpha=0.3)
    plt.colorbar(sc, ax=a, label="MolWt (Da)")

    # 2: residual vs MolWt
    a = ax[0, 1]
    a.scatter(mw, y_pred - y_true, s=42, color="#c44e52", edgecolor="k",
              linewidth=0.4, alpha=0.8)
    a.axhline(0, color="k", ls="--", lw=2)
    a.axhline(m["Bias"], color="blue", ls=":", lw=2,
              label=f"Mean bias ({m['Bias']:+.2f})")
    a.set_title("Residual vs Molecular Weight\n(above 0 = over-predicts)", fontsize=TIT)
    a.set_xlabel("MolWt (Da)", fontsize=LAB)
    a.set_ylabel("Predicted - Actual (pIC50)", fontsize=LAB)
    a.legend(fontsize=LEG)
    a.tick_params(labelsize=TICK)
    a.grid(alpha=0.3)

    # 3: precision-recall
    a = ax[1, 0]
    yt = (y_true >= thr).astype(int)
    if yt.sum() and np.std(y_pred) > 1e-12:
        prec, rec, _ = precision_recall_curve(yt, y_pred)
        a.plot(rec, prec, color="darkorange", lw=2.5,
               label=f"PR-AUC = {m['PR_AUC']:.3f}")
    a.axhline(m["PR_AUC_base"], color="navy", ls="--", lw=2,
              label=f"Baseline = {m['PR_AUC_base']:.3f}")
    a.set_xlim([0, 1]); a.set_ylim([0, 1.05])
    a.set_title(f"Precision-Recall (pIC50 >= {thr:.0f})\n"
                f"{int(yt.sum())} actives / {len(yt)} compounds", fontsize=TIT)
    a.set_xlabel("Recall", fontsize=LAB)
    a.set_ylabel("Precision", fontsize=LAB)
    a.legend(fontsize=LEG, loc="upper right")
    a.tick_params(labelsize=TICK)
    a.grid(alpha=0.3)

    # 4: distributions
    a = ax[1, 1]
    bins = np.linspace(min(y_true.min(), y_pred.min()) - 0.2,
                       max(y_true.max(), y_pred.max()) + 0.2, 34)
    a.hist(y_true, bins=bins, alpha=0.6, color="#4c72b0", edgecolor="k",
           label=f"Actual (std {m['True_std']:.2f})")
    a.hist(y_pred, bins=bins, alpha=0.6, color="#dd8452", edgecolor="k",
           label=f"Predicted (std {m['Pred_std']:.2f})")
    a.axvline(thr, color="grey", lw=1.5, label=f"Threshold ({thr:.0f})")
    if train_mean is not None:
        a.axvline(train_mean, color="purple", ls=":", lw=2, label="Train mean")
    a.set_title("Distribution: predicted vs actual\n(narrow orange = variance collapse)",
                fontsize=TIT)
    a.set_xlabel("pIC50", fontsize=LAB)
    a.set_ylabel("Count", fontsize=LAB)
    a.legend(fontsize=LEG)
    a.tick_params(labelsize=TICK)
    a.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if save:
        path = os.path.join(axl_common.FIG_DIR,
                            f"fig_size_extrap_{axl_common._slug(model_name)}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  figure saved -> {path}")
    if show:
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)
