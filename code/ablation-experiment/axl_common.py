"""
================================================================================
axl_common.py  --  shared foundation for the AXL model-benchmarking harness
================================================================================

WHAT THIS IS
    Every run_*.py imports this module. It guarantees that ALL models are
    evaluated identically: same data splits, same features, same metrics, same
    figure style. Keep this file in your working directory.

HOW TO USE
    As scripts:   put this file next to run_xgboost.py etc. and run them.
    In Jupyter:   keep this file in the notebook's folder, then paste any
                  run_*.py into a cell -- the line `from axl_common import *`
                  will pick it up. (Or run `%run axl_common.py` once.)

DESIGN DECISIONS (agreed)
    * Dataset is LOCKED to the 3,320-compound IC50 master. Splits are
      regenerated from it deterministically per seed -- the master never
      changes, only the partition seed does.
    * 3 seeds (= 3 partitions) per regime  ->  mean +/- std error bars.
    * Two regimes: 'random' (stratified) and 'scaffold' (Murcko, disjoint).
    * Training data = 80% train; 10% val is an early-stopping monitor for
      models that support it (XGBoost, neural nets); 10% test is the held-out
      evaluation for EVERY model.
    * Features (tabular models): 2048-bit Morgan (r=2) + 6 RDKit descriptors.
    * AUC is computed for every model by thresholding the continuous
      prediction (roc_curve on (y>=7) vs predicted pIC50).

DEPENDENCIES
    numpy pandas scikit-learn rdkit xgboost matplotlib seaborn
================================================================================
"""

import os
import re
import math
import random
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             mean_absolute_percentage_error, accuracy_score,
                             roc_curve, auc, confusion_matrix)

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

# --------------------------------------------------------------------------- #
#  CONFIG  (override any of these before calling, e.g. axl_common.MASTER_CSV=...)
# --------------------------------------------------------------------------- #
MASTER_CSV   = "axl_master_isomeric_clean.csv"   # the locked 3,320 IC50 master
SEEDS        = [42, 79, 137]                       # 3 partitions per regime
REGIMES      = ("random", "scaffold")
ACT_THR      = 7.0                                # pIC50 >= 7.0  ->  Active
SPLIT_FRACS  = (0.8, 0.1, 0.1)                    # train / val / test

MORGAN_RADIUS = 2
MORGAN_BITS   = 2048
DESC_NAMES    = ["MolWt", "LogP", "TPSA", "NumHDonors", "NumHAcceptors",
                 "NumRotatableBonds"]

RESULTS_DIR  = "results"
FIG_DIR      = "figures"
RESULTS_CSV     = os.path.join(RESULTS_DIR, "model_results.csv")        # mean+/-std (machine)
RESULTS_RAW_CSV = os.path.join(RESULTS_DIR, "model_results_raw.csv")    # per-seed
RESULTS_FMT_CSV = os.path.join(RESULTS_DIR, "results_formatted.csv")    # paste-ready "mean +/- std"

SHOW_FIGURES = False   # set False for headless runs; PNGs are always saved

_METRIC_KEYS = ["R2", "RMSE", "MAE", "Acc_0.5", "Acc_1.0", "Class_Acc",
                "ROC_AUC", "MAPE"]

for _d in (RESULTS_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

_morgan_gen = None       # built lazily; the arm decides its settings


def morgan_gen():
    """The Morgan generator for the SELECTED ARM, built once per process.

    Lazy rather than module-level because two arms want different generators
    (arm 7 turns `includeChirality` on, arm 11 turns `countSimulation` on) and
    a constant built at import time would be fixed before the runner has
    chosen. `ablation_config.feat` raises if no arm is selected, so an
    unselected process cannot quietly featurize with the defaults.
    """
    global _morgan_gen
    if _morgan_gen is None:
        import ablation_config as _A
        _morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=_A.feat("morgan_radius"), fpSize=_A.feat("morgan_bits"),
            includeChirality=_A.feat("morgan_chirality"),
            countSimulation=_A.feat("morgan_counts"))
    return _morgan_gen


# --------------------------------------------------------------------------- #
#  REPRODUCIBILITY
# --------------------------------------------------------------------------- #
def set_seed(seed):
    """Seed python + numpy (+ torch if present). Call at the top of each run."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
#  DATA  --  regenerate locked splits from the master, per seed
# --------------------------------------------------------------------------- #
_MASTER_CACHE = None
_SPLIT_COLS = ["Isomeric_SMILES", "IC50_nM", "pIC50", "Source", "Activity"]


def _load_master():
    global _MASTER_CACHE
    if _MASTER_CACHE is None:
        if not os.path.exists(MASTER_CSV):
            raise FileNotFoundError(
                f"Master dataset not found at '{MASTER_CSV}'. Set "
                f"axl_common.MASTER_CSV to the path of axl_master_isomeric_clean.csv.")
        df = pd.read_csv(MASTER_CSV).rename(
            columns={"Clean_Isomeric_SMILES": "Isomeric_SMILES"})
        df["Activity"] = np.where(df["pIC50"] >= ACT_THR, "Active", "Inactive")
        _MASTER_CACHE = df.reset_index(drop=True)
    return _MASTER_CACHE.copy()


def _murcko(smi):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smi, includeChirality=False)
    except Exception:
        return ""


def _scaffold_split(df, seed, fracs):
    """Seeded Murcko scaffold split -- scaffold-disjoint across train/val/test."""
    groups = defaultdict(list)
    for i, smi in enumerate(df["Isomeric_SMILES"]):
        groups[_murcko(smi)].append(i)
    group_lists = list(groups.values())
    random.Random(seed).shuffle(group_lists)          # seed varies the partition
    n = len(df)
    tr_cut, va_cut = fracs[0] * n, (fracs[0] + fracs[1]) * n
    tr, va, te = [], [], []
    for g in group_lists:
        if len(tr) + len(g) > tr_cut:
            if len(tr) + len(va) + len(g) > va_cut:
                te += g
            else:
                va += g
        else:
            tr += g
    return tr, va, te


def get_split(regime, seed, fracs=SPLIT_FRACS):
    """Return (train_df, val_df, test_df) for a regime/seed, from the locked master."""
    df = _load_master()
    if regime == "random":
        idx = np.arange(len(df))
        tr, tmp = train_test_split(idx, train_size=fracs[0], random_state=seed,
                                   stratify=df["Activity"].values)
        rel = fracs[1] / (fracs[1] + fracs[2])
        va, te = train_test_split(tmp, train_size=rel, random_state=seed,
                                  stratify=df["Activity"].values[tmp])
        tri, vai, tei = list(tr), list(va), list(te)
    elif regime == "scaffold":
        tri, vai, tei = _scaffold_split(df, seed, fracs)
    else:
        raise ValueError(f"Unknown regime: {regime!r} (use 'random' or 'scaffold')")
    cut = lambda ii: df.iloc[ii][_SPLIT_COLS].reset_index(drop=True)
    return cut(tri), cut(vai), cut(tei)


# --------------------------------------------------------------------------- #
#  FEATURES  --  2048 Morgan bits + 6 descriptors (the canonical tabular set)
# --------------------------------------------------------------------------- #
def n_morgan():
    """Fingerprint width for the selected arm. MORGAN_BITS is the default."""
    import ablation_config as _A
    return int(_A.feat("morgan_bits"))


def desc_names():
    """Descriptor names for the selected arm: the published six, or the
    curated 94 of stage 5.2. Arms that do not set the switch get the six,
    so every existing arm is unaffected by this function existing.
    """
    import ablation_config as _A
    if _A.feat("desc_block") == "curated94":
        import descriptor_blocks as _DB
        return _DB.curated_names()
    return DESC_NAMES


def featurize_tabular(smiles_iterable):
    """SMILES -> (X float32 [n, 2054], feature_names). Used by XGB / SVR / RF / MLP."""
    import descriptor_blocks as _DB
    nbits, dnames = n_morgan(), desc_names()
    rows = []
    for smi in smiles_iterable:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:                                   # master is clean; guard anyway
            rows.append(np.zeros(nbits + len(dnames), dtype=np.float32))
            continue
        fp = morgan_gen().GetFingerprint(mol)
        bits = np.zeros(nbits, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, bits)
        desc = (_DB.curated_vector(mol) if len(dnames) != len(DESC_NAMES)
                else np.array([Descriptors.MolWt(mol), Descriptors.MolLogP(mol),
                               Descriptors.TPSA(mol), Descriptors.NumHDonors(mol),
                               Descriptors.NumHAcceptors(mol),
                               Descriptors.NumRotatableBonds(mol)], dtype=np.float32))
        rows.append(np.concatenate([bits, desc.astype(np.float32)]))
    names = [f"morgan_{i}" for i in range(nbits)] + list(dnames)
    return np.asarray(rows, dtype=np.float32), names


# --------------------------------------------------------------------------- #
#  METRICS  --  identical for every model (incl. AUC via thresholded prediction)
# --------------------------------------------------------------------------- #
def compute_metrics(y_true, y_pred, threshold=ACT_THR):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ae = np.abs(y_true - y_pred)
    yt = (y_true >= threshold).astype(int)
    yp = (y_pred >= threshold).astype(int)
    roc = float("nan")
    if len(np.unique(yt)) > 1:
        fpr, tpr, _ = roc_curve(yt, y_pred)
        roc = auc(fpr, tpr)
    return {
        "R2":        r2_score(y_true, y_pred),
        "RMSE":      math.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE":       mean_absolute_error(y_true, y_pred),
        "Acc_0.5":   float(np.mean(ae <= 0.5) * 100),
        "Acc_1.0":   float(np.mean(ae <= 1.0) * 100),
        "Class_Acc": accuracy_score(yt, yp) * 100,
        "ROC_AUC":   roc,
        "MAPE":      mean_absolute_percentage_error(y_true, y_pred) * 100,
    }


# --------------------------------------------------------------------------- #
#  RESULTS RECORDING  --  upsert mean+/-std table + per-seed raw table
# --------------------------------------------------------------------------- #
def _upsert(csv_path, rows, key_cols):
    rows = rows if isinstance(rows, list) else [rows]
    new = pd.DataFrame(rows)
    if os.path.exists(csv_path):
        old = pd.read_csv(csv_path)
        drop = pd.Series(False, index=old.index)
        for r in rows:
            m = pd.Series(True, index=old.index)
            for k in key_cols:
                m &= (old[k] == r[k])
            drop |= m
        out = pd.concat([old[~drop], new], ignore_index=True)
    else:
        out = new
    out.to_csv(csv_path, index=False)


def record_result(model_name, regime, seed_metric_dicts):
    """Aggregate per-seed metrics to mean+/-std, write both summary and raw tables."""
    arrs = {k: np.array([d[k] for d in seed_metric_dicts], dtype=float)
            for k in _METRIC_KEYS}
    row = {"Model": model_name, "Regime": regime, "n_seeds": len(seed_metric_dicts)}
    for k in _METRIC_KEYS:
        row[f"{k}_mean"] = round(float(np.nanmean(arrs[k])), 4)
        row[f"{k}_std"]  = round(float(np.nanstd(arrs[k])), 4)
    _upsert(RESULTS_CSV, row, key_cols=("Model", "Regime"))

    raw_rows = []
    for i, d in enumerate(seed_metric_dicts):
        rr = {"Model": model_name, "Regime": regime,
              "seed": SEEDS[i] if i < len(SEEDS) else i}
        rr.update({k: round(float(d[k]), 4) for k in _METRIC_KEYS})
        raw_rows.append(rr)
    _upsert(RESULTS_RAW_CSV, raw_rows, key_cols=("Model", "Regime", "seed"))

    # paste-ready table: one "mean +/- std" cell per metric, report-style columns
    def cell(k, dec=4, pct=False):
        m, s = row[f"{k}_mean"], row[f"{k}_std"]
        return f"{m:.2f} +/- {s:.2f}%" if pct else f"{m:.{dec}f} +/- {s:.{dec}f}"
    fmt = {"Model": model_name, "Split": regime,
           "R2": cell("R2"), "RMSE": cell("RMSE"), "MAE": cell("MAE"),
           "Acc(+/-0.5)": cell("Acc_0.5", pct=True),
           "Acc(+/-1.0)": cell("Acc_1.0", pct=True),
           "MAPE": cell("MAPE", pct=True),
           "Class_Acc": cell("Class_Acc", pct=True),
           "ROC-AUC": cell("ROC_AUC", dec=3)}
    _upsert(RESULTS_FMT_CSV, fmt, key_cols=("Model", "Split"))

    print(f"  >> RECORDED  {model_name} [{regime}]:  "
          f"R2={row['R2_mean']:.4f}+/-{row['R2_std']:.4f} | "
          f"RMSE={row['RMSE_mean']:.4f} | MAE={row['MAE_mean']:.4f} | "
          f"AUC={row['ROC_AUC_mean']:.3f}+/-{row['ROC_AUC_std']:.3f}")


# --------------------------------------------------------------------------- #
#  PLOTTING  --  2x2 panel, IEEE-readable fonts; PNG saved + shown inline
# --------------------------------------------------------------------------- #
def _slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()


def plot_model_panels(y_true, y_pred, model_name, regime, weights=None,
                      save=True, show=None):
    """
    2x2 figure with LARGE fonts (place it as a full-width figure* in LaTeX).
    Panels: [meta-weights OR residuals] | [actual vs predicted]
            [confusion matrix]          | [ROC curve]
    `weights` = {'XGBoost':0.77,'GAT':0.25} renders the weights panel (ensemble);
    otherwise a residuals histogram fills that slot.
    """
    show = SHOW_FIGURES if show is None else show
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    m = compute_metrics(y_true, y_pred)

    TIT, LAB, TICK, SUP, ANNOT, LEG, LW = 20, 17, 15, 24, 22, 16, 2.5
    fig, ax = plt.subplots(2, 2, figsize=(16, 13))
    fig.suptitle(f"{model_name}  -  {regime} split", fontsize=SUP, fontweight="bold")

    # Panel 1: meta-weights (ensemble) or residuals (single model)
    a = ax[0, 0]
    if weights is not None:
        names, vals = list(weights.keys()), list(weights.values())
        bars = a.bar(names, vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"][:len(names)])
        a.set_title("Meta-model Weights", fontsize=TIT)
        a.set_ylabel("Weight", fontsize=LAB)
        for b, v in zip(bars, vals):
            a.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                   ha="center", fontsize=LAB, fontweight="bold")
    else:
        a.hist(y_true - y_pred, bins=30, color="#4c72b0", edgecolor="k", alpha=0.85)
        a.axvline(0, color="r", ls="--", lw=LW)
        a.set_title("Residuals (Actual - Predicted)", fontsize=TIT)
        a.set_xlabel("Residual (pIC50)", fontsize=LAB)
        a.set_ylabel("Count", fontsize=LAB)
    a.tick_params(labelsize=TICK)
    a.grid(alpha=0.3)

    # Panel 2: actual vs predicted
    a = ax[0, 1]
    a.scatter(y_true, y_pred, alpha=0.6, color="teal", edgecolor="k", s=45)
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    a.plot([lo, hi], [lo, hi], "r--", lw=LW, label="Perfect (1:1)")
    a.set_title(f"Actual vs Predicted\nR2 = {m['R2']:.3f}  |  MAE = {m['MAE']:.3f}",
                fontsize=TIT)
    a.set_xlabel("Actual pIC50", fontsize=LAB)
    a.set_ylabel("Predicted pIC50", fontsize=LAB)
    a.legend(fontsize=LEG)
    a.tick_params(labelsize=TICK)
    a.grid(alpha=0.3)

    # Panel 3: confusion matrix
    a = ax[1, 0]
    yt = (y_true >= ACT_THR).astype(int)
    yp = (y_pred >= ACT_THR).astype(int)
    sns.heatmap(confusion_matrix(yt, yp), annot=True, fmt="d", cmap="Greens",
                cbar=False, xticklabels=["Inactive", "Active"],
                yticklabels=["Inactive", "Active"],
                annot_kws={"size": ANNOT}, ax=a)
    a.set_title(f"Confusion Matrix (pIC50 >= {ACT_THR:.0f})\n"
                f"Class Acc = {m['Class_Acc']:.1f}%", fontsize=TIT)
    a.set_xlabel("Predicted", fontsize=LAB)
    a.set_ylabel("Actual", fontsize=LAB)
    a.tick_params(labelsize=TICK)

    # Panel 4: ROC curve
    a = ax[1, 1]
    if len(np.unique(yt)) > 1:
        fpr, tpr, _ = roc_curve(yt, y_pred)
        a.plot(fpr, tpr, color="darkorange", lw=LW, label=f"AUC = {auc(fpr, tpr):.3f}")
    a.plot([0, 1], [0, 1], color="navy", lw=LW, ls="--")
    a.set_xlim([0, 1])
    a.set_ylim([0, 1.05])
    a.set_title("ROC Curve", fontsize=TIT)
    a.set_xlabel("False Positive Rate", fontsize=LAB)
    a.set_ylabel("True Positive Rate", fontsize=LAB)
    a.legend(fontsize=LEG, loc="lower right")
    a.tick_params(labelsize=TICK)
    a.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    if save:
        path = os.path.join(FIG_DIR, f"fig_{_slug(model_name)}_{regime}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  figure saved -> {path}")
    if show:
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)


# --------------------------------------------------------------------------- #
#  GENERIC TABULAR RUNNER  --  one identical loop for XGB / SVR / RF / MLP-tab
# --------------------------------------------------------------------------- #
def print_header(msg):
    print("\n" + "=" * 78 + f"\n  {msg}\n" + "=" * 78)


def evaluate_tabular_model(model_name, fit_predict, regimes=REGIMES, plot_seed=42):
    """
    Run a tabular model across regimes x seeds and record results + a figure.

    fit_predict(X_tr, y_tr, X_va, y_va, X_te, seed, feat_names) -> y_pred_test
        Receives pre-computed Morgan+descriptor matrices for the 80% train,
        10% val (monitor; ignore if unused) and 10% test of one partition.
    """
    print_header(model_name)
    for regime in regimes:
        seed_metrics, ref = [], None
        for seed in SEEDS:
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            X_tr, fn = featurize_tabular(tr["Isomeric_SMILES"])
            X_va, _  = featurize_tabular(va["Isomeric_SMILES"])
            X_te, _  = featurize_tabular(te["Isomeric_SMILES"])
            y_tr, y_va, y_te = (tr["pIC50"].values, va["pIC50"].values,
                                te["pIC50"].values)
            y_pred = fit_predict(X_tr, y_tr, X_va, y_va, X_te, seed, fn)
            mt = compute_metrics(y_te, y_pred)
            seed_metrics.append(mt)
            print(f"  [{regime}] seed {seed}: R2={mt['R2']:.4f}  "
                  f"RMSE={mt['RMSE']:.4f}  MAE={mt['MAE']:.4f}  "
                  f"AUC={mt['ROC_AUC']:.3f}")
            if seed == plot_seed:
                ref = (y_te, np.asarray(y_pred, float))
        record_result(model_name, regime, seed_metrics)
        if ref is not None:
            plot_model_panels(ref[0], ref[1], model_name, regime)
