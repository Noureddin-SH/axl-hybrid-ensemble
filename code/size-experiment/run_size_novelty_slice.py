"""
================================================================================
run_size_novelty_slice.py  --  is the failure SIZE, or NOVELTY?
================================================================================
Requires axl_common.py, axl_gat.py, axl_ensemble.py, axl_size_split.py and
axl_master_isomeric_clean.csv in the folder, plus a WARM GAT cache:
    cache/gat_ensemble_size_seed{42,79,137}.npz
(created by run_size_extrapolation.py). Novel_compounds.csv is optional -- it is
used only to annotate the figure.

  python run_size_novelty_slice.py

WHY THIS EXISTS
    run_size_extrapolation.py showed the ensemble ranks compounds smaller than
    anything it trained on at rho = 0.714. But the 331 held-out small compounds
    have median max-Tanimoto 0.600 to the training set -- they are small but
    chemically FAMILIAR. The 22 novel compounds sit at 0.299. So that experiment
    varied size while holding novelty constant, which is not the situation the
    22 are in.

    This script re-slices the SAME 331 predictions by chemical novelty:
        maxT <  0.4  (n=75)   -- as unfamiliar as the 22
        maxT >= 0.4  (n=256)  -- familiar
    If rho collapses on the novel slice, size x novelty is the interaction that
    breaks the model, and the OOD story for the 22 is confirmed WITH LABELS.
    If rho holds, the model is genuinely robust and its 4.4-5.7 calls on the 22
    deserve to be believed.

COST
    ~3-5 min the first time (the GAT branch is a cache hit; only XGBoost is
    refit). Predictions are then cached to results/size_preds_seed*.npz, so
    every later re-slice is instant. Delete those to force a refit.

TWO STATISTICAL RESERVATIONS THIS SCRIPT PRINTS FOR YOU -- read them:
  1. RANGE RESTRICTION. The novel slice has pIC50 std 1.26; the familiar slice
     0.78. Wider spread makes rho EASIER to achieve. So the comparison is
     conservative in the direction of interest: if rho still collapses on the
     novel slice, it collapses despite favourable conditions.
  2. POWER. At n=75 vs n=256 this design detects a drop to rho <= 0.50
     (p<0.05) but NOT a subtle drop to 0.60. Absence of a significant
     difference is not evidence of no difference.
================================================================================
"""
from axl_ensemble import *

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, matthews_corrcoef
from scipy.stats import spearmanr, norm
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

import axl_common
import axl_ensemble
import axl_size_split

axl_size_split.install(extra_namespaces=(globals(),))
axl_ensemble.REGIMES = (axl_size_split.SIZE_REGIME,)

REGIME     = axl_size_split.SIZE_REGIME
# [REWRITTEN]: the slice cut is now settable, because the paper
# needs it at the published applicability-domain criterion of 0.50 as well as
# at the 0.40 this script was written around. The default is unchanged, so an
# invocation with no environment set reproduces the recorded numbers exactly.
#   AXL_NOVEL_T=0.5 python run_size_novelty_slice.py
# A non-default cut suffixes the CSV and the figure, so a re-slice can never
# overwrite the other cut's record.
NOVEL_T    = float(os.environ.get("AXL_NOVEL_T", 0.4))
_T_SUFFIX  = "" if abs(NOVEL_T - 0.4) < 1e-12 else "_T%03d" % round(NOVEL_T * 100)
N_BOOT     = 2000
RNG        = np.random.default_rng(0)
SLICE_CSV  = os.path.join(RESULTS_DIR, "size_novelty_slices%s.csv" % _T_SUFFIX)
_PRED_CACHE = os.path.join(axl_common.RESULTS_DIR, "size_preds_seed{}.npz")
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)


# --------------------------------------------------------------------------- #
#  NOVELTY OF THE 331  --  seed-invariant, so computed once
# --------------------------------------------------------------------------- #
def test_novelty():
    """
    max-Tanimoto of each held-out small compound to the training pool, plus a
    Murcko-scaffold-novelty flag.

    The training pool for this regime is EVERY compound with MolWt > 410,
    regardless of seed (the seed only moves the train/val boundary inside that
    pool, and the ensemble re-folds over train+val anyway). So this is computed
    once and reused for all three seeds -- asserted below, not assumed.
    """
    df = axl_common._load_master()
    mw = axl_size_split.master_mw()
    small = np.where(mw <= axl_size_split.MW_CUT)[0]
    big   = np.where(mw >  axl_size_split.MW_CUT)[0]

    fps = [_gen.GetFingerprint(Chem.MolFromSmiles(str(s)))
           for s in df["Isomeric_SMILES"]]
    big_fps = [fps[i] for i in big]
    maxT = np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], big_fps))
                     for i in small])

    scaf = [axl_common._murcko(str(s)) for s in df["Isomeric_SMILES"]]
    train_scaf = set(scaf[i] for i in big)
    scaf_novel = np.array([scaf[i] not in train_scaf for i in small])

    out = df.iloc[small][["Isomeric_SMILES", "pIC50"]].reset_index(drop=True)
    out["maxT"] = maxT
    out["scaf_novel"] = scaf_novel
    out["MW"] = mw[small]
    return out


# --------------------------------------------------------------------------- #
#  PREDICTIONS  --  GAT from cache, XGBoost refit, Ridge stack. Cached.
# --------------------------------------------------------------------------- #
def ensemble_predictions(seed):
    cache = _PRED_CACHE.format(seed)
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"  [seed {seed}] predictions loaded from {cache}")
        return d["pred"], d["y_test"], d["w"], d["smiles"]

    set_seed(seed)
    tr, va, te = get_split(REGIME, seed)
    full = pd.concat([tr, va]).reset_index(drop=True)

    print(f"  [seed {seed}] GAT branch from cache, refitting XGBoost ...")
    oof_gat, test_gat, y_full, y_test, _ = gat_oof_and_final(REGIME, seed)
    assert np.allclose(y_full, full["pIC50"].values), \
        f"stale cache/gat_ensemble_{REGIME}_seed{seed}.npz -- labels disagree with the split"
    assert np.allclose(y_test, te["pIC50"].values), \
        f"stale cache/gat_ensemble_{REGIME}_seed{seed}.npz -- test labels disagree"

    oof_xgb, test_xgb = xgb_oof_and_final(full, te, y_full, seed)
    meta = Ridge(alpha=1.0, fit_intercept=False).fit(
        np.column_stack([oof_xgb, oof_gat]), y_full)
    pred = meta.predict(np.column_stack([test_xgb, test_gat]))
    smiles = np.asarray(te["Isomeric_SMILES"].values, dtype=str)

    np.savez(cache, pred=pred, y_test=y_test, w=meta.coef_, smiles=smiles,
             test_xgb=test_xgb, test_gat=test_gat)
    print(f"  [seed {seed}] cached -> {cache}")
    return pred, y_test, meta.coef_, smiles


# --------------------------------------------------------------------------- #
#  STATISTICS
# --------------------------------------------------------------------------- #
def _rho(y, p):
    if len(y) < 4 or np.std(p) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan")
    r = spearmanr(y, p)
    return float(r.statistic), float(r.pvalue)


def boot_ci(y, p, n_boot=N_BOOT, alpha=0.05):
    """Percentile bootstrap CI on Spearman rho. n=75 is small; the CI is the
    honest way to show how much of the point estimate is noise."""
    n = len(y)
    if n < 8:
        return float("nan"), float("nan")
    vals = []
    for _ in range(n_boot):
        i = RNG.integers(0, n, n)
        r, _p = _rho(y[i], p[i])
        if np.isfinite(r):
            vals.append(r)
    if not vals:
        return float("nan"), float("nan")
    return (float(np.percentile(vals, 100 * alpha / 2)),
            float(np.percentile(vals, 100 * (1 - alpha / 2))))


def _z_se(r, n):
    """Bonett-Wright standard error of the Fisher-z-transformed Spearman rho."""
    return np.sqrt((1.0 + r ** 2 / 2.0) / (n - 3))


def fisher_compare(r1, n1, r2, n2):
    """
    Two-sided test that two INDEPENDENT Spearman correlations differ.
    Returns (z, p). r1 = novel slice, r2 = familiar slice; z < 0 means the
    novel slice ranks worse.
    """
    if not (np.isfinite(r1) and np.isfinite(r2)) or min(n1, n2) < 5:
        return float("nan"), float("nan")
    z = (np.arctanh(r1) - np.arctanh(r2)) / np.sqrt(_z_se(r1, n1) ** 2 + _z_se(r2, n2) ** 2)
    return float(z), float(2 * norm.sf(abs(z)))


def slice_stats(y, p, thr=None):
    thr = axl_common.ACT_THR if thr is None else thr
    yt = (y >= thr).astype(int)
    r, pv = _rho(y, p)
    lo, hi = boot_ci(y, p)
    n_act = int(yt.sum())
    return {
        "n": len(y), "n_act": n_act, "act_pct": 100.0 * yt.mean(),
        "true_std": float(np.std(y)), "pred_std": float(np.std(p)),
        "rho": r, "rho_p": pv, "rho_lo": lo, "rho_hi": hi,
        "bias": float(np.mean(p - y)),
        "MAE": float(np.mean(np.abs(p - y))),
        "R2": float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)),
        "PR_AUC": (float(average_precision_score(yt, p))
                   if 0 < n_act < len(y) else float("nan")),
        "PR_base": float(yt.mean()),
        "MCC": float(matthews_corrcoef(yt, (p >= thr).astype(int))),
    }


# --------------------------------------------------------------------------- #
#  RUN
# --------------------------------------------------------------------------- #
print_header("Size x novelty re-slice")
nov = test_novelty()
print(f"  331 held-out small compounds: max-Tanimoto to training pool "
      f"median {nov.maxT.median():.3f}  (5-95pct {nov.maxT.quantile(.05):.3f}-{nov.maxT.quantile(.95):.3f})")

t22 = None
try:
    n22 = pd.read_csv("Novel_compounds.csv", encoding="utf-8-sig")
    col = [c for c in n22.columns if "smiles" in c.lower()][-1]
    all_fps = [_gen.GetFingerprint(Chem.MolFromSmiles(str(s)))
               for s in axl_common._load_master()["Isomeric_SMILES"]]
    t22 = np.array([max(DataStructs.BulkTanimotoSimilarity(
        _gen.GetFingerprint(Chem.MolFromSmiles(str(s))), all_fps)) for s in n22[col]])
    print(f"  22 novel compounds:           max-Tanimoto to full master "
          f"median {np.median(t22):.3f}  (range {t22.min():.3f}-{t22.max():.3f})")
except Exception as e:
    print(f"  (Novel_compounds.csv not read: {e} -- figure annotation skipped)")

SLICES = {
    f"novel   (maxT < {NOVEL_T})":  lambda d: d.maxT < NOVEL_T,
    f"familiar (maxT >= {NOVEL_T})": lambda d: d.maxT >= NOVEL_T,
    "scaffold-novel (Murcko absent)": lambda d: d.scaf_novel.values,
    "scaffold-known":                 lambda d: ~d.scaf_novel.values,
    "ALL 331":                        lambda d: np.ones(len(d), bool),
}

per_seed = {k: [] for k in SLICES}
fisher_per_seed = []
ref = None

print()
for seed in SEEDS:
    pred, y_test, w, smiles = ensemble_predictions(seed)
    assert np.array_equal(smiles, np.asarray(nov["Isomeric_SMILES"].values, dtype=str)), \
        "test-set order disagrees with the novelty table -- the split is not seed-invariant?"
    for name, sel in SLICES.items():
        mask = np.asarray(sel(nov))
        per_seed[name].append(slice_stats(y_test[mask], pred[mask]))
    n_mask = np.asarray(SLICES[f"novel   (maxT < {NOVEL_T})"](nov))
    f_mask = np.asarray(SLICES[f"familiar (maxT >= {NOVEL_T})"](nov))
    rn, _ = _rho(y_test[n_mask], pred[n_mask])
    rf, _ = _rho(y_test[f_mask], pred[f_mask])
    z, pv = fisher_compare(rn, int(n_mask.sum()), rf, int(f_mask.sum()))
    fisher_per_seed.append({"seed": seed, "rho_novel": rn, "rho_familiar": rf,
                            "z": z, "p": pv})
    if seed == 42:
        ref = (y_test.copy(), pred.copy())

# ---- aggregate ----
rows = []
for name in SLICES:
    ds = per_seed[name]
    agg = {"Slice": name, "n": ds[0]["n"], "n_act": ds[0]["n_act"],
           "true_std": round(ds[0]["true_std"], 2)}
    for k in ("rho", "rho_lo", "rho_hi", "rho_p", "bias", "pred_std", "R2",
              "MAE", "PR_AUC", "PR_base", "MCC"):
        agg[k] = round(float(np.nanmean([d[k] for d in ds])), 4)
    agg["rho_seed_std"] = round(float(np.nanstd([d["rho"] for d in ds])), 4)
    rows.append(agg)
res = pd.DataFrame(rows)
res.to_csv(SLICE_CSV, index=False)

print_header("Spearman by slice  (mean over 3 seeds; CI is the seed-42 bootstrap)")
show = res[["Slice", "n", "n_act", "true_std", "rho", "rho_lo", "rho_hi",
            "rho_seed_std", "rho_p", "bias", "pred_std", "R2", "MAE", "PR_AUC",
            "PR_base", "MCC"]].copy()
for c in ("rho", "rho_lo", "rho_hi", "bias", "R2"):
    show[c] = show[c].map(lambda v: f"{v:+.3f}")
for c in ("true_std", "pred_std", "MAE", "PR_AUC", "PR_base", "MCC", "rho_seed_std"):
    show[c] = show[c].map(lambda v: f"{v:.3f}")
show["rho_p"] = show["rho_p"].map(lambda v: f"{v:.1g}")
print(show.to_string(index=False))

print_header("Does novelty significantly degrade ranking?  (Fisher z on Spearman)")
fp = pd.DataFrame(fisher_per_seed)
for _, r in fp.iterrows():
    verdict = ("novel WORSE (p<0.05)" if r.p < 0.05 and r.z < 0 else
               "novel BETTER (p<0.05)" if r.p < 0.05 else "no significant difference")
    print(f"  seed {int(r.seed):3d}:  rho_novel={r.rho_novel:+.3f}  "
          f"rho_familiar={r.rho_familiar:+.3f}  z={r.z:+.2f}  p={r.p:.3g}   -> {verdict}")
n_sig = int(((fp.p < 0.05) & (fp.z < 0)).sum())
print(f"\n  {n_sig}/3 seeds show a significant collapse on the novel slice.")

print("""
  TWO RESERVATIONS BEFORE YOU READ THAT
    1. RANGE RESTRICTION. Compare the true_std column: the novel slice has MORE
       label spread than the familiar one. Wider spread makes rho EASIER, so
       this comparison is stacked AGAINST finding a collapse. If a collapse
       shows up anyway, it is real. If the novel slice merely ties, that tie is
       flattered by its wider spread.
    2. POWER. At n=75 vs n=256 this detects a drop to rho <= 0.50 but NOT a
       subtle drop to 0.60. "No significant difference" here means "no LARGE
       difference", not "no difference".
""")


# --------------------------------------------------------------------------- #
#  FIGURE
# --------------------------------------------------------------------------- #
if ref is not None:
    y, p = ref
    nb = pd.qcut(nov.maxT, 4, labels=False)
    TIT, LAB, TICK, SUP, LEG = 15, 13, 11, 18, 11
    fig, ax = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle("Does the ensemble fail on SIZE, or on NOVELTY?  "
                 "(331 held-out compounds, MolWt <= 410, seed 42)",
                 fontsize=SUP, fontweight="bold")

    # 1: rho by Tanimoto quartile
    a = ax[0, 0]
    xs, rs, los, his, labs = [], [], [], [], []
    for q in range(4):
        mk = (nb == q).values
        r, _pv = _rho(y[mk], p[mk])
        lo, hi = boot_ci(y[mk], p[mk])
        xs.append(q); rs.append(r); los.append(r - lo); his.append(hi - r)
        labs.append(f"{nov.maxT[mk].min():.2f}-{nov.maxT[mk].max():.2f}\nn={int(mk.sum())}")
    a.bar(xs, rs, color="#4c72b0", edgecolor="k", alpha=0.9)
    a.errorbar(xs, rs, yerr=[los, his], fmt="none", ecolor="k", capsize=5, lw=1.8)
    a.axhline(0, color="k", lw=1)
    a.set_xticks(xs); a.set_xticklabels(labs, fontsize=TICK - 1)
    a.set_title("Ranking skill vs chemical familiarity\n(bars = Spearman rho, "
                "whiskers = 95% bootstrap CI)", fontsize=TIT)
    a.set_xlabel("max Tanimoto to training set (quartiles)", fontsize=LAB)
    a.set_ylabel("Spearman rho", fontsize=LAB)
    a.tick_params(labelsize=TICK); a.grid(alpha=0.3, axis="y")

    # 2: novel slice
    a = ax[0, 1]
    mk = (nov.maxT < NOVEL_T).values
    r, _pv = _rho(y[mk], p[mk])
    a.scatter(y[mk], p[mk], s=48, color="#c44e52", edgecolor="k", linewidth=0.4, alpha=0.85)
    lim = [min(y.min(), p.min()) - 0.3, max(y.max(), p.max()) + 0.3]
    a.plot(lim, lim, "r--", lw=2)
    a.axhline(axl_common.ACT_THR, color="grey", lw=1); a.axvline(axl_common.ACT_THR, color="grey", lw=1)
    a.set_title(f"NOVEL slice: maxT < {NOVEL_T}  (n={int(mk.sum())})\n"
                f"rho = {r:+.3f}   -- the regime the 22 are in", fontsize=TIT)
    a.set_xlabel("Actual pIC50", fontsize=LAB); a.set_ylabel("Predicted pIC50", fontsize=LAB)
    a.tick_params(labelsize=TICK); a.grid(alpha=0.3)

    # 3: familiar slice
    a = ax[1, 0]
    mk = (nov.maxT >= NOVEL_T).values
    r, _pv = _rho(y[mk], p[mk])
    a.scatter(y[mk], p[mk], s=48, color="#55a868", edgecolor="k", linewidth=0.4, alpha=0.85)
    a.plot(lim, lim, "r--", lw=2)
    a.axhline(axl_common.ACT_THR, color="grey", lw=1); a.axvline(axl_common.ACT_THR, color="grey", lw=1)
    a.set_title(f"FAMILIAR slice: maxT >= {NOVEL_T}  (n={int(mk.sum())})\n"
                f"rho = {r:+.3f}", fontsize=TIT)
    a.set_xlabel("Actual pIC50", fontsize=LAB); a.set_ylabel("Predicted pIC50", fontsize=LAB)
    a.tick_params(labelsize=TICK); a.grid(alpha=0.3)

    # 4: where the 22 sit
    a = ax[1, 1]
    a.hist(nov.maxT, bins=30, color="#4c72b0", edgecolor="k", alpha=0.8,
           label="331 held-out small compounds")
    if t22 is not None:
        a.axvspan(t22.min(), t22.max(), color="red", alpha=0.25,
                  label=f"the 22 novel compounds\n({t22.min():.2f}-{t22.max():.2f})")
    a.axvline(NOVEL_T, color="k", ls="--", lw=2, label=f"slice cut ({NOVEL_T})")
    a.set_title("Chemical novelty: the test set vs the 22\n"
                "(left = unfamiliar to the model)", fontsize=TIT)
    a.set_xlabel("max Tanimoto to training set", fontsize=LAB)
    a.set_ylabel("Count", fontsize=LAB)
    a.legend(fontsize=LEG); a.tick_params(labelsize=TICK); a.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(FIG_DIR, "fig_size_novelty_slice%s.png" % _T_SUFFIX)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  figure saved -> {path}")
    plt.close(fig)

print(f"\nSlice table -> {SLICE_CSV}")
print("Predictions cached -> results/size_preds_seed*.npz  "
      "(every later re-slice is now instant; delete to force a refit).")
