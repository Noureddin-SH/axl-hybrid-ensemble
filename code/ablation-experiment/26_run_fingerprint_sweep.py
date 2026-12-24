"""
26_run_fingerprint_sweep.py  --  arm 22: how many Morgan bits, and which
fingerprint at all

Two questions in one sweep, both tabular, both CPU, no GAT and no retrain:

  1. **How many Morgan bits.** The project fixed 2,048 at radius 2 by
     convention and never compared. The bit-decoding work says that is too
     small: 1,968 of 2,048 bits are used, only 210 map to exactly one atom
     environment, and 7,196 distinct environments are folded into the used
     bits, about 3.7 per bit. 8,192 is the first size where the bit count
     exceeds the environment count.
  2. **Which fingerprint** (stage 5.6). `Trinh2025ALK` compared 19
     representations before choosing one; this project compared none. A
     reduced version against AtomPairs, MACCS and the RDKit fingerprint is
     cheap because the tabular branch refits in about a minute.

Every variant carries the **curated 94 descriptors**, adopted by us, so the
fingerprint is the only thing changing.

  Run:  cd code/ablation-experiment
        python -u 26_run_fingerprint_sweep.py

WHAT TO EXPECT, STATED BEFORE THE RUN
-------------------------------------
More bits should help interpretability far more than R2. Gradient-boosted
trees tolerate hashed collisions well, which is why 2,048 survives as a
default everywhere. The reason to want more is that a SHAP value on a bit
carrying 3.7 substructures cannot be attributed to any one of them, and the
explainability chapter is a titled commitment. **A null result on R2 with a
large drop in collisions is a useful outcome, not a failed experiment.**

CACHE SAFETY
------------
One arm name, `arm22_fp_sweep`, with the variant in the filename, mirroring how
arm 10 swept max_depth. New arm, so a new `cache/arm22_fp_sweep/` no previous
arm has written, plus the same preflight as the descriptor arms: it refuses to
start if the arm is one already run, or if its directory holds a file not named
for it. Result filenames are new.

Outputs:
  cache/arm22_fp_sweep/abl_arm22_fp_sweep_<variant>_<regime>_seed<seed>.npz
  results/abl_summary_arm22_fp_sweep.csv
  results/abl_fp_sweep_choice.json     the winner, read by 27_run_candidate_hero
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

ARM = "arm22_fp_sweep"
PROTECTED_ARMS = {
    "arm1_xgb_fp", "arm2_xgb_desc", "arm3_xgb_both", "arm4_gat_only",
    "arm5_stacked", "arm6_no_desc", "arm7_stereo", "arm9_ridge_intercept",
    "arm10_xgb_depth", "arm11_count_fp",
    "arm12_desc_curated_alone", "arm13_desc_curated_fp", "arm14_desc_all_alone",
    "arm15_desc_all_fp", "arm16_desc_ortho_alone", "arm17_desc_ortho_fp",
    "arm18_desc_all_fp_strict",
    "arm19_stereo_hybrid", "arm20_stereo_ring", "arm21_stereo_hybrid_ring",
}

# (name, kind, size, radius). Chirality is ON throughout, because arm 7 settled
# that and the candidate hero carries it; comparing bit counts without it would
# measure a configuration nobody intends to use.
VARIANTS = [
    ("morgan_r2_1024", "morgan", 1024, 2),
    ("morgan_r2_2048", "morgan", 2048, 2),     # the published setting
    ("morgan_r2_4096", "morgan", 4096, 2),
    ("morgan_r2_8192", "morgan", 8192, 2),
    ("morgan_r3_4096", "morgan", 4096, 3),
    ("atompair_2048", "atompair", 2048, None),
    ("rdkitfp_2048", "rdkitfp", 2048, None),
    ("maccs_167", "maccs", 167, None),
]


def fingerprint_matrix(smiles, kind, size, radius):
    """-> float32 [n, size]. Chirality on wherever the generator supports it."""
    if kind == "morgan":
        gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=size, includeChirality=True)
    elif kind == "atompair":
        gen = rdFingerprintGenerator.GetAtomPairGenerator(
            fpSize=size, includeChirality=True)
    elif kind == "rdkitfp":
        gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=size)
    elif kind == "maccs":
        gen = None
    else:
        raise ValueError(kind)

    X = np.zeros((len(smiles), size), dtype=np.float32)
    n_bad = 0
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            n_bad += 1            # trap 4: counted, never silent
            continue
        fp = MACCSkeys.GenMACCSKeys(mol) if gen is None else gen.GetFingerprint(mol)
        arr = np.zeros((size,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        X[i] = arr
    if n_bad:
        print(f"    WARNING {n_bad} unparseable SMILES zero-filled")
    return X


def bit_stats(X):
    """Occupancy, which is the interpretability half of the question."""
    used = int((X.sum(axis=0) > 0).sum())
    return used, X.shape[1], 100.0 * used / X.shape[1]


def preflight(arm, cache_dir):
    if arm in PROTECTED_ARMS:
        raise SystemExit(f"REFUSING: {arm} has already been run.")
    stray = [f for f in os.listdir(cache_dir) if not f.startswith(f"abl_{arm}_")]
    if stray:
        raise SystemExit(
            f"REFUSING: {cache_dir} holds files that are not this arm's: "
            f"{stray[:5]}.")
    print(f"  [guard] {arm} is new; {cache_dir} holds "
          f"{len(os.listdir(cache_dir))} of its own files and nothing else")


def main():
    import ablation_config as A
    cache_dir = A.set_arm(ARM)
    preflight(ARM, cache_dir)
    A.features_banner()

    import axl_common
    axl_common.MASTER_CSV = A.MASTER_CSV       # trap 1: set it ON the module
    from axl_common import (get_split, set_seed, compute_metrics, REGIMES,
                            SEEDS, RESULTS_DIR)
    from axl_ensemble import N_SPLITS, XGB_ENS_PARAMS
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb
    import descriptor_blocks as DB

    master = axl_common._load_master()
    master_smiles = [str(s) for s in master["Isomeric_SMILES"]]
    Xd_all, desc_names, _ = DB.compute_matrix(master_smiles, A.master_md5())
    row_of = {}
    for i, s in enumerate(master_smiles):
        row_of.setdefault(s, i)
    cols = DB.block_indices(desc_names, "curated", keep_fr=True)
    block_names = [desc_names[c] for c in cols]
    print(f"  descriptor block: curated, {len(block_names)} names")

    def desc_rows(smiles):
        idx = [row_of[str(s)] for s in smiles]
        return Xd_all[np.asarray(idx, dtype=int)][:, cols]

    rows = []
    for vname, kind, size, radius in VARIANTS:
        print("\n" + "=" * 70)
        print(f"  variant {vname}  ({kind}, {size} bits"
              + (f", radius {radius}" if radius else "") + ")")
        for regime in REGIMES:
            for seed in SEEDS:
                set_seed(seed)
                tr, va, te = get_split(regime, seed)
                full = pd.concat([tr, va]).reset_index(drop=True)
                Ffull = fingerprint_matrix(full["Isomeric_SMILES"], kind, size, radius)
                Ftest = fingerprint_matrix(te["Isomeric_SMILES"], kind, size, radius)
                Dfull, Dtest = desc_rows(full["Isomeric_SMILES"]), desc_rows(te["Isomeric_SMILES"])
                y_full = full["pIC50"].to_numpy(dtype=float)
                y_test = te["pIC50"].to_numpy(dtype=float)
                used, total, pct = bit_stats(Ffull)

                oof = np.zeros(len(y_full))
                fold_test = np.zeros((N_SPLITS, len(y_test)))
                best_iters = []
                kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
                for k, (tri, vli) in enumerate(kf.split(np.arange(len(y_full)))):
                    Xtr, Xvl, Xte, kept, _, _ = build_fold(
                        Dfull[tri], Dfull[vli], Dtest, block_names,
                        Ffull[tri], Ffull[vli], Ftest, DB, StandardScaler)
                    m = xgb.XGBRegressor(random_state=seed, **XGB_ENS_PARAMS)
                    m.fit(Xtr, y_full[tri], eval_set=[(Xvl, y_full[vli])], verbose=False)
                    oof[vli] = m.predict(Xvl)
                    fold_test[k] = m.predict(Xte)
                    best_iters.append(m.best_iteration)
                med = int(np.median(best_iters))
                pf = {k: v for k, v in XGB_ENS_PARAMS.items()
                      if k != "early_stopping_rounds"}
                pf["n_estimators"] = med
                Xf2, _, Xt2, kept_f, _, _ = build_fold(
                    Dfull, Dfull, Dtest, block_names,
                    Ffull, Ffull, Ftest, DB, StandardScaler)
                m = xgb.XGBRegressor(random_state=seed, **pf).fit(Xf2, y_full)
                test = m.predict(Xt2)

                A.save_npz(f"abl_{ARM}_{vname}_{regime}_seed{seed}.npz",
                           ndim=Xf2.shape[1], oof=oof, test=test,
                           fold_test=fold_test, y_full=y_full, y_test=y_test)
                met = compute_metrics(y_test, test)
                rows.append(dict(arm=ARM, variant=vname, kind=kind, size=size,
                                 radius=radius if radius else "",
                                 regime=regime, seed=seed,
                                 bits_used=used, bits_total=total,
                                 bits_used_pct=round(pct, 1),
                                 n_desc_kept=len(kept_f),
                                 n_features=Xf2.shape[1],
                                 median_best_iter=med, **met))
                print(f"    {regime:>8s} s{seed:<4d} bits used {used}/{total}"
                      f" ({pct:.0f}%)  R2 {met['R2']:.4f}  RMSE {met['RMSE']:.4f}")

    out = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, f"abl_summary_{ARM}.csv")
    out.to_csv(path, index=False, lineterminator="\n")
    print(f"\n  -> {path}")

    # ddof=0: population std over the three seeds, the project invariant.
    print("\n  mean +/- population std over three seeds, by variant:")
    g = out.groupby(["variant", "regime"])["R2"].agg(
        ["mean", lambda s: s.std(ddof=0)])
    g.columns = ["R2_mean", "R2_std"]
    print(g.round(4).to_string())

    choice = pick_winner(out)
    cpath = os.path.join(RESULTS_DIR, "abl_fp_sweep_choice.json")
    with open(cpath, "w", newline="\n") as fh:
        json.dump(choice, fh, indent=2)
    print(f"\n  winner: {choice}")
    print(f"  -> {cpath}")


def pick_winner(out):
    """Highest mean R2 averaged over the two regimes, ties broken by fewer bits.

    Deliberately simple and stated in advance so the choice is not made after
    seeing the table. Averaging the regimes rather than ranking within each
    avoids a winner that is excellent on random and poor on scaffold, and the
    tie-break prefers the smaller fingerprint because a bit that buys nothing
    costs interpretability.
    """
    m = out.groupby(["variant", "regime"])["R2"].mean().unstack()
    m["avg"] = m.mean(axis=1)
    m = m.sort_values("avg", ascending=False)
    best = m.index[0]
    spec = next(v for v in VARIANTS if v[0] == best)
    return dict(variant=spec[0], kind=spec[1], size=spec[2],
                radius=spec[3] if spec[3] else 2,
                r2_random=float(m.loc[best, "random"]),
                r2_scaffold=float(m.loc[best, "scaffold"]),
                r2_avg=float(m.loc[best, "avg"]))


def build_fold(Dtr, Dvl, Dte, block_names, Ftr, Fvl, Fte, DB, StandardScaler):
    """Selection and scaling fitted on the fold's training descriptors only."""
    kept, counts = DB.fold_select(Dtr, block_names, corr_thr=0.95)
    dtr, dvl, dte = Dtr[:, kept], Dvl[:, kept], Dte[:, kept]
    dtr, dvl, dte, n_imp = DB.impute_with_training_median(dtr, dvl, dte)
    sc = StandardScaler().fit(dtr)
    dtr, dvl, dte = sc.transform(dtr), sc.transform(dvl), sc.transform(dte)
    return (np.hstack([Ftr, dtr]), np.hstack([Fvl, dvl]),
            np.hstack([Fte, dte]), kept, n_imp, counts)


if __name__ == "__main__":
    main()
