"""
23_run_arm_descriptors.py  --  stage 5.2, the widened-descriptor experiment

Arms 12 to 18. Every one is an XGBoost refit over a different descriptor block,
so this whole file is CPU and nothing here touches the GPU or retrains a GAT.
The GAT half of stage 5.2 is deliberately NOT run: the plan makes it
conditional on the tabular arms clearing both bars, and this script is what
measures whether they do.

  Run:  cd code/ablation-experiment
        python -u 23_run_arm_descriptors.py arm14_desc_all_fp
        python -u 23_run_arm_descriptors.py --all

THE TWO BARS, WHICH ARE WHAT THIS EXPERIMENT IS FOR
---------------------------------------------------
Already measured in this folder, same splits, same seeds, same XGB_ENS_PARAMS:

    arm2_xgb_desc    descriptors alone        R2  0.631 random / 0.530 scaffold
    arm3_xgb_both    fingerprint + the six    R2  0.800 random / 0.747 scaffold

A widened block earns the GPU half only by beating the first when it stands
alone AND the second when it joins the fingerprint. The second is the harder
one: the published six add only +0.003 and +0.015 over the fingerprint, so
most of the room the first bar suggests is already occupied.

WHAT EACH ARM IS
----------------
  arm12_desc_curated_alone   94 curated descriptors, one group per axis
  arm13_desc_curated_fp      the same, beside the 2,048 Morgan bits
  arm14_desc_all_alone       all 216 RDKit descriptors, fr_* kept
  arm15_desc_all_fp          all 216 minus fr_*, beside the fingerprint
  arm16_desc_ortho_alone     |r| < 0.3 against heavy-atom count, fr_* kept
  arm17_desc_ortho_fp        the same, beside the fingerprint
  arm18_desc_all_fp_strict   arm15 with the stricter 0.85 correlation cut

`fr_*` is kept or dropped per arm rather than globally, for the reason
the project notes 5.2 gives: beside a Morgan fingerprint those
85 counts are redundant, but in a descriptors-alone arm they are the only
chemistry present, and in the orthogonal arm they are the main source of
size-independent signal.

CACHE SAFETY, WHICH IS A HARD REQUIREMENT ON THIS RUN
-----------------------------------------------------
Nothing here may overwrite any existing result. Three things enforce it:

  1. Every arm below is a NEW name, so `ablation_config.set_arm` gives it a new
     `cache/<arm>/` directory that no previous arm has ever written.
  2. `preflight` refuses to start if the arm is one of the ten already run, or
     if its cache directory holds any file not named for it.
  3. The summary CSV is `results/abl_summary_<arm>.csv`, a new filename per arm.

The shared 216-descriptor matrix lives in `cache/descriptor-blocks/`, which is
not an arm directory and cannot become one: `set_arm` only accepts names
declared in `ablation_config.ARMS`.

Outputs, per arm:
  cache/<arm>/abl_<arm>_<regime>_seed<seed>.npz   oof, test, fold_test, y_*
  results/abl_summary_<arm>.csv                   one row per regime, seed
  results/abl_descriptor_selection_<arm>.csv      what survived each filter
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

# The ten arms already run in this folder. Named explicitly rather than read
# from disk, so the guard states its own intent and does not depend on what a
# directory listing happens to contain.
PROTECTED_ARMS = {
    "arm1_xgb_fp", "arm2_xgb_desc", "arm3_xgb_both", "arm4_gat_only",
    "arm5_stacked", "arm6_no_desc", "arm7_stereo", "arm9_ridge_intercept",
    "arm10_xgb_depth", "arm11_count_fp",
}

# block, whether the Morgan bits come too, the correlation cut, and the fr_*
# decision. Order is the run order: each "alone" arm is followed by its
# fingerprint partner, so a run that stops early still has matched pairs.
DESC_ARMS = {
    "arm12_desc_curated_alone": dict(block="curated", with_fp=False,
                                     corr=0.95, keep_fr=True),
    "arm13_desc_curated_fp":    dict(block="curated", with_fp=True,
                                     corr=0.95, keep_fr=True),
    "arm14_desc_all_alone":     dict(block="all", with_fp=False,
                                     corr=0.95, keep_fr=True),
    "arm15_desc_all_fp":        dict(block="all", with_fp=True,
                                     corr=0.95, keep_fr=False),
    "arm16_desc_ortho_alone":   dict(block="ortho", with_fp=False,
                                     corr=0.95, keep_fr=True),
    "arm17_desc_ortho_fp":      dict(block="ortho", with_fp=True,
                                     corr=0.95, keep_fr=True),
    "arm18_desc_all_fp_strict": dict(block="all", with_fp=True,
                                     corr=0.85, keep_fr=False),
}


def main():
    args = sys.argv[1:]
    if "--all" in args:
        failed = []
        for arm in DESC_ARMS:
            print("\n" + "#" * 78)
            print("#  launching", arm)
            print("#" * 78, flush=True)
            r = subprocess.run([sys.executable, "-u", __file__, arm])
            # One arm per process, for the reason set_arm documents. A failure
            # is recorded and the remaining arms still run: they are
            # independent, and losing six because the first died would waste
            # the sitting.
            if r.returncode != 0:
                print(f"!! {arm} exited {r.returncode}", flush=True)
                failed.append((arm, r.returncode))
        print("\n" + "=" * 78)
        if failed:
            print("ARMS THAT FAILED:", failed)
            raise SystemExit(1)
        print("all descriptor arms done")
        return
    if len(args) != 1:
        raise SystemExit(__doc__)
    run_arm(args[0])


def preflight(arm, cache_dir):
    """Refuse to start if this run could touch anything already measured."""
    if arm in PROTECTED_ARMS:
        raise SystemExit(
            f"REFUSING: {arm} is one of the ten arms already run. This script "
            f"only writes new arms; it must never overwrite a measured one.")
    if arm not in DESC_ARMS:
        raise SystemExit(f"unknown descriptor arm {arm!r}. "
                         f"Known: {', '.join(DESC_ARMS)}")
    stray = [f for f in os.listdir(cache_dir) if not f.startswith(f"abl_{arm}_")]
    if stray:
        raise SystemExit(
            f"REFUSING: {cache_dir} holds files that are not this arm's: "
            f"{stray[:5]}. Investigate before writing anything here.")
    print(f"  [guard] {arm} is new; {cache_dir} holds "
          f"{len(os.listdir(cache_dir))} of its own files and nothing else")


def run_arm(arm):
    import ablation_config as A
    cache_dir = A.set_arm(arm)              # must precede importing axl_gat
    preflight(arm, cache_dir)
    A.features_banner()

    import axl_common
    axl_common.MASTER_CSV = A.MASTER_CSV    # trap 1: set it ON the module
    from axl_common import (get_split, set_seed, featurize_tabular,
                            compute_metrics, REGIMES, SEEDS, MORGAN_BITS,
                            RESULTS_DIR)
    from axl_ensemble import N_SPLITS, XGB_ENS_PARAMS
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb
    import descriptor_blocks as DB

    spec = DESC_ARMS[arm]
    print(f"\n  block={spec['block']}  with_fp={spec['with_fp']}  "
          f"corr_cut={spec['corr']}  keep_fr={spec['keep_fr']}")

    # The descriptor matrix is a pure function of the master, so it is built
    # once over every master row and indexed by SMILES afterwards, rather than
    # recomputed for each of the six splits.
    master = axl_common._load_master()
    master_smiles = [str(s) for s in master["Isomeric_SMILES"]]
    print(f"  master rows: {len(master_smiles)}")
    Xd_all, desc_names, _ = DB.compute_matrix(master_smiles, A.master_md5())
    row_of = {}
    for i, s in enumerate(master_smiles):
        row_of.setdefault(s, i)
    print(f"  unique SMILES in master: {len(row_of)} of {len(master_smiles)}")

    cols = DB.block_indices(desc_names, spec["block"], spec["keep_fr"])
    block_names = [desc_names[c] for c in cols]
    print(f"  block '{spec['block']}' before fold filtering: "
          f"{len(desc_names)} -> {len(block_names)} descriptors"
          + ("" if spec["keep_fr"] else f"  (fr_* dropped)"))

    def desc_rows(smiles):
        idx = []
        for s in smiles:
            s = str(s)
            if s not in row_of:
                raise KeyError(f"SMILES not in the master: {s[:60]}")
            idx.append(row_of[s])
        return Xd_all[np.asarray(idx, dtype=int)][:, cols]

    rows, sel_rows = [], []
    for regime in REGIMES:
        for seed in SEEDS:
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)
            print(f"\n  {regime} seed {seed}: train {len(tr)} + val {len(va)} "
                  f"= pool {len(full)}, test {len(te)}")

            Dfull, Dtest = desc_rows(full["Isomeric_SMILES"]), \
                desc_rows(te["Isomeric_SMILES"])
            if spec["with_fp"]:
                Ffull, _ = featurize_tabular(full["Isomeric_SMILES"])
                Ftest, _ = featurize_tabular(te["Isomeric_SMILES"])
                # featurize_tabular returns 2,048 bits PLUS the published six;
                # the six are dropped here because this arm supplies its own
                # descriptor block and must not carry them twice.
                Ffull, Ftest = Ffull[:, :MORGAN_BITS], Ftest[:, :MORGAN_BITS]
            else:
                Ffull = Ftest = None

            y_full = full["pIC50"].to_numpy(dtype=float)
            y_test = te["pIC50"].to_numpy(dtype=float)
            if len(y_full) != Dfull.shape[0] or len(y_test) != Dtest.shape[0]:
                raise AssertionError("descriptor rows and labels disagree")

            oof = np.zeros(len(y_full))
            fold_test = np.zeros((N_SPLITS, len(y_test)))
            best_iters, filled_total, kept_counts = [], 0, []
            kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            for k, (tri, vli) in enumerate(kf.split(np.arange(len(y_full)))):
                Xtr, Xvl, Xte, kept, n_filled, counts = build_fold(
                    Dfull[tri], Dfull[vli], Dtest, block_names, spec,
                    None if Ffull is None else Ffull[tri],
                    None if Ffull is None else Ffull[vli],
                    Ftest, DB, StandardScaler)
                filled_total += n_filled
                kept_counts.append(len(kept))
                m = xgb.XGBRegressor(random_state=seed, **XGB_ENS_PARAMS)
                m.fit(Xtr, y_full[tri], eval_set=[(Xvl, y_full[vli])],
                      verbose=False)
                oof[vli] = m.predict(Xvl)
                fold_test[k] = m.predict(Xte)      # arm 8 needs this
                best_iters.append(m.best_iteration)
                if k == 0:
                    print(f"    fold 1 selection: {counts}")

            # The final model, fitted on the whole pool at the folds' median
            # iteration count, exactly as 20_run_arm_tabular.py does.
            med = int(np.median(best_iters))
            pf = {k: v for k, v in XGB_ENS_PARAMS.items()
                  if k != "early_stopping_rounds"}
            pf["n_estimators"] = med
            Xf2, _, Xt2, kept_f, n_filled_f, counts_f = build_fold(
                Dfull, Dfull, Dtest, block_names, spec,
                Ffull, Ffull, Ftest, DB, StandardScaler)
            filled_total += n_filled_f
            m = xgb.XGBRegressor(random_state=seed, **pf).fit(Xf2, y_full)
            test = m.predict(Xt2)

            A.save_npz(f"abl_{arm}_{regime}_seed{seed}.npz", ndim=Xf2.shape[1],
                       oof=oof, test=test, fold_test=fold_test,
                       y_full=y_full, y_test=y_test)
            met = compute_metrics(y_test, test)
            rows.append(dict(arm=arm, regime=regime, seed=seed,
                             block=spec["block"], with_fp=spec["with_fp"],
                             corr_cut=spec["corr"], keep_fr=spec["keep_fr"],
                             n_desc_in=len(block_names),
                             n_desc_kept=len(kept_f),
                             n_features=Xf2.shape[1],
                             mean_fold_desc_kept=float(np.mean(kept_counts)),
                             n_imputed=filled_total,
                             median_best_iter=med, **met))
            sel_rows.append(dict(arm=arm, regime=regime, seed=seed, **counts_f))
            print(f"    descriptors kept {len(kept_f)} of {len(block_names)}; "
                  f"total features {Xf2.shape[1]}; imputed cells {filled_total}")
            print(f"    R2 {met['R2']:.4f}  RMSE {met['RMSE']:.4f}  "
                  f"MAE {met['MAE']:.4f}")

    out = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, f"abl_summary_{arm}.csv")
    out.to_csv(path, index=False, lineterminator="\n")
    sel = pd.DataFrame(sel_rows)
    sel_path = os.path.join(RESULTS_DIR, f"abl_descriptor_selection_{arm}.csv")
    sel.to_csv(sel_path, index=False, lineterminator="\n")
    print(f"\n  -> {path}\n  -> {sel_path}")

    # ddof=0: the project reports POPULATION std over the three seeds, matching
    # record_result. pandas' default is ddof=1 and overstates n=3 by about 22%.
    g = out.groupby("regime")[["R2", "RMSE", "MAE"]].agg(
        ["mean", lambda s: s.std(ddof=0)])
    g.columns = [f"{a}_{'std' if 'lambda' in str(b) else b}" for a, b in g.columns]
    print("\n  mean +/- population std over the three seeds:")
    print(g.round(4).to_string())

    bar = "arm3_xgb_both (0.8004 / 0.7466)" if spec["with_fp"] \
        else "arm2_xgb_desc (0.6310 / 0.5300)"
    ref = {"random": 0.8004, "scaffold": 0.7466} if spec["with_fp"] \
        else {"random": 0.6310, "scaffold": 0.5300}
    print(f"\n  against the bar, {bar}:")
    for regime in REGIMES:
        got = float(out.loc[out.regime == regime, "R2"].mean())
        print(f"    {regime:>8s}  {got:.4f}  delta {got - ref[regime]:+.4f}")
    print("\n  A delta this size is not a result on its own. The project reads "
          "a change an order below\n  the seed spread as no detectable effect, "
          "and asks for the same sign in 3 of 3 seeds.")


def build_fold(Dtr, Dvl, Dte, block_names, spec, Ftr, Fvl, Fte, DB,
               StandardScaler):
    """One fold's feature matrices, with selection and scaling fitted on Dtr.

    Returns (Xtr, Xvl, Xte, kept, n_imputed, counts). The fingerprint bits, if
    present, are passed through unselected and unscaled, which is what the
    published pipeline does: it scales the descriptor block and leaves the
    binary bits alone.
    """
    kept, counts = DB.fold_select(
        Dtr, block_names, corr_thr=spec["corr"],
        orthogonal=(spec["block"] == "ortho"))
    if len(kept) == 0:
        raise RuntimeError(
            "every descriptor was filtered out; the block or the thresholds "
            "are wrong. Refusing to fit a model on nothing.")
    dtr, dvl, dte = Dtr[:, kept], Dvl[:, kept], Dte[:, kept]
    dtr, dvl, dte, n_imputed = DB.impute_with_training_median(dtr, dvl, dte)
    sc = StandardScaler().fit(dtr)
    dtr, dvl, dte = sc.transform(dtr), sc.transform(dvl), sc.transform(dte)
    if Ftr is None:
        return dtr, dvl, dte, kept, n_imputed, counts
    return (np.hstack([Ftr, dtr]), np.hstack([Fvl, dvl]),
            np.hstack([Fte, dte]), kept, n_imputed, counts)


if __name__ == "__main__":
    main()
