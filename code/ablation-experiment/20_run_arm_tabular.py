"""
20_run_arm_tabular.py  --  the cheap arms: XGBoost-only, no GAT, no retrain

Arms 1, 2, 3, 10 and 11 of the project notes. Every one of them is an
XGBoost refit over a column slice or a parameter change, so the whole file runs
in minutes on CPU and nothing here touches the GPU.

  Run:  cd code/ablation-experiment
        python -u 20_run_arm_tabular.py arm3_xgb_both
        python -u 20_run_arm_tabular.py --all

ONE ARM PER PROCESS. `ablation_config.set_arm` refuses a second, because
`axl_gat` binds `CACHE_DIR` at import and a mid-run switch would leave it
pointing at the previous arm's directory. `--all` therefore re-launches this
script once per arm as a subprocess rather than looping in-process.

WHAT EACH ARM IS
----------------
  arm1_xgb_fp      2,048 Morgan bits only
  arm2_xgb_desc    the six descriptors only
  arm3_xgb_both    both, which is the published tabular branch and therefore
                   the control: it must reproduce the recorded XGBoost row or
                   this folder disagrees with the paper and nothing expensive
                   should run until that is understood
  arm10_xgb_depth  M9, the max_depth sweep, reported per depth
  arm11_count_fp   M4, count-simulated fingerprints

WHY fold_test IS WRITTEN BY EVERY ARM
--------------------------------------
Arm 8 computes CV+ intervals ACROSS arms, and CV+ needs each fold model's
predictions on the test rows, not just the final model's. Nothing can
reconstruct them afterwards without retraining, so every arm persists
`fold_test` of shape (n_folds, n_test) from arm 1 onward. the project notes
is explicit that forgetting this makes arm 8 impossible rather than merely
harder.

Outputs, per arm, in results/:
  abl_<arm>_<regime>_seed<seed>.npz   oof, test, fold_test, y_full, y_test
  abl_summary_<arm>.csv               one row per regime, seed (and depth)
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

TABULAR_ARMS = ["arm1_xgb_fp", "arm2_xgb_desc", "arm3_xgb_both",
                "arm10_xgb_depth", "arm11_count_fp"]
DEPTHS = (3, 4, 6, 8, 10, 12)          # M9's sweep; 10 is the published value


def main():
    args = [a for a in sys.argv[1:]]
    if "--all" in args:
        for arm in TABULAR_ARMS:
            print("\n" + "#" * 78)
            print("#  launching", arm)
            print("#" * 78, flush=True)
            r = subprocess.run([sys.executable, "-u", __file__, arm])
            if r.returncode != 0:
                raise SystemExit(f"{arm} failed with exit code {r.returncode}")
        print("\nall tabular arms done")
        return
    if len(args) != 1:
        raise SystemExit(__doc__)
    run_arm(args[0])


def run_arm(arm):
    import ablation_config as A
    A.set_arm(arm)
    A.features_banner()

    import axl_common
    axl_common.MASTER_CSV = A.MASTER_CSV       # trap 1: set it ON the module
    from axl_common import (get_split, set_seed, featurize_tabular,
                            compute_metrics, REGIMES, SEEDS, DESC_NAMES,
                            MORGAN_BITS, RESULTS_DIR)
    from axl_ensemble import N_SPLITS, XGB_ENS_PARAMS
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb

    if arm == "arm1_xgb_fp":
        cols, label = slice(0, MORGAN_BITS), "fingerprints only"
    elif arm == "arm2_xgb_desc":
        cols, label = slice(MORGAN_BITS, None), "descriptors only"
    else:
        cols, label = slice(None), "fingerprints + descriptors"
    depths = DEPTHS if arm == "arm10_xgb_depth" else (None,)

    print(f"\n  columns: {label}")
    rows = []
    for regime in REGIMES:
        for seed in SEEDS:
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)
            A.log_count("train+val pool", len(tr) + len(va), len(full)) \
                if hasattr(A, "log_count") else None
            Xf, names = featurize_tabular(full["Isomeric_SMILES"])
            Xt, _ = featurize_tabular(te["Isomeric_SMILES"])
            y_full = full["pIC50"].to_numpy(dtype=float)
            y_test = te["pIC50"].to_numpy(dtype=float)
            Xf, Xt = Xf[:, cols], Xt[:, cols]
            n_desc = len(DESC_NAMES)

            for depth in depths:
                params = dict(XGB_ENS_PARAMS)
                if depth is not None:
                    params["max_depth"] = depth
                oof, fold_test, best_iters = fit_xgb(
                    Xf, Xt, y_full, seed, params, arm, n_desc,
                    MORGAN_BITS, N_SPLITS, KFold, StandardScaler, xgb)
                med = int(np.median(best_iters))
                pf = {k: v for k, v in params.items()
                      if k != "early_stopping_rounds"}
                pf["n_estimators"] = med
                Xf2, Xt2 = scale_block(Xf, Xt, arm, n_desc, MORGAN_BITS,
                                       StandardScaler)
                m = xgb.XGBRegressor(random_state=seed, **pf).fit(Xf2, y_full)
                test = m.predict(Xt2)

                tag = f"{regime}_seed{seed}" + (f"_depth{depth}" if depth else "")
                A.save_npz(f"abl_{arm}_{tag}.npz", ndim=Xf.shape[1],
                           oof=oof, test=test, fold_test=fold_test,
                           y_full=y_full, y_test=y_test)
                met = compute_metrics(y_test, test)
                rec = dict(arm=arm, regime=regime, seed=seed,
                           depth=depth if depth else "", n_features=Xf.shape[1],
                           median_best_iter=med, **met)
                rows.append(rec)
                print(f"  {regime:>8s} seed {seed:>3d}"
                      + (f" depth {depth:>2d}" if depth else "")
                      + f"  R2 {met['R2']:.4f}  RMSE {met['RMSE']:.4f}")

    out = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, f"abl_summary_{arm}.csv")
    out.to_csv(path, index=False, lineterminator="\n")
    print(f"\n  -> {path}")
    print("\n  mean +/- population std over the three seeds:")
    keys = ["regime"] + (["depth"] if arm == "arm10_xgb_depth" else [])
    # ddof=0: the project reports POPULATION std over the three seeds, matching
    # record_result. pandas' default std is ddof=1 and would overstate every
    # spread here by about 22% at n=3.
    g = out.groupby(keys)[["R2", "RMSE"]].agg(
        ["mean", lambda s: s.std(ddof=0)])
    g.columns = [f"{a}_{'std' if 'lambda' in str(b) else b}" for a, b in g.columns]
    print(g.round(4).to_string())


def scale_block(Xf, Xt, arm, n_desc, morgan_bits, StandardScaler):
    """Per-fold scaling on the DESCRIPTOR columns only, as the hero does.

    The published pipeline scales the six descriptors and leaves the binary
    fingerprint alone. Arm 1 has no descriptors, arm 2 is nothing but
    descriptors, so the split point moves with the arm rather than being
    hardcoded at 2048.
    """
    if arm == "arm1_xgb_fp":
        return Xf, Xt
    if arm == "arm2_xgb_desc":
        sc = StandardScaler().fit(Xf)
        return sc.transform(Xf), sc.transform(Xt)
    sc = StandardScaler().fit(Xf[:, morgan_bits:])
    return (np.hstack([Xf[:, :morgan_bits], sc.transform(Xf[:, morgan_bits:])]),
            np.hstack([Xt[:, :morgan_bits], sc.transform(Xt[:, morgan_bits:])]))


def fit_xgb(Xf, Xt, y_full, seed, params, arm, n_desc, morgan_bits,
            n_splits, KFold, StandardScaler, xgb):
    """5-fold OOF, and every fold model's prediction on the TEST rows.

    The second return value is what arm 8 needs and what cannot be
    reconstructed later. Scalers are fitted on the fold's training rows only.
    """
    oof = np.zeros(len(y_full))
    fold_test = np.zeros((n_splits, Xt.shape[0]))
    best_iters = []
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (tri, vli) in enumerate(kf.split(np.arange(len(y_full)))):
        Xtr, Xvl = scale_block(Xf[tri], Xf[vli], arm, n_desc, morgan_bits,
                               StandardScaler)
        _, Xte = scale_block(Xf[tri], Xt, arm, n_desc, morgan_bits,
                             StandardScaler)
        m = xgb.XGBRegressor(random_state=seed, **params)
        m.fit(Xtr, y_full[tri], eval_set=[(Xvl, y_full[vli])], verbose=False)
        oof[vli] = m.predict(Xvl)
        fold_test[k] = m.predict(Xte)
        best_iters.append(m.best_iteration)
    return oof, fold_test, best_iters


if __name__ == "__main__":
    main()
