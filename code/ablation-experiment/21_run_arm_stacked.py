"""
21_run_arm_stacked.py  --  the sitting: arms 5, 6, 7 and 9

The full ensemble arms of the project notes. Each one trains the GAT six
times per configuration (5 folds plus a final) over two regimes and three
seeds, so each arm is 4.5 to 7 GPU-hours and the three of them are one sitting.

  Run:  cd code/ablation-experiment
        python -u 21_run_arm_stacked.py arm5_stacked
        python -u 21_run_arm_stacked.py arm7_stereo

ONE ARM PER PROCESS, enforced by `ablation_config.set_arm`. Run the arms as
separate invocations; the GAT cache is per arm, so a later arm never reads an
earlier one's weights.

WHAT EACH ARM IS
----------------
  arm5_stacked   the baseline. Not interesting in itself: it is what arms 6
                 and 7 are measured against, and it must be measured HERE
                 rather than against the published hero, because comparing
                 across folders is exactly what the project notes forbids.
  arm6_no_desc   the six descriptors removed from BOTH branches. The GAT head
                 shrinks from (hidden_dim * 2) + 6 to (hidden_dim * 2); the
                 tabular branch is a column slice. The reviewer's actual point.
  arm7_stereo    stereochemistry on in all three places it is currently
                 absent: the Morgan generator (M3), the atom chiral tag (M7)
                 and the bond E/Z tag (M8). The bond half was missing from the
                 arm as specified and was added.
  arm9_ridge_intercept   M10, Ridge `fit_intercept=True`, re-measured against
                 arm 5 rather than against the published hero. Reuses arm 5's
                 GAT cache is NOT possible (per-arm directories), so this arm
                 is as expensive as the others; run it only if the comparison
                 inside this folder is wanted.

ORDER. Run arm 5 first. Arms 6 and 7 are deltas against it and reporting
either without it is meaningless.

THE RIDGE, AND TRAP 5
---------------------
`alpha=1, fit_intercept=False` over [tabular, GAT] out-of-fold predictions,
unchanged from the published pipeline except in arm 9, which is the arm whose
whole purpose is to vary it. The meta-learner is refitted per arm because its
inputs change; that is not a methodology change.

WHAT IS PERSISTED, AND WHY
--------------------------
Every arm writes `fold_test` for BOTH branches, shape (n_folds, n_test).
Arm 8 computes CV+ intervals across arms from exactly this and nothing else
can reconstruct it without retraining.

Outputs, per arm, in results/:
  abl_<arm>_<regime>_seed<seed>.npz   all branches, oof, test, fold_test
  abl_summary_<arm>.csv               one row per regime, seed, per branch
"""
import os
import sys
import time

import numpy as np
import pandas as pd

STACKED_ARMS = ["arm5_stacked", "arm6_no_desc", "arm7_stereo",
                "arm9_ridge_intercept",
                # Stage 5.1 / item 20. Each is arm 7 plus
                # the feature named, so arm 7 is the baseline, not arm 5.
                "arm21_stereo_hybrid_ring", "arm19_stereo_hybrid",
                "arm20_stereo_ring",
                # Stage 5.2 plus the frozen featurization: arm 20 with the
                # curated 94 descriptors in both branches.
                "arm23_candidate_hero",
                # Split-branch heroes: tabular and GAT descriptor blocks differ.
                "arm24_split_gat_nodesc", "arm25_split_gat_six",
                # GAT-head descriptor-count sweep and the final hybrid.
                "arm26_gatdesc12", "arm27_gatdesc24", "arm28_gatdesc48",
                "arm29_final_hybrid",
                # architecture items,
                "arm31_desc_projection", "arm32_attention_pool",
                #: the fusion test arm31 is not. See ablation_config.
                "arm33_desc_proj_wide"]


def main():
    args = sys.argv[1:]
    allow_rerun = "--rerun" in args
    args = [a for a in args if a != "--rerun"]
    if len(args) != 1 or args[0] not in STACKED_ARMS:
        raise SystemExit(f"usage: python -u {os.path.basename(__file__)} "
                         f"<{'|'.join(STACKED_ARMS)}> [--rerun]")
    run_arm(args[0], allow_rerun)


def preflight(arm, cache_dir, allow_rerun):
    """Refuse to overwrite anything already measured.

    No experiment may overwrite another's output. An arm that already has a
    summary or a non-empty cache directory has been run, and these arms cost
    hours of GPU each, so the default is to stop rather than to redo.
    `--rerun` is the deliberate escape hatch and has to be typed.
    """
    summary = os.path.join("results", f"abl_summary_{arm}.csv")
    existing = sorted(os.listdir(cache_dir))
    # Two kinds of file live in an arm directory and they mean different
    # things. `gat_ensemble_*.npz` is the branch cache that axl_ensemble
    # writes fold by fold, so an arm that died part way leaves it behind and
    # RESUMING is the point of having it. `abl_<arm>_*.npz` is a finished
    # configuration. Only the second means "already run".
    results = [f for f in existing if f.startswith(f"abl_{arm}_")]
    stray = [f for f in existing
             if not f.startswith(f"abl_{arm}_")
             and not f.startswith("gat_ensemble_")]
    if stray:
        raise SystemExit(
            f"REFUSING: {cache_dir} holds files that are not this arm's: "
            f"{stray[:5]}. Investigate before writing anything here.")
    if (results or os.path.exists(summary)) and not allow_rerun:
        print(f"  cache   : {len(existing)} file(s), of which "
              f"{len(results)} finished result(s), in {cache_dir}")
        print(f"  summary : {summary} "
              f"{'exists' if os.path.exists(summary) else 'absent'}")
        raise SystemExit(
            f"REFUSING: {arm} has already been run. Pass --rerun to "
            f"overwrite this arm deliberately.")
    print(f"  [guard] {arm} has no finished results; "
          f"{len(existing)} cache file(s) present, safe to "
          f"{'resume' if existing else 'start'}")


def run_arm(arm, allow_rerun=False):
    t0 = time.time()
    import ablation_config as A
    cache_dir = A.set_arm(arm)
    preflight(arm, cache_dir, allow_rerun)
    A.features_banner()

    import axl_common
    axl_common.MASTER_CSV = A.MASTER_CSV       # trap 1: set it ON the module
    from axl_common import (get_split, set_seed, featurize_tabular,
                            compute_metrics, REGIMES, SEEDS, MORGAN_BITS,
                            n_morgan,
                            DESC_NAMES, RESULTS_DIR)
    from axl_ensemble import gat_oof_and_final, N_SPLITS, XGB_ENS_PARAMS
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb
    import torch

    use_desc = A.feat("use_descriptors")
    fit_intercept = (arm == "arm9_ridge_intercept")
    print(f"\n  descriptors in the model : {use_desc}")
    print(f"  Ridge fit_intercept      : {fit_intercept}  "
          f"(published is False; trap 5)")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. This arm trains the GAT six "
                         "times per configuration; check the environment "
                         "before spending the wall time.")

    rows = []
    for regime in REGIMES:
        for seed in SEEDS:
            t1 = time.time()
            print(f"\n=== {arm} | {regime} seed {seed} " + "=" * 34)
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)
            print(f"  train+val pool {len(tr) + len(va)} -> {len(full)}")

            # --- graph branch (cached per arm) ------------------------------ #
            (oof_gat, test_gat, y_full, y_test,
             med_ep, foldtest_gat) = gat_oof_and_final(regime, seed)

            # --- tabular branch -------------------------------------------- #
            Xf, _ = featurize_tabular(full["Isomeric_SMILES"])
            Xt, _ = featurize_tabular(te["Isomeric_SMILES"])
            if not use_desc:
                Xf, Xt = Xf[:, :n_morgan()], Xt[:, :n_morgan()]
            oof_tab, foldtest_tab, test_tab = fit_tabular(
                Xf, Xt, y_full, seed, use_desc, n_morgan(),
                N_SPLITS, XGB_ENS_PARAMS, KFold, StandardScaler, xgb)

            # --- the label guard, trap 8, before the Ridge ------------------ #
            labels = full["pIC50"].to_numpy(dtype=float)
            if len(y_full) != len(labels):
                raise SystemExit(
                    f"[{arm} {regime} s{seed}] BRANCH LENGTH MISMATCH: GAT "
                    f"branch {len(y_full)} rows, split {len(labels)}. Trap 8.")
            if not np.allclose(y_full, labels, atol=1e-8):
                bad = int((~np.isclose(y_full, labels, atol=1e-8)).sum())
                raise SystemExit(
                    f"[{arm} {regime} s{seed}] BRANCH ROW MISMATCH: {bad} of "
                    f"{len(labels)} labels differ between the GAT branch and "
                    f"this split. Trap 8; do not fit the Ridge.")
            print(f"  label guard passed: {len(labels)} rows match by value")

            # --- the meta-learner ------------------------------------------ #
            w, b = ridge_fit(np.column_stack([oof_tab, oof_gat]), y_full,
                             alpha=1.0, fit_intercept=fit_intercept)
            test_ens = w[0] * test_tab + w[1] * test_gat + b
            foldtest_ens = w[0] * foldtest_tab + w[1] * foldtest_gat + b
            print(f"  Ridge weights XGB={w[0]:.4f} GAT={w[1]:.4f} "
                  f"intercept={b:+.4f}")

            A.save_npz(f"abl_{arm}_{regime}_seed{seed}.npz",
                       ndim=Xf.shape[1],
                       oof_tab=oof_tab, oof_gat=oof_gat,
                       test_tab=test_tab, test_gat=test_gat,
                       test_ens=test_ens,
                       fold_test_tab=foldtest_tab, fold_test_gat=foldtest_gat,
                       fold_test=foldtest_ens,
                       y_full=y_full, y_test=y_test,
                       weights=np.array([w[0], w[1], b], dtype=float),
                       median_epochs=med_ep)

            for branch, pred in (("tabular", test_tab), ("gat", test_gat),
                                 ("stacked", test_ens)):
                met = compute_metrics(y_test, pred)
                rows.append(dict(arm=arm, regime=regime, seed=seed,
                                 branch=branch, n_features=Xf.shape[1],
                                 median_epochs=med_ep,
                                 w_tab=w[0], w_gat=w[1], intercept=b, **met))
                print(f"    {branch:>8s}  R2 {met['R2']:.4f}  "
                      f"RMSE {met['RMSE']:.4f}")
            print(f"  configuration done in {(time.time() - t1) / 60:.1f} min")

    out = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, f"abl_summary_{arm}.csv")
    out.to_csv(path, index=False, lineterminator="\n")
    print(f"\n  -> {path}")
    print("\n  mean +/- population std over the three seeds:")
    # ddof=0: population std over the three seeds, the project invariant.
    g = out.groupby(["branch", "regime"])[["R2", "RMSE"]].agg(
        ["mean", lambda s: s.std(ddof=0)])
    g.columns = [f"{a}_{'std' if 'lambda' in str(b) else b}" for a, b in g.columns]
    print(g.round(4).to_string())
    print(f"\n  {arm} total wall time: {(time.time() - t0) / 60:.1f} min")


def ridge_fit(X, y, alpha=1.0, fit_intercept=False):
    """Ridge in numpy. Returns (coef, intercept).

    numpy rather than sklearn because sklearn's dense Ridge routes through a
    scipy LAPACK path that is fragile in this environment; the closed form
    reproduces it to ~3e-14 and was validated  against the stored
    arm 3A weights. the project notes, same date. Trap 5 is untouched: alpha, the
    intercept policy and the stacked columns are unchanged.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if not fit_intercept:
        coef = np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ y)
        return coef, 0.0
    xm, ym = X.mean(axis=0), y.mean()
    Xc = X - xm
    coef = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return coef, float(ym - xm @ coef)


def fit_tabular(Xf, Xt, y_full, seed, use_desc, morgan_bits,
                n_splits, params, KFold, StandardScaler, xgb):
    """5-fold OOF, each fold model's test predictions, and the final refit.

    Mirrors `axl_ensemble.xgb_oof_and_final` exactly, with two additions: the
    fold models' test predictions are kept for arm 8, and the descriptor block
    is absent when the arm removed it, in which case there is nothing to scale.
    """
    def scale(A_, B_):
        if not use_desc:
            return A_, B_
        sc = StandardScaler().fit(A_[:, morgan_bits:])
        return (np.hstack([A_[:, :morgan_bits], sc.transform(A_[:, morgan_bits:])]),
                np.hstack([B_[:, :morgan_bits], sc.transform(B_[:, morgan_bits:])]))

    oof = np.zeros(len(y_full))
    fold_test = np.zeros((n_splits, Xt.shape[0]))
    best_iters = []
    # [REMEDIATION item 2a -- SPECIFICATION, NOT APPLIED. This folder produced
    # the paper's ablation arms 1 to 8.]
    #
    # Fourth of the five instances. It matters here for a reason the other
    # three do not share: the ablation's whole purpose is to compare a stacked
    # arm against its own branches, and the stack's calibration is what this
    # splitter sets. A defect in the inner folds is therefore inside the
    # comparison, not beside it.
    #
    #   folds = scaffold_grouped_folds(<the arm frame>["Isomeric_SMILES"],
    #                                  n_splits, seed)
    #
    # Every arm persists its fold models' test-set predictions, so arm 8 can be
    # recomputed afterwards; that property is unaffected by the fold
    # construction and must be preserved by any correction.
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (tri, vli) in enumerate(kf.split(np.arange(len(y_full)))):
        Xtr, Xvl = scale(Xf[tri], Xf[vli])
        _, Xte = scale(Xf[tri], Xt)
        m = xgb.XGBRegressor(random_state=seed, **params)
        m.fit(Xtr, y_full[tri], eval_set=[(Xvl, y_full[vli])], verbose=False)
        oof[vli] = m.predict(Xvl)
        fold_test[k] = m.predict(Xte)
        best_iters.append(m.best_iteration)
    med = int(np.median(best_iters))
    pf = {k: v for k, v in params.items() if k != "early_stopping_rounds"}
    pf["n_estimators"] = med
    Xf2, Xt2 = scale(Xf, Xt)
    final = xgb.XGBRegressor(random_state=seed, **pf).fit(Xf2, y_full)
    return oof, fold_test, final.predict(Xt2)


if __name__ == "__main__":
    main()
