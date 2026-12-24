"""
34_third_branch.py  --  does a third stacked branch earn its place?

Adds a third column to the meta-learner: an XGBoost model on **atom-pair**
fingerprints plus the curated 94 descriptors, beside the existing Morgan
branch and the graph branch. Compares a three-column blend against the
two-column blend the selected configuration already uses.

  Run:  cd code/ablation-experiment
        python -u 34_third_branch.py

NO GRAPH RETRAIN. The graph branch's out-of-fold and test predictions are
already cached by the selected configuration's arm, and this reads them. That
is why the item costs under an hour instead of three.

WHY ATOM-PAIR, AND WHY THIS IS EXPECTED TO FAIL
-----------------------------------------------
Stacking pays only when branches make different mistakes. Residual correlation
against the Morgan branch from cached predictions without
training anything:

    atom-pair      0.943
    RDKit path     0.947
    MACCS          0.971
    graph branch   0.817   <- the existing second branch

**Every candidate third branch is more redundant with the first than the
existing second branch is.** A third column at 0.943 is close to a copy of the
first, and a Ridge over near-duplicates gains nothing. Atom-pair is used
because it is the least redundant of the three, not because it is the
strongest alone.

`Wu2024KinaseProfiling` reports a three-way fusion at AUC 0.825 against 0.815
for its best two-way, which is the published support for trying this. That gain
was measured on their representations, not these.

**The prediction is a null result. It is run anyway because a prediction is not
a measurement, and because closing the item honestly is worth an hour.** If the
three-column blend clears the stacked noise floor of 0.008 in both regimes,
the prediction was wrong and that is the more interesting outcome.

READING THE RESULT
------------------
The comparison is against the two-column blend on identical splits, seeds and
fold indices, so it is paired. The graph column is byte-identical between the
two, which removes training noise from the comparison entirely: the only thing
that differs is whether the third column is present.
"""
import os
import sys

import numpy as np
import pandas as pd

ARM = "arm30_third_branch"
SOURCE_ARM = "arm29_final_hybrid"
REGIMES = ("random", "scaffold")
SEEDS = (42, 79, 137)
FLOOR = 0.008          # measured stacked run-to-run floor


def main():
    import ablation_config as A
    A.set_arm(ARM)
    A.FEATURES[ARM] = dict(morgan_chirality=True, desc_block="curated94",
                           morgan_bits=8192, morgan_radius=2)
    A.features_banner()

    import axl_common
    axl_common.MASTER_CSV = A.MASTER_CSV
    from axl_common import get_split, set_seed, compute_metrics, RESULTS_DIR
    from axl_ensemble import N_SPLITS, XGB_ENS_PARAMS
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    import xgboost as xgb
    import descriptor_blocks as DB
    RDLogger.DisableLog("rdApp.*")

    gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048,
                                                      includeChirality=True)

    def atompair(smiles):
        X = np.zeros((len(smiles), 2048), dtype=np.float32)
        for i, s in enumerate(smiles):
            mol = Chem.MolFromSmiles(str(s))
            if mol is None:
                continue
            arr = np.zeros((2048,), dtype=np.float32)
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), arr)
            X[i] = arr
        return X

    master = axl_common._load_master()
    Xd_all, dnames, _ = DB.compute_matrix(
        [str(s) for s in master["Isomeric_SMILES"]], A.master_md5())
    cols = DB.block_indices(dnames, "curated", keep_fr=True)
    block = [dnames[c] for c in cols]
    row_of = {}
    for i, s in enumerate(master["Isomeric_SMILES"]):
        row_of.setdefault(str(s), i)

    rows = []
    for regime in REGIMES:
        for seed in SEEDS:
            src = os.path.join("cache", SOURCE_ARM,
                               f"abl_{SOURCE_ARM}_{regime}_seed{seed}.npz")
            if not os.path.exists(src):
                raise SystemExit(f"missing {src}; run the selected "
                                 f"configuration first")
            d = np.load(src, allow_pickle=True)
            oof_tab, oof_gat = d["oof_tab"], d["oof_gat"]
            test_tab, test_gat = d["test_tab"], d["test_gat"]
            y_full, y_test = d["y_full"], d["y_test"]

            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)
            if len(full) != len(y_full):
                raise SystemExit("cached rows and the split disagree")
            # Label guard,: compare labels, never row counts.
            if not np.allclose(full["pIC50"].to_numpy(float), y_full):
                raise SystemExit("cached y_full does not match this split")

            Ap = atompair(full["Isomeric_SMILES"])
            At = atompair(te["Isomeric_SMILES"])
            Dp = Xd_all[[row_of[str(s)] for s in full["Isomeric_SMILES"]]][:, cols]
            Dt = Xd_all[[row_of[str(s)] for s in te["Isomeric_SMILES"]]][:, cols]

            def build(tri, vli, Dte):
                kept, _ = DB.fold_select(Dp[tri], block, corr_thr=0.95)
                a, b, c = Dp[tri][:, kept], Dp[vli][:, kept], Dte[:, kept]
                a, b, c, _ = DB.impute_with_training_median(a, b, c)
                sc = StandardScaler().fit(a)
                return (np.hstack([Ap[tri], sc.transform(a)]),
                        np.hstack([Ap[vli], sc.transform(b)]),
                        np.hstack([At, sc.transform(c)]))

            oof3 = np.zeros(len(y_full))
            best = []
            kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            for tri, vli in kf.split(np.arange(len(y_full))):
                Xtr, Xvl, _ = build(tri, vli, Dt)
                m = xgb.XGBRegressor(random_state=seed, **XGB_ENS_PARAMS)
                m.fit(Xtr, y_full[tri], eval_set=[(Xvl, y_full[vli])],
                      verbose=False)
                oof3[vli] = m.predict(Xvl)
                best.append(m.best_iteration)
            allidx = np.arange(len(y_full))
            Xf, _, Xt = build(allidx, allidx, Dt)
            pf = {k: v for k, v in XGB_ENS_PARAMS.items()
                  if k != "early_stopping_rounds"}
            pf["n_estimators"] = int(np.median(best))
            test3 = xgb.XGBRegressor(random_state=seed, **pf).fit(
                Xf, y_full).predict(Xt)

            r2 = Ridge(alpha=1.0, fit_intercept=False).fit(
                np.column_stack([oof_tab, oof_gat]), y_full)
            r3 = Ridge(alpha=1.0, fit_intercept=False).fit(
                np.column_stack([oof_tab, oof_gat, oof3]), y_full)
            p2 = r2.predict(np.column_stack([test_tab, test_gat]))
            p3 = r3.predict(np.column_stack([test_tab, test_gat, test3]))
            m2, m3 = compute_metrics(y_test, p2), compute_metrics(y_test, p3)
            corr = float(np.corrcoef(y_full - oof_tab, y_full - oof3)[0, 1])
            rows.append(dict(regime=regime, seed=seed,
                             R2_two=m2["R2"], R2_three=m3["R2"],
                             delta=m3["R2"] - m2["R2"],
                             RMSE_two=m2["RMSE"], RMSE_three=m3["RMSE"],
                             w_tab=r3.coef_[0], w_gat=r3.coef_[1],
                             w_third=r3.coef_[2], resid_corr_vs_morgan=corr))
            print(f"  {regime:>8s} s{seed:<4d} two {m2['R2']:.4f} -> three "
                  f"{m3['R2']:.4f}  delta {m3['R2'] - m2['R2']:+.4f}   "
                  f"third weight {r3.coef_[2]:+.3f}")

    out = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, f"abl_summary_{ARM}.csv")
    out.to_csv(path, index=False, lineterminator="\n")
    print(f"\n  -> {path}")
    print("\n  mean delta by regime (population std over three seeds):")
    for regime in REGIMES:
        s = out.loc[out.regime == regime, "delta"]
        npos = int((s > 0).sum())
        print(f"    {regime:>8s}  {s.mean():+.4f} +/- {s.std(ddof=0):.4f}   "
              f"{npos}/3 seeds")
    both = all(out.loc[out.regime == r, "delta"].mean() > FLOOR
               for r in REGIMES)
    print(f"\n  VERDICT: {'CLEARS' if both else 'does NOT clear'} the stacked "
          f"noise floor of {FLOOR} in both regimes.")
    print(f"  Mean weight the meta-learner gave the third branch: "
          f"{out.w_third.mean():+.3f}")
    print(f"  Mean residual correlation with the Morgan branch: "
          f"{out.resid_corr_vs_morgan.mean():.3f}  (the graph branch is 0.817)")


if __name__ == "__main__":
    main()
