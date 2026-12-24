"""
36_config_vs_trainsize.py  --  did the configuration hurt, or the training set?

The selected configuration is WORSE on the 74 published compounds than the
model it replaces: RMSE 1.096 against 0.965, Spearman 0.175 against 0.396. Four
things changed at once, so that comparison cannot say why.

This separates two of them with a 2x2, tabular branch only, on CPU:

                        trained on 2,988      trained on all 3,320
    published config         cell A                  cell B
    selected config          cell C                  cell D

  A vs C, and B vs D   ->  the effect of the CONFIGURATION
  A vs B, and C vs D   ->  the effect of the TRAINING SET SIZE

  Run:  cd code/ablation-experiment
        python -u 36_config_vs_trainsize.py

WHY THE TABULAR BRANCH ALONE
----------------------------
Three reasons, and together they are the whole case for this being cheap.
It is **deterministic** - two arms with identical tabular settings reproduced
each other to 0.00e+00 - so no run-to-run noise contaminates the comparison and
one run per cell suffices. It is **fast**, refitting in minutes rather than
hours. And it is **the branch that broke**: its ranking on the external set
collapsed to 0.127 while the graph branch held at 0.316, so if the cause is
findable it is findable here.

THE TWO CONFIGURATIONS, AS SHIPPED
----------------------------------
  published   2,048 Morgan bits, radius 2, chirality OFF, binary
              + the six descriptors
  selected    8,192 Morgan bits, radius 2, chirality ON, binary
              + the curated 94, filtered inside each fold

They are compared as whole packages rather than feature by feature. If the
configuration turns out to be the culprit, decomposing it further (bits against
descriptors against chirality) is the obvious next step and is equally cheap.

THE HYPOTHESIS BEING TESTED
---------------------------
The selected configuration gives this branch 8,286 features against 2,054 under
identical hyperparameters. More capacity means a tighter fit to the training
distribution, which on out-of-distribution inputs shows up as stronger
regression toward the training mean - a systematic downward shift, which is
exactly what was measured (-0.137 per compound, lower on 53 of 73).

**If that is right, the finding does not transfer to the pan-kinase work**,
where 141,086 molecules would support far more capacity than 3,320 do. That is
the decision this experiment exists to inform, and it is why it runs before a
multi-GPU-day build rather than after.

The 74 compounds are external to every cell: verified by canonical SMILES, 0 of
74 appear in the master.

Output: results/config_vs_trainsize.csv, one row per cell per seed.
"""
import os
import sys

import numpy as np
import pandas as pd

SEEDS = (42, 79, 137)
N_FOLDS = 5
EXT_CSV = os.path.join("..", "novel-compound-scoring",
                       "external_axl_combined_for_scoring.csv")
ISO = "Isomeric Canonical SMILES"
BASELINE = dict(RMSE=0.9652, MAE=0.8314, Spearman=0.3955, bias=-0.8290)


def main():
    import ablation_config as A
    A.set_arm("arm3_xgb_both")          # only to satisfy the config guard
    import axl_common
    axl_common.MASTER_CSV = A.MASTER_CSV
    from axl_common import get_split, set_seed
    from axl_ensemble import XGB_ENS_PARAMS
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import spearmanr
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    import xgboost as xgb
    import descriptor_blocks as DB
    RDLogger.DisableLog("rdApp.*")

    master = axl_common._load_master()
    ext = pd.read_csv(EXT_CSV)
    ext = ext[ext["pIC50"].notna()].reset_index(drop=True)
    print(f"  master {len(master)} rows; external {len(ext)} with a measured value")

    gen_pub = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False)
    gen_sel = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=8192, includeChirality=True)

    def fp(smiles, gen, n):
        X = np.zeros((len(smiles), n), dtype=np.float32)
        for i, s in enumerate(smiles):
            mol = Chem.MolFromSmiles(str(s))
            if mol is None:
                continue
            a = np.zeros((n,), dtype=np.float32)
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), a)
            X[i] = a
        return X

    def desc6(smiles):
        out = []
        for s in smiles:
            m = Chem.MolFromSmiles(str(s))
            out.append([Descriptors.MolWt(m), Descriptors.MolLogP(m),
                        Descriptors.TPSA(m), Descriptors.NumHDonors(m),
                        Descriptors.NumHAcceptors(m),
                        Descriptors.NumRotatableBonds(m)])
        return np.asarray(out, dtype=np.float64)

    Xd_all, dnames, _ = DB.compute_matrix(
        [str(s) for s in master["Isomeric_SMILES"]], A.master_md5())
    cols = DB.block_indices(dnames, "curated", keep_fr=True)
    block = [dnames[c] for c in cols]
    row_of = {}
    for i, s in enumerate(master["Isomeric_SMILES"]):
        row_of.setdefault(str(s), i)

    ms = [str(s) for s in master["Isomeric_SMILES"]]
    es = [str(s) for s in ext[ISO]]
    F = {"published": (fp(ms, gen_pub, 2048), fp(es, gen_pub, 2048)),
         "selected": (fp(ms, gen_sel, 8192), fp(es, gen_sel, 8192))}
    D6 = (desc6(ms), desc6(es))
    D94 = (Xd_all[:, cols],
           DB.compute_matrix(es, "external_" + A.master_md5()[:8],
                             verbose=False)[0][:, cols])
    y_all = master["pIC50"].to_numpy(float)
    y_ext = ext["pIC50"].to_numpy(float)

    rows = []
    for cfg in ("published", "selected"):
        Fm, Fe = F[cfg]
        Dm, De = (D6 if cfg == "published" else D94)
        filt = (cfg == "selected")            # the curated block is fold-filtered
        for n_train, label in ((2988, "2988"), (len(master), "3320")):
            for seed in SEEDS:
                set_seed(seed)
                if n_train == 2988:
                    tr, va, te = get_split("scaffold", seed)
                    keep = np.array([row_of[str(s)] for s in
                                     pd.concat([tr, va])["Isomeric_SMILES"]])
                else:
                    keep = np.arange(len(master))
                Xm, ym = Fm[keep], y_all[keep]
                Dk = Dm[keep]

                def assemble(tri, Dte):
                    if filt:
                        kept, _ = DB.fold_select(Dk[tri], block, corr_thr=0.95)
                    else:
                        kept = np.arange(Dk.shape[1])
                    a, b = Dk[:, kept], Dte[:, kept]
                    a, b, _ = DB.impute_with_training_median(a, b)[0:3]
                    sc = StandardScaler().fit(Dk[tri][:, kept])
                    return (np.hstack([Xm, sc.transform(a)]),
                            np.hstack([Fe, sc.transform(b)]))

                best = []
                kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                for tri, vli in kf.split(np.arange(len(ym))):
                    Xf, _ = assemble(tri, De)
                    m = xgb.XGBRegressor(random_state=seed, **XGB_ENS_PARAMS)
                    m.fit(Xf[tri], ym[tri], eval_set=[(Xf[vli], ym[vli])],
                          verbose=False)
                    best.append(m.best_iteration)
                pf = {k: v for k, v in XGB_ENS_PARAMS.items()
                      if k != "early_stopping_rounds"}
                pf["n_estimators"] = int(np.median(best))
                allidx = np.arange(len(ym))
                Xf, Xe = assemble(allidx, De)
                p = xgb.XGBRegressor(random_state=seed, **pf).fit(
                    Xf, ym).predict(Xe)
                rows.append(dict(config=cfg, n_train=label, seed=seed,
                                 n_features=Xf.shape[1],
                                 RMSE=float(np.sqrt(((y_ext - p) ** 2).mean())),
                                 MAE=float(np.abs(y_ext - p).mean()),
                                 Spearman=float(spearmanr(y_ext, p).statistic),
                                 bias=float((p - y_ext).mean()),
                                 max_pred=float(p.max())))
                r = rows[-1]
                print(f"  {cfg:<10s} {label:>5s} s{seed:<4d} feat {Xf.shape[1]:>5d}"
                      f"  RMSE {r['RMSE']:.4f}  rho {r['Spearman']:.4f}"
                      f"  bias {r['bias']:+.4f}")

    out = pd.DataFrame(rows)
    out.to_csv("results/config_vs_trainsize.csv", index=False,
               lineterminator="\n")
    print("\n  -> results/config_vs_trainsize.csv")
    g = out.groupby(["config", "n_train"])[
        ["RMSE", "MAE", "Spearman", "bias"]].mean().round(4)
    print("\n  mean over three seeds, on the 73 external compounds:")
    print(g.to_string())
    print(f"\n  old model of record, for reference: RMSE {BASELINE['RMSE']}  "
          f"MAE {BASELINE['MAE']}  rho {BASELINE['Spearman']}  "
          f"bias {BASELINE['bias']}")

    def cell(c, n, k):
        return float(out[(out.config == c) & (out.n_train == n)][k].mean())
    print("\n  DECOMPOSITION")
    for k in ("RMSE", "Spearman"):
        cfg_2988 = cell("selected", "2988", k) - cell("published", "2988", k)
        cfg_3320 = cell("selected", "3320", k) - cell("published", "3320", k)
        sz_pub = cell("published", "3320", k) - cell("published", "2988", k)
        sz_sel = cell("selected", "3320", k) - cell("selected", "2988", k)
        print(f"    {k}:")
        print(f"      configuration effect  {cfg_2988:+.4f} (at 2,988)   "
              f"{cfg_3320:+.4f} (at 3,320)")
        print(f"      training-size effect  {sz_pub:+.4f} (published)   "
              f"{sz_sel:+.4f} (selected)")
    print("\n  Read RMSE and bias as lower-is-better, Spearman as "
          "higher-is-better.")


if __name__ == "__main__":
    main()
