"""
Does WARM-STARTING XGBoost on the kinase corpus help, where feature injection
failed?

WHY THIS EXISTS. `pf_config.py` asserted until that "XGBoost cannot
be warm-started (there is no such thing as a warm tree)". **That was false**,
and it justified the feature-injection design that MEASURABLY FAILED: 964
encoder columns cost 0.023 to 0.032 test R2 at either fingerprint width
(06_tabular_probe.py). XGBoost supports continued boosting through
`xgb_model=`, which freezes the existing trees and appends new ones fitted to
the residuals of the new data. The claim was never tested; this tests it.

WHAT IT DOES.
  1. Trains a base model on the pre-training corpus, ONE row per compound
     (median pIC50 across the kinases it was measured against), using the
     SAME featurizer as the AXL branch so the column spaces match exactly.
  2. For each of the six AXL partitions, continues boosting from that base on
     train+val, and separately fits a from-scratch model as the control.
  3. Scores the held-out test split, the 73 published compounds and the 44.

THE TARGET PROBLEM, STATED NOT HIDDEN. XGBoost has no target embedding, so the
base model predicts something like average kinase potency from structure. That
is the within-compound variance (14.7% of the total) becoming noise. This arm
does NOT solve that; it measures whether warm-starting helps anyway.

Outputs: results/xgb_warmstart.csv, results/xgb_warmstart_preds_ext74.csv
"""
import os
import sys
import time

os.environ.setdefault("ABL_ARM", "optuna_search")

import numpy as np
import pandas as pd

import pf_config as C

BASE_TREES = 400      # size of the pre-trained model
CONT_TREES = 600      # trees appended during continuation
FEAT_CACHE = os.path.join(C.CACHE_DIR, "warmstart_corpus_features.npz")


def verdict(dr):
    """CORRECTED after the first run. This judged RANKING ALONE and
    printed "warm-starting HURTS", which is true of ranking (-0.0212, losing 4
    splits of 6) and false of the run as a whole: warm-starting improved RMSE
    in 6 splits of 6 (-0.0784) and cut the systematic bias by +0.1146, the
    largest movement in that bias measured all session. A one-metric verdict on
    a two-metric question is how a wrong summary gets into a paper."""
    if dr > 0.01:
        return "HELPS"
    if dr > -0.01:
        return "does NOT help"
    return "HURTS"


def main():
    C.banner("XGBoost warm start :: continued boosting from the kinase corpus")
    import ablation_config as A
    A.set_arm("optuna_search")
    A.FEATURES["optuna_search"] = dict(C.SEARCH_FEATURES)

    from sklearn.preprocessing import StandardScaler
    from scipy.stats import spearmanr
    import xgboost as xgb
    import axl_common
    axl_common.MASTER_CSV = C.RUN_MASTER_CSV
    from axl_common import get_split, featurize_tabular, n_morgan, compute_metrics

    nb = n_morgan()
    tx, why = C.load_tuned_xgb()
    if tx is None:
        raise SystemExit("  STOP: " + str(why))
    print("  tuned tabular: " + str(why))
    print(f"  fingerprint {nb} bits + curated 94")

    # ---- the corpus, ONE row per compound ----------------------------------
    if os.path.exists(FEAT_CACHE):
        z = np.load(FEAT_CACHE)
        Xc, yc = z["X"], z["y"]
        print(f"  corpus features from cache: {Xc.shape}")
    else:
        c = pd.read_csv(C.RUN_CORPUS_CSV,
                        usecols=["Clean_Isomeric_SMILES", "p_value"])
        g = c.groupby("Clean_Isomeric_SMILES", as_index=False)["p_value"].median()
        print(f"  corpus: {len(c):,} rows -> {len(g):,} compounds "
              f"(median across kinases)")
        # TOLERANT FEATURISATION, CORPUS ONLY. `featurize_tabular` calls
        # `descriptor_blocks.curated_vector`, which RAISES on a non-finite
        # descriptor. That guard is correct and is deliberately left alone:
        # the AXL master has zero such failures, so a silent imputation there
        # would hide a real problem. But this corpus is 262,444 molecules from
        # four databases, and a handful have structures for which Gasteiger
        # charges do not converge, so MaxPartialCharge comes back non-finite.
        # The first attempt at this script died on one of them.
        #
        # So the corpus gets its own loop that drops those molecules and
        # COUNTS them. The AXL side below still uses the strict path.
        from rdkit import Chem, DataStructs, RDLogger
        import descriptor_blocks as _DB
        import axl_common as _AC
        RDLogger.DisableLog("rdApp.*")
        t0 = time.time()
        smis = g["Clean_Isomeric_SMILES"].astype(str).tolist()
        yall = g["p_value"].to_numpy(float)
        rows, keep, n_unparsed, n_desc = [], [], 0, 0
        for k, smi in enumerate(smis):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                n_unparsed += 1
                continue
            try:
                desc = _DB.curated_vector(mol)
            except ValueError:
                n_desc += 1
                continue
            bits = np.zeros(nb, dtype=np.float32)
            DataStructs.ConvertToNumpyArray(
                _AC.morgan_gen().GetFingerprint(mol), bits)
            rows.append(np.concatenate([bits, desc.astype(np.float32)]))
            keep.append(k)
            if (k + 1) % 50000 == 0:
                print(f"    {k + 1:,} / {len(smis):,} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        Xc = np.asarray(rows, dtype=np.float32)
        yc = yall[np.asarray(keep, dtype=int)]
        print(f"  featurized in {(time.time() - t0) / 60:.1f} min -> {Xc.shape}")
        print(f"  dropped: {n_unparsed} unparseable SMILES, "
              f"{n_desc} non-finite descriptors "
              f"({100 * (n_unparsed + n_desc) / len(smis):.3f}% of the corpus)")
        assert len(Xc) == len(yc) == len(smis) - n_unparsed - n_desc
        np.savez_compressed(FEAT_CACHE, X=Xc, y=yc)

    if Xc.shape[1] != nb + 94:
        sys.exit(f"feature width {Xc.shape[1]} != {nb + 94}; the corpus and "
                 f"the AXL branch must share a column space exactly")

    # ---- the base model ----------------------------------------------------
    base_p = os.path.join(C.CKPT_DIR, "xgb_warmstart_base.json")
    bp = {k: v for k, v in tx.items() if k != "early_stopping_rounds"}
    bp["n_estimators"] = BASE_TREES
    if os.path.exists(base_p):
        base = xgb.XGBRegressor(**bp)
        base.load_model(base_p)
        print(f"  base model loaded, "
              f"{base.get_booster().num_boosted_rounds()} trees")
    else:
        t0 = time.time()
        base = xgb.XGBRegressor(random_state=42, **bp).fit(Xc, yc)
        base.save_model(base_p)
        print(f"  base model trained on {len(yc):,} compounds in "
              f"{(time.time() - t0) / 60:.1f} min, "
              f"{base.get_booster().num_boosted_rounds()} trees")
    del Xc, yc

    # ---- per split: warm start against from scratch ------------------------
    novel = pd.read_csv(C.NOVEL_44_CSV)
    ext = pd.read_csv(C.EXTERNAL_74_CSV)
    ext = ext[ext["pIC50"].notna()].reset_index(drop=True)
    y_ext = ext["pIC50"].to_numpy(float)

    def scale(A_, *rest):
        sc = StandardScaler().fit(A_[:, nb:])
        out = [np.hstack([A_[:, :nb], sc.transform(A_[:, nb:])])]
        for B_ in rest:
            out.append(np.hstack([B_[:, :nb], sc.transform(B_[:, nb:])]))
        return out

    rows, preds = [], []
    for regime in C.REGIMES:
        for seed in C.SEEDS:
            axl_common.set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va], ignore_index=True)
            y = full["pIC50"].to_numpy(float)
            y_te = te["pIC50"].to_numpy(float)
            X, _ = featurize_tabular(full["Isomeric_SMILES"])
            Xt, _ = featurize_tabular(te["Isomeric_SMILES"])
            Xe, _ = featurize_tabular(ext[C.ISO_COL])
            Xn, _ = featurize_tabular(novel[C.ISO_COL])
            Xf, Xtf, Xef, Xnf = scale(X, Xt, Xe, Xn)

            cp = dict(bp)
            cp["n_estimators"] = CONT_TREES
            warm = xgb.XGBRegressor(random_state=seed, **cp).fit(
                Xf, y, xgb_model=base.get_booster())
            cold = xgb.XGBRegressor(random_state=seed, **cp).fit(Xf, y)

            for name, m in (("warm", warm), ("cold", cold)):
                mt = compute_metrics(y_te, m.predict(Xtf))
                pe = m.predict(Xef)
                pn = m.predict(Xnf)
                rows.append(dict(
                    regime=regime, seed=seed, arm=name,
                    trees=m.get_booster().num_boosted_rounds(),
                    test_R2=mt["R2"], test_RMSE=mt["RMSE"],
                    ext_RMSE=float(np.sqrt(((pe - y_ext) ** 2).mean())),
                    ext_Spearman=float(spearmanr(y_ext, pe).statistic),
                    ext_bias=float((pe - y_ext).mean()),
                    nov_n_active=int((pn >= C.ACT_THR).sum())))
                for lb, mv, pv in zip(ext["Label"], y_ext, pe):
                    preds.append(dict(regime=regime, seed=seed, arm=name,
                                      label=lb, measured=float(mv),
                                      pred=float(pv)))
            print(f"  {regime} seed {seed}: warm rho "
                  f"{rows[-2]['ext_Spearman']:+.4f} / cold rho "
                  f"{rows[-1]['ext_Spearman']:+.4f}", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(C.RESULTS_DIR, "xgb_warmstart.csv"), index=False)
    pd.DataFrame(preds).to_csv(
        os.path.join(C.RESULTS_DIR, "xgb_warmstart_preds_ext74.csv"), index=False)
    s = d.groupby("arm").agg(test_R2=("test_R2", "mean"),
                             ext_RMSE=("ext_RMSE", "mean"),
                             ext_Spearman=("ext_Spearman", "mean"),
                             ext_bias=("ext_bias", "mean"))
    print("\n" + "-" * 78)
    print(s.round(4).to_string())
    dr = float(s.loc["warm", "ext_Spearman"] - s.loc["cold", "ext_Spearman"])
    dm = float(s.loc["warm", "ext_RMSE"] - s.loc["cold", "ext_RMSE"])
    db = float(s.loc["warm", "ext_bias"] - s.loc["cold", "ext_bias"])
    nw_r = int((d.pivot_table(index=["regime", "seed"], columns="arm",
                              values="ext_Spearman").eval("warm - cold") > 0).sum())
    nw_m = int((d.pivot_table(index=["regime", "seed"], columns="arm",
                              values="ext_RMSE").eval("warm - cold") < 0).sum())
    print(f"  warm minus cold: ranking {dr:+.4f} (warm wins {nw_r}/6), "
          f"RMSE {dm:+.4f} (warm wins {nw_m}/6), bias {db:+.4f}")
    print(f"  VERDICT on RANKING  : warm-starting {verdict(dr)}")
    print(f"  VERDICT on ACCURACY : warm-starting {verdict(-dm)}")
    print("  REPORT BOTH. They disagree, and a single-metric verdict on a "
          "two-metric question is misleading.")
    print("-" * 78, flush=True)


if __name__ == "__main__":
    sys.exit(main())
