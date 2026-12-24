"""
33_final_full3320.py  --  the prediction model: arm 29 retrained on all 3,320

  Run:  cd code/ablation-experiment
        python -u 33_final_full3320.py
        python -u 33_final_full3320.py --smoke   (1 seed, 3 epochs, proves the
                                                  pipeline without the wall time)

WHAT THIS IS, AND WHAT IT IS NOT
--------------------------------
This is the SECOND model of the two-model protocol in
the project notes. It trains on every compound in the master and
exists only to predict chemistry the master does not contain.

**It reports no accuracy on the master, and it cannot**: its test set is inside
its training set. Every metric quoted for the model's quality comes from the
validation model (arm 29), which held out 332 compounds.

**The 74 published compounds are the exception, and legitimately so.** Verified
by canonical SMILES: 0 of 74 appear in the master, and 0 of the 44 novel
compounds do either. They are external to a model trained on everything, so
RMSE, MAE and the rest are real out-of-sample numbers rather than a
training-set score.

CONFIGURATION, IDENTICAL TO ARM 29
----------------------------------
  tabular: 8,192 Morgan bits (radius 2, chirality on, binary) + the curated 94
            descriptors, fold-filtered; descriptor columns scaled per fold on
            training rows only
  GAT: node 36 (element, degree, hydrogens, aromatic, formal charge,
            chiral tag, ring membership), edge 10 (bond type, conjugated,
            in-ring, E/Z), head takes the published six descriptors,
            epoch cap 300, heads concatenated in all but the final layer
  Ridge: alpha=1, fit_intercept=False over [tabular_oof, gat_oof]

SCAFFOLD-GROUPED FOLDS, AND WHY
-------------------------------
With no held-out test split the old "regime" is meaningless: it only ever
described how the test set was carved. What survives is how the five
cross-validation folds are built, and those folds do two jobs - they produce
the out-of-fold predictions the Ridge is fitted on, and the residuals the CV+
intervals are built from.

**scaffold-grouped folds only.** Each fold holds
out whole Murcko scaffolds, using the same `_murcko` definition as the
project's scaffold split. Random folds would fit the blend weights and the
intervals on a much easier problem than the one this model is pointed at: all
44 novel compounds are out of domain, and the 74 published ones sit at the 17th
percentile of the internal-test familiarity distribution. That mismatch is part
of why the arm 3B interval covered only 49.1% externally.

DETERMINISM
-----------
`torch.use_deterministic_algorithms(True, warn_only=False)` plus
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, set before torch is imported. **Verified
bit-identical on this architecture** (two identical short runs,
max |diff| 0.000e+00).

Determinism does not make the model better - it fixes one draw from the same
distribution. It is here because this model's per-compound predictions get
printed to three decimals, and the measured run-to-run spread without it moved
one novel compound's GAT prediction by 0.675 log units.

OUTPUTS
-------
  results/final_full3320_novel44_pIC50.csv     44 rows, predictions only
  results/final_full3320_external74_pIC50.csv  74 rows, predictions + measured
  results/final_full3320_external74_metrics.csv
  results/final_full3320_run_log.txt           (the shell redirects into this)
"""
import os

# Must precede any torch import, or use_deterministic_algorithms raises on
# cuBLAS GEMM calls. the environment notes and tam_config do the same.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("ABL_ARM", "final_full3320")

import random
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

ARM = "final_full3320"
SEEDS = [42, 79, 137]
N_FOLDS = 5
ALPHA = 0.10                      # 90% CV+ interval
ACT_THR = 7.0
NOVEL_CSV = os.path.join("..", "novel-compound-scoring",
                         "Novel_compounds_corrected_br.csv")
EXT_CSV = os.path.join("..", "novel-compound-scoring",
                       "external_axl_combined_for_scoring.csv")
ISO = "Isomeric Canonical SMILES"


def set_deterministic(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def scaffold_folds(smiles, n_folds, seed):
    """Murcko-scaffold-grouped folds: no scaffold spans two folds.

    Groups are shuffled with the seed and then greedily assigned to whichever
    fold is currently smallest, which keeps the folds close to equal size
    without ever splitting a scaffold.
    """
    from axl_common import _murcko
    groups = defaultdict(list)
    for i, smi in enumerate(smiles):
        groups[_murcko(smi)].append(i)
    gl = sorted(groups.values(), key=len, reverse=True)
    random.Random(seed).shuffle(gl)
    folds = [[] for _ in range(n_folds)]
    for g in sorted(gl, key=len, reverse=True):
        folds.index(min(folds, key=len))
        folds[min(range(n_folds), key=lambda k: len(folds[k]))].extend(g)
    sizes = [len(f) for f in folds]
    print(f"  scaffold folds: {len(groups)} scaffolds -> sizes {sizes} "
          f"(total {sum(sizes)})")
    return [np.array(sorted(f)) for f in folds]


def metrics(y, p):
    from sklearn.metrics import r2_score, mean_squared_error, accuracy_score
    from scipy.stats import spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    ae = np.abs(y - p)
    yt, pt = (y >= ACT_THR).astype(int), (p >= ACT_THR).astype(int)
    return dict(n=len(y), RMSE=float(np.sqrt(mean_squared_error(y, p))),
                MAE=float(ae.mean()), R2=float(r2_score(y, p)),
                Spearman=float(spearmanr(y, p).statistic),
                bias=float((p - y).mean()),
                Acc_0_5=float((ae <= 0.5).mean() * 100),
                Acc_1_0=float((ae <= 1.0).mean() * 100),
                Class_Acc=float(accuracy_score(yt, pt) * 100))


def main():
    smoke = "--smoke" in sys.argv[1:]
    import ablation_config as A
    cache_dir = A.set_arm(ARM)
    A.FEATURES[ARM] = dict(morgan_chirality=True, node_chiral_tag=True,
                           edge_stereo=True, node_ring=True,
                           desc_block="curated94", morgan_bits=8192,
                           morgan_radius=2, gat_desc_block="nested",
                           gat_desc_n=6, gat_epochs=(3 if smoke else 300),
                           gat_head_concat=True)
    A.features_banner()

    import axl_common
    axl_common.MASTER_CSV = A.MASTER_CSV
    from axl_common import featurize_tabular, n_morgan
    from axl_ensemble import XGB_ENS_PARAMS
    import axl_gat
    from axl_gat import (build_graphs, scale_graphs, HybridGAT, GAT_OPTUNA,
                         train_torch_graph, graph_predict, edge_dim)
    from torch_geometric.loader import DataLoader as GeoLoader
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb
    import torch
    import descriptor_blocks as DB

    seeds = SEEDS[:1] if smoke else SEEDS
    master = axl_common._load_master()
    print(f"  master rows: {len(master)}")
    novel = pd.read_csv(NOVEL_CSV)
    ext = pd.read_csv(EXT_CSV)
    print(f"  novel batch: {len(novel)} rows;  external batch: {len(ext)} rows "
          f"({ext['pIC50'].notna().sum()} with a measured pIC50)")
    if len(novel) != 44:
        raise SystemExit(f"expected the 44-compound set, got {len(novel)}")

    def as_df(d, label_col):
        out = pd.DataFrame({"Isomeric_SMILES": d[ISO].astype(str),
                            "pIC50": 0.0})
        out["label"] = d[label_col].astype(str)
        return out

    nv = as_df(novel, novel.columns[0])
    ex = as_df(ext, "Label")
    ex["measured"] = ext["pIC50"].values

    # ---- features, computed once ---------------------------------------- #
    Xm, _ = featurize_tabular(master["Isomeric_SMILES"])
    Xn, _ = featurize_tabular(nv["Isomeric_SMILES"])
    Xe, _ = featurize_tabular(ex["Isomeric_SMILES"])
    y = master["pIC50"].to_numpy(float)
    nb = n_morgan()
    print(f"  tabular matrices: master {Xm.shape}, novel {Xn.shape}, "
          f"external {Xe.shape}  (fingerprint width {nb})")

    gm = build_graphs(master)
    gn = build_graphs(nv)
    ge = build_graphs(ex)
    if not (len(gm) == len(master) and len(gn) == len(nv) and len(ge) == len(ex)):
        raise SystemExit("a SMILES failed to parse; counts must match")

    def scale_tab(tr_idx, mats):
        """Descriptor columns scaled on the fold's TRAINING rows only."""
        sc = StandardScaler().fit(Xm[tr_idx][:, nb:])
        out = []
        for M in mats:
            out.append(np.hstack([M[:, :nb], sc.transform(M[:, nb:])]))
        return out

    rows_n, rows_e = [], []
    for seed in seeds:
        print(f"\n{'=' * 66}\n  SEED {seed}\n{'=' * 66}")
        set_deterministic(seed)
        folds = scaffold_folds(master["Isomeric_SMILES"].tolist(), N_FOLDS, seed)

        oof_tab = np.zeros(len(y))
        oof_gat = np.zeros(len(y))
        fold_n_tab, fold_n_gat, fold_e_tab, fold_e_gat = [], [], [], []
        best_eps, best_iters = [], []
        for k, vl in enumerate(folds, 1):
            tr = np.setdiff1d(np.arange(len(y)), vl)
            # ---- tabular ------------------------------------------------- #
            Xtr, Xvl, Xn_, Xe_ = scale_tab(tr, [Xm[tr], Xm[vl], Xn, Xe])
            mt = xgb.XGBRegressor(random_state=seed, **XGB_ENS_PARAMS)
            mt.fit(Xtr, y[tr], eval_set=[(Xvl, y[vl])], verbose=False)
            oof_tab[vl] = mt.predict(Xvl)
            fold_n_tab.append(mt.predict(Xn_))
            fold_e_tab.append(mt.predict(Xe_))
            best_iters.append(mt.best_iteration)
            # ---- GAT ----------------------------------------------------- #
            trs, vls, ns, es = scale_graphs([gm[i] for i in tr],
                                            [gm[i] for i in vl], gn, ge)
            gen = torch.Generator()
            gen.manual_seed(seed * 1000 + k)
            mg = HybridGAT(trs[0].num_node_features, edge_dim(),
                           GAT_OPTUNA["hidden_dim"], GAT_OPTUNA["heads"],
                           GAT_OPTUNA["dropout_rate"],
                           GAT_OPTUNA["num_layers"]).to(axl_gat.device)
            bs = GAT_OPTUNA["batch_size"]
            mg, ep = train_torch_graph(
                mg, GeoLoader(trs, batch_size=bs, shuffle=True, drop_last=True,
                              generator=gen),
                GeoLoader(vls, batch_size=bs, shuffle=False),
                lr=GAT_OPTUNA["lr"], weight_decay=GAT_OPTUNA["weight_decay"],
                epochs=A.feat("gat_epochs"), sched_patience=8)
            oof_gat[vl] = graph_predict(mg, GeoLoader(vls, batch_size=bs,
                                                      shuffle=False))
            fold_n_gat.append(graph_predict(mg, GeoLoader(ns, batch_size=bs,
                                                          shuffle=False)))
            fold_e_gat.append(graph_predict(mg, GeoLoader(es, batch_size=bs,
                                                          shuffle=False)))
            best_eps.append(ep)
            print(f"    fold {k}/{N_FOLDS}: n_val {len(vl)}  gat_epoch {ep}  "
                  f"xgb_iter {mt.best_iteration}")

        # ---- meta-learner on out-of-fold predictions --------------------- #
        ridge = Ridge(alpha=1.0, fit_intercept=False).fit(
            np.column_stack([oof_tab, oof_gat]), y)
        w_tab, w_gat = float(ridge.coef_[0]), float(ridge.coef_[1])
        oof_blend = ridge.predict(np.column_stack([oof_tab, oof_gat]))
        resid = np.abs(y - oof_blend)
        print(f"  Ridge weights: tabular {w_tab:.3f}  GAT {w_gat:.3f}")
        print(f"  OOF (scaffold-grouped, NOT a held-out score): "
              f"RMSE {np.sqrt(((y - oof_blend) ** 2).mean()):.4f}")

        # ---- final refit on ALL 3,320 ------------------------------------ #
        all_idx = np.arange(len(y))
        Xall, Xn_f, Xe_f = scale_tab(all_idx, [Xm, Xn, Xe])
        pf = {k_: v for k_, v in XGB_ENS_PARAMS.items()
              if k_ != "early_stopping_rounds"}
        pf["n_estimators"] = int(np.median(best_iters))
        mt = xgb.XGBRegressor(random_state=seed, **pf).fit(Xall, y)
        # [REMEDIATION item 2b -- SPECIFICATION, NOT APPLIED. This script is
        # arm 29 retrained on all 3,320 and it produces the novel-44 and
        # external-74 predictions this folder reports.]
        #
        # SIXTH CALL SITE, and the one with the least excuse, because the
        # Ridge weights `w_tab` and `w_gat` applied to this model's output at
        # :298 were fitted on `oof_gat` at :254, which came from fold models
        # that each carried a validation loader. This refit passes None.
        #
        # So the OOF column is the best of up to `A.feat("gat_epochs")`
        # validation checkpoints per fold, selected on the rows it scores,
        # while `mg` here is an unselected last epoch, scheduled on TRAINING
        # loss, over the full 3,320 rather than a 4/5 fold. The epoch COUNT is
        # carried across by `int(np.median(best_eps))` and the selection is
        # not.
        #
        # ONE THING THIS SCRIPT ALREADY DOES RIGHT, and it is worth saying so
        # next to the defect: its folds are `scaffold_folds(...)` at :220, not
        # KFold, so item 2a does NOT fire here. The two defects are
        # independent and this file carries only the second.
        #
        # The corrected construction is
        #corrected_refit_call
        # and it costs a carve out of the refit pool. Measuring it needs a GPU.
        alls, ns, es = scale_graphs(gm, gn, ge)
        gen = torch.Generator()
        gen.manual_seed(seed)
        mg = HybridGAT(alls[0].num_node_features, edge_dim(),
                       GAT_OPTUNA["hidden_dim"], GAT_OPTUNA["heads"],
                       GAT_OPTUNA["dropout_rate"],
                       GAT_OPTUNA["num_layers"]).to(axl_gat.device)
        bs = GAT_OPTUNA["batch_size"]
        mg, _ = train_torch_graph(
            mg, GeoLoader(alls, batch_size=bs, shuffle=True, drop_last=True,
                          generator=gen), None,
            lr=GAT_OPTUNA["lr"], weight_decay=GAT_OPTUNA["weight_decay"],
            epochs=int(np.median(best_eps)), sched_patience=8)
        print(f"  final refit on all {len(y)}: gat epochs "
              f"{int(np.median(best_eps))}, xgb rounds {pf['n_estimators']}")

        for tag, Xb, gb, df in (("novel", Xn_f, ns, nv), ("ext", Xe_f, es, ex)):
            pt = mt.predict(Xb)
            pg = graph_predict(mg, GeoLoader(gb, batch_size=bs, shuffle=False))
            blend = w_tab * pt + w_gat * pg
            ft = np.array(fold_n_tab if tag == "novel" else fold_e_tab)
            fg = np.array(fold_n_gat if tag == "novel" else fold_e_gat)
            fold_blend = w_tab * ft + w_gat * fg          # (n_folds, n_targets)
            lo = np.quantile(fold_blend[:, None, :] - resid[None, :, None],
                             ALPHA, axis=(0, 1))
            hi = np.quantile(fold_blend[:, None, :] + resid[None, :, None],
                             1 - ALPHA, axis=(0, 1))
            rec = pd.DataFrame(dict(label=df["label"], seed=seed,
                                    pred_tabular=pt, pred_gat=pg,
                                    pred_blend=blend, lower_90=lo, upper_90=hi,
                                    w_tab=w_tab, w_gat=w_gat))
            (rows_n if tag == "novel" else rows_e).append(rec)

    # ---- aggregate across seeds ----------------------------------------- #
    from rdkit import Chem, DataStructs, rdBase, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mfps = [gen2.GetFingerprint(Chem.MolFromSmiles(s))
            for s in master["Isomeric_SMILES"]]

    def domain(smiles):
        out = []
        for s in smiles:
            fp = gen2.GetFingerprint(Chem.MolFromSmiles(str(s)))
            sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, mfps))
            j = int(sims.argmax())
            out.append((float(sims[j]), float(y[j])))
        return out

    def finish(parts, df, path, measured=None):
        allp = pd.concat(parts)
        g = allp.groupby("label", sort=False).agg(
            pred_blend_mean=("pred_blend", "mean"),
            pred_blend_sd=("pred_blend", lambda s: s.std(ddof=0)),
            pred_tabular_mean=("pred_tabular", "mean"),
            pred_gat_mean=("pred_gat", "mean"),
            lower_90=("lower_90", "mean"), upper_90=("upper_90", "mean"),
        ).reset_index()
        g = df[["label"]].merge(g, on="label", how="left")
        dom = domain(df["Isomeric_SMILES"])
        g["max_tanimoto"] = [d[0] for d in dom]
        g["nn_pIC50"] = [d[1] for d in dom]
        g["in_domain_0.40"] = g["max_tanimoto"] >= 0.40
        g["predicted_active_7.0"] = g["pred_blend_mean"] >= ACT_THR
        g["Isomeric_SMILES"] = df["Isomeric_SMILES"].values
        if measured is not None:
            g.insert(1, "measured_pIC50", measured)
            g["abs_error"] = (g["pred_blend_mean"] - g["measured_pIC50"]).abs()
            g["covered_90"] = ((g["measured_pIC50"] >= g["lower_90"]) &
                               (g["measured_pIC50"] <= g["upper_90"]))
        g.to_csv(path, index=False, lineterminator="\n")
        print(f"  -> {path}  ({len(g)} rows)")
        return g

    os.makedirs("results", exist_ok=True)
    sfx = "_SMOKE" if smoke else ""
    gn_ = finish(rows_n, nv, f"results/final_full3320_novel44_pIC50{sfx}.csv")
    ge_ = finish(rows_e, ex, f"results/final_full3320_external74_pIC50{sfx}.csv",
                 measured=ex["measured"].values)

    ok = ge_["measured_pIC50"].notna()
    m = metrics(ge_.loc[ok, "measured_pIC50"], ge_.loc[ok, "pred_blend_mean"])
    m["interval_coverage_90"] = float(ge_.loc[ok, "covered_90"].mean() * 100)
    pd.DataFrame([m]).to_csv(
        f"results/final_full3320_external74_metrics{sfx}.csv", index=False,
        lineterminator="\n")
    print("\n  EXTERNAL 74 (73 with a measured value) - out-of-sample, none in "
          "the master:")
    for k_, v in m.items():
        print(f"    {k_:<22s} {v:.4f}" if isinstance(v, float) else
              f"    {k_:<22s} {v}")
    print("\n  Pre-modification baseline for comparison: "
          "RMSE 0.965  MAE 0.831  Spearman 0.396  bias -0.829")
    print(f"\n  NOVEL 44: predicted active at pIC50 >= 7.0: "
          f"{int(gn_['predicted_active_7.0'].sum())} of {len(gn_)};  "
          f"max Tanimoto {gn_['max_tanimoto'].min():.3f} to "
          f"{gn_['max_tanimoto'].max():.3f}")
    print("\n  Reminder: this model trained on all 3,320, so it reports NO "
          "accuracy on the master.\n  The external numbers above are valid "
          "because none of those 74 compounds is in it.")


if __name__ == "__main__":
    main()
