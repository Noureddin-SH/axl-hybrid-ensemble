"""The six-partition models. Every held-out metric in the article comes from here.

Three seeds across two partitioning regimes, 80/10/10, on the 3,797-compound
expanded master, with both branches starting from the pan-kinase pre-trained
encoder. Six models, each evaluated once on the compounds it holds out; every
held-out figure in the article is the mean over those six.

04_prediction_model.py fits the other half of the protocol and reports no
accuracy figure at all, because its test rows are inside its training set.

Nothing is configured here. pf_config supplies all of it:

  features    2,048-bit Morgan at radius 2 with chirality, plus the curated
              94-descriptor block
  tabular     the tuned XGBoost parameters, accepted on four of four unseen
              splits
  graph       the tuned GATv2 parameters, warm-started from the pre-trained
              encoder at a differential learning rate of 0.847
  encoder     pre-trained on 262,444 compounds, IC50 only, so its supervision
              was pIC50 and nothing else
  master      the 3,797. These are NEW partitions: test-split numbers from
              this run are not comparable with the first stage's. Compare
              across stages on the two external sets only
  blend       the fixed 50-50 blend is the model; the ridge is fitted and
              reported beside it

Five guards, each of which fails the run rather than warning, and each of
which exists because its absence has cost this project time:

  1  encoder compatibility: 36 node and 10 edge features, asserted at load
  2  encoder actually loaded: strict=True, and the weights must change
  3  branch label alignment: the graph branch's labels are compared against
     the tabular ones immediately before the ridge is fitted, with a length
     check first. Comparing fold indices proves nothing, because both
     branches build them the same way by construction
  4  extra features aligned by structure, never by row position
  5  no test data anywhere near early stopping

Outputs
  results/finetune_metrics.csv           per model and regime, mean and
                                         population standard deviation
  results/finetune_per_seed.csv          every seed, every metric
  results/finetune_blend_weights.csv     ridge weights and the 50-50 control
  results/finetune_test_predictions.csv  per compound, per seed, per regime
  checkpoints/ft_<regime>_<seed>_fold<k>_gat.pt and _xgb.json
  figures/<model>_<regime>.png
"""
import argparse
import os
import sys
import time

os.environ.setdefault("ABL_ARM", "pretrained")

import numpy as np
import pandas as pd

import pf_config as C

ARM = "pretrained"


def load_extra_features():
    """emb512 + kinome452, keyed by canonical SMILES. Joined by SMILES, NEVER by
    row position: the corpus, the master and the novel sets are in different
    orders and a positional join would silently pair the wrong molecules."""
    p = os.path.join(C.CACHE_DIR, "pretrain_features.npz")
    if not os.path.exists(p):
        sys.exit(f"missing {p}; run 02b_embed.py first")
    z = np.load(p, allow_pickle=True)
    smi = [str(s) for s in z["smiles"]]
    blocks, names = [], []
    if C.XGB_EXTRA_FEATURES["use_emb512"]:
        blocks.append(z["emb"])
        names += [f"emb_{i}" for i in range(z["emb"].shape[1])]
    if C.XGB_EXTRA_FEATURES["use_kinome452"]:
        blocks.append(z["prof"])
        names += [f"kin_{i}" for i in range(z["prof"].shape[1])]
    if not blocks:
        # Both flags off: the tabular branch is arm 29 exactly. Measured
        # by 06_tabular_probe.py as the best of four configurations.
        # np.concatenate([]) would raise, so return empty and let the caller
        # skip the join entirely.
        return {}, []
    mat = np.concatenate(blocks, axis=1).astype(np.float32)
    return {s: mat[i] for i, s in enumerate(smi)}, names


def extra_for(smiles_list, table, width):
    """Rows for these SMILES, zero-filled if absent, with a count printed.
    Zero-fill matches featurize_tabular's behaviour for an unparseable SMILES."""
    out = np.zeros((len(smiles_list), width), dtype=np.float32)
    miss = 0
    for i, s in enumerate(smiles_list):
        v = table.get(str(s))
        if v is None:
            miss += 1
        else:
            out[i] = v
    if miss:
        print(f"      WARNING: {miss}/{len(smiles_list)} compounds had no "
              f"pre-training features and were zero-filled")
    return out, miss


def fit_tabular(Xf, Xt, y_full, seed, morgan_bits, n_splits, params,
                KFold, StandardScaler, xgb, np):
    """Byte-for-byte the logic of ablation-experiment/21_run_arm_stacked.py's
    fit_tabular, which is what produced the arm 29 baseline we compare against.

    THREE THINGS THAT MATTER, and getting any of them wrong silently changes the
    number by ~0.016 R2:
      1. ONLY the descriptor block is scaled. The Morgan bits are binary and
         stay raw; standardizing them changes how XGBoost splits.
      2. The test matrix is re-scaled against EACH fold's training rows.
      3. The reported test prediction comes from a FINAL refit on all of `full`
         at n_estimators = median(best_iteration), NOT from averaging the five
         fold models.
    """
    def scale(A_, B_):
        sc = StandardScaler().fit(A_[:, morgan_bits:])
        return (np.hstack([A_[:, :morgan_bits], sc.transform(A_[:, morgan_bits:])]),
                np.hstack([B_[:, :morgan_bits], sc.transform(B_[:, morgan_bits:])]))

    oof = np.zeros(len(y_full))
    fold_test = np.zeros((n_splits, Xt.shape[0]))
    best_iters = []
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (tri, vli) in enumerate(kf.split(np.arange(len(y_full)))):
        # NESTED EARLY STOPPING (defect 11). This previously
        # fitted with eval_set=[(Xvl, y[vli])] and then wrote oof[vli] =
        # predict(Xvl): the model chose its stopping point by looking at the
        # rows it was about to be graded on. Measured cost: +0.0143 OOF
        # inflation for -0.0014 test R2, so it barely touched generalization
        # but badly skewed anything FITTED on OOF - the Ridge weights and the
        # CV+ residuals. The stopping rows now come from the fold's own
        # training set. the project notes,.
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(tri))
        n_es = max(int(0.12 * len(tri)), 50)
        es_i, in_i = tri[perm[:n_es]], tri[perm[n_es:]]
        Xin, Xes = scale(Xf[in_i], Xf[es_i])
        _, Xvl = scale(Xf[in_i], Xf[vli])
        _, Xte = scale(Xf[in_i], Xt)
        m = xgb.XGBRegressor(random_state=seed, **params)
        m.fit(Xin, y_full[in_i], eval_set=[(Xes, y_full[es_i])], verbose=False)
        oof[vli] = m.predict(Xvl)
        fold_test[k] = m.predict(Xte)
        best_iters.append(m.best_iteration)
    med = int(np.median(best_iters))
    pf = {k: v for k, v in params.items() if k != "early_stopping_rounds"}
    pf["n_estimators"] = med
    Xf2, Xt2 = scale(Xf, Xt)
    final = xgb.XGBRegressor(random_state=seed, **pf).fit(Xf2, y_full)
    return oof, fold_test, final.predict(Xt2), med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="1 seed, 1 regime, 3 GAT epochs")
    args = ap.parse_args()

    C.banner("phase 2 :: fine-tune (VALIDATION MODEL)")
    import ablation_config as A
    A.set_arm(ARM)
    # SEARCH_FEATURES: 2,048 Morgan bits plus the curated
    # 94, our decision and the width every accepted tuned parameter
    # was searched at. This file previously used ARM29_FEATURES (8,192 bits),
    # which `36_config_vs_trainsize.py` measured as the cause of the
    # external-ranking collapse (Spearman 0.16 at 8,192 against 0.31 at 2,048).
    # The pre-2026-09-21 behaviour is preserved in
    # 03_finetune_ARCHIVED_20260920.py.
    A.FEATURES[ARM] = dict(C.SEARCH_FEATURES)
    if args.smoke:
        A.FEATURES[ARM]["gat_epochs"] = 3
    A.features_banner()

    # ---- TUNED PARAMETERS,. Loaded, never hand-typed. -----------
    # Both loaders carry a held-out veto: if a search result on disk did not
    # beat the incumbent on a partition it never saw, the loader returns None
    # and this run stops rather than silently using a worse configuration.
    # XGBoost was accepted on 4 of 4 unseen splits (mean -0.0118) and GATv2 on
    # 4 of 4 (mean -0.0229). the project notes,.
    TUNED_XGB, _why_x = C.load_tuned_xgb()
    TUNED_GAT, _why_g = C.load_tuned_gat()
    if TUNED_XGB is None or TUNED_GAT is None:
        raise SystemExit(f"  STOP: tabular {_why_x}; graph {_why_g}")
    TUNED_GAT = dict(TUNED_GAT)
    TUNED_GAT.setdefault("hidden_dim", 256)
    TUNED_GAT.setdefault("heads", 8)
    TUNED_GAT.setdefault("num_layers", 3)
    # enc_lr_mult 0.847 replaces the hand-set 0.05 in C.FINETUNE, which was
    # borrowed from Liu2026FerrGAT, froze the encoder nearly solid and is why
    # the pan-kinase run looked negative.
    HEAD_LR = float(TUNED_GAT["lr"])
    ENC_LR = HEAD_LR * float(TUNED_GAT["enc_lr_mult"])
    print(f"  tuned tabular : {_why_x}")
    print(f"  tuned graph   : {_why_g}")
    print(f"  head lr {HEAD_LR:.6g} | encoder lr {ENC_LR:.6g} "
          f"(mult {TUNED_GAT['enc_lr_mult']:.4f}, NOT the hand-set 0.05)")

    import torch
    from torch_geometric.loader import DataLoader as GeoLoader
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb

    import axl_common
    # THE 3,797 EXPANDED MASTER. The locked 3,320 stays
    # byte-unchanged on disk; this only points the loader at the larger file.
    # NOTE: this creates NEW partitions, so test-split numbers from this run do
    # NOT compare with the paper's or with anything measured before
    #. Compare across runs using the 74 and the 44 only.
    # the project notes, "Splits".
    # C.RUN_MASTER_CSV is C.MASTER_EXPANDED_CSV, read through the single name
    # every stage in the chain uses, so the master cannot be changed in one
    # stage and not another (). Trap 1: this must be set on
    # axl_common, which is where _load_master reads it. A bare local
    # assignment would do nothing.
    axl_common.MASTER_CSV = C.RUN_MASTER_CSV
    from axl_common import (compute_metrics, record_result, get_split,
                            featurize_tabular, plot_model_panels)
    import axl_common as from_axl
    # XGB_ENS_PARAMS and GAT_OPTUNA are NOT imported, deliberately,.
    # They are the pre-tuning incumbents and nothing here may reach them: the
    # accepted parameters come from C.load_tuned_xgb() and C.load_tuned_gat(),
    # which refuse to return anything that failed its held-out check. An unused
    # import of the old names is an invitation to reuse them by autocomplete.
    from axl_gat import (build_graphs, scale_graphs, HybridGAT,
                         train_torch_graph, graph_predict, edge_dim)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {dev}")

    # ---------------- guard 1 + 2: the encoder ------------------------------
    enc_p = os.path.join(C.CKPT_DIR, "encoder_pretrained.pt")
    if not os.path.exists(enc_p):
        sys.exit(f"missing {enc_p}; run 02_pretrain.py first")
    enc = torch.load(enc_p, map_location="cpu", weights_only=False)
    C.assert_encoder_compatible(enc["node_dim"], enc["edge_dim"], where="03_finetune")
    # Compare the GRAPH switches only. This used to compare
    # the whole feature dict against ARM29_FEATURES, which would now reject a
    # valid encoder: SEARCH_FEATURES differs from ARM29_FEATURES only in
    # morgan_bits, and Morgan width does not touch a graph. An encoder is
    # compatible iff the node and edge featurization match.
    _enc_feat = enc.get("features") or enc.get("arm29_features") or {}
    if C.graph_features(_enc_feat) != C.graph_features(C.SEARCH_FEATURES):
        sys.exit("the encoder was pre-trained under different GRAPH feature "
                 "switches and must not be used.\n"
                 f"  encoder: {C.graph_features(_enc_feat)}\n"
                 f"  wanted : {C.graph_features(C.SEARCH_FEATURES)}")
    print(f"  encoder: epoch {enc['epoch']}, pre-train val_rmse {enc['val_rmse']:.4f}")

    extra_tbl, extra_names = load_extra_features()
    n_extra = len(extra_names)
    print(f"  extra tabular features: {n_extra:,} "
          f"({'emb512 ' if C.XGB_EXTRA_FEATURES['use_emb512'] else ''}"
          f"{'kinome452' if C.XGB_EXTRA_FEATURES['use_kinome452'] else ''})")

    seeds = C.SEEDS[:1] if args.smoke else C.SEEDS
    regimes = C.REGIMES[:1] if args.smoke else C.REGIMES

    per_seed, blend_rows, pred_rows = [], [], []
    panel = {}

    for regime in regimes:
        m_tab, m_gat, m_hero, m_5050 = [], [], [], []
        for seed in seeds:
            t0 = time.time()
            print(f"\n  === {regime} / seed {seed} ===", flush=True)
            axl_common.set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va], ignore_index=True)
            y_full = full["pIC50"].to_numpy(float)
            y_test = te["pIC50"].to_numpy(float)
            print(f"    train+val {len(full)} | test {len(te)}")

            # ---------------- tabular branch ------------------------------
            # featurize_tabular returns (X, names). Unpacking matters: the
            # tuple would hstack into nonsense.
            Xf_base, feat_names = featurize_tabular(full["Isomeric_SMILES"])
            Xt_base, _ = featurize_tabular(te["Isomeric_SMILES"])
            if n_extra:
                Ef, n_miss_full = extra_for(full["Isomeric_SMILES"], extra_tbl, n_extra)
                Et, n_miss_test = extra_for(te["Isomeric_SMILES"], extra_tbl, n_extra)
            else:
                Ef = np.zeros((len(full), 0), dtype=np.float32)
                Et = np.zeros((len(te), 0), dtype=np.float32)
                n_miss_full = n_miss_test = 0
            if n_miss_full or n_miss_test:
                sys.exit(f"guard 4 FAILED: {n_miss_full} train and {n_miss_test} "
                         f"test compounds have no pre-training features. Every "
                         f"master compound must be in 02b_embed.py's output; a "
                         f"zero-filled row is a silently wrong molecule.")
            Xf = np.hstack([Xf_base, Ef]).astype(np.float32)
            Xt = np.hstack([Xt_base, Et]).astype(np.float32)
            print(f"    tabular matrix: {Xf_base.shape[1]:,} arm29 + {n_extra:,} "
                  f"pre-train = {Xf.shape[1]:,} features")

            oof_tab, fold_test_tab, test_tab_m, med_tab = fit_tabular(
                Xf, Xt, y_full, seed, from_axl.n_morgan(), C.N_FOLDS,
                TUNED_XGB, KFold, StandardScaler, xgb, np)
            np.save(os.path.join(C.CKPT_DIR,
                                 f"ft_{regime}_{seed}_tab_foldtest.npy"),
                    fold_test_tab)      # arm-8 lesson: keep per-fold test preds
            print(f"    tabular median best_iteration: {med_tab}")

            # ---------------- GAT branch, warm-started --------------------
            g_full = build_graphs(full)
            g_test = build_graphs(te)
            oof_gat = np.zeros(len(g_full))
            test_gat = np.zeros((C.N_FOLDS, len(g_test)))
            fold_epochs = []          # median feeds the prediction model refit
            # The GAT branch builds its own KFold. It MUST use the same
            # arguments as the tabular branch inside fit_tabular -- same
            # n_splits, shuffle=True, random_state=seed, over an arange of the
            # same length -- so the two branches' folds match by construction.
            #: the fold indices are never compared directly,
            # only the labels are, so a mismatch here would corrupt the Ridge
            # silently.
            kf = KFold(C.N_FOLDS, shuffle=True, random_state=seed)
            y_graph = np.array([float(g.y) for g in g_full])
            for k, (itr, iva) in enumerate(kf.split(np.arange(len(g_full)))):
                # NESTED EARLY STOPPING ON THE GRAPH BRANCH TOO, fixed
                #. Defect 11 applies to BOTH branches: this loop
                # used to pass `gva` as train_torch_graph's val_loader, which
                # keeps the best-val checkpoint, and then wrote
                # oof_gat[iva] = predict(gva). The model chose its stopping
                # epoch on the very rows it was about to be scored on. The
                # tabular half was fixed earlier the same day; this is the
                # other half. The stopping set is carved from the fold's own
                # training rows, matching 08_optuna_gat.py's train_fold.
                rng_g = np.random.RandomState(seed)
                perm_g = rng_g.permutation(len(itr))
                n_es_g = max(int(0.12 * len(itr)), 40)
                i_es, i_in = itr[perm_g[:n_es_g]], itr[perm_g[n_es_g:]]
                g_in = [g_full[i] for i in i_in]
                g_es = [g_full[i] for i in i_es]
                gva = [g_full[i] for i in iva]
                # scaler fitted on the inner-train rows ONLY
                g_in, g_es, gva, gte = scale_graphs(g_in, g_es, gva, g_test)
                gtr = g_in
                model = HybridGAT(g_full[0].x.shape[1], edge_dim(),
                                  TUNED_GAT["hidden_dim"], TUNED_GAT["heads"],
                                  TUNED_GAT["dropout"],
                                  TUNED_GAT["num_layers"]).to(dev)
                # Snapshot on CPU: the model is already on the GPU, and
                # torch.equal refuses to compare across devices.
                before = {n: p.detach().cpu().clone()
                          for n, p in model.gat_layers.named_parameters()}
                model.gat_layers.load_state_dict(enc["gat_layers"], strict=True)
                if all(torch.equal(before[n], p.detach().cpu())
                       for n, p in model.gat_layers.named_parameters()):
                    sys.exit("guard 2 FAILED: loading the encoder changed no "
                             "weight. The run would measure nothing.")
                # differential LR: warm encoder, fresh everything else
                enc_ids = {id(p) for p in model.gat_layers.parameters()}
                groups = [
                    {"params": list(model.gat_layers.parameters()),
                     "lr": ENC_LR},
                    {"params": [p for p in model.parameters()
                                if id(p) not in enc_ids],
                     "lr": HEAD_LR},
                ]
                opt = torch.optim.AdamW(groups,
                                        weight_decay=TUNED_GAT["weight_decay"])
                ep = A.feat("gat_epochs") or 300
                model, best_ep = train_torch_graph(
                    model,
                    GeoLoader(gtr, batch_size=TUNED_GAT["batch_size"], shuffle=True),
                    # g_es, NOT gva: the stopping set must never be the scored
                    # fold. See the nested-early-stopping note above.
                    GeoLoader(g_es, batch_size=TUNED_GAT["batch_size"]),
                    epochs=ep, optimizer=opt)
                fold_epochs.append(best_ep)
                oof_gat[iva] = graph_predict(
                    model, GeoLoader(gva, batch_size=TUNED_GAT["batch_size"]))
                test_gat[k] = graph_predict(
                    model, GeoLoader(gte, batch_size=TUNED_GAT["batch_size"]))
                C.atomic_save({"model": model.state_dict(), "fold": k,
                               "regime": regime, "seed": seed,
                               "features": dict(C.SEARCH_FEATURES),
                               "best_epoch": int(best_ep)},
                              os.path.join(C.CKPT_DIR,
                                           f"ft_{regime}_{seed}_fold{k}_gat.pt"),
                              torch_mod=torch)
            # ---- DEFECT 10 FIX, -------------------------------
            # The GAT test prediction must come from a SINGLE MODEL REFIT ON
            # ALL of train+val at median(best_epoch), exactly as
            # axl_ensemble.gat_oof_and_final does and exactly as fit_tabular
            # does for the tabular branch.
            #
            # This block previously used test_gat.mean(0), the average of the
            # five fold models. That is a DIFFERENT ESTIMATOR from arm 29's,
            # so every graph-branch and stacked delta measured against arm 29
            #  was confounded: it mixed the encoder's effect with
            # the estimator's. The per-fold test predictions are still kept
            # (arm 8 lesson), they are simply no longer what is reported.
            med_ep = int(np.median(fold_epochs))
            gfull_s, gtest_s = scale_graphs(g_full, g_test)
            final_gat = HybridGAT(g_full[0].x.shape[1], edge_dim(),
                                  TUNED_GAT["hidden_dim"], TUNED_GAT["heads"],
                                  TUNED_GAT["dropout"],
                                  TUNED_GAT["num_layers"]).to(dev)
            final_gat.gat_layers.load_state_dict(enc["gat_layers"], strict=True)
            f_eids = {id(p) for p in final_gat.gat_layers.parameters()}
            f_opt = torch.optim.AdamW(
                [{"params": list(final_gat.gat_layers.parameters()),
                  "lr": ENC_LR},
                 {"params": [p for p in final_gat.parameters()
                             if id(p) not in f_eids],
                  "lr": HEAD_LR}],
                weight_decay=TUNED_GAT["weight_decay"])
            # [REMEDIATION item 2b -- SPECIFICATION, NOT APPLIED.
            # pretrain-finetune/ is FROZEN: it produced the paper's three
            # reported configurations.]
            #
            # A SIXTH INSTANCE, FOUND BY CALL-SITE CENSUS. The
            # remediation plan recorded five; this one was not among them, and
            # it is in the folder that produced the three reported
            # configurations.
            #
            # The existing comment "no val loader: fixed epochs" states the
            # mechanism and not its consequence. With `val_loader=None`
            # (axl_gat.py:195-214) the scheduler follows TRAINING loss,
            # `best_state` stays None so the LAST epoch's weights are returned
            # with no checkpoint selection, and the pool is all of `gfull_s`.
            # The fold models above were selected on their own validation
            # folds, and the Ridge at :204 is fitted on their out-of-fold
            # column. So the blend is calibrated on a selected estimator and
            # applied to an unselected one.
            #
            # The corrected construction carves a validation fraction out of
            # `gfull_s` and passes it here, making `med_ep` a ceiling rather
            # than a target. That is a GPU run, which is why this is a
            # specification: see
            #
            # WHAT IT DOES NOT TOUCH: the held-out test metrics are computed
            # from `test_gat_m` below, which comes from THIS refit, so they are
            # the refit's own numbers and are internally consistent. What the
            # mismatch affects is the BLEND: weights fitted on the OOF column
            # applied to this model's predictions.
            final_gat, _ = train_torch_graph(       # no val loader: fixed epochs
                final_gat,
                GeoLoader(gfull_s, batch_size=TUNED_GAT["batch_size"], shuffle=True),
                None, epochs=med_ep, optimizer=f_opt)
            test_gat_m = graph_predict(
                final_gat, GeoLoader(gtest_s, batch_size=TUNED_GAT["batch_size"]))
            np.save(os.path.join(C.CKPT_DIR,
                                 f"ft_{regime}_{seed}_gat_foldtest.npy"), test_gat)
            C.atomic_save({"model": final_gat.state_dict(), "epochs": med_ep,
                           "regime": regime, "seed": seed},
                          os.path.join(C.CKPT_DIR,
                                       f"ft_{regime}_{seed}_gat_final.pt"),
                          torch_mod=torch)
            print(f"    GAT refit on all {len(g_full)} at median epoch {med_ep} "
                  f"(matches arm 29's estimator)")

            # ------------- guard 3: label alignment, -----
            if len(y_graph) != len(y_full):
                sys.exit(f"guard 3 FAILED: GAT branch has {len(y_graph)} rows, "
                         f"tabular has {len(y_full)}. A SMILES was dropped by "
                         f"build_graphs and zero-filled by featurize_tabular; "
                         f"every row after it is paired with the wrong "
                         f"compound. Do not trust anything downstream.")
            if not np.allclose(y_graph, y_full, atol=1e-8):
                bad = int((~np.isclose(y_graph, y_full)).sum())
                sys.exit(f"guard 3 FAILED: {bad} labels differ between the GAT "
                         f"and tabular branches. The branches describe "
                         f"different rows.")

            # ---------------- Ridge, and the 50-50 control ----------------
            meta = Ridge(alpha=1.0, fit_intercept=False).fit(
                np.column_stack([oof_tab, oof_gat]), y_full)
            w = meta.coef_
            hero = meta.predict(np.column_stack([test_tab_m, test_gat_m]))
            fifty = 0.5 * test_tab_m + 0.5 * test_gat_m

            mt = compute_metrics(y_test, test_tab_m)
            mg = compute_metrics(y_test, test_gat_m)
            mh = compute_metrics(y_test, hero)
            m5 = compute_metrics(y_test, fifty)
            m_tab.append(mt); m_gat.append(mg); m_hero.append(mh); m_5050.append(m5)

            for nm, mm in (("Tabular_XGB_pretrainfeat", mt), ("GAT_pretrained", mg),
                           ("Hero_stacked", mh), ("Hero_5050", m5)):
                per_seed.append(dict(model=nm, regime=regime, seed=seed, **mm))
            blend_rows.append(dict(regime=regime, seed=seed,
                                   w_tabular=float(w[0]), w_gat=float(w[1]),
                                   w_sum=float(w.sum()),
                                   median_gat_epochs=int(np.median(fold_epochs))))
            pred_rows.append(pd.DataFrame({
                "regime": regime, "seed": seed,
                "smiles": te["Isomeric_SMILES"].to_numpy(),
                "y_true": y_test, "pred_tabular": test_tab_m,
                "pred_gat": test_gat_m, "pred_stacked": hero,
                "pred_5050": fifty}))
            panel.setdefault((regime,), (y_test, hero,
                                         {"XGBoost": float(w[0]),
                                          "GAT": float(w[1])}))

            print(f"    tabular  R2={mt['R2']:.4f} RMSE={mt['RMSE']:.4f}")
            print(f"    GAT      R2={mg['R2']:.4f} RMSE={mg['RMSE']:.4f}")
            print(f"    stacked  R2={mh['R2']:.4f} RMSE={mh['RMSE']:.4f} "
                  f"| weights tab={w[0]:.3f} gat={w[1]:.3f}")
            print(f"    50-50    R2={m5['R2']:.4f} RMSE={m5['RMSE']:.4f}")
            print(f"    seed took {(time.time()-t0)/60:.1f} min", flush=True)

        record_result("Tabular_XGB_pretrainfeat", regime, m_tab)
        record_result("GAT_pretrained", regime, m_gat)
        record_result("Hero_stacked", regime, m_hero)
        record_result("Hero_5050", regime, m_5050)
        yt, yp, ww = panel[(regime,)]
        plot_model_panels(yt, yp, "Hero_stacked", regime, weights=ww)

    ps = pd.DataFrame(per_seed)
    ps.to_csv(os.path.join(C.RESULTS_DIR, "finetune_per_seed.csv"), index=False)
    pd.DataFrame(blend_rows).to_csv(
        os.path.join(C.RESULTS_DIR, "finetune_blend_weights.csv"), index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(
        os.path.join(C.RESULTS_DIR, "finetune_test_predictions.csv"), index=False)

    agg = (ps.groupby(["model", "regime"])
             .agg(["mean", lambda s: np.nanstd(s, ddof=0)]))
    agg.to_csv(os.path.join(C.RESULTS_DIR, "finetune_metrics.csv"))
    C.write_manifest("finetune", extra={
        "seeds": seeds, "regimes": regimes, "n_extra_features": n_extra,
        "encoder_epoch": int(enc["epoch"])})

    print("\n" + "-" * 78)
    for regime in regimes:
        for nm in ("Tabular_XGB_pretrainfeat", "GAT_pretrained",
                   "Hero_stacked", "Hero_5050"):
            s = ps[(ps.model == nm) & (ps.regime == regime)]
            if len(s):
                print(f"  {regime:<9} {nm:<26} R2 {s.R2.mean():.4f} "
                      f"+/-{np.nanstd(s.R2, ddof=0):.4f}  "
                      f"RMSE {s.RMSE.mean():.4f}")
    print("-" * 78, flush=True)


if __name__ == "__main__":
    sys.exit(main())
