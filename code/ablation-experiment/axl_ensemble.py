"""
================================================================================
axl_ensemble.py  --  shared 5-fold parallel-stacking machinery (GAT + tabular)
================================================================================
Imports axl_gat (hence axl_common). Keep all three helpers in the folder.

Builds the three parallel-stacked rows of the report from the latest ensemble
recipe in notebooka3b4 cell 73:
  * GAT branch (GATv2, Optuna config) -> 5-fold OUT-OF-FOLD preds on train+val,
    plus a final GAT on the full train+val (median best-epoch). Computed ONCE
    per split/seed and cached, then REUSED by both the XGBoost and SVR
    ensembles -- this is the single most expensive piece, so sharing it is what
    makes the roster affordable. IN THIS FOLDER the cache lives in
    cache/<arm>/gat_ensemble_*.npz and carries a signature: arms differ in
    featurization, so they must not share cache files. See ablation_config.py.
  * Tabular branch (XGBoost or SVR) -> matching 5-fold OOF + final-on-full preds.
  * Ridge(alpha=1, fit_intercept=False) meta-learner stacks [tabular, GAT] OOF
    preds; the learned coefficients are the blend weights (hero "5-fold stacked").
    A fixed 0.5/0.5 blend gives the "50-50" row.

Faithfulness notes (deliberate, minor):
  * Per-fold descriptor scaling is used for BOTH branches (the GAT+SVR notebook
    scaled on full-train; per-fold is the leakage-safe choice and matches the
    hero XGB notebook).
  * Ridge uses fit_intercept=False for both branches (matches the hero notebook),
    so stacking is a pure non-negative-ish weighted blend with no bias term.
================================================================================
"""
from axl_gat import *
import ablation_config as _A      # underscore names do not survive `import *`
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import xgboost as xgb

N_SPLITS = 5

# ensemble XGB config (notebooka3b4 cell 73; intentionally NOT the standalone XGB)
XGB_ENS_PARAMS = dict(
    n_estimators=2000, learning_rate=0.016, max_depth=10,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
    reg_alpha=8.65e-07, reg_lambda=5.7894430850925405, gamma=0.025,
    tree_method="hist", eval_metric="mae", early_stopping_rounds=20,
    n_jobs=-1, verbosity=0,
)
# ensemble SVR config (Optuna; Hybrid_gat_svr_5fold)
SVR_ENS_KW = dict(kernel="rbf", C=3.6866300392405655,
                  epsilon=0.0181224844400594, gamma="scale")


def _morgan_desc(df):
    """-> (Morgan bits [n,2048], raw descriptors [n,6]) for per-fold scaling."""
    X, _ = featurize_tabular(df["Isomeric_SMILES"])
    return X[:, :MORGAN_BITS], X[:, MORGAN_BITS:]


# --------------------------------------------------------------------------- #
#  GAT branch: 5-fold OOF + final-on-full  (cached; shared by both ensembles)
# --------------------------------------------------------------------------- #
def gat_oof_and_final(regime, seed, config=GAT_OPTUNA, n_splits=N_SPLITS):
    # Per-arm cache. The name is unchanged but CACHE_DIR is now this arm's
    # own directory, and the signature inside the file is checked on load,
    # which is what catches a re-run after the featurizer changed (trap 6).
    # ndim is not known until the graphs are built, so the signature check
    # happens after that; the cheap existence check stays here.
    cache_name = f"gat_ensemble_{regime}_seed{seed}.npz"
    cache = _A.cache_path(cache_name)
    if os.path.exists(cache):
        set_seed(seed)
        tr, va, te = get_split(regime, seed)
        _probe = smiles_to_graph(pd.concat([tr, va]).iloc[0]["Isomeric_SMILES"], 0.0)
        d = _A.load_npz(cache_name, _probe.num_node_features)
        if "fold_test" not in d.files:
            raise RuntimeError(
                f"{cache} predates the fold_test requirement, so arm 8 cannot "
                f"use this arm. Delete the file and re-run the arm.")
        return (d["oof"], d["test"], d["y_full"], d["y_test"],
                int(d["median_epochs"]), d["fold_test"])

    set_seed(seed)
    tr, va, te = get_split(regime, seed)
    full = pd.concat([tr, va]).reset_index(drop=True)
    full_g, test_g = build_graphs(full), build_graphs(te)
    y_full = np.array([g.y.item() for g in full_g])
    y_test = np.array([g.y.item() for g in test_g])
    bs = config["batch_size"]
    # The epoch cap is arm-overridable. GAT_OPTUNA's 150 was
    # measured to truncate 5.5% of fold trainings outright and 25.5% within
    # ten epochs of it, which is an avoidable variance source, not a setting.
    # NO local `import ablation_config as _A` here: the module-level import at
    # the top of this file already binds it, and re-importing it inside the
    # function makes _A local to the WHOLE function, so the cache_path call
    # near the top raises UnboundLocalError before this line is ever reached.
    # That is exactly what killed arms 27, 28 and 29.
    _ep = _A.feat("gat_epochs")
    config = dict(config)
    if _ep is not None:
        config["epochs"] = int(_ep)
        print(f"  [abl] epoch cap raised to {config['epochs']} (published 150)")

    oof, best_epochs = np.zeros(len(full_g)), []
    # Arm 8 computes CV+ intervals across arms and needs each FOLD model's
    # predictions on the test rows. Nothing can reconstruct them later without
    # retraining, so they are collected here even though the point estimate
    # does not use them. the project notes is explicit that skipping this
    # makes arm 8 impossible rather than merely harder.
    fold_test = np.zeros((n_splits, len(test_g)))
    # [REMEDIATION item 2a -- SPECIFICATION, NOT APPLIED. This folder produced
    # the paper's ablation arms 1 to 8.]
    #
    # Fifth instance, added by the call-site pass. It is a DIFFERENT
    # one from `item-2a-inner-folds-ablation-arm`: that patch names the
    # splitter inside 21_run_arm_stacked.py's own tabular path, and this one
    # names the splitter in the shared graph helper that the same script calls
    # at :170 through `gat_oof_and_final`. Both fire in one arm run.
    #
    # Under the scaffold-disjoint OUTER split a random inner splitter puts
    # 69.1 to 69.2 per cent of inner out-of-fold rows in a fold whose training
    # half contains their own Murcko framework, measured on all three seeds.
    #
    #   folds = scaffold_grouped_folds(full["Isomeric_SMILES"], n_splits, seed)
    #   for fold, vli in enumerate(folds, 1):
    #       tri = np.setdiff1d(np.arange(len(full_g)), vli)
    # constructor at
    #; `full` is in
    # scope, so the SMILES need no plumbing.
    #
    # ONLY THE GRAPH BRANCH OF THIS FILE IS LIVE HERE. 21_run_arm_stacked.py
    # imports `gat_oof_and_final, N_SPLITS, XGB_ENS_PARAMS` at :142 and carries
    # its own XGBoost path at :262; every other importer in this folder takes
    # `N_SPLITS` and `XGB_ENS_PARAMS` only. So the xgb and svr splitters below
    # are dead code in this folder and are deliberately left unannotated.
    #
    # WHAT THIS INVALIDATES: the arms' fitted blend weights under the scaffold
    # regime. WHAT IT DOES NOT TOUCH: their held-out test metrics, and the
    # per-fold test predictions arm 8 needs, which this file still persists.
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tri, vli) in enumerate(kf.split(np.arange(len(full_g))), 1):
        tr_s, vl_s, te_s_fold = scale_graphs(
            [full_g[i] for i in tri], [full_g[i] for i in vli], test_g)
        ndim = tr_s[0].num_node_features
        model = HybridGAT(ndim, edge_dim(), config["hidden_dim"], config["heads"],
                          config["dropout_rate"], config["num_layers"]).to(device)
        model, best_ep = train_torch_graph(
            model, GeoLoader(tr_s, batch_size=bs, shuffle=True, drop_last=True),
            GeoLoader(vl_s, batch_size=bs, shuffle=False),
            lr=config["lr"], weight_decay=config["weight_decay"],
            epochs=config["epochs"], sched_patience=8)
        oof[vli] = graph_predict(model, GeoLoader(vl_s, batch_size=bs, shuffle=False))
        fold_test[fold - 1] = graph_predict(
            model, GeoLoader(te_s_fold, batch_size=bs, shuffle=False))
        best_epochs.append(best_ep)
        print(f"    [GAT OOF {regime} s{seed}] fold {fold}/{n_splits} best_epoch={best_ep}")

    # [REMEDIATION item 2b -- SPECIFICATION, NOT APPLIED. This folder produced
    # the paper's ablation arms 1 to 8.]
    #
    # The refit below is a DIFFERENT ESTIMATOR from the `oof` column above, and
    # here it is LIVE: 21_run_arm_stacked.py:170 calls `gat_oof_and_final` for
    # every stacked arm, and the Ridge at that script's meta-learner step is
    # fitted on `oof` and applied to `test_pred`.
    #
    # train_torch_graph with val_loader=None: `best_state` stays None so the
    # LAST epoch's weights are returned with no checkpoint selection, while
    # each fold model returned the best of up to config["epochs"] validation
    # checkpoints; the scheduler steps on TRAINING loss instead of validation
    # loss; and the pool is the whole train+val frame rather than a 4/5 fold,
    # so the refit takes about 24 per cent more gradient steps per epoch.
    #
    # `epochs=median_epochs` targets the epoch COUNT, which is enough for the
    # tabular branch's n_estimators and is not enough here: the weights at
    # epoch `med` of a different run on a different pool under a different
    # schedule are not the weights that were selected.
    #
    # IT MATTERS MORE IN THIS FOLDER THAN IN THE OTHERS. The ablation's whole
    # purpose is to compare a stacked arm against its own branches, so a refit
    # that does not match its own OOF column sits INSIDE the comparison rather
    # than beside it, and it sits there identically in every arm, which is the
    # one mercy: the arms are affected alike.
    #
    # The corrected construction is
    #corrected_refit_call
    # and it costs a carve out of the refit pool. Measuring it needs a GPU.
    median_epochs = int(np.median(best_epochs))
    full_s, test_s = scale_graphs(full_g, test_g)
    ndim = full_s[0].num_node_features
    gat_final = HybridGAT(ndim, edge_dim(), config["hidden_dim"], config["heads"],
                          config["dropout_rate"], config["num_layers"]).to(device)
    gat_final, _ = train_torch_graph(
        gat_final, GeoLoader(full_s, batch_size=bs, shuffle=True, drop_last=True), None,
        lr=config["lr"], weight_decay=config["weight_decay"],
        epochs=median_epochs, sched_patience=8)
    test_pred = graph_predict(gat_final, GeoLoader(test_s, batch_size=bs, shuffle=False))

    _A.save_npz(cache_name, full_g[0].num_node_features, oof=oof,
                test=test_pred, y_full=y_full, y_test=y_test,
                fold_test=fold_test, median_epochs=median_epochs)
    return oof, test_pred, y_full, y_test, median_epochs, fold_test


# --------------------------------------------------------------------------- #
#  Tabular branches: 5-fold OOF + final-on-full  (per-fold descriptor scaling)
# --------------------------------------------------------------------------- #
def xgb_oof_and_final(full, te, y_full, seed, params=XGB_ENS_PARAMS, n_splits=N_SPLITS):
    fps_f, desc_f = _morgan_desc(full)
    fps_t, desc_t = _morgan_desc(te)
    oof, best_iters = np.zeros(len(y_full)), []
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tri, vli in kf.split(np.arange(len(y_full))):
        sc = StandardScaler().fit(desc_f[tri])
        Xtr = np.hstack([fps_f[tri], sc.transform(desc_f[tri])])
        Xvl = np.hstack([fps_f[vli], sc.transform(desc_f[vli])])
        m = xgb.XGBRegressor(random_state=seed, **params)
        m.fit(Xtr, y_full[tri], eval_set=[(Xvl, y_full[vli])], verbose=False)
        oof[vli] = m.predict(Xvl)
        best_iters.append(m.best_iteration)
    med = int(np.median(best_iters))
    sc = StandardScaler().fit(desc_f)
    Xf = np.hstack([fps_f, sc.transform(desc_f)])
    Xt = np.hstack([fps_t, sc.transform(desc_t)])
    pf = {k: v for k, v in params.items() if k != "early_stopping_rounds"}
    pf["n_estimators"] = med
    m = xgb.XGBRegressor(random_state=seed, **pf)
    m.fit(Xf, y_full)
    return oof, m.predict(Xt)


def svr_oof_and_final(full, te, y_full, seed, svr_kw=SVR_ENS_KW, n_splits=N_SPLITS):
    fps_f, desc_f = _morgan_desc(full)
    fps_t, desc_t = _morgan_desc(te)
    oof = np.zeros(len(y_full))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tri, vli in kf.split(np.arange(len(y_full))):
        sc = StandardScaler().fit(desc_f[tri])
        Xtr = np.hstack([fps_f[tri], sc.transform(desc_f[tri])])
        Xvl = np.hstack([fps_f[vli], sc.transform(desc_f[vli])])
        m = SVR(**svr_kw).fit(Xtr, y_full[tri])
        oof[vli] = m.predict(Xvl)
    sc = StandardScaler().fit(desc_f)
    Xf = np.hstack([fps_f, sc.transform(desc_f)])
    Xt = np.hstack([fps_t, sc.transform(desc_t)])
    m = SVR(**svr_kw).fit(Xf, y_full)
    return oof, m.predict(Xt)


# --------------------------------------------------------------------------- #
#  High-level runner (used by run_ensemble_parallel.py and run_parallel_gat_svr.py)
# --------------------------------------------------------------------------- #
def run_parallel_ensemble(hero_name, branch, also_5050=False, fname_5050=None,
                          plot_seed=42):
    """branch in {'xgb','svr'}. GAT branch is cached and shared across both."""
    branch_fn = xgb_oof_and_final if branch == "xgb" else svr_oof_and_final
    branch_label = "XGBoost" if branch == "xgb" else "SVR"
    print_header(hero_name)
    for regime in REGIMES:
        hero_m, f50_m, ref = [], [], None
        for seed in SEEDS:
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)

            oof_gat, test_gat, y_full, y_test, _, _ = gat_oof_and_final(regime, seed)
            oof_tab, test_tab = branch_fn(full, te, y_full, seed)

            # Both branches must describe the same rows in the same order before
            # Ridge stacks them. Two ways they can disagree without raising:
            #   * build_graphs() skips unparseable SMILES while featurize_tabular()
            #     zero-fills them, so one bad SMILES shifts every tabular row after
            #     it against y_full. The OOF arrays still have equal length, so
            #     column_stack accepts the result and the meta-learner is fit on
            #     mismatched pairs.
            #   * the GAT npz is keyed on (regime, seed) only, not on the dataset,
            #     so a stale or cross-dataset cache returns labels for different
            #     compounds entirely.
            # Lengths first: np.allclose on mismatched shapes raises a broadcast
            # ValueError instead of the message below.
            _npz = _A.cache_path(f"gat_ensemble_{regime}_seed{seed}.npz")
            assert len(y_full) == len(full), (
                f"branch misalignment on train+val ({regime} s{seed}): "
                f"{len(y_full)} graph rows vs {len(full)} dataframe rows; "
                f"build_graphs() dropped {len(full) - len(y_full)} SMILES that "
                f"featurize_tabular() kept")
            assert len(y_test) == len(te), (
                f"branch misalignment on test ({regime} s{seed}): "
                f"{len(y_test)} graph rows vs {len(te)} dataframe rows")
            assert len(oof_tab) == len(oof_gat) == len(y_full), (
                f"OOF length mismatch ({regime} s{seed}): tab={len(oof_tab)} "
                f"gat={len(oof_gat)} y={len(y_full)}")
            assert len(test_tab) == len(test_gat) == len(y_test), (
                f"test-pred length mismatch ({regime} s{seed}): "
                f"tab={len(test_tab)} gat={len(test_gat)} y={len(y_test)}")
            assert np.allclose(y_full, full["pIC50"].to_numpy(dtype=float)), (
                f"GAT train+val labels do not match the current split "
                f"({regime} s{seed}); '{_npz}' was built from different data. "
                f"Delete it and re-run.")
            assert np.allclose(y_test, te["pIC50"].to_numpy(dtype=float)), (
                f"GAT test labels do not match the current split "
                f"({regime} s{seed}); '{_npz}' was built from different data. "
                f"Delete it and re-run.")
            meta = Ridge(alpha=1.0, fit_intercept=False).fit(
                np.column_stack([oof_tab, oof_gat]), y_full)
            w = meta.coef_
            pred = meta.predict(np.column_stack([test_tab, test_gat]))
            hm = compute_metrics(y_test, pred)
            hero_m.append(hm)
            print(f"  [{regime}] seed {seed}: R2={hm['R2']:.4f}  RMSE={hm['RMSE']:.4f}  "
                  f"AUC={hm['ROC_AUC']:.3f}  | weights {branch_label}={w[0]:.3f} GAT={w[1]:.3f}")

            if also_5050:
                p50 = 0.5 * test_tab + 0.5 * test_gat
                f50_m.append(compute_metrics(y_test, p50))
            if seed == plot_seed:
                ref = (y_test, pred, {branch_label: float(w[0]), "GAT": float(w[1])})

        record_result(hero_name, regime, hero_m)
        if also_5050:
            record_result(fname_5050, regime, f50_m)
        if ref is not None:
            plot_model_panels(ref[0], ref[1], hero_name, regime, weights=ref[2])
