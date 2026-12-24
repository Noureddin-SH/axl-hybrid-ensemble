"""Five-fold parallel stacking of the graph and tabular branches.

Imports axl_gat, which imports axl_common, so keep all three helpers together.
This file builds the three parallel-stacked rows of the benchmark.

The graph branch produces out-of-fold predictions over the training pool plus a
final model refitted on the whole pool at the median best epoch. It is the most
expensive piece, so it is computed once per split and seed, cached to
cache/gat_ensemble_*.npz, and reused by both the XGBoost and the SVR ensemble.
The tabular branch produces a matching pair of columns.

A ridge meta-learner at alpha=1 with no intercept stacks the two out-of-fold
columns, and its coefficients are the blend weights of the stacked row. A fixed
0.5/0.5 blend of the same two branches gives the 50-50 row.

Two choices worth naming. Descriptor scaling is fitted per fold for both
branches, which is the leakage-safe option. The ridge has no intercept, so the
stack is a weighted blend of the two branches with no bias term.
"""
from axl_gat import *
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
    cache = os.path.join(CACHE_DIR, f"gat_ensemble_{regime}_seed{seed}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["oof"], d["test"], d["y_full"], d["y_test"], int(d["median_epochs"])

    set_seed(seed)
    tr, va, te = get_split(regime, seed)
    full = pd.concat([tr, va]).reset_index(drop=True)
    full_g, test_g = build_graphs(full), build_graphs(te)
    y_full = np.array([g.y.item() for g in full_g])
    y_test = np.array([g.y.item() for g in test_g])
    bs = config["batch_size"]

    oof, best_epochs = np.zeros(len(full_g)), []
    # Known limitation. The inner folds are random even when the outer split is
    # scaffold-disjoint, so under that regime about 69% of inner out-of-fold
    # rows sit in a fold whose training half holds their own Murcko framework.
    # Grouping the inner folds by framework is the fix. It would change the
    # fitted blend weights under the scaffold regime; it does not touch the
    # held-out test metrics, since the test split takes part in no fold.
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tri, vli) in enumerate(kf.split(np.arange(len(full_g))), 1):
        tr_s, vl_s = scale_graphs([full_g[i] for i in tri], [full_g[i] for i in vli])
        ndim = tr_s[0].num_node_features
        model = HybridGAT(ndim, EDGE_DIM, config["hidden_dim"], config["heads"],
                          config["dropout_rate"], config["num_layers"]).to(device)
        model, best_ep = train_torch_graph(
            model, GeoLoader(tr_s, batch_size=bs, shuffle=True, drop_last=True),
            GeoLoader(vl_s, batch_size=bs, shuffle=False),
            lr=config["lr"], weight_decay=config["weight_decay"],
            epochs=config["epochs"], sched_patience=8)
        oof[vli] = graph_predict(model, GeoLoader(vl_s, batch_size=bs, shuffle=False))
        best_epochs.append(best_ep)
        print(f"    [GAT OOF {regime} s{seed}] fold {fold}/{n_splits} best_epoch={best_ep}")

    # Known limitation. This refit is not quite the same estimator as the
    # out-of-fold column above. With no validation loader it returns the last
    # epoch's weights rather than the best checkpoint, its scheduler follows
    # training loss, and its pool is the whole training set, so it takes about
    # a quarter more gradient steps per epoch than a fold model did. Matching
    # the epoch count, as done here, is enough for the tabular branch but not
    # for this one. Reserving a validation carve from the refit pool is the
    # fix; measuring what it changes needs a GPU run.
    median_epochs = int(np.median(best_epochs))
    full_s, test_s = scale_graphs(full_g, test_g)
    ndim = full_s[0].num_node_features
    gat_final = HybridGAT(ndim, EDGE_DIM, config["hidden_dim"], config["heads"],
                          config["dropout_rate"], config["num_layers"]).to(device)
    gat_final, _ = train_torch_graph(
        gat_final, GeoLoader(full_s, batch_size=bs, shuffle=True, drop_last=True), None,
        lr=config["lr"], weight_decay=config["weight_decay"],
        epochs=median_epochs, sched_patience=8)
    test_pred = graph_predict(gat_final, GeoLoader(test_s, batch_size=bs, shuffle=False))

    np.savez(cache, oof=oof, test=test_pred, y_full=y_full, y_test=y_test,
             median_epochs=median_epochs)
    return oof, test_pred, y_full, y_test, median_epochs


# --------------------------------------------------------------------------- #
#  Tabular branches: 5-fold OOF + final-on-full  (per-fold descriptor scaling)
# --------------------------------------------------------------------------- #
def xgb_oof_and_final(full, te, y_full, seed, params=XGB_ENS_PARAMS, n_splits=N_SPLITS):
    fps_f, desc_f = _morgan_desc(full)
    fps_t, desc_t = _morgan_desc(te)
    oof, best_iters = np.zeros(len(y_full)), []
    # Same random inner folds as the graph branch above, and it matters that it
    # is the same: both out-of-fold columns the ridge sees are in-scaffold
    # together, so neither branch is a clean control for the other.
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
    # Random inner folds again, this time in the SVR branch.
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

            oof_gat, test_gat, y_full, y_test, _ = gat_oof_and_final(regime, seed)
            oof_tab, test_tab = branch_fn(full, te, y_full, seed)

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
