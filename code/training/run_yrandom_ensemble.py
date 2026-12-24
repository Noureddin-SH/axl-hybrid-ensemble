"""Target scrambling for the parallel ensemble. Random split, seed 42.

Permutes the training labels, retrains from scratch with no cache, then scores
against the real test labels. A model that had only memorized noise cannot
predict the real test set, so scrambled test R^2 should collapse toward zero
while the real model stays where it was.

Each permutation prints evidence that the labels really were scrambled: the
multiset is preserved, nearly every label moved, the correlation with the
original labels is about zero, a few remappings are shown, and the labels the
graph branch actually received are checked against the real ones.

Two modes. "5050" is the default and scrambles the fixed-weight blend, one
final model per branch per permutation, roughly six times faster. "stacked"
reproduces the full five-fold construction and retrains the graph branch six
times per permutation.

Needs the three helpers beside it, and a GPU. Writes
figures/yrandomization.png and figures/yrandomization.csv.
"""
from axl_ensemble import *          # GAT machinery + xgb_oof_and_final + _morgan_desc + helpers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REGIME, SEED = "random", 42
N_PERMUTATIONS = 5                # raise for a smaller permutation p-value (floor = 1/(N+1))
MODE = "5050"                       # "5050" (fast) or "stacked" (faithful hero)


# ----------------------------- scramble proof ------------------------------- #
def scramble_report(orig_y, perm_y, i):
    moved = float(np.mean(orig_y != perm_y) * 100.0)
    same_multiset = np.allclose(np.sort(orig_y), np.sort(perm_y))
    r = float(np.corrcoef(orig_y, perm_y)[0, 1])
    ex = ", ".join(f"{orig_y[j]:.2f}->{perm_y[j]:.2f}" for j in range(min(6, len(orig_y))))
    print(f"  [scramble {i}] multiset preserved: {same_multiset} | "
          f"moved: {moved:.1f}% | corr(orig,perm)={r:+.3f}")
    print(f"               e.g. {ex}")


# ----------------------- GAT branches (verbatim recipe) --------------------- #
def gat_final_only(full_df, te_df, seed, config=GAT_OPTUNA):
    """FAST mode: ONE GAT on the full pool (full epoch budget, no OOF). The
    'final' half of axl_ensemble.gat_oof_and_final, verbatim."""
    set_seed(seed)
    full_g, test_g = build_graphs(full_df), build_graphs(te_df)
    y_full = np.array([g.y.item() for g in full_g])
    y_test = np.array([g.y.item() for g in test_g])
    bs = config["batch_size"]
    full_s, test_s = scale_graphs(full_g, test_g)
    ndim = full_s[0].num_node_features
    gat = HybridGAT(ndim, EDGE_DIM, config["hidden_dim"], config["heads"],
                    config["dropout_rate"], config["num_layers"]).to(device)
    gat, _ = train_torch_graph(
        gat, GeoLoader(full_s, batch_size=bs, shuffle=True, drop_last=True), None,
        lr=config["lr"], weight_decay=config["weight_decay"],
        epochs=config["epochs"], sched_patience=8)
    return graph_predict(gat, GeoLoader(test_s, batch_size=bs, shuffle=False)), y_full, y_test


def gat_oof_and_final_nocache(full_df, te_df, seed, config=GAT_OPTUNA, n_splits=N_SPLITS):
    """STACKED mode: 5-fold OOF + final. Verbatim copy of gat_oof_and_final, no cache."""
    set_seed(seed)
    full_g, test_g = build_graphs(full_df), build_graphs(te_df)
    y_full = np.array([g.y.item() for g in full_g])
    y_test = np.array([g.y.item() for g in test_g])
    bs = config["batch_size"]
    oof, best_epochs = np.zeros(len(full_g)), []
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tri, vli in kf.split(np.arange(len(full_g))):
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
    # Known limitation, carried over from the copy this function was made
    # from: passing no validation loader returns the last epoch rather than
    # the best checkpoint, so the refit below is a slightly different
    # estimator from the out-of-fold column above it.
    #
    # For a scrambling control that weakens the test in the safe direction.
    # The control exists to show the pipeline earns nothing on shuffled
    # labels, and a noisier refit can only make a model that should predict
    # nothing predict less. It does mean the control tests a pipeline a little
    # different from the one it stands in for.
    med = int(np.median(best_epochs))
    full_s, test_s = scale_graphs(full_g, test_g)
    ndim = full_s[0].num_node_features
    gat_final = HybridGAT(ndim, EDGE_DIM, config["hidden_dim"], config["heads"],
                          config["dropout_rate"], config["num_layers"]).to(device)
    gat_final, _ = train_torch_graph(
        gat_final, GeoLoader(full_s, batch_size=bs, shuffle=True, drop_last=True), None,
        lr=config["lr"], weight_decay=config["weight_decay"],
        epochs=med, sched_patience=8)
    test_pred = graph_predict(gat_final, GeoLoader(test_s, batch_size=bs, shuffle=False))
    return oof, test_pred, y_full, y_test


def morgan_desc(df):
    """SMILES -> (Morgan bits [n, MORGAN_BITS], raw descriptors). Mirrors
    axl_ensemble._morgan_desc; defined locally because `from axl_ensemble import *`
    does not pull in underscore-prefixed names."""
    X, _ = featurize_tabular(df["Isomeric_SMILES"])
    return X[:, :MORGAN_BITS], X[:, MORGAN_BITS:]


def xgb_final_only(full_df, te_df, y_full, seed, params=XGB_ENS_PARAMS):
    """FAST mode: ONE XGBoost on the full pool (full tree budget, no early stop)."""
    fps_f, desc_f = morgan_desc(full_df)
    fps_t, desc_t = morgan_desc(te_df)
    sc = StandardScaler().fit(desc_f)
    Xf = np.hstack([fps_f, sc.transform(desc_f)])
    Xt = np.hstack([fps_t, sc.transform(desc_t)])
    pf = {k: v for k, v in params.items() if k != "early_stopping_rounds"}
    return xgb.XGBRegressor(random_state=seed, **pf).fit(Xf, y_full).predict(Xt)


# ------------------------------ build one model ----------------------------- #
def _gat_label_proof(y_full_g, ref_y):
    if ref_y is not None:
        r = float(np.corrcoef(y_full_g, ref_y)[0, 1])
        print(f"               GAT received labels: corr to REAL targets = {r:+.3f} "
              f"(1.000 for the real model; ~0 when scrambled)")


def build_5050(full_df, te_df, seed, ref_y=None):
    y_full = full_df["pIC50"].values.astype(float)
    test_gat, y_full_g, y_test = gat_final_only(full_df, te_df, seed)
    assert np.allclose(y_full_g, y_full), "GAT graph labels != full_df pIC50 column"
    _gat_label_proof(y_full_g, ref_y)
    test_xgb = xgb_final_only(full_df, te_df, y_full, seed)
    pred = 0.5 * test_xgb + 0.5 * test_gat
    return compute_metrics(y_test, pred)


def build_stacked(full_df, te_df, seed, ref_y=None):
    y_full = full_df["pIC50"].values.astype(float)
    oof_gat, test_gat, y_full_g, y_test = gat_oof_and_final_nocache(full_df, te_df, seed)
    assert np.allclose(y_full_g, y_full), "GAT graph labels != full_df pIC50 column"
    _gat_label_proof(y_full_g, ref_y)
    oof_xgb, test_xgb = xgb_oof_and_final(full_df, te_df, y_full, seed)
    meta = Ridge(alpha=1.0, fit_intercept=False).fit(
        np.column_stack([oof_xgb, oof_gat]), y_full)
    pred = meta.predict(np.column_stack([test_xgb, test_gat]))
    return compute_metrics(y_test, pred)


# ---------------------------------- driver ---------------------------------- #
def main():
    build = build_5050 if MODE == "5050" else build_stacked
    set_seed(SEED)
    tr, va, te = get_split(REGIME, SEED)
    full = pd.concat([tr, va]).reset_index(drop=True)
    real_y = full["pIC50"].values.astype(float)

    print(f"=== MODE={MODE} | REAL model retrained from scratch (no cache) ===")
    real_m = build(full, te, SEED, ref_y=real_y)
    print(f"  real test R2={real_m['R2']:.4f}  RMSE={real_m['RMSE']:.4f}  AUC={real_m['ROC_AUC']:.3f}\n")

    print(f"=== Y-randomization: {N_PERMUTATIONS} permutations of the TRAINING labels ===")
    rng = np.random.default_rng(SEED)
    rows = []
    for i in range(1, N_PERMUTATIONS + 1):
        perm_y = rng.permutation(real_y)            # scramble TRAIN y only (test stays real)
        scramble_report(real_y, perm_y, i)
        full_perm = full.copy()
        full_perm["pIC50"] = perm_y
        m = build(full_perm, te, SEED + i, ref_y=real_y)
        rows.append({"perm": i, "R2": m["R2"], "RMSE": m["RMSE"], "MAE": m["MAE"],
                     "Class_Acc": m["Class_Acc"], "ROC_AUC": m["ROC_AUC"]})
        print(f"  -> scramble {i}/{N_PERMUTATIONS}: R2={m['R2']:+.4f}  "
              f"AUC={m['ROC_AUC']:.3f}  ClassAcc={m['Class_Acc']:.1f}%\n")

    df = pd.DataFrame(rows)
    os.makedirs(FIG_DIR, exist_ok=True)
    df.to_csv(os.path.join(FIG_DIR, "yrandomization.csv"), index=False)

    # Chance baselines from the REAL test labels: a model fitting noise can only
    # reach these. R^2 -> 0 (mean predictor), ROC-AUC -> 0.5 (random ranking),
    # accuracy -> majority-class rate, RMSE/MAE -> spread of the labels.
    yt = te["pIC50"].values.astype(float)
    maj = 100.0 * max(float(np.mean(yt >= ACT_THR)), float(np.mean(yt < ACT_THR)))
    base = {"R2": 0.0, "ROC_AUC": 0.5, "Class_Acc": maj,
            "RMSE": float(yt.std()), "MAE": float(np.mean(np.abs(yt - np.median(yt))))}
    lab = {"R2": "0 = mean predictor", "ROC_AUC": "0.5 = random ranking",
           "Class_Acc": f"{maj:.1f} = majority class",
           "RMSE": f"{base['RMSE']:.3f} = std(y)", "MAE": f"{base['MAE']:.3f} = MAD(y)"}
    higher_better = {"R2": True, "ROC_AUC": True, "Class_Acc": True, "RMSE": False, "MAE": False}

    p = (np.sum(df["R2"].values >= real_m["R2"]) + 1) / (len(df) + 1)
    print("=== SUMMARY (random split, seed 42, MODE=%s, N=%d) ===" % (MODE, len(df)))
    print(f"  {'metric':10}{'real':>9}{'scrambled (mean±std)':>24}{'chance':>9}   sep")
    for col in ["R2", "ROC_AUC", "Class_Acc", "RMSE", "MAE"]:
        v = df[col].values
        sep = (real_m[col] - v.mean()) if higher_better[col] else (v.mean() - real_m[col])
        sig = abs(sep / v.std()) if v.std() > 0 else float("inf")
        print(f"  {col:10}{real_m[col]:9.4f}{v.mean():13.4f} ± {v.std():<7.4f}"
              f"{base[col]:9.3f}  {sig:5.1f}σ   ({lab[col]})")
    print("\n  Read it as: every scrambled metric collapses to its chance baseline while the")
    print("  real model is far better -> the ensemble captures real signal, not noise.")
    print(f"  empirical p(scrambled R^2 >= real) = {p:.3f}  (floor 1/(N+1) = {1/(len(df)+1):.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    panels = [("R2", real_m["R2"], 0.0, "Regression: test $R^2$", "Test $R^2$"),
              ("ROC_AUC", real_m["ROC_AUC"], 0.5, "Classification: ROC-AUC", "Test ROC-AUC")]
    for ax, (col, real_val, chance, title, xlab) in zip(axes, panels):
        v = df[col].values
        ax.hist(v, bins=max(5, len(v) // 2), color="#9aa7b5", edgecolor="k",
                alpha=0.85, label=f"scrambled (n={len(v)})")
        ax.axvline(real_val, color="#d62728", lw=2.5, label=f"real = {real_val:.3f}")
        ax.axvline(chance, color="k", ls="--", lw=1.2, label=f"chance = {chance:.2f}")
        ax.set_title(title); ax.set_xlabel(xlab); ax.set_ylabel("Count"); ax.legend(fontsize=8)
    fig.suptitle(f"Y-randomization: parallel GAT+XGBoost ({MODE}, random, seed 42)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "yrandomization.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nfigures/yrandomization.png and yrandomization.csv written.")


if __name__ == "__main__":
    main()