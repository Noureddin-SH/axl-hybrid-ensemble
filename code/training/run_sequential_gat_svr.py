"""The sequential GAT + SVR rows: the graph embedding appended, not stacked.

Takes the tuned GAT's 64-dimensional embeddings from cache/gat_optuna_*.npz,
which run_gat.py writes, training the branch here if the cache is absent.
Concatenates them with the 2,048 Morgan bits and the six scaled descriptors,
fits an SVR on that, and predicts the test set.

The two rows differ only in the SVR hyperparameters, C=3.69 with epsilon 0.018
against C=10 with epsilon 0.1, on identical embeddings.

Three seeds across both regimes per configuration, one figure each.

Needs axl_common.py and axl_gat.py beside it.
"""
from axl_gat import *
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler

SVR_CONFIGS = {
    "Sequential GAT + SVR (Optuna)":   dict(kernel="rbf", C=3.6866300392405655,
                                            epsilon=0.0181224844400594, gamma="scale"),
    "Sequential GAT + SVR (Baseline)": dict(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale"),
}


def run_sequential_gat_svr(plot_seed=42):
    print_header("Sequential GAT + SVR  (Optuna / Baseline)")
    for regime in REGIMES:
        acc = {name: [] for name in SVR_CONFIGS}
        ref = {name: None for name in SVR_CONFIGS}
        for seed in SEEDS:
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            emb_tr, _, emb_te, y_tr, _, y_te = gat_embeddings_cached(regime, seed)  # 64-dim (val ignored)

            Xtr_full, _ = featurize_tabular(tr["Isomeric_SMILES"])
            Xte_full, _ = featurize_tabular(te["Isomeric_SMILES"])
            fps_tr, desc_tr = Xtr_full[:, :MORGAN_BITS], Xtr_full[:, MORGAN_BITS:]
            fps_te, desc_te = Xte_full[:, :MORGAN_BITS], Xte_full[:, MORGAN_BITS:]
            assert len(fps_tr) == len(emb_tr), "embedding/feature row mismatch (train)"
            assert len(fps_te) == len(emb_te), "embedding/feature row mismatch (test)"

            sg = StandardScaler().fit(desc_tr)            # scale descriptors (fit on train)
            se = StandardScaler().fit(emb_tr)             # scale GAT embeddings (fit on train)
            Xtr = np.hstack([fps_tr, sg.transform(desc_tr), se.transform(emb_tr)])
            Xte = np.hstack([fps_te, sg.transform(desc_te), se.transform(emb_te)])

            for name, kw in SVR_CONFIGS.items():
                yp = SVR(**kw).fit(Xtr, y_tr).predict(Xte)
                mt = compute_metrics(y_te, yp)
                acc[name].append(mt)
                tag = name.split("(")[-1].rstrip(")")
                print(f"  [{regime}] seed {seed} {tag:>8}: R2={mt['R2']:.4f}  "
                      f"RMSE={mt['RMSE']:.4f}  AUC={mt['ROC_AUC']:.3f}")
                if seed == plot_seed:
                    ref[name] = (y_te, yp)

        for name in SVR_CONFIGS:
            record_result(name, regime, acc[name])
            if ref[name] is not None:
                plot_model_panels(ref[name][0], ref[name][1], name, regime)


run_sequential_gat_svr()
print("\nSequential GAT+SVR complete. See results/ and figures/.")
