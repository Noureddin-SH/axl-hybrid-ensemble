"""The sequential GAT + XGBoost rows: the graph embedding appended, not stacked.

Three steps. Read the tuned GAT's 64-dimensional embeddings for train,
validation and test from cache/gat_optuna_*.npz, which run_gat.py writes, and
train the branch here if the cache is absent. Concatenate them with the 2,048
Morgan bits and the six scaled descriptors, giving 2,118 features. Fit XGBoost
on the training rows, early-stopping on the validation ones, and predict the
test set.

The two rows use the same two XGBoost configurations as the standalone rows, on
identical embeddings, so the only thing that differs is the tabular learner.

Three seeds across both regimes per configuration, one figure each.

Needs axl_common.py and axl_gat.py beside it.
"""
from axl_gat import *
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

# exact standalone XGB configs (verbatim from run_xgboost.py)
XGB_OPTUNA = dict(
    n_estimators=1100, learning_rate=0.041958898606267336, max_depth=10,
    subsample=0.7921781965033161, colsample_bytree=0.5599115848164621,
    min_child_weight=2, reg_alpha=0.04570921773170047,
    reg_lambda=0.13639661839865505, tree_method="hist", eval_metric="mae",
    n_jobs=-1, verbosity=0,
)
XGB_BASELINE = dict(
    n_estimators=100, learning_rate=0.3, max_depth=6, subsample=1.0,
    colsample_bytree=1.0, min_child_weight=1, reg_alpha=0, reg_lambda=1,
    tree_method="hist", eval_metric="rmse", n_jobs=-1, verbosity=0,
)
XGB_CONFIGS = {
    "Sequential GAT + XGBoost (Optuna)":   XGB_OPTUNA,
    "Sequential GAT + XGBoost (Baseline)": XGB_BASELINE,
}


def run_sequential_gat_xgb(plot_seed=42):
    print_header("Sequential GAT + XGBoost  (Optuna / Baseline)")
    for regime in REGIMES:
        acc = {name: [] for name in XGB_CONFIGS}
        ref = {name: None for name in XGB_CONFIGS}
        for seed in SEEDS:
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            emb_tr, emb_va, emb_te, y_tr, y_va, y_te = gat_embeddings_cached(regime, seed)

            Xtr_f, _ = featurize_tabular(tr["Isomeric_SMILES"])
            Xva_f, _ = featurize_tabular(va["Isomeric_SMILES"])
            Xte_f, _ = featurize_tabular(te["Isomeric_SMILES"])
            B = MORGAN_BITS
            assert len(Xtr_f) == len(emb_tr) and len(Xva_f) == len(emb_va) \
                and len(Xte_f) == len(emb_te), "embedding/feature row mismatch"

            sg = StandardScaler().fit(Xtr_f[:, B:])    # descriptors (fit on train)
            se = StandardScaler().fit(emb_tr)          # GAT embeddings (fit on train)
            Xtr = np.hstack([Xtr_f[:, :B], sg.transform(Xtr_f[:, B:]), se.transform(emb_tr)])
            Xva = np.hstack([Xva_f[:, :B], sg.transform(Xva_f[:, B:]), se.transform(emb_va)])
            Xte = np.hstack([Xte_f[:, :B], sg.transform(Xte_f[:, B:]), se.transform(emb_te)])

            for name, cfg in XGB_CONFIGS.items():
                m = xgb.XGBRegressor(random_state=seed, early_stopping_rounds=30, **cfg)
                m.fit(Xtr, y_tr, eval_set=[(Xva, y_va)], verbose=False)
                yp = m.predict(Xte)
                mt = compute_metrics(y_te, yp)
                acc[name].append(mt)
                tag = name.split("(")[-1].rstrip(")")
                print(f"  [{regime}] seed {seed} {tag:>8}: R2={mt['R2']:.4f}  "
                      f"RMSE={mt['RMSE']:.4f}  AUC={mt['ROC_AUC']:.3f}")
                if seed == plot_seed:
                    ref[name] = (y_te, yp)

        for name in XGB_CONFIGS:
            record_result(name, regime, acc[name])
            if ref[name] is not None:
                plot_model_panels(ref[name][0], ref[name][1], name, regime)


run_sequential_gat_xgb()
print("\nSequential GAT+XGBoost complete. See results/ and figures/.")
