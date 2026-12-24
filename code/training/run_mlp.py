"""The two dense networks. Needs axl_common.py and axl_gat.py beside it.

They differ in whether the six descriptors accompany the fingerprint. Base
reads 2,048 Morgan bits; Hybrid reads the bits plus the descriptors, which
enter unstandardized, with batch normalization after the first linear layer
rather than on the input. Both are 1024 -> 256 -> 1.

Same recipe for both: Adam at learning rate 1e-3, weight decay 1e-4, early
stopping with patience 15 on the validation tenth. Three seeds across both
regimes, one figure per regime.
"""
from axl_gat import *

MLP_CONFIG = dict(lr=1e-3, weight_decay=1e-4, epochs=200, batch_size=128, patience=15)


class MLP(nn.Module):
    """Matches FingerprintMLP / HybridMLP (input_dim selects Base vs Hybrid)."""
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.do1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(1024, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.do2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(256, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.do1(self.relu(self.bn1(self.fc1(x))))
        x = self.do2(self.relu(self.bn2(self.fc2(x))))
        return self.fc3(x).view(-1)


def run_mlp(model_name, use_descriptors, cfg=MLP_CONFIG, plot_seed=42):
    print_header(model_name)
    for regime in REGIMES:
        seed_metrics, ref = [], None
        for seed in SEEDS:
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            X_tr, _ = featurize_tabular(tr["Isomeric_SMILES"])
            X_va, _ = featurize_tabular(va["Isomeric_SMILES"])
            X_te, _ = featurize_tabular(te["Isomeric_SMILES"])
            if not use_descriptors:                    # MLP Base: Morgan bits only
                X_tr, X_va, X_te = X_tr[:, :MORGAN_BITS], X_va[:, :MORGAN_BITS], X_te[:, :MORGAN_BITS]
            y_tr, y_va, y_te = tr["pIC50"].values, va["pIC50"].values, te["pIC50"].values
            model = MLP(X_tr.shape[1]).to(device)
            model = train_torch_tabular(model, X_tr, y_tr, X_va, y_va,
                                        lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                                        epochs=cfg["epochs"], batch=cfg["batch_size"],
                                        patience=cfg["patience"])
            y_pred = tabular_predict(model, X_te)
            mt = compute_metrics(y_te, y_pred)
            seed_metrics.append(mt)
            print(f"  [{regime}] seed {seed}: R2={mt['R2']:.4f}  RMSE={mt['RMSE']:.4f}  "
                  f"AUC={mt['ROC_AUC']:.3f}")
            if seed == plot_seed:
                ref = (y_te, y_pred)
        record_result(model_name, regime, seed_metrics)
        if ref is not None:
            plot_model_panels(ref[0], ref[1], model_name, regime)


run_mlp("MLP Base",   use_descriptors=False)
run_mlp("MLP Hybrid", use_descriptors=True)

print("\nMLP runs complete. See results/model_results.csv and figures/.")
