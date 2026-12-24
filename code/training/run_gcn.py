"""Both graph convolutional rows. Needs axl_common.py and axl_gat.py beside it.

A plain three-layer GCN. It reads the shared graph builder but uses only atom
features and connectivity, ignoring the edge and global features the attention
network consumes. That is the point of the comparison.

Baseline is hidden 128, dropout 0.20, learning rate 0.005, weight decay 1e-4.
The tuned row is hidden 256, dropout 0.112, learning rate 0.0049, weight decay
3.5e-6. "Baseline" refers to the hyperparameters only; both rows go through the
same featurizer as every other model here, so the numbers will differ from a
GCN with its own atom encoder. Identical inputs are what makes the comparison
fair.

Three seeds across both regimes per configuration, one figure per regime.
"""
from axl_gat import *
from torch_geometric.nn import GCNConv, global_mean_pool

# [BASELINE] default/literature hyperparameters (round numbers, from standalone GCN)
GCN_BASELINE_CONFIG = dict(hidden_dim=128, dropout_rate=0.2,
                           lr=0.005, weight_decay=1e-4,
                           batch_size=64, epochs=150)

# [OPTUNA] tuned hyperparameters from the Optuna study (was: GCN_CONFIG)
GCN_OPTUNA_CONFIG = dict(hidden_dim=256, dropout_rate=0.11232399688881409,
                         lr=0.004914302872624446, weight_decay=3.5057274094046386e-06,
                         batch_size=64, epochs=150)


class GCNRegressor(nn.Module):
    def __init__(self, num_node_features, hidden_dim=256, dropout_rate=0.112):
        super().__init__()
        self.conv1 = GCNConv(num_node_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.fc2 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = self.conv3(x, edge_index)
        x = global_mean_pool(x, batch)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x).view(-1)


def run_gcn(model_name, cfg, plot_seed=42):
    print_header(model_name)
    for regime in REGIMES:
        seed_metrics, ref = [], None
        for seed in SEEDS:
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            g_tr, g_va, g_te = scale_graphs(build_graphs(tr), build_graphs(va), build_graphs(te))
            ndim = g_tr[0].num_node_features
            model = GCNRegressor(ndim, cfg["hidden_dim"], cfg["dropout_rate"]).to(device)
            bs = cfg["batch_size"]
            # [FIXED] unpack (model, best_epoch); was: model = train_torch_graph(
            model, _ = train_torch_graph(
                model, GeoLoader(g_tr, batch_size=bs, shuffle=True),
                GeoLoader(g_va, batch_size=bs, shuffle=False),
                lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                epochs=cfg["epochs"], sched_patience=10)
            y_pred = graph_predict(model, GeoLoader(g_te, batch_size=bs, shuffle=False))
            y_te = np.array([g.y.item() for g in g_te])
            mt = compute_metrics(y_te, y_pred)
            seed_metrics.append(mt)
            print(f"  [{regime}] seed {seed}: R2={mt['R2']:.4f}  RMSE={mt['RMSE']:.4f}  "
                  f"AUC={mt['ROC_AUC']:.3f}")
            if seed == plot_seed:
                ref = (y_te, y_pred)
        record_result(model_name, regime, seed_metrics)
        if ref is not None:
            plot_model_panels(ref[0], ref[1], model_name, regime)


# [CHANGED] run both configs as separate models (was: single run_gcn() call)
run_gcn("GCN (Baseline)", GCN_BASELINE_CONFIG)
run_gcn("GCN (Optuna)",   GCN_OPTUNA_CONFIG)
print("\nGCN runs complete (Baseline + Optuna). See results/model_results.csv and figures/.")