"""
================================================================================
axl_gat.py  --  shared neural backbone (GATv2 branch + torch utilities)
================================================================================
Imports axl_common, so keep BOTH files in your working directory.
  As scripts:  put this next to run_gat.py / run_gcn.py / run_mlp.py.
  In Jupyter:  keep axl_common.py AND axl_gat.py in the folder, then paste any
               run_*.py into a cell.

WHAT THIS HOSTS
  * The latest GATv2 branch (from notebooka3b4 cell 73): GATv2Conv with edge
    features + residual skip connections, mean+max pool concatenated with 6
    scaled global descriptors, then a 256->64->1 head. This SAME branch is used
    by the standalone GAT rows here and (Chunk 3) by the sequential models and
    the parallel ensemble -- one consistent GAT everywhere.
  * Graph featurization (31-dim atoms, 6-dim bonds, 6 global descriptors).
  * Generic torch trainers reused by GCN (graph) and MLP/CNN (tabular).
  * run_standalone_gat(): trains the GAT once per split/seed, evaluates, and
    (optionally) CACHES its 64-dim embeddings to disk so Chunk 3 can reuse them
    instead of retraining -- this is what keeps the full roster tractable.

DEPENDENCIES (in addition to Chunk 1): torch, torch_geometric
================================================================================
"""
from axl_common import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import (GATv2Conv, global_add_pool, global_max_pool,
                                global_mean_pool)
from sklearn.preprocessing import StandardScaler

try:
    from torch_geometric.loader import DataLoader as GeoLoader
except ImportError:                                   # older PyG
    from torch_geometric.data import DataLoader as GeoLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[axl_gat] device = {device}")

# Cache isolation: every arm gets its own directory and every npz carries a
# signature. See ablation_config.py for why a shared "cache" directory is
# unsafe in THIS folder specifically. No default arm: importing this module
# without selecting one is an error, not a silent fallback.
import ablation_config as _A
_A._require_arm()
CACHE_DIR = _A.CACHE_DIR

EDGE_DIM = 6   # bond feature width produced by get_edge_features

# --------------------------------------------------------------------------- #
#  GAT CONFIGS  (latest from notebooka3b4: Optuna = tuned, Baseline = untuned)
# --------------------------------------------------------------------------- #
GAT_OPTUNA = dict(hidden_dim=256, heads=8, num_layers=3, dropout_rate=0.207,
                  lr=0.002, weight_decay=2.44e-05, batch_size=64, epochs=150)
GAT_BASELINE = dict(hidden_dim=128, heads=3, num_layers=3, dropout_rate=0.3,
                    lr=0.002, weight_decay=1e-04, batch_size=64, epochs=100)


# --------------------------------------------------------------------------- #
#  GRAPH FEATURIZATION
# --------------------------------------------------------------------------- #
def _ohe(val, choices):
    enc = [0] * len(choices)
    enc[choices.index(val) if val in choices else -1] = 1
    return enc


_CHIRAL_TAGS = [Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
                Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
                Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW]
_HYBRIDIZATIONS = [Chem.rdchem.HybridizationType.SP,
                   Chem.rdchem.HybridizationType.SP2,
                   Chem.rdchem.HybridizationType.SP3,
                   Chem.rdchem.HybridizationType.SP3D,
                   Chem.rdchem.HybridizationType.SP3D2]
_BOND_STEREO = [Chem.rdchem.BondStereo.STEREONONE,
                Chem.rdchem.BondStereo.STEREOE,
                Chem.rdchem.BondStereo.STEREOZ]


def get_node_features(atom):
    """31-dim atom features, plus the tags the selected arm asks for.

    The published vector is 31: symbol, degree, implicit-H, aromatic, formal
    charge. Arm 7 appends a one-hot chiral tag, which is M7 in
    the project notes and the strongest point on Dr Nafie's list: without
    it the two enantiomers of a molecule are literally the same graph, and
    32.7% of the master has a stereocentre.
    """
    base = (_ohe(atom.GetSymbol(), ['C', 'N', 'O', 'F', 'S', 'Cl', 'Br', 'I', 'P', 'Unknown'])
            + _ohe(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 'Other'])
            # [REMEDIATION fix-plan item 8 -- THE LINE BELOW IS DEFECTIVE AND IT
            # STAYS. Do not "fix" it. A silent correction makes this repository
            # stop reproducing the published numbers, which is worse than the
            # defect: the project notes item 8, tier 2.]
            #
            # THE DEFECT. GetTotalValence() counts the valence contributed by
            # EXPLICIT hydrogens as well, so this subtraction returns the
            # IMPLICIT hydrogen count alone and every hydrogen written inside
            # brackets reads ZERO. The correct call is atom.GetTotalNumHs().
            #
            # DEMONSTRATED, NOT ASSERTED, in this project's own
            #
            # hydrogen_defect_probes.csv: pyrrole's aromatic [nH] reads 0
            # against a true 1, indazole's the same, aromatic pyridine n reads
            # 0 correctly, and methanol's IMPLICIT O-H reads 1 correctly. So
            # the defect is about BRACKETS and not about hydrogens, which is
            # why it is invisible over most of a corpus and total over the part
            # written in brackets.
            #
            # MEASURED REACH, and the corpus is named because it differs:
            #   locked 3,320 IC50 master  1,482 molecules, 44.6 per cent
            #   external 74               68, 91.9 per cent, including 66
            #                             aromatic [nH] hinge-binding donors
            #   the 44 novel compounds    ZERO, so the prospective ranking and
            #                             the whole assay comparison are clean
            # The locked 4,525 pchembl master has NOT been measured, and
            # `code/pchembl-data-and-test/` runs on it under the IC50 master's
            # filename, so quote no figure there.
            # Filed as novel-compound-scoring G-02, scoped there under trap 2.
            # Verified by grep: the identical line is in all nine
            # folders, this one included.
            #
            # WHETHER IT MOVES A REPORTED METRIC IS NOT KNOWN, and that is what
            # run B measures: the project notes section 4, band
            # 2.1 of the project notes, one overnight GPU run the
            # author starts. Until it has run, say the defect is present and
            # its sensitivity unmeasured. Do not guess a sign. The ranking
            # configuration is graph-only, so the external-73 figure sits
            # entirely on the affected branch.
            + _ohe(atom.GetTotalValence() - atom.GetExplicitValence(), [0, 1, 2, 3, 4, 5, 'Other'])
            + [1 if atom.GetIsAromatic() else 0]
            + _ohe(atom.GetFormalCharge(), [-2, -1, 0, 1, 2, 'Other']))
    import ablation_config as _A
    if _A.feat("node_chiral_tag"):
        base = base + _ohe(atom.GetChiralTag(), _CHIRAL_TAGS + ['Other'])
    # M5 and M6, appended AFTER the chiral tag so that arms 19 to 21 are
    # arm 7's vector with columns added on the end rather than a reordering
    # of it. Order matters here only for reading a cache, and the cache
    # signature carries ndim, but keeping the prefix stable is what makes
    # the arms comparable by eye in a debugger.
    if _A.feat("node_hybridization"):
        base = base + _ohe(atom.GetHybridization(), _HYBRIDIZATIONS + ['Other'])
    if _A.feat("node_ring"):
        base = base + [1 if atom.IsInRing() else 0]
    return base


def get_edge_features(bond):
    """6-dim bond features, plus a 4-dim E/Z tag when the arm asks for it.

    The published vector is 6: single/double/triple/aromatic, conjugated,
    in-ring. **It carries no stereochemistry**, which is M8 in
    the project notes: arm 7 turned stereo on in the fingerprint and the
    atom vector but not here, so it did not cover bond E/Z at all until this
    was added. Affected in 1.6% of molecules, which is rare but
    not nothing, and the omission would have been invisible in the result.
    """
    bt = bond.GetBondType()
    base = [int(bt == Chem.rdchem.BondType.SINGLE), int(bt == Chem.rdchem.BondType.DOUBLE),
            int(bt == Chem.rdchem.BondType.TRIPLE), int(bt == Chem.rdchem.BondType.AROMATIC),
            int(bond.GetIsConjugated()), int(bond.IsInRing())]
    import ablation_config as _A
    if _A.feat("edge_stereo"):
        base = base + _ohe(bond.GetStereo(), _BOND_STEREO + ['Other'])
    return base


def gat_desc_block():
    """Which descriptor block the GAT HEAD takes, resolved.

    None means follow the tabular branch, which is how every arm earlier
    behaved, so those arms are unaffected. `use_descriptors` (arm 6) still
    overrides everything to none.
    """
    import ablation_config as _A
    if not _A.feat("use_descriptors"):
        return "none"
    b = _A.feat("gat_desc_block")
    return b if b is not None else _A.feat("desc_block")


def desc_dim():
    """Width of the GAT head's descriptor input: 0, 6, or the curated 94."""
    b = gat_desc_block()
    if b == "none":
        return 0
    if b == "curated94":
        import descriptor_blocks as _DB
        return len(_DB.curated_names())
    if b == "nested":
        import ablation_config as _A
        n = _A.feat("gat_desc_n")
        if n is None:
            raise ValueError("gat_desc_block='nested' needs gat_desc_n")
        return int(n)
    return 6


def edge_dim():
    """The bond vector width for the selected arm. EDGE_DIM is the default."""
    import ablation_config as _A
    return EDGE_DIM + (4 if _A.feat("edge_stereo") else 0)


def smiles_to_graph(smiles, target):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    x = torch.tensor([get_node_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    edges, eattr = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ef = get_edge_features(b)
        edges += [[i, j], [j, i]]
        eattr += [ef, ef]
    edge_index = (torch.tensor(edges, dtype=torch.long).t().contiguous()
                  if edges else torch.empty((2, 0), dtype=torch.long))
    edge_attr = (torch.tensor(eattr, dtype=torch.float)
                 if eattr else torch.empty((0, edge_dim()), dtype=torch.float))
    import ablation_config as _A
    _gb = gat_desc_block()
    if _gb == "nested":
        import descriptor_blocks as _DB
        glob = torch.tensor(_DB.nested_vector(mol, desc_dim()), dtype=torch.float)
    elif _gb == "curated94":
        # Stage 5.2. The GAT head takes the curated block UNFILTERED, because
        # a network's input width cannot vary by fold while the tabular
        # branch's correlation prune can. Deliberate asymmetry; see
        # the project notes, "The descriptor decision".
        import descriptor_blocks as _DB
        glob = torch.tensor(_DB.curated_vector(mol), dtype=torch.float)
    else:
        glob = torch.tensor([Descriptors.MolWt(mol), Descriptors.MolLogP(mol),
                             Descriptors.TPSA(mol), Descriptors.NumHDonors(mol),
                             Descriptors.NumHAcceptors(mol), Descriptors.NumRotatableBonds(mol)],
                            dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                y=torch.tensor([target], dtype=torch.float), raw_global=glob)


def build_graphs(df):
    """SMILES dataframe -> list[Data] (master is clean, so order matches df)."""
    out = []
    for _, r in df.iterrows():
        g = smiles_to_graph(r["Isomeric_SMILES"], r["pIC50"])
        if g is not None:
            out.append(g)
    # Every filter prints its counts. featurize_tabular() zero-fills a bad
    # SMILES where this drops it, so a non-zero count here means the two
    # branches no longer describe the same rows; see the pre-Ridge guard in
    # axl_ensemble.run_parallel_ensemble.
    n_bad = len(df) - len(out)
    print(f"  [build_graphs] {len(df)} SMILES in -> {len(out)} graphs out"
          + (f"  ({n_bad} unparseable, DROPPED)" if n_bad else ""))
    return out


def scale_graphs(train_graphs, *other_lists):
    """Fit StandardScaler on TRAIN raw_global only; attach scaled.global_features."""
    sc = StandardScaler().fit(np.array([g.raw_global.numpy() for g in train_graphs]))

    def apply(gs):
        sv = sc.transform(np.array([g.raw_global.numpy() for g in gs]))
        return [Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr, y=g.y,
                     global_features=torch.tensor(sv[k], dtype=torch.float).unsqueeze(0))
                for k, g in enumerate(gs)]

    return (apply(train_graphs),) + tuple(apply(lst) for lst in other_lists)


# --------------------------------------------------------------------------- #
#  GATv2 MODEL  (edge features + residual connections; 64-dim embedding head)
# --------------------------------------------------------------------------- #
class HybridGAT(nn.Module):
    def __init__(self, num_node_features, num_edge_features, hidden_dim, heads,
                 dropout_rate, num_layers):
        super().__init__()
        self.dropout_rate = dropout_rate
        self.num_layers = num_layers
        import ablation_config as _A
        self.head_concat = bool(_A.feat("gat_head_concat"))
        # Head handling. Published: concat=False everywhere, so all `heads`
        # heads are AVERAGED at every layer. E2 measured their atom maps at
        # 0.03 to 0.29 correlation, i.e. near-orthogonal, so averaging throws
        # most of that away. With head_concat the early layers give each head
        # its own subspace of width hidden_dim // heads and concatenate, so
        # EVERY LAYER STILL OUTPUTS hidden_dim and the parameter count barely
        # moves; only the final layer averages. hidden_dim must divide by heads.
        self.gat_layers = nn.ModuleList()
        if self.head_concat:
            if hidden_dim % heads:
                raise ValueError(
                    f"gat_head_concat needs hidden_dim ({hidden_dim}) divisible "
                    f"by heads ({heads})")
            per = hidden_dim // heads
            first_out, mid_out, cat = per, per, True
        else:
            first_out, mid_out, cat = hidden_dim, hidden_dim, False
        self.gat_layers.append(GATv2Conv(num_node_features, first_out, heads=heads,
                                         edge_dim=num_edge_features, concat=cat))
        for _i in range(num_layers - 1):
            last = (_i == num_layers - 2)
            self.gat_layers.append(GATv2Conv(
                hidden_dim, hidden_dim if (self.head_concat and last) else mid_out,
                heads=heads, edge_dim=num_edge_features,
                concat=(cat and not last)))
        # Arm 6 removes the six descriptors from the head, so the input
        # shrinks by exactly 6. Recorded on the module so a checkpoint
        # cannot be loaded into a differently shaped head unnoticed.
        self.use_descriptors = (_A.feat("use_descriptors")
                                and gat_desc_block() != "none")
        self.n_desc = desc_dim()
        # 5.3: project the descriptors through a learned Linear before they
        # meet the pooled graph vector, instead of concatenating them raw.
        _proj = _A.feat("gat_desc_proj")
        self.desc_proj = None
        if self.use_descriptors and _proj:
            self.desc_proj = nn.Sequential(nn.Linear(self.n_desc, int(_proj)),
                                           nn.ReLU())
            desc_width = int(_proj)
        else:
            desc_width = self.n_desc
        # 5.4: a gated mean alongside the plain max, so atoms are weighted
        # rather than averaged equally. The gate also yields per-atom weights.
        self.attn_pool = bool(_A.feat("gat_attn_pool"))
        if self.attn_pool:
            self.gate = nn.Linear(hidden_dim, 1)
        linear_input_dim = (hidden_dim * 2) + (desc_width if self.use_descriptors else 0)
        self.fc1 = nn.Linear(linear_input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.fc3 = nn.Linear(64, 1)

    def _body(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        batch = data.batch
        glob = data.global_features.squeeze(1) if self.use_descriptors else None
        x = F.elu(self.gat_layers[0](x, edge_index, edge_attr=edge_attr))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        for i in range(1, self.num_layers):
            res = x
            x = F.elu(self.gat_layers[i](x, edge_index, edge_attr=edge_attr))
            if i < self.num_layers - 1:
                x = F.dropout(x, p=self.dropout_rate, training=self.training)
            x = x + res                                # residual: mitigates over-smoothing
        if self.attn_pool:
            w = torch.sigmoid(self.gate(x))          # per-atom weight in (0,1)
            num = global_add_pool(x * w, batch)
            den = global_add_pool(w, batch).clamp_min(1e-6)
            pooled = [num / den, global_max_pool(x, batch)]
        else:
            pooled = [global_mean_pool(x, batch), global_max_pool(x, batch)]
        if self.use_descriptors:
            pooled.append(self.desc_proj(glob) if self.desc_proj is not None else glob)
        x = torch.cat(pooled, dim=1)
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        return F.relu(self.bn2(self.fc2(x)))           # 64-dim embedding

    def forward(self, data):
        return self.fc3(self._body(data)).view(-1)

    def embed(self, data):
        return self._body(data)


# --------------------------------------------------------------------------- #
#  GENERIC TORCH TRAINERS  (graph: GAT/GCN; tabular: MLP/CNN)
# --------------------------------------------------------------------------- #
def train_torch_graph(model, train_loader, val_loader=None, lr=1e-3, weight_decay=0.0,
                      epochs=100, sched_patience=8, optimizer=None):
    """Run `epochs`, keep the best-val checkpoint (matches the notebook GAT trainer).

    DIVERGENCE FROM ablation-experiment/axl_gat.py, THIS COPY ONLY.
    `optimizer` was added so phase 2 can pass a differential learning rate
    (warm encoder 1e-4, fresh head 1e-3) rather than one lr for the whole model.
    Passing None reproduces the original behaviour exactly, so every other
    caller in this folder is unaffected. Never sync this back.
    """
    opt = (optimizer if optimizer is not None
           else torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                       patience=sched_patience)
    crit = nn.MSELoss()
    best, best_state, best_epoch = float("inf"), None, epochs
    for ep in range(epochs):
        model.train()
        tl, n = 0.0, 0
        for data in train_loader:
            data = data.to(device)
            opt.zero_grad()
            loss = crit(model(data), data.y)
            loss.backward()
            opt.step()
            tl += loss.item() * data.num_graphs
            n += data.num_graphs
        if val_loader is not None:
            model.eval()
            vl, m = 0.0, 0
            with torch.no_grad():
                for data in val_loader:
                    data = data.to(device)
                    vl += crit(model(data), data.y).item() * data.num_graphs
                    m += data.num_graphs
            v = vl / m
            sched.step(v)
            if v < best:
                best = v
                best_state = {k: vv.clone() for k, vv in model.state_dict().items()}
                best_epoch = ep + 1
        else:
            sched.step(tl / n)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch                            # best_epoch == epochs when no val_loader


def graph_predict(model, loader):
    model.eval()
    out = []
    with torch.no_grad():
        for data in loader:
            out.extend(model(data.to(device)).cpu().numpy())
    return np.array(out)


def graph_embed(model, loader):
    model.eval()
    out = []
    with torch.no_grad():
        for data in loader:
            out.append(model.embed(data.to(device)).cpu().numpy())
    return np.vstack(out)


class _TabDS(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(np.asarray(X), dtype=torch.float32)
        self.y = torch.tensor(np.asarray(y), dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def train_torch_tabular(model, X_tr, y_tr, X_va, y_va, lr=1e-3, weight_decay=1e-4,
                        epochs=200, batch=128, patience=15, sched_patience=10):
    """Adam + early stopping on val (matches the MLP/CNN notebooks)."""
    from torch.utils.data import DataLoader
    tl = DataLoader(_TabDS(X_tr, y_tr), batch_size=batch, shuffle=True, drop_last=True)
    vl = DataLoader(_TabDS(X_va, y_va), batch_size=batch, shuffle=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                       patience=sched_patience)
    crit = nn.MSELoss()
    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        for xb, yb in tl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        vloss, n = 0.0, 0
        with torch.no_grad():
            for xb, yb in vl:
                xb, yb = xb.to(device), yb.to(device)
                vloss += crit(model(xb), yb).item() * len(yb)
                n += len(yb)
        v = vloss / n
        sched.step(v)
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: vv.clone() for k, vv in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def tabular_predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(np.asarray(X), dtype=torch.float32).to(device)).cpu().numpy()


# --------------------------------------------------------------------------- #
#  HIGH-LEVEL STANDALONE GAT RUNNER  (+ embedding cache for Chunk 3 reuse)
# --------------------------------------------------------------------------- #
def run_standalone_gat(model_name, config, cache_tag=None, plot_seed=42):
    print_header(model_name)
    for regime in REGIMES:
        seed_metrics, ref = [], None
        for seed in SEEDS:
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            g_tr, g_va, g_te = scale_graphs(build_graphs(tr), build_graphs(va), build_graphs(te))
            ndim = g_tr[0].num_node_features
            model = HybridGAT(ndim, EDGE_DIM, config["hidden_dim"], config["heads"],
                              config["dropout_rate"], config["num_layers"]).to(device)
            bs = config["batch_size"]
            model, _ = train_torch_graph(
                model, GeoLoader(g_tr, batch_size=bs, shuffle=True, drop_last=True),
                GeoLoader(g_va, batch_size=bs, shuffle=False),
                lr=config["lr"], weight_decay=config["weight_decay"],
                epochs=config["epochs"], sched_patience=8)
            te_loader = GeoLoader(g_te, batch_size=bs, shuffle=False)
            y_pred = graph_predict(model, te_loader)
            y_te = np.array([g.y.item() for g in g_te])
            mt = compute_metrics(y_te, y_pred)
            seed_metrics.append(mt)
            print(f"  [{regime}] seed {seed}: R2={mt['R2']:.4f}  RMSE={mt['RMSE']:.4f}  "
                  f"AUC={mt['ROC_AUC']:.3f}")
            if cache_tag:                              # cache embeddings for sequential reuse
                emb_tr = graph_embed(model, GeoLoader(g_tr, batch_size=bs, shuffle=False))
                emb_va = graph_embed(model, GeoLoader(g_va, batch_size=bs, shuffle=False))
                emb_te = graph_embed(model, te_loader)
                np.savez(os.path.join(CACHE_DIR, f"{cache_tag}_{regime}_seed{seed}.npz"),
                         emb_train=emb_tr, emb_val=emb_va, emb_test=emb_te,
                         y_train=np.array([g.y.item() for g in g_tr]),
                         y_val=np.array([g.y.item() for g in g_va]), y_test=y_te,
                         pred_test=y_pred)
            if seed == plot_seed:
                ref = (y_te, y_pred)
        record_result(model_name, regime, seed_metrics)
        if ref is not None:
            plot_model_panels(ref[0], ref[1], model_name, regime)


def gat_embeddings_cached(regime, seed, config=GAT_OPTUNA, cache_tag="gat_optuna"):
    """Return (emb_train, emb_val, emb_test, y_train, y_val, y_test) for the
    sequential models. Loads cache/{cache_tag}_{regime}_seed{seed}.npz if present
    (written by run_standalone_gat); otherwise trains the GAT on the 80% train
    split, caches, and returns -- so the sequential runners work whether or not
    run_gat.py ran. (The SVR variant ignores the val arrays; the XGB variant uses
    them as its early-stopping monitor.)"""
    cache = os.path.join(CACHE_DIR, f"{cache_tag}_{regime}_seed{seed}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        if "emb_val" in d.files:                       # fresh cache: use it
            return (d["emb_train"], d["emb_val"], d["emb_test"],
                    d["y_train"], d["y_val"], d["y_test"])
        print(f"  (stale cache without val embeddings) rebuilding: {regime} seed {seed}")
    else:
        print(f"  (no cache) training GAT to build embeddings: {regime} seed {seed}")
    set_seed(seed)
    tr, va, te = get_split(regime, seed)
    g_tr, g_va, g_te = scale_graphs(build_graphs(tr), build_graphs(va), build_graphs(te))
    ndim, bs = g_tr[0].num_node_features, config["batch_size"]
    model = HybridGAT(ndim, EDGE_DIM, config["hidden_dim"], config["heads"],
                      config["dropout_rate"], config["num_layers"]).to(device)
    model, _ = train_torch_graph(
        model, GeoLoader(g_tr, batch_size=bs, shuffle=True, drop_last=True),
        GeoLoader(g_va, batch_size=bs, shuffle=False),
        lr=config["lr"], weight_decay=config["weight_decay"],
        epochs=config["epochs"], sched_patience=8)
    emb_tr = graph_embed(model, GeoLoader(g_tr, batch_size=bs, shuffle=False))
    emb_va = graph_embed(model, GeoLoader(g_va, batch_size=bs, shuffle=False))
    emb_te = graph_embed(model, GeoLoader(g_te, batch_size=bs, shuffle=False))
    y_tr = np.array([g.y.item() for g in g_tr])
    y_va = np.array([g.y.item() for g in g_va])
    y_te = np.array([g.y.item() for g in g_te])
    np.savez(cache, emb_train=emb_tr, emb_val=emb_va, emb_test=emb_te,
             y_train=y_tr, y_val=y_va, y_test=y_te,
             pred_test=graph_predict(model, GeoLoader(g_te, batch_size=bs, shuffle=False)))
    return emb_tr, emb_va, emb_te, y_tr, y_va, y_te
