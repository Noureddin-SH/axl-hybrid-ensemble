"""A one-dimensional CNN reading the SMILES string directly.

Character embedding, three convolution blocks at 128, 256 and 512 channels with
kernels 7, 5 and 3 and batch normalization, adaptive max pooling, then
512 -> 256 -> 1. The character vocabulary is built once from the whole master so
it is the same across splits, with 0 reserved for padding, and strings are
padded or truncated to 112 characters.

Adam at learning rate 1e-3, weight decay 1e-4, early stopping with patience 15
on the validation tenth. Three seeds across both regimes, one figure per regime.

Needs axl_common.py and axl_gat.py beside it.
"""
from axl_gat import *
from torch.utils.data import Dataset, DataLoader

MAX_LEN = 112
CNN_CFG = dict(lr=1e-3, weight_decay=1e-4, epochs=100, batch_size=64, patience=15)


def _build_vocab():
    df = pd.read_csv(MASTER_CSV)
    col = "Clean_Isomeric_SMILES" if "Clean_Isomeric_SMILES" in df.columns else "Isomeric_SMILES"
    chars = sorted(set("".join(df[col].astype(str))))
    vocab = {c: i + 1 for i, c in enumerate(chars)}    # 0 reserved for padding
    return vocab, len(vocab) + 1


VOCAB, VOCAB_SIZE = _build_vocab()


def _tok(s):
    t = [VOCAB[c] for c in str(s) if c in VOCAB][:MAX_LEN]
    return t + [0] * (MAX_LEN - len(t))


class _SeqDS(Dataset):
    def __init__(self, df):
        self.x = [_tok(s) for s in df["Isomeric_SMILES"].astype(str)]
        self.y = df["pIC50"].values

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.tensor(self.x[i], dtype=torch.long), torch.tensor(self.y[i], dtype=torch.float32)


class DeepSMILESCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embedding_dim, 128, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 256, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(256)
        self.conv3 = nn.Conv1d(256, 512, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(512)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc1 = nn.Linear(512, 256)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(256, 1)

    def forward(self, x):
        x = self.embedding(x).transpose(1, 2)          # (B, embed_dim, seq_len)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).squeeze(-1)                   # (B, 512)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x).view(-1)


def _train_cnn(model, tr_loader, vl_loader, cfg):
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=10)
    crit = nn.MSELoss()
    best, best_state, bad = float("inf"), None, 0
    for _ in range(cfg["epochs"]):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        vl, n = 0.0, 0
        with torch.no_grad():
            for xb, yb in vl_loader:
                xb, yb = xb.to(device), yb.to(device)
                vl += crit(model(xb), yb).item() * len(yb)
                n += len(yb)
        v = vl / n
        sched.step(v)
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: vv.clone() for k, vv in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def run_cnn(model_name="CNN", cfg=CNN_CFG, plot_seed=42):
    print_header(model_name)
    bs = cfg["batch_size"]
    for regime in REGIMES:
        seed_m, ref = [], None
        for seed in SEEDS:
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            tl = DataLoader(_SeqDS(tr), batch_size=bs, shuffle=True, drop_last=True)
            vl = DataLoader(_SeqDS(va), batch_size=bs, shuffle=False)
            model = _train_cnn(DeepSMILESCNN(VOCAB_SIZE).to(device), tl, vl, cfg)

            model.eval()
            preds = []
            with torch.no_grad():
                for xb, _ in DataLoader(_SeqDS(te), batch_size=bs, shuffle=False):
                    preds.extend(model(xb.to(device)).cpu().numpy())
            y_pred, y_te = np.array(preds), te["pIC50"].values
            mt = compute_metrics(y_te, y_pred)
            seed_m.append(mt)
            print(f"  [{regime}] seed {seed}: R2={mt['R2']:.4f}  RMSE={mt['RMSE']:.4f}  "
                  f"AUC={mt['ROC_AUC']:.3f}")
            if seed == plot_seed:
                ref = (y_te, y_pred)
        record_result(model_name, regime, seed_m)
        if ref is not None:
            plot_model_panels(ref[0], ref[1], model_name, regime)


run_cnn()
print("\nCNN complete. See results/ and figures/.")
