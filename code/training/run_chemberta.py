"""ChemBERTa-77M-MTR, fine-tuned on the master as a regression head.

SMILES tokenized to 128 tokens, 15 epochs of AdamW at learning rate 2e-5,
weight decay 0.01, linear warmup over the first tenth of the steps, gradient
clipping at 1.0, batch size 16. The best validation checkpoint is held in
memory rather than written, and a fresh model is loaded for every split and
seed.

Three seeds across both regimes, one figure per regime.

Needs axl_common.py, axl_gat.py and the transformers package. The first run
downloads the pre-trained weights, so it needs the network once.
"""
from axl_gat import *
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)

MODEL_NAME = "DeepChem/ChemBERTa-77M-MTR"
CB_CFG = dict(max_len=128, batch_size=16, epochs=15, lr=2e-5, weight_decay=0.01,
              warmup_frac=0.1, max_grad_norm=1.0)


class ChemBERTaDataset(Dataset):
    def __init__(self, smiles, targets, tokenizer, max_len=128):
        self.enc = tokenizer(list(smiles.astype(str)), truncation=True,
                             padding="max_length", max_length=max_len,
                             return_tensors="pt")
        self.y = torch.tensor(np.asarray(targets), dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.y[i]
        return item


def _train_chemberta(model, tr_loader, vl_loader, cfg):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    total = len(tr_loader) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(
        opt, int(total * cfg["warmup_frac"]), total)
    best, best_state = float("inf"), None
    for ep in range(cfg["epochs"]):
        model.train()
        for b in tr_loader:
            opt.zero_grad()
            out = model(b["input_ids"].to(device),
                        attention_mask=b["attention_mask"].to(device),
                        labels=b["labels"].to(device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            opt.step()
            sched.step()
        model.eval()
        vl, n = 0.0, 0
        with torch.no_grad():
            for b in vl_loader:
                out = model(b["input_ids"].to(device),
                            attention_mask=b["attention_mask"].to(device),
                            labels=b["labels"].to(device))
                vl += out.loss.item() * len(b["labels"])
                n += len(b["labels"])
        v = vl / n
        print(f"    epoch {ep + 1:02d}/{cfg['epochs']}  val_loss={v:.4f}")
        if v < best:
            best = v
            best_state = {k: vv.detach().cpu().clone() for k, vv in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _predict(model, loader):
    model.eval()
    preds = []
    with torch.no_grad():
        for b in loader:
            out = model(b["input_ids"].to(device),
                        attention_mask=b["attention_mask"].to(device))
            preds.extend(out.logits.detach().cpu().numpy().flatten())
    return np.array(preds)


def run_chemberta(model_name="ChemBERTa", cfg=CB_CFG, plot_seed=42):
    print_header(model_name)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    bs, ml = cfg["batch_size"], cfg["max_len"]
    for regime in REGIMES:
        seed_m, ref = [], None
        for seed in SEEDS:
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            tl = DataLoader(ChemBERTaDataset(tr["Isomeric_SMILES"], tr["pIC50"].values, tokenizer, ml),
                            batch_size=bs, shuffle=True)
            vl = DataLoader(ChemBERTaDataset(va["Isomeric_SMILES"], va["pIC50"].values, tokenizer, ml),
                            batch_size=bs, shuffle=False)
            tel = DataLoader(ChemBERTaDataset(te["Isomeric_SMILES"], te["pIC50"].values, tokenizer, ml),
                             batch_size=bs, shuffle=False)
            model = AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME, num_labels=1, use_safetensors=True).to(device)
            model = _train_chemberta(model, tl, vl, cfg)
            y_pred, y_te = _predict(model, tel), te["pIC50"].values
            mt = compute_metrics(y_te, y_pred)
            seed_m.append(mt)
            print(f"  [{regime}] seed {seed}: R2={mt['R2']:.4f}  RMSE={mt['RMSE']:.4f}  "
                  f"AUC={mt['ROC_AUC']:.3f}")
            if seed == plot_seed:
                ref = (y_te, y_pred)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        record_result(model_name, regime, seed_m)
        if ref is not None:
            plot_model_panels(ref[0], ref[1], model_name, regime)


run_chemberta()
print("\nChemBERTa complete. See results/ and figures/.")
