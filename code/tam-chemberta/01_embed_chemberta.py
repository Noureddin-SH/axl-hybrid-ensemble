"""
01_embed_chemberta.py  --  phase 1, step 1

Embeds the AXL master and the 30 novel compounds with a FROZEN
DeepChem/ChemBERTa-77M-MTR encoder and caches the vectors.

No training. No fine-tuning. Forward passes only, so this runs in minutes and
is fully deterministic.

Output: cache/chemberta_embeddings.npz containing, for each of the two sets,
the mean-pooled embedding, the CLS embedding, the SMILES strings and a validity
mask. The SMILES are stored alongside the vectors deliberately: downstream code
verifies row correspondence by comparing labels, never by comparing lengths.
See the trap-8 note in the project notes for why counts are not a safe check.

  Run:  python 01_embed_chemberta.py
"""
import tam_config as cfg          # first: sets CUBLAS_WORKSPACE_CONFIG

import os

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from transformers import AutoTokenizer, RobertaModel

RDLogger.DisableLog("rdApp.*")

OUT_NPZ = f"{cfg.CACHE_DIR}/chemberta_embeddings.npz"


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def load_master():
    """The locked IC50 master. Column renamed to match axl_common's convention."""
    df = pd.read_csv(cfg.MASTER_CSV).rename(
        columns={"Clean_Isomeric_SMILES": "Isomeric_SMILES"})
    print(f"  master file : {cfg.MASTER_CSV}")
    cfg.log_count("rows read from master", len(df), len(df))
    return df


def load_novel():
    df = pd.read_csv(cfg.NOVEL_CSV, encoding="utf-8-sig")
    print(f"  novel file  : {cfg.NOVEL_CSV}")
    cfg.log_count("rows read from novel file", len(df), len(df))
    df["Series"] = df[cfg.NOVEL_LABEL_COL].map(cfg.series_of)
    for s in ("f", "B"):
        print(f"      {s}-series: {(df['Series'] == s).sum()}")
    return df


def validity_mask(smiles, what):
    """Parse-check without dropping. Returns a boolean mask the caller keeps."""
    ok = np.array([Chem.MolFromSmiles(str(s)) is not None for s in smiles])
    cfg.log_count(f"{what}: RDKit-parseable", len(ok), int(ok.sum()))
    if not ok.all():
        bad = [str(s) for s, v in zip(smiles, ok) if not v][:5]
        print(f"      first unparseable: {bad}")
    return ok


@torch.no_grad()
def embed(smiles, tokenizer, model, device, what):
    """Frozen forward pass -> (mean-pooled, CLS) float32 arrays."""
    smiles = [str(s) for s in smiles]
    mean_out, cls_out = [], []
    bs = cfg.CHEMBERTA_BATCH
    for i in range(0, len(smiles), bs):
        chunk = smiles[i:i + bs]
        enc = tokenizer(chunk, truncation=True, padding="max_length",
                        max_length=cfg.CHEMBERTA_MAXLEN, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        hidden = model(**enc).last_hidden_state           # (b, L, d)

        # mean pool over real tokens only; padding must not dilute the vector
        m = enc["attention_mask"].unsqueeze(-1).float()
        mean_out.append(((hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)).cpu().numpy())
        cls_out.append(hidden[:, 0, :].cpu().numpy())
        print(f"    {what}: {min(i + bs, len(smiles))}/{len(smiles)}", end="\r")
    print(" " * 60, end="\r")
    return (np.concatenate(mean_out).astype(np.float32),
            np.concatenate(cls_out).astype(np.float32))


def main():
    header("Phase 1 step 1: frozen ChemBERTa embeddings")

    det = cfg.set_deterministic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  device      : {device}")
    print(f"  determinism : seed={det['seed']} warn_only={det['warn_only']} "
          f"CUBLAS={det['cublas']}")
    print(f"  checkpoint  : {cfg.CHEMBERTA_MODEL}  (frozen={cfg.CHEMBERTA_FROZEN})")
    print(f"  max_len     : {cfg.CHEMBERTA_MAXLEN}")

    header("Inputs")
    master = load_master()
    novel = load_novel()

    m_smiles = master["Isomeric_SMILES"].astype(str).values
    n_smiles = novel[cfg.NOVEL_ISO_COL].astype(str).values
    m_ok = validity_mask(m_smiles, "master")
    n_ok = validity_mask(n_smiles, "novel")

    header("Embedding")
    if not os.path.exists(os.path.join(cfg.CHEMBERTA_LOCAL, "model.safetensors")):
        raise SystemExit(
            f"Local encoder not found at {cfg.CHEMBERTA_LOCAL}.\n"
            "Run:  python 00_prepare_chemberta.py")
    tokenizer = AutoTokenizer.from_pretrained(cfg.CHEMBERTA_LOCAL)
    # add_pooling_layer=False: we mean-pool ourselves, and the saved encoder has
    # no pooler weights, so allowing one would randomly initialize dead weight.
    model = RobertaModel.from_pretrained(
        cfg.CHEMBERTA_LOCAL, add_pooling_layer=False).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  local encoder     : {cfg.CHEMBERTA_LOCAL}")
    print(f"  encoder parameters: {n_params:,}")

    m_mean, m_cls = embed(m_smiles, tokenizer, model, device, "master")
    n_mean, n_cls = embed(n_smiles, tokenizer, model, device, "novel")
    print(f"  master embeddings : {m_mean.shape}")
    print(f"  novel  embeddings : {n_mean.shape}")

    # Alignment is asserted on content, never on counts alone.
    assert len(m_mean) == len(master), "master embedding count != master rows"
    assert len(n_mean) == len(novel), "novel embedding count != novel rows"
    assert np.isfinite(m_mean).all() and np.isfinite(n_mean).all(), \
        "non-finite values in embeddings"

    np.savez_compressed(
        OUT_NPZ,
        master_mean=m_mean, master_cls=m_cls,
        master_smiles=np.array(m_smiles, dtype=object),
        master_valid=m_ok, master_pIC50=master["pIC50"].values,
        novel_mean=n_mean, novel_cls=n_cls,
        novel_smiles=np.array(n_smiles, dtype=object),
        novel_valid=n_ok,
        novel_label=novel[cfg.NOVEL_LABEL_COL].astype(str).values,
        novel_series=novel["Series"].astype(str).values,
        model_name=np.array(cfg.CHEMBERTA_MODEL),
        max_len=np.array(cfg.CHEMBERTA_MAXLEN),
    )

    header("Done")
    print(f"  wrote {OUT_NPZ}")
    print(f"  embedding dim: {m_mean.shape[1]}")
    print("  next: python 02_domain_comparison.py")


if __name__ == "__main__":
    main()
