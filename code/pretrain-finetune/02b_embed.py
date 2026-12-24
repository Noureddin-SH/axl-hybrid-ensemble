"""
Phase 1, step 3: push the pre-training into the TABULAR branch as well.

WHY THIS EXISTS. XGBoost is GIVEN what the encoder learned, as features, rather
than having it loaded as weights. both
branches benefit from the pre-training on this run.

**CORRECTION,.** This header previously read "Gradient-boosted trees
have no weights to warm-start, so XGBoost cannot be fine-tuned the way the
GATv2 encoder can". **THAT IS FALSE.** XGBoost supports continued boosting: an
existing booster passed as `xgb_model=` to `.fit()` is kept and new trees are
appended against the new data's residuals. Verified on xgboost 3.2.0 in this
environment. The false claim justified the feature-injection design in this
file, and feature injection MEASURABLY FAILED, costing 0.023 to 0.032 test R2
(06_tabular_probe.py), which is why both XGB_EXTRA_FEATURES flags are off.
`20_xgb_warmstart.py` tests the alternative that this sentence wrongly
excluded. See pf_config.py for the full correction.

Two feature blocks are computed for every AXL-side compound, from the FROZEN
pre-trained network:

  emb512     the pooled graph embedding, mean-pool || max-pool over 256 dims.
             The encoder's own representation of the molecule.
  kinome452  the predicted pIC50 against all 452 corpus kinases, i.e. a
             predicted selectivity profile. Chemically meaningful in its own
             right, and the thing a pan-kinase corpus uniquely provides.

WHY THIS IS NOT LEAKAGE, AND IT IS WORTH BEING PRECISE. The encoder was trained
on the DECONTAMINATED corpus, from which every one of the 3,320 master compounds
and all 74 external compounds were removed (05_decontaminate.py). So the network
producing these features has never seen these structures, let alone their AXL
labels. The check is asserted below, not assumed.

The frozen pre-trained encoder is used here, NOT a fine-tuned one. A
fine-tuned encoder has seen AXL training labels, and its embeddings would
carry them into the tabular branch across fold boundaries.

Output: cache/pretrain_features.npz   keyed by canonical SMILES
"""
import json
import os
import sys

os.environ.setdefault("ABL_ARM", "pretrain_kinase")

import numpy as np
import pandas as pd

import pf_config as C

BATCH = 256
TGT_CHUNK = 128          # targets scored per forward pass


def main():
    C.banner("phase 1 step 3 :: embed AXL compounds with the frozen encoder")
    import ablation_config as A
    A.set_arm("pretrain_kinase")
    # SEARCH_FEATURES, to match 01_build_graphs.py and
    # 03_finetune.py. Graph features are identical under both dicts; changed so
    # the stages cannot disagree about which configuration the run belongs to.
    A.FEATURES["pretrain_kinase"] = dict(C.SEARCH_FEATURES)

    import torch
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader as GeoLoader
    from axl_gat import smiles_to_graph
    sys.path.insert(0, C.HERE)
    from importlib import import_module
    build_net = import_module("02_pretrain").build_net

    ck_path = os.path.join(C.CKPT_DIR, "pretrain_best.pt")
    if not os.path.exists(ck_path):
        sys.exit(f"missing {ck_path}; run 02_pretrain.py first")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    node_dim, edge_dim = ck["node_dim"], ck["edge_dim"]
    n_targets = ck["n_targets"]
    C.assert_encoder_compatible(node_dim, edge_dim, where="02b_embed")
    # Compare the GRAPH switches only, and read either manifest key:
    # 02_pretrain.py now writes "features"; older checkpoints wrote
    # "arm29_features". A plain ck["arm29_features"] would KeyError on any
    # checkpoint written after.
    _ck_feat = ck.get("features") or ck.get("arm29_features") or {}
    if C.graph_features(_ck_feat) != C.graph_features(C.SEARCH_FEATURES):
        sys.exit("checkpoint was trained under different GRAPH feature "
                 "switches.\n"
                 f"  checkpoint: {C.graph_features(_ck_feat)}\n"
                 f"  wanted    : {C.graph_features(C.SEARCH_FEATURES)}")
    # pretrain_best.pt is the FULL checkpoint: its best val RMSE is under
    # "best". Only encoder_pretrained.pt carries "val_rmse".
    best_rmse = float(ck.get("val_rmse", ck.get("best", float("nan"))))
    print(f"  checkpoint epoch {ck['epoch']}, best val_rmse {best_rmse:.4f}, "
          f"{n_targets} targets")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_net(node_dim, edge_dim, n_targets).to(dev)
    net.load_state_dict(ck["model"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)

    with open(os.path.join(C.CKPT_DIR, "pretrain_desc_scaler.json"),
              encoding="utf-8") as fh:
        sc = json.load(fh)
    mu = np.asarray(sc["mean"], dtype=np.float32)
    sd = np.asarray(sc["scale"], dtype=np.float32)

    # ---- every compound we will ever need a feature row for -----------------
    # The 3,797 expanded master: every compound the
    # fine-tune will need a feature row for must be embedded here.
    master = pd.read_csv(C.RUN_MASTER_CSV)
    novel = pd.read_csv(C.NOVEL_44_CSV)
    ext = pd.read_csv(C.EXTERNAL_74_CSV)
    smis = pd.unique(pd.concat([
        master["Clean_Isomeric_SMILES"].astype(str),
        novel[C.ISO_COL].astype(str),
        ext[C.ISO_COL].astype(str)]))
    print(f"  compounds to embed : {len(smis):,} "
          f"(master {len(master)}, novel {len(novel)}, external {len(ext)})")

    # ---- the decontamination assertion, not an assumption -------------------
    # The SAME corpus 01_build_graphs.py used and again
    # when the run moved to the pure-pIC50 subset. Reading any other
    # one here makes this assertion meaningless: it must check the corpus the
    # encoder was actually pre-trained on. Both stages read C.RUN_CORPUS_CSV so
    # they cannot drift apart.
    corpus = pd.read_csv(C.RUN_CORPUS_CSV, usecols=["Clean_Isomeric_SMILES"])
    overlap = set(smis) & set(corpus["Clean_Isomeric_SMILES"].astype(str))
    print(f"  overlap with the pre-training corpus: {len(overlap)}")
    if overlap:
        sys.exit(f"LEAKAGE: {len(overlap)} AXL-side compounds are in the corpus "
                 f"the encoder trained on. Re-run 05_decontaminate.py and "
                 f"re-train. Example: {sorted(overlap)[:3]}")
    print("  -> the encoder has never seen any of these structures\n")

    # ---- graphs -------------------------------------------------------------
    graphs, keep = [], []
    for s in smis:
        g = smiles_to_graph(s, 0.0)
        if g is not None:
            raw = g.raw_global.numpy().astype(np.float32)
            g.global_features = torch.tensor((raw - mu) / np.where(sd == 0, 1, sd),
                                             dtype=torch.float).view(1, -1)
            graphs.append(g)
            keep.append(s)
    print(f"  graphs built       : {len(graphs):,} "
          f"({len(smis) - len(graphs)} unparseable)")

    loader = GeoLoader(graphs, batch_size=BATCH, shuffle=False)
    embs, profs = [], []
    tgt_ids = torch.arange(n_targets, device=dev)
    with torch.no_grad():
        for bi, batch in enumerate(loader, 1):
            batch = batch.to(dev)
            h = net.encode(batch)                                # (B, 512)
            desc = batch.global_features.squeeze(1)              # (B, 6)
            base = torch.cat([h, desc], dim=1)                   # (B, 518)
            embs.append(h.float().cpu().numpy())

            # predicted pIC50 against every kinase, in target chunks
            B = base.shape[0]
            rows = []
            for lo in range(0, n_targets, TGT_CHUNK):
                ids = tgt_ids[lo:lo + TGT_CHUNK]
                T = ids.numel()
                te = net.tgt_emb(ids)                            # (T, E)
                rep = base.unsqueeze(1).expand(B, T, base.shape[1])
                tt = te.unsqueeze(0).expand(B, T, te.shape[1])
                x = torch.cat([rep, tt], dim=2).reshape(B * T, -1)
                rows.append(net.head(x).view(B, T).float().cpu().numpy())
            profs.append(np.concatenate(rows, axis=1))
            if bi % 5 == 0:
                print(f"    batch {bi}/{len(loader)}", flush=True)

    emb = np.concatenate(embs).astype(np.float32)
    prof = np.concatenate(profs).astype(np.float32)
    print(f"\n  emb512    {emb.shape}")
    print(f"  kinome452 {prof.shape}")
    assert emb.shape[0] == len(keep) and prof.shape[0] == len(keep)

    out = os.path.join(C.CACHE_DIR, "pretrain_features.npz")
    np.savez_compressed(out, smiles=np.array(keep, dtype=object),
                        emb=emb, prof=prof)
    C.write_manifest("embed", extra={
        "n_compounds": len(keep), "emb_dim": int(emb.shape[1]),
        "prof_dim": int(prof.shape[1]), "corpus_overlap": 0,
        "checkpoint_epoch": int(ck["epoch"]),
        "checkpoint_val_rmse": best_rmse})

    print(f"\n  wrote {out}")
    # The width and the flags, stated honestly. This said
    # "arm 29's 8,192 Morgan" while the run uses SEARCH_FEATURES at 2,048, and
    # it implied the extras reach XGBoost when both flags are OFF (measured
    # best by 06_tabular_probe.py). They are computed and cached
    # here because 03_finetune.load_extra_features() exits if the file is
    # missing, before it ever reads the flags.
    on = [k for k, v in C.XGB_EXTRA_FEATURES.items() if v]
    print(f"  emb512 + kinome{prof.shape[1]} cached: "
          f"{emb.shape[1] + prof.shape[1]:,} columns available")
    print(f"  XGB_EXTRA_FEATURES enabled: {on if on else 'NONE'}  -> the "
          f"tabular branch is {C.SEARCH_FEATURES['morgan_bits']:,} Morgan + "
          f"curated 94, unchanged")


if __name__ == "__main__":
    sys.exit(main())
