"""
Phase 1, step 1: featurize the pan-kinase corpus once and cache it.

Building a quarter of a million PyG graphs takes tens of minutes. Doing it per
epoch would be absurd, so it happens once here, in shards, resumably. A dropped
run costs one shard.

THE CORPUS,. `merged4_ic50_from_alltypes_decontam3797.csv`:
262,444 compounds across 406 kinases, IC50 only, so the regression target is
pIC50 and nothing else. The all-types corpus it is filtered from mixes pKi,
pKd and pEC50 into the same column; the is that this run
trains on pIC50. That is asserted below, not taken from the filename.

THE CRITICAL INVARIANT. These graphs feed the encoder that phase 2 loads into
the arm 29 hybrid. The featurization must be arm 29's exactly, so the arm is
selected and its features injected BEFORE axl_gat is imported, and the resulting
node/edge widths are asserted against pf_config.EXPECT_NODE_DIM / EXPECT_EDGE_DIM.
If those assertions fire, stop: nothing downstream is salvageable.

Outputs (all under cache/):
  graphs_shard_XXX.pt      list[Data] with raw_global, y placeholder 0.0
  compound_index.csv       row -> shard, offset, canonical SMILES
  target_vocab.json        target gene symbol -> embedding index [LOAD-BEARING]
  pairs.npz                (compound_idx, target_idx, pIC50) for every row
"""
import glob
import os
import sys

os.environ.setdefault("ABL_ARM", "pretrain_kinase")

import numpy as np
import pandas as pd

import pf_config as C

SHARD = 20000


def main():
    C.banner("phase 1 step 1 :: build graphs")
    import ablation_config as A
    A.set_arm("pretrain_kinase")
    # SEARCH_FEATURES. Graphs are IDENTICAL under
    # ARM29_FEATURES and SEARCH_FEATURES (they differ only in morgan_bits,
    # which is tabular-only), so this changes no graph. It is changed anyway so
    # the build and fine-tune stages cannot disagree about which configuration
    # the run belongs to.
    A.FEATURES["pretrain_kinase"] = dict(C.SEARCH_FEATURES)
    A.features_banner()

    import torch
    from axl_gat import smiles_to_graph, edge_dim

    # THE 303k FOUR-SOURCE CORPUS. Previously C.CORPUS_CSV,
    # the 169,502-compound ChEMBL-only set. This one is decontaminated against
    # the 3,797 master: 384 of the 477 new AXL compounds sit in it under OTHER
    # kinases, so banning only the old 3,320 master would let pre-training see
    # 384 fine-tuning structures. the project notes, step 0.
    # THE PURE-pIC50 CORPUS on the
    # ("I want this run to be in pIC50, not p value"). Previously
    # C.CORPUS_MERGED4_CSV, the all-types set, whose `p_value` column is pIC50
    # for IC50 rows but pKi, pKd or pEC50 for the rest. The fine-tuning master
    # is pIC50 throughout, so the mixed column trained the encoder against a
    # label whose definition changed from row to row. `11_ic50_only.py`.
    CORPUS = C.RUN_CORPUS_CSV
    if not os.path.exists(CORPUS):
        sys.exit(f"missing corpus: {CORPUS}\n"
                 f"Run:  cd ../data-expansion && python 11_ic50_only.py")

    # COLUMN NAMES. This read `Target_ChEMBL_ID` and
    # `pIC50`, which are the 169k ChEMBL corpus's names. Every four-source
    # corpus uses `Target_Gene` and `p_value`, so the run died here with a
    # KeyError after the preflight had passed: the preflight reads the corpus
    # with its own column list and could not see it. It now checks these names
    # too. the project notes,.
    SMILES_COL, TARGET_COL, Y_COL = "Clean_Isomeric_SMILES", "Target_Gene", "p_value"
    df = pd.read_csv(CORPUS)
    missing = [c for c in (SMILES_COL, TARGET_COL, Y_COL, "Activity_Type")
               if c not in df.columns]
    if missing:
        sys.exit(f"corpus {os.path.basename(CORPUS)} lacks {missing}.\n"
                 f"  got: {list(df.columns)}")

    # THE pIC50 GUARANTEE, ASSERTED NOT ASSUMED. `p_value` is only pIC50 when
    # every row is an IC50 measurement. A filename cannot promise that; this
    # can. If a mixed corpus is ever pointed at this script it stops here
    # rather than silently pre-training on four different quantities.
    types = sorted(df["Activity_Type"].astype(str).unique())
    if types != ["IC50"]:
        sys.exit(f"REFUSING TO BUILD: the corpus holds activity types {types}, "
                 f"so `p_value` is NOT pIC50 for every row.\n"
                 f"  Our instruction of 2026-09-22 is that this run "
                 f"trains on pIC50.\n"
                 f"  Use merged4_ic50_from_alltypes_decontam3797.csv, built by "
                 f"../data-expansion/11_ic50_only.py.")
    print(f"  corpus: {os.path.basename(CORPUS)}  "
          f"{df[SMILES_COL].nunique():,} unique compounds")
    print(f"  activity type      : {types[0]} only, so p_value IS pIC50")
    print(f"\n  corpus rows        : {len(df):,}")

    smiles = df[SMILES_COL].astype(str)
    uniq = pd.Index(smiles.unique())
    print(f"  unique compounds   : {len(uniq):,}")

    targets = sorted(df[TARGET_COL].astype(str).unique())
    tvocab = {t: i for i, t in enumerate(targets)}
    print(f"  targets (embedding): {len(tvocab):,}")

    # ---- the pair table: one row per (compound, target, pIC50) measurement --
    cidx = pd.Series(range(len(uniq)), index=uniq)
    pairs = np.stack([
        smiles.map(cidx).to_numpy(dtype=np.int64),
        df[TARGET_COL].astype(str).map(tvocab).to_numpy(dtype=np.int64),
    ], axis=1)
    y = df[Y_COL].to_numpy(dtype=np.float32)
    assert not np.isnan(y).any(), "NaN pIC50 in the corpus"
    assert pairs.min() >= 0, "an unmapped compound or target survived the join"
    print(f"  pIC50 range        : [{y.min():.2f}, {y.max():.2f}]")

    C.atomic_save(tvocab, os.path.join(C.CACHE_DIR, "target_vocab.json"))
    print(f"  wrote target_vocab.json")

    # ---- graphs, sharded and resumable -------------------------------------
    n_shards = (len(uniq) + SHARD - 1) // SHARD
    print(f"\n  building {len(uniq):,} graphs in {n_shards} shards of {SHARD:,} ...",
          flush=True)
    kept_mask = np.zeros(len(uniq), dtype=bool)
    node_dim = edim = None

    # CORPUS FINGERPRINT. THE SHARD CACHE IS RESUMABLE AND
    # THAT IS A TRAP WHEN THE CORPUS CHANGES.
    #
    # The loop below reuses any shard already on disk. The cache held nine
    # shards built from the 169,502-compound ChEMBL corpus; on the 303k run
    # those nine would have been reused, so the first ~450,000 graphs would
    # have been the OLD corpus's molecules while pairs.npz, target_vocab.json
    # and compound_index.csv described the NEW one. Row i of the index would
    # point at a different compound. **It does not crash. It trains on
    # scrambled data.** Verified: shard 000's first cached molecule
    # is not the new corpus's first molecule.
    #
    # So the cache is stamped with what built it, and a mismatch wipes it.
    import hashlib
    import json as _json
    fp = hashlib.md5(
        f"{os.path.basename(CORPUS)}|{len(uniq)}|{uniq[0]}|{uniq[-1]}"
        .encode()).hexdigest()
    fp_path = os.path.join(C.CACHE_DIR, "corpus_fingerprint.json")
    prev = None
    if os.path.exists(fp_path):
        try:
            with open(fp_path, encoding="utf-8") as fh:
                prev = _json.load(fh).get("fingerprint")
        except Exception:                                       # noqa: BLE001
            prev = None
    if prev is not None and prev != fp:
        stale = sorted(glob.glob(os.path.join(C.CACHE_DIR, "graphs_shard_*.pt")))
        for q in stale:
            os.remove(q)
        for q in ("pairs.npz", "target_vocab.json", "compound_index.csv"):
            qq = os.path.join(C.CACHE_DIR, q)
            if os.path.exists(qq):
                os.remove(qq)
        print(f"  CORPUS CHANGED since the cache was built "
              f"({prev[:8]} -> {fp[:8]}).")
        print(f"  Removed {len(stale)} shard(s) and the index files. Reusing "
              f"them would have paired the OLD corpus's graphs with the NEW "
              f"corpus's labels.")
    C.atomic_save({"fingerprint": fp, "corpus": os.path.basename(CORPUS),
                   "n_compounds": int(len(uniq))}, fp_path)

    # DELETE STALE SHARDS BEYOND THIS RUN'S COUNT.
    # 02_pretrain.py loads graphs_shard_000, 001,... until one is MISSING, so
    # a leftover shard from a previous, larger corpus would be silently folded
    # into the training set. The 169k corpus produced 9 shards; this corpus
    # produces more, so nothing is stale today - but a future smaller corpus
    # would inherit the tail without this.
    _stale = 0
    while True:
        _p = os.path.join(C.CACHE_DIR, f"graphs_shard_{n_shards + _stale:03d}.pt")
        if not os.path.exists(_p):
            break
        os.remove(_p)
        _stale += 1
    if _stale:
        print(f"  removed {_stale} stale shard(s) left by a previous, larger "
              f"corpus; 02_pretrain.py would have loaded them")

    for s in range(n_shards):
        path = os.path.join(C.CACHE_DIR, f"graphs_shard_{s:03d}.pt")
        lo, hi = s * SHARD, min((s + 1) * SHARD, len(uniq))
        if os.path.exists(path):
            blob = torch.load(path, weights_only=False)
            kept_mask[lo:hi] = blob["kept"]
            node_dim = node_dim or blob["node_dim"]
            edim = edim or blob["edge_dim"]
            print(f"    shard {s:03d}  cached  ({int(blob['kept'].sum()):,} graphs)",
                  flush=True)
            continue
        gs, kept = [], np.zeros(hi - lo, dtype=bool)
        for k, smi in enumerate(uniq[lo:hi]):
            g = smiles_to_graph(smi, 0.0)
            if g is None:
                continue
            gs.append(g)
            kept[k] = True
        if gs and node_dim is None:
            node_dim, edim = int(gs[0].x.shape[1]), int(gs[0].edge_attr.shape[1])
            C.assert_encoder_compatible(node_dim, edim, where="01_build_graphs")
        C.atomic_save({"graphs": gs, "kept": kept, "lo": lo, "hi": hi,
                       "node_dim": node_dim, "edge_dim": edim},
                      path, torch_mod=torch)
        kept_mask[lo:hi] = kept
        print(f"    shard {s:03d}  {len(gs):>6,} graphs  "
              f"({int((~kept).sum())} unparseable)  -> {os.path.basename(path)}",
              flush=True)

    C.assert_encoder_compatible(node_dim, edim, where="01_build_graphs final")
    n_bad = int((~kept_mask).sum())
    print(f"\n  graphs built       : {int(kept_mask.sum()):,}"
          + (f"  ({n_bad} unparseable, DROPPED)" if n_bad else ""))

    # ---- drop pairs whose compound failed to featurize ----------------------
    keep_row = kept_mask[pairs[:, 0]]
    print(f"  pairs before        : {len(pairs):,}")
    pairs, y = pairs[keep_row], y[keep_row]
    print(f"  pairs after         : {len(pairs):,}  ({int((~keep_row).sum())} dropped)")

    # Re-index compounds to the compacted set, so index == position in the
    # concatenated shard list. Off-by-one here corrupts every label silently.
    old2new = -np.ones(len(uniq), dtype=np.int64)
    old2new[kept_mask] = np.arange(int(kept_mask.sum()))
    pairs[:, 0] = old2new[pairs[:, 0]]
    assert pairs[:, 0].min() >= 0

    np.savez_compressed(os.path.join(C.CACHE_DIR, "pairs.npz"),
                        pairs=pairs, y=y)
    pd.DataFrame({"compound_idx": np.arange(int(kept_mask.sum())),
                  "smiles": uniq[kept_mask]}).to_csv(
        os.path.join(C.CACHE_DIR, "compound_index.csv"), index=False)

    C.write_manifest("build_graphs", extra={
        "n_compounds": int(kept_mask.sum()), "n_pairs": int(len(pairs)),
        "n_targets": len(tvocab), "node_dim": node_dim, "edge_dim": edim,
        "n_shards": n_shards, "unparseable": n_bad})

    print("\n" + "-" * 78)
    print(f"  compounds {int(kept_mask.sum()):,} | pairs {len(pairs):,} | "
          f"targets {len(tvocab):,} | node {node_dim} edge {edim}")
    print(f"  cache: {C.CACHE_DIR}")
    print("-" * 78, flush=True)


if __name__ == "__main__":
    sys.exit(main())
