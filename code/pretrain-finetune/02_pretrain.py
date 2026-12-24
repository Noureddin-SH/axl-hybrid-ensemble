"""
Phase 1, step 2: multi-task pre-training of the GATv2 encoder on the pan-kinase
corpus, conditioned on a learned per-target embedding.

THE MODEL. `PretrainNet` COMPOSES a real `HybridGAT` and reuses its
`gat_layers` untouched, so the encoder geometry is guaranteed identical to arm
29 by construction rather than by my retyping it. Only `gat_layers` is exported
for phase 2; the pre-training head is thrown away, which is why it can differ
freely (it carries the target embedding, which arm 29 has no use for).

THE SPLIT IS BY COMPOUND, NEVER BY ROW. A compound tested against five kinases
is five rows. Splitting rows would put the same structure in train and val.
the project notes, "How to build Tier 2", step 3b.

CRASH SAFETY. Checkpoints are written atomically every PRETRAIN["ckpt_every"]
epochs plus on every new best. `--resume` restarts from `last.pt` with the
optimizer, scheduler, epoch counter and RNG states restored, so an interrupted
run continues rather than starting over.

Outputs:
  checkpoints/pretrain_last.pt, pretrain_best.pt, pretrain_epoch_NNN.pt
  checkpoints/encoder_pretrained.pt     <- the ONLY thing phase 2 reads
  results/pretrain_history.csv, figures/pretrain_curve.png
"""
import argparse
import json
import os
import random
import sys
import time

os.environ.setdefault("ABL_ARM", "pretrain_kinase")

import numpy as np
import pandas as pd

import pf_config as C


def load_cache():
    import torch
    graphs = []
    s = 0
    while True:
        p = os.path.join(C.CACHE_DIR, f"graphs_shard_{s:03d}.pt")
        if not os.path.exists(p):
            break
        graphs.extend(torch.load(p, weights_only=False)["graphs"])
        s += 1
    if not graphs:
        sys.exit("no graph shards; run 01_build_graphs.py first")
    z = np.load(os.path.join(C.CACHE_DIR, "pairs.npz"))
    with open(os.path.join(C.CACHE_DIR, "target_vocab.json"), encoding="utf-8") as fh:
        tvocab = json.load(fh)
    return graphs, z["pairs"], z["y"], tvocab


ENC_DIMS_OVERRIDE = None       # set from --enc-dims in main()


def build_net(node_dim, edge_dim, n_targets):
    import torch
    import torch.nn as nn
    from torch_geometric.nn import global_mean_pool, global_max_pool
    import torch.nn.functional as F
    from axl_gat import HybridGAT
    # ENCODER SHAPE FROM pf_config, not from axl_gat.GAT_OPTUNA. Changed
    #. The two agree at 256 / 8 heads / 3 layers, so this changes no
    # weight - but GAT_OPTUNA is the OLD hand-set fine-tuning config, and
    # reading an encoder's shape from it invites someone to "update" it later
    # and silently desynchronize the encoder from what 03_finetune.py expects.
    # ENC_DIMS is the single definition both stages read.
    ED = ENC_DIMS_OVERRIDE or dict(hidden_dim=256, heads=8, num_layers=3)
    if ENC_DIMS_OVERRIDE is None:
        assert (ED["hidden_dim"], ED["heads"], ED["num_layers"]) == (256, 8, 3)

    class PretrainNet(nn.Module):
        def __init__(self):
            super().__init__()
            # A real HybridGAT, built with arm 29's switches. We use its
            # gat_layers and nothing else, which makes the exported encoder
            # shape-identical to phase 2's by construction.
            # PRE-TRAINING dropout is HAND-SET and has never been searched:
            # stages 11.2 and 11.3 did not run. It used to be read from
            # GAT_OPTUNA["dropout_rate"] (0.207), which is the OLD fine-tuning
            # value and was never chosen for pre-training. Same number, stated
            # honestly and in one place. Do not describe it as optimized.
            self.backbone = HybridGAT(node_dim, edge_dim,
                                      ED["hidden_dim"], ED["heads"],
                                      C.PRETRAIN["dropout"], ED["num_layers"])
            self.dropout_rate = self.backbone.dropout_rate
            self.num_layers = self.backbone.num_layers
            self.n_desc = self.backbone.n_desc if self.backbone.use_descriptors else 0
            self.tgt_emb = nn.Embedding(n_targets, C.PRETRAIN["target_emb_dim"])
            h = C.PRETRAIN["head_hidden"]
            din = ED["hidden_dim"] * 2 + self.n_desc + C.PRETRAIN["target_emb_dim"]
            self.head = nn.Sequential(
                nn.Linear(din, h), nn.BatchNorm1d(h), nn.ReLU(),
                nn.Dropout(self.dropout_rate), nn.Linear(h, 1))

        def encode(self, data):
            """Byte-for-byte the gat_layers half of HybridGAT._body."""
            x, ei, ea = data.x, data.edge_index, data.edge_attr
            x = F.elu(self.backbone.gat_layers[0](x, ei, edge_attr=ea))
            x = F.dropout(x, p=self.dropout_rate, training=self.training)
            for i in range(1, self.num_layers):
                res = x
                x = F.elu(self.backbone.gat_layers[i](x, ei, edge_attr=ea))
                if i < self.num_layers - 1:
                    x = F.dropout(x, p=self.dropout_rate, training=self.training)
                x = x + res
            return torch.cat([global_mean_pool(x, data.batch),
                              global_max_pool(x, data.batch)], dim=1)

        def forward(self, data):
            pooled = [self.encode(data)]
            if self.n_desc:
                pooled.append(data.global_features.squeeze(1))
            pooled.append(self.tgt_emb(data.tgt.view(-1)))
            return self.head(torch.cat(pooled, dim=1)).view(-1)

    return PretrainNet()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="2 epochs on 5%% of pairs")
    # STEP 4,. The representation saturates at 256/8/3 over 36-dim
    # atom features: two encoders trained on 169k and 262k compounds are
    # orthogonal in weight space (cosine 0.0093) yet agree at CKA 0.9783 on
    # what they encode. More molecules of the same kind cannot change that, so
    # the only remaining route is a different architecture. Anything other
    # than 256,8,3 produces an encoder that does NOT transfer to the searched
    # fine-tuning configuration, so it writes to its own checkpoint name.
    ap.add_argument("--enc-dims", default="256,8,3",
                    help="hidden,heads,layers for the encoder")
    ap.add_argument("--out-suffix", default="",
                    help="suffix for the checkpoint names, e.g. _big")
    # TARGET CONDITIONING,. Measured after the 262k run: the target
    # embedding moved about 8% from random initialization (mean row norm 8.678
    # against ~8.00 untrained), TYRO3 ranked 167 of 405 among MERTK's
    # neighbours, and receptor tyrosine kinases showed no clustering
    # (permutation p = 0.59). The conditioning did not learn kinase biology.
    #
    # WHY. The embedding shares ONE parameter group with the whole network, so
    # it gets the same learning rate, while its gradient is sparse: only the
    # targets in a batch update, and the corpus is heavily skewed (EGFR 17,122
    # rows, many targets a single row). It also only has to explain the
    # WITHIN-compound variance, 14.7% of the total, and 72.4% of compounds
    # carry exactly one target, so for most rows the molecule alone determines
    # the label and the target can simply be ignored.
    #
    # These flags give the table its own group: a higher rate so it moves, and
    # no weight decay, standard for embeddings because decoupled decay shrinks
    # every row each step while gradients reach only a few.
    ap.add_argument("--emb-lr-mult", type=float, default=1.0,
                    help="learning-rate multiplier for the target embedding")
    ap.add_argument("--emb-no-wd", action="store_true",
                    help="exclude the target embedding from weight decay")
    args = ap.parse_args()

    global ENC_DIMS_OVERRIDE
    _ed = [int(x) for x in args.enc_dims.split(",")]
    ENC_DIMS_OVERRIDE = dict(hidden_dim=_ed[0], heads=_ed[1], num_layers=_ed[2])
    SFX = args.out_suffix
    C.banner("phase 1 step 2 :: pre-train encoder")
    print(f"  ENC DIMS : {ENC_DIMS_OVERRIDE}"
          + ("" if (_ed == [256, 8, 3]) else
             "   NOT the searched geometry; this encoder transfers only to a "
             "fine-tune using the SAME dims"))
    if SFX:
        print(f"  checkpoints suffixed {SFX}; the 256/8/3 encoder is untouched")
    import ablation_config as A
    A.set_arm("pretrain_kinase")
    # SEARCH_FEATURES, matching 01_build_graphs.py,
    # 02b_embed.py and 03_finetune.py. Graph features are identical under both
    # dicts, so this changes no encoder weight; it is changed so no stage in
    # the chain disagrees about which configuration the run belongs to.
    A.FEATURES["pretrain_kinase"] = dict(C.SEARCH_FEATURES)

    import torch
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader as GeoLoader
    from sklearn.preprocessing import StandardScaler

    P = dict(C.PRETRAIN)
    if args.smoke:
        P["epochs"], P["ckpt_every"] = 2, 1

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {dev}")
    if dev.type != "cuda":
        print("  WARNING: no GPU. This will be very slow.")

    graphs, pairs, y, tvocab = load_cache()
    node_dim = int(graphs[0].x.shape[1])
    edge_dim = int(graphs[0].edge_attr.shape[1])
    C.assert_encoder_compatible(node_dim, edge_dim, where="02_pretrain")
    print(f"  graphs {len(graphs):,} | pairs {len(pairs):,} | targets {len(tvocab):,}")

    # ---- compound-level split ---------------------------------------------
    rng = np.random.RandomState(42)
    n_comp = len(graphs)
    perm = rng.permutation(n_comp)
    n_val = int(round(P["val_frac"] * n_comp))
    val_comp = np.zeros(n_comp, dtype=bool)
    val_comp[perm[:n_val]] = True
    is_val = val_comp[pairs[:, 0]]
    print(f"  split BY COMPOUND: train {n_comp - n_val:,} / val {n_val:,} compounds"
          f"  ->  train {int((~is_val).sum()):,} / val {int(is_val.sum()):,} pairs")
    assert not (set(pairs[is_val, 0]) & set(pairs[~is_val, 0])), \
        "a compound appears in both splits; the split leaked"

    if args.smoke:
        keep = rng.rand(len(pairs)) < 0.05
        pairs, y, is_val = pairs[keep], y[keep], is_val[keep]
        print(f"  SMOKE: {len(pairs):,} pairs")

    # ---- descriptor scaler, fitted on TRAIN compounds only -----------------
    tr_comp = np.unique(pairs[~is_val, 0])
    sc = StandardScaler().fit(np.stack([graphs[i].raw_global.numpy() for i in tr_comp]))
    allg = sc.transform(np.stack([g.raw_global.numpy() for g in graphs]))
    gf = torch.tensor(allg, dtype=torch.float)
    # This wrote one untagged file, so EVERY pre-training
    # run overwrote the previous run's scaler. Nothing in the queue reads it
    # (only 02b_embed.py does, and XGB_EXTRA_FEATURES is off both ways), so no
    # result was wrong, but the artefact for every earlier encoder was lost.
    # The untagged copy is still written so 02b_embed.py keeps working
    # unchanged; the suffixed copy is the one that survives the next run.
    _scaler = {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist()}
    C.atomic_save(_scaler, os.path.join(C.CKPT_DIR, "pretrain_desc_scaler.json"))
    if SFX:
        C.atomic_save(_scaler,
                      os.path.join(C.CKPT_DIR, f"pretrain_desc_scaler{SFX}.json"))

    def make(idx):
        out = []
        for r in idx:
            ci, ti = int(pairs[r, 0]), int(pairs[r, 1])
            g = graphs[ci]
            out.append(Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr,
                            global_features=gf[ci].view(1, -1),
                            y=torch.tensor([float(y[r])]),
                            tgt=torch.tensor([ti], dtype=torch.long)))
        return out

    tr = make(np.where(~is_val)[0])
    va = make(np.where(is_val)[0])
    tl = GeoLoader(tr, batch_size=P["batch_size"], shuffle=True,
                   num_workers=P["num_workers"], drop_last=True)
    vl = GeoLoader(va, batch_size=P["batch_size"] * 2, shuffle=False,
                   num_workers=P["num_workers"])

    net = build_net(node_dim, edge_dim, len(tvocab)).to(dev)
    n_par = sum(p.numel() for p in net.parameters())
    n_enc = sum(p.numel() for p in net.backbone.gat_layers.parameters())
    print(f"  parameters: {n_par:,} total, {n_enc:,} in the encoder")

    # TARGET-EMBEDDING PARAMETER GROUP,. Defaults reproduce the
    # previous single-group behaviour exactly, so nothing already measured
    # changes unless a flag is passed.
    emb_ids = {id(q) for q in net.tgt_emb.parameters()}
    rest = [q for q in net.parameters() if id(q) not in emb_ids]
    groups = [{"params": rest, "lr": P["lr"],
               "weight_decay": P["weight_decay"]},
              {"params": list(net.tgt_emb.parameters()),
               "lr": P["lr"] * args.emb_lr_mult,
               "weight_decay": 0.0 if args.emb_no_wd else P["weight_decay"]}]
    opt = torch.optim.AdamW(groups)
    emb0 = net.tgt_emb.weight.detach().cpu().clone()
    print(f"  target embedding: lr x{args.emb_lr_mult}, weight decay "
          f"{'OFF' if args.emb_no_wd else 'on'}")
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[P["lr"], P["lr"] * args.emb_lr_mult],
        total_steps=P["epochs"] * max(len(tl), 1),
        # pct_start must sit strictly inside (0, 1). warmup/epochs hits 1.0
        # whenever epochs <= warmup (e.g. --smoke), and OneCycleLR then
        # divides by a zero-length anneal phase. Clamped, not hoped for.
        pct_start=min(max(P["warmup_epochs"] / max(P["epochs"], 1), 0.02), 0.5))
    lossf = torch.nn.MSELoss()
    use_amp = bool(P["amp"]) and dev.type == "cuda"

    start_ep, best, bad, hist = 0, float("inf"), 0, []
    last_p = os.path.join(C.CKPT_DIR, f"pretrain_last{SFX}.pt")
    if args.resume and os.path.exists(last_p):
        ck = torch.load(last_p, map_location=dev, weights_only=False)
        # RESUMING ACROSS A CORPUS CHANGE. `--resume` is
        # the natural thing to type after a three-hour job dies, and
        # pretrain_last.pt from the 169,502-compound run sat on disk at epoch
        # 39 with n_targets=452 while the 303k corpus has 430. load_state_dict
        # would raise a shape mismatch deep in the embedding table, which is
        # the RIGHT failure but an unreadable one in the middle of a recovery.
        # Fail here instead, and say what to do.
        ck_n = ck.get("n_targets")
        if ck_n is not None and int(ck_n) != int(len(tvocab)):
            sys.exit(
                f"  STOP: refusing to resume across a corpus change.\n"
                f"  checkpoint {os.path.basename(last_p)} was trained on "
                f"{ck_n} targets; this corpus has {len(tvocab)}.\n"
                f"  Resuming would load a target-embedding table of the wrong "
                f"size, and if the counts ever HAPPENED to match it would "
                f"silently continue the old encoder on new data.\n"
                f"  Delete checkpoints/pretrain_last.pt (and pretrain_best.pt, "
                f"pretrain_epoch_*.pt) and start fresh, or re-run without "
                f"--resume.")
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); start_ep = ck["epoch"] + 1
        best, bad, hist = ck["best"], ck["bad"], ck["hist"]
        torch.set_rng_state(ck["rng_torch"].cpu())
        np.random.set_state(ck["rng_numpy"]); random.setstate(ck["rng_python"])
        print(f"  RESUMED from epoch {start_ep}, best val {best:.4f}")

    def save_ck(path, ep):
        C.atomic_save({"model": net.state_dict(), "opt": opt.state_dict(),
                       "sched": sched.state_dict(), "epoch": ep, "best": best,
                       "bad": bad, "hist": hist,
                       "rng_torch": torch.get_rng_state(),
                       "rng_numpy": np.random.get_state(),
                       "rng_python": random.getstate(),
                       "features": dict(C.SEARCH_FEATURES),
                       "node_dim": node_dim, "edge_dim": edge_dim,
                       "n_targets": len(tvocab)}, path, torch_mod=torch)

    print(f"\n  {P['epochs']} epochs, batch {P['batch_size']}, "
          f"{len(tl)} steps/epoch, amp={use_amp}\n", flush=True)
    t0 = time.time()
    for ep in range(start_ep, P["epochs"]):
        net.train(); tot = n = 0
        te = time.time()
        for batch in tl:
            batch = batch.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = lossf(net(batch), batch.y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), P["grad_clip"])
            opt.step(); sched.step()
            tot += float(loss) * batch.num_graphs; n += batch.num_graphs
        tr_mse = tot / max(n, 1)

        net.eval(); pe, ye = [], []
        with torch.no_grad():
            for batch in vl:
                batch = batch.to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    pe.append(net(batch).float().cpu().numpy())
                ye.append(batch.y.view(-1).cpu().numpy())
        pe, ye = np.concatenate(pe), np.concatenate(ye)
        va_rmse = float(np.sqrt(((pe - ye) ** 2).mean()))
        va_r2 = float(1 - ((pe - ye) ** 2).sum() / ((ye - ye.mean()) ** 2).sum())
        hist.append({"epoch": ep, "train_mse": tr_mse, "val_rmse": va_rmse,
                     "val_r2": va_r2, "lr": sched.get_last_lr()[0],
                     "seconds": round(time.time() - te, 1)})
        # the third untagged write found in this file. The
        # per-epoch curve for the 169k, _big, _cond, _xl and _bigcond runs was
        # overwritten in turn; only the run in progress ever survived. The
        # numbers themselves are recoverable from the run logs, which echo
        # every epoch line, and 24_recover_pretrain_history.py does that.
        pd.DataFrame(hist).to_csv(
            os.path.join(C.RESULTS_DIR, "pretrain_history.csv"), index=False)
        if SFX:
            pd.DataFrame(hist).to_csv(
                os.path.join(C.RESULTS_DIR, f"pretrain_history{SFX}.csv"),
                index=False)

        flag = ""
        if va_rmse < best - 1e-4:
            best, bad = va_rmse, 0
            save_ck(os.path.join(C.CKPT_DIR, f"pretrain_best{SFX}.pt"), ep)
            C.atomic_save({"gat_layers": net.backbone.gat_layers.state_dict(),
                           "node_dim": node_dim, "edge_dim": edge_dim,
                           "features": dict(C.SEARCH_FEATURES), "epoch": ep,
                           "val_rmse": va_rmse},
                          os.path.join(C.CKPT_DIR, f"encoder_pretrained{SFX}.pt"),
                          torch_mod=torch)
            flag = "  <- best, encoder exported"
        else:
            bad += 1
        save_ck(last_p, ep)
        if P["ckpt_every"] and ep % P["ckpt_every"] == 0:
            save_ck(os.path.join(C.CKPT_DIR, f"pretrain_epoch_{ep:03d}{SFX}.pt"), ep)

        print(f"    epoch {ep:>3}  train_mse {tr_mse:.4f}  val_rmse {va_rmse:.4f}  "
              f"val_r2 {va_r2:+.4f}  {hist[-1]['seconds']:.0f}s{flag}", flush=True)
        if bad >= P["patience"]:
            print(f"    early stop: {bad} epochs without improvement")
            break

    # DID THE TABLE MOVE? Printed every run, because the
    # previous one had to be discovered by unpickling a checkpoint afterwards.
    #
    # ORDER MATTERS after this crashed a completed 52-minute
    # run: the manifest below reads `_rel`, so `_rel` must be computed BEFORE
    # the manifest, not after it. The first version had them the other way
    # round and died with UnboundLocalError at the very last step, after all
    # 40 epochs had finished and the encoder had been exported. The training
    # survived; the manifest and the two downstream stages did not.
    _e1 = net.tgt_emb.weight.detach().cpu()
    _rel = float((_e1 - emb0).norm() / emb0.norm())
    print(f"\n  target embedding moved {100 * _rel:.1f}% from initialization "
          f"(mean row norm {float(_e1.norm(dim=1).mean()):.3f}, untrained "
          f"{float(emb0.norm(dim=1).mean()):.3f})")
    if _rel < 0.25:
        print("  WARNING: the target conditioning barely trained. Any "
              "'multi-task' or 'target-conditioned' description of this run "
              "is unsupported until 18_target_embedding.py says otherwise.")

    # and this one MATTERED. The stage name was the constant
    # "pretrain", so every run overwrote manifest_pretrain.json: the git sha,
    # corpus md5, PRETRAIN dict and encoder parameter count for the 169k, _big,
    # _cond and _xl runs were all destroyed in turn. **The _big encoder is the
    # one behind the best result in the project and its manifest is gone.**
    # The configuration is reconstructible from pf_config.PRETRAIN plus the
    # --enc-dims and --out-suffix in run_queue_20260923.sh and the checkpoint's
    # own stored fields, but the provenance record itself is not.
    # `out_suffix` is recorded below so a manifest can name its own run, which
    # the old ones could not: manifest_pretrain_bigcond.json had to be
    # identified by its enc_dims and emb_lr_mult.
    C.write_manifest("pretrain" + SFX, extra={
        "out_suffix": SFX or "(none)",
        "epochs_run": len(hist), "best_val_rmse": best,
        "n_pairs": int(len(pairs)), "n_compounds": int(n_comp),
        "n_targets": len(tvocab), "encoder_params": int(n_enc),
        # the conditioning settings and what they achieved, recorded so a
        # later run cannot be compared against this one without knowing them
        "enc_dims": ENC_DIMS_OVERRIDE,
        "emb_lr_mult": float(args.emb_lr_mult),
        "emb_weight_decay": 0.0 if args.emb_no_wd else P["weight_decay"],
        "emb_moved_frac": _rel,
        "minutes": round((time.time() - t0) / 60, 1)})

    print("\n" + "-" * 78)
    print(f"  best val RMSE {best:.4f} over {len(hist)} epochs, "
          f"{(time.time()-t0)/60:.1f} min")
    print(f"  encoder -> {os.path.join(C.CKPT_DIR, f'encoder_pretrained{SFX}.pt')}")
    print("-" * 78, flush=True)


if __name__ == "__main__":
    sys.exit(main())
