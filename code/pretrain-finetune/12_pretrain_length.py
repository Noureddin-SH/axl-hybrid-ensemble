"""
12_pretrain_length.py  --  stage 11.1: how long should the encoder pre-train?

THE QUESTION. `pf_config.PRETRAIN` was hand-set: batch 512, lr 2e-3, 40 epochs.
Stage 10 searched the FINE-TUNING hyperparameters on top of that encoder and
found a winner, so the accepted graph configuration currently sits on an
encoder whose own settings were never measured. Training length is the single
biggest pre-training lever and the one that costs nothing to test, because
`02_pretrain.py` already wrote 20 checkpoints.

THE OBJECTIVE IS TRANSFER, NOT PRE-TRAINING LOSS. Every arm below is scored by
AXL 5-fold out-of-fold RMSE after fine-tuning, never by the encoder's own val
RMSE on the kinase corpus. Both numbers are printed side by side precisely so
the difference can be seen: the best-transferring checkpoint is often NOT the
best pre-training checkpoint, and if the best one is early, that is the finding.

WHAT IS HELD FIXED. The accepted stage 10 fine-tuning configuration, loaded
through `pf_config.load_tuned_gat()` so its held-out veto still applies. Only
the encoder weights change between arms. The scratch arm is a reference line,
not a candidate.

DISCIPLINE, THE SAME THREE THINGS THAT MADE THE v2 GRAPH SEARCH WORK.
  objective   5-fold OOF over all 2,988 compounds, SE about 0.0071, never a
              332-row validation slice
  selection   the ONE-SE RULE, preferring the EARLIEST checkpoint among those
              statistically tied, because a shorter pre-training run is the
              cheaper and simpler claim
  held out    the chosen checkpoint is re-scored against the incumbent encoder
              on four splits that took no part in the selection

NO LEAKAGE. Trains and scores inside train+val only; the 10% test split is
never loaded. Early stopping is nested, carved from each fold's own training
rows. `train_fold` and `oof_rmse` are copied VERBATIM from 08_optuna_gat.py as
 so that the numbers here are directly comparable with the
search's. They are a deliberate copy, not a shared helper: do not refactor
either into the other, and if one is changed the other's numbers stop being
comparable and both must be re-run.

ONE JOB AT A TIME. Takes a lock; refuses to start if another instance is live.

Run:  cd code/pretrain-finetune
      python -u 12_pretrain_length.py

Outputs: results/pretrain_length.csv, results/pretrain_length_best.json
"""
import os
import time

os.environ.setdefault("ABL_ARM", "optuna_search")

import numpy as np
import pandas as pd

import pf_config as C
import search_common as SC

ENC_DIMS = dict(hidden_dim=256, heads=8, num_layers=3)

# Every second epoch was checkpointed, 000 to 038. Scoring all 20 costs about
# 100 minutes for a curve that 7 points already resolve; these span the run.
EPOCHS = [4, 10, 16, 22, 28, 34, 38]


def main():
    C.banner("stage 11.1 :: pre-training length, scored by TRANSFER")
    lock = C.acquire_lock("pretrain_length")
    try:
        _run()
    finally:
        C.release_lock(lock)


def _run():
    import ablation_config as A
    A.set_arm("optuna_search")
    # Without this the arm falls back to DEFAULT_FEATURES: edge width 6 instead
    # of 10 and head-concat off, and the pre-trained encoder then refuses to
    # load. Every other search script in this folder does the same thing.
    A.FEATURES["optuna_search"] = dict(C.SEARCH_FEATURES)

    import torch
    import torch.nn as nn
    from torch_geometric.loader import DataLoader as GeoLoader
    from sklearn.model_selection import KFold

    import axl_common
    axl_common.MASTER_CSV = C.MASTER_CSV
    from axl_common import get_split
    from axl_gat import build_graphs, scale_graphs, HybridGAT, edge_dim

    G = C.GAT_SEARCH
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {dev}")

    # ---- the fine-tuning configuration, held fixed across every arm --------
    tuned, why = C.load_tuned_gat()
    if tuned is None:
        raise SystemExit(
            f"  STOP: no accepted graph configuration to sit on ({why}).\n"
            f"  Stage 11.1 varies the ENCODER underneath a fixed fine-tuning\n"
            f"  configuration. Without one there is nothing to hold constant.")
    print(f"  fine-tuning config: {why}")
    base = dict(tuned)
    base.update(ENC_DIMS)              # the encoder's architecture is fixed
    for k in ("dropout", "lr", "weight_decay", "batch_size", "enc_lr_mult"):
        if k not in base:
            raise SystemExit(f"  STOP: tuned config is missing {k!r}: {base}")
    print(f"    lr {base['lr']:.6g}  enc_lr_mult {base['enc_lr_mult']:.4g}  "
          f"dropout {base['dropout']:.4g}  wd {base['weight_decay']:.4g}  "
          f"batch {base['batch_size']}")

    # ---- the arms. Encoder weights are the ONLY thing that varies. ---------
    def epoch_ckpt(ep):
        return os.path.join(C.CKPT_DIR, f"pretrain_epoch_{ep:03d}.pt")

    def load_epoch_encoder(ep):
        """The epoch checkpoints hold the WHOLE multi-task net's training
        state; encoder_pretrained.pt holds the bare encoder. Pull the backbone
        out and strip the prefix so it loads into HybridGAT.gat_layers."""
        ck = torch.load(epoch_ckpt(ep), map_location="cpu", weights_only=False)
        pre = "backbone.gat_layers."
        sd = {k[len(pre):]: v for k, v in ck["model"].items()
              if k.startswith(pre)}
        if not sd:
            raise SystemExit(f"  STOP: no {pre}* keys in {epoch_ckpt(ep)}")
        vr = None
        for h in reversed(ck.get("hist") or []):
            if int(h.get("epoch", -1)) == int(ck.get("epoch", -2)):
                v = h.get("val_rmse")
                vr = float(v) if v is not None else None
                break
        return sd, vr

    missing = [ep for ep in EPOCHS if not os.path.exists(epoch_ckpt(ep))]
    if missing:
        raise SystemExit(f"  STOP: checkpoints absent for epochs {missing}. "
                         f"Stage 11.1 is only free because they are on disk.")

    arms = []            # (name, epoch_for_ordering, state_dict, pre_val_rmse)
    for ep in EPOCHS:
        sd, vr = load_epoch_encoder(ep)
        arms.append((f"epoch_{ep:03d}", ep, sd, vr))

    inc_p = os.path.join(C.CKPT_DIR, "encoder_pretrained.pt")
    if not os.path.exists(inc_p):
        raise SystemExit(f"  STOP: the incumbent encoder {inc_p} is absent.")
    inc_ck = torch.load(inc_p, map_location="cpu", weights_only=False)
    inc_ep = int(inc_ck.get("epoch", -1))
    inc_vr = inc_ck.get("val_rmse")
    arms.append(("incumbent", inc_ep, inc_ck["gat_layers"],
                 float(inc_vr) if inc_vr is not None else None))
    print(f"  incumbent encoder: best-val epoch {inc_ep}, "
          f"corpus val RMSE {inc_vr}")
    print(f"  arms: {len(arms)} encoders + 1 scratch reference\n", flush=True)

    # ---- data. train+val only; the test split is never loaded. -------------
    pools = {}

    def pool(regime, seed):
        if (regime, seed) not in pools:
            axl_common.set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va], ignore_index=True)
            pools[(regime, seed)] = build_graphs(full)
            print(f"  {regime:<9} seed {seed:>3}: "
                  f"{len(pools[(regime, seed)])} compounds "
                  f"(test {len(te)} NOT loaded)", flush=True)
        return pools[(regime, seed)]

    key = (G["search_regime"], G["search_seed"])
    sel_pool = pool(*key)
    n_obj = len(sel_pool)
    node_dim = sel_pool[0].x.shape[1]
    ed = edge_dim()
    C.assert_encoder_compatible(node_dim, ed, where="12_pretrain_length.py")
    se = SC.rmse_se(0.55, n_obj)
    print(f"  node {node_dim} / edge {ed} | objective on {n_obj} compounds, "
          f"SE ~ {se:.4f}\n", flush=True)

    # ---- VERBATIM from 08_optuna_gat.py,. See the docstring. ----
    def train_fold(cfg, enc_sd, g_tr, g_va, seed):
        """Train on g_tr with NESTED early stopping, return preds on g_va."""
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(g_tr))
        n_es = max(int(0.12 * len(g_tr)), 40)
        es = [g_tr[i] for i in perm[:n_es]]
        inner = [g_tr[i] for i in perm[n_es:]]
        s_in, s_es, s_va = scale_graphs(inner, es, g_va)  # scaler on inner only
        torch.manual_seed(seed)
        m = HybridGAT(node_dim, ed, cfg["hidden_dim"], cfg["heads"],
                      cfg["dropout"], cfg["num_layers"]).to(dev)
        if enc_sd is not None:
            m.gat_layers.load_state_dict(enc_sd, strict=True)
            eid = {id(p) for p in m.gat_layers.parameters()}
            groups = [{"params": list(m.gat_layers.parameters()),
                       "lr": cfg["lr"] * cfg["enc_lr_mult"]},
                      {"params": [p for p in m.parameters() if id(p) not in eid],
                       "lr": cfg["lr"]}]
        else:
            groups = [{"params": list(m.parameters()), "lr": cfg["lr"]}]
        opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min",
                                                           factor=0.5,
                                                           patience=6)
        crit = nn.MSELoss()
        tl = GeoLoader(s_in, batch_size=cfg["batch_size"], shuffle=True)
        el = GeoLoader(s_es, batch_size=256)
        y_es = np.array([float(g.y) for g in s_es])
        best, bad, best_state = float("inf"), 0, None
        for _ in range(G["epoch_cap"]):
            m.train()
            for d in tl:
                d = d.to(dev)
                opt.zero_grad(set_to_none=True)
                crit(m(d), d.y).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                p = np.concatenate([m(d.to(dev)).cpu().numpy() for d in el])
            v = float(np.sqrt(((p - y_es) ** 2).mean()))
            sched.step(v)
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {k: t.detach().clone()
                              for k, t in m.state_dict().items()}
            else:
                bad += 1
                if bad >= G["patience"]:
                    break
        if best_state is not None:
            m.load_state_dict(best_state)
        m.eval()
        with torch.no_grad():
            return np.concatenate([m(d.to(dev)).cpu().numpy()
                                   for d in GeoLoader(s_va, batch_size=256)])

    def oof_rmse(cfg, enc_sd, graphs, seed):
        y = np.array([float(g.y) for g in graphs])
        oof = np.zeros(len(y))
        kf = KFold(C.N_FOLDS, shuffle=True, random_state=seed)
        for tri, vli in kf.split(np.arange(len(y))):
            oof[vli] = train_fold(cfg, enc_sd, [graphs[i] for i in tri],
                                  [graphs[i] for i in vli], seed)
        return float(np.sqrt(((oof - y) ** 2).mean()))
    # ---- end verbatim block ------------------------------------------------

    # ---- phase 1: the transfer curve ---------------------------------------
    t0 = time.time()
    rows = []
    print(f"  PHASE 1: transfer of each checkpoint, "
          f"{G['search_regime']} seed {G['search_seed']}\n", flush=True)

    r = oof_rmse(base, None, sel_pool, G["search_seed"])
    rows.append(dict(arm="scratch", epoch=None, pretrain_val_rmse=None,
                     transfer_oof_rmse=r, candidate=False))
    print(f"    {'scratch':<12} pre-train    -     transfer {r:.4f}   "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    for name, ep, sd, vr in arms:
        r = oof_rmse(base, sd, sel_pool, G["search_seed"])
        rows.append(dict(arm=name, epoch=ep, pretrain_val_rmse=vr,
                         transfer_oof_rmse=r, candidate=True))
        pv = f"{vr:.4f}" if vr is not None else "  -   "
        print(f"    {name:<12} pre-train {pv}  transfer {r:.4f}   "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS_DIR, "pretrain_length.csv"), index=False)

    # ---- selection. One SE, earliest checkpoint among the tied. ------------
    cand = [(i, row["transfer_oof_rmse"],
             {"epoch": row["epoch"], "arm": row["arm"]})
            for i, row in enumerate(rows) if row["candidate"]]
    print()
    chosen_i, chosen_p, info = SC.select_one_se(
        cand, n_obj, 1, lambda p: float(p["epoch"]), verbose=True)
    chosen = rows[chosen_i]
    inc_row = next(r for r in rows if r["arm"] == "incumbent")
    print(f"\n  chosen: {chosen['arm']} at {chosen['transfer_oof_rmse']:.4f}")
    print(f"  incumbent: {inc_row['transfer_oof_rmse']:.4f}")

    # Does the pre-training loss rank the checkpoints the same way transfer
    # does? This is the question 11.1 exists to answer, so measure it.
    sub = df[df["candidate"] & df["pretrain_val_rmse"].notna()]
    rho = None
    if len(sub) >= 3:
        rho = float(sub["pretrain_val_rmse"].corr(sub["transfer_oof_rmse"],
                                                  method="spearman"))
        print(f"\n  Spearman(pre-training val RMSE, transfer OOF RMSE) over "
              f"{len(sub)} checkpoints: {rho:+.3f}")
        print("    +1 would mean the best pre-training checkpoint is also the "
              "best transferring one.")

    # ---- phase 2: held-out check, only if the choice actually moves --------
    delta = chosen["transfer_oof_rmse"] - inc_row["transfer_oof_rmse"]
    held = []
    if chosen["arm"] == "incumbent":
        verdict = ("NO CHANGE: the one-SE rule chose the incumbent encoder. "
                   "Training length is not a lever here.")
        print(f"\n  {verdict}")
    elif delta > -se:
        verdict = (f"NO CHANGE: {chosen['arm']} is {delta:+.4f} against the "
                   f"incumbent, inside one SE ({se:.4f}). Statistically tied, "
                   f"so there is nothing to carry forward.")
        print(f"\n  {verdict}")
    else:
        print(f"\n  PHASE 2: {chosen['arm']} beats the incumbent by "
              f"{delta:+.4f}, more than one SE. Scoring both on "
              f"{len(G['holdout'])} splits held out of the selection.\n",
              flush=True)
        chosen_sd = next(a[2] for a in arms if a[0] == chosen["arm"])
        wins = 0
        for regime, seed in G["holdout"]:
            gp = pool(regime, seed)
            rc = oof_rmse(base, chosen_sd, gp, seed)
            ri = oof_rmse(base, inc_ck["gat_layers"], gp, seed)
            held.append(dict(regime=regime, seed=seed, chosen=rc,
                             incumbent=ri, delta=rc - ri))
            wins += int(rc < ri)
            print(f"    {regime:<9} seed {seed:>3}: chosen {rc:.4f}  "
                  f"incumbent {ri:.4f}  delta {rc - ri:+.4f}", flush=True)
        mean_d = float(np.mean([h["delta"] for h in held]))
        if wins == len(held) and mean_d < 0:
            verdict = (f"ACCEPTED: {chosen['arm']} wins {wins} of {len(held)} "
                       f"unseen splits, mean {mean_d:+.4f}.")
        else:
            verdict = (f"REJECTED: {chosen['arm']} wins only {wins} of "
                       f"{len(held)} unseen splits, mean {mean_d:+.4f}. The "
                       f"phase 1 gain did not survive selection-free splits.")
        print(f"\n  {verdict}")
        pd.DataFrame(held).to_csv(
            os.path.join(C.RESULTS_DIR, "pretrain_length_holdout.csv"),
            index=False)

    out = dict(stage="11.1", chosen_arm=chosen["arm"],
               chosen_epoch=chosen["epoch"],
               chosen_transfer=chosen["transfer_oof_rmse"],
               incumbent_transfer=inc_row["transfer_oof_rmse"],
               scratch_transfer=rows[0]["transfer_oof_rmse"],
               delta_vs_incumbent=delta, se=se, one_se_info=info,
               spearman_pretrain_vs_transfer=rho, holdout=held,
               verdict=verdict, fine_tune_config=base,
               minutes=round((time.time() - t0) / 60, 1))
    C.atomic_save(out, os.path.join(C.RESULTS_DIR, "pretrain_length_best.json"))
    C.write_manifest("pretrain_length", out)
    print(f"\n  total {(time.time() - t0) / 60:.1f} min")
    print("  -> results/pretrain_length.csv, results/pretrain_length_best.json")


if __name__ == "__main__":
    main()
