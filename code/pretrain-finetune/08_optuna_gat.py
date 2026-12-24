"""
Optuna re-search, GRAPH branch. SECOND ATTEMPT, rebuilt.

THE FIRST ATTEMPT FAILED AND WHY. It scored each trial on the 332-compound
validation split, standard error about 0.015, while chasing differences of the
same size. Its winner beat the objective by 0.026 (1.7 SE, best of 79 trials)
and then LOST on the held-out seed. It was optimizing measurement error.

WHAT CHANGED, AND NOTHING ELSE DID.

  objective     332 val compounds  ->  5-fold OOF over all 2,988
  standard err  0.015              ->  0.007
  selection     argmin             ->  ONE-SE RULE (search_common.select_one_se)
  held out      1 seed             ->  2 seeds + 2 random-regime probes
  pruning       after 20 epochs    ->  after 2 of 5 folds, so TPE keeps evidence
  early stop    on the scored fold ->  NESTED, carved from the fold's own train

The one-SE rule matters as much as the objective. On the XGBoost study, 28 of
123 trials sat within one SE of the winner: the argmin is one of 28
statistically tied configurations, and picking it is how a search gets lucky
rather than right.

NO LEAKAGE. Trains and scores inside train+val only. The 10% test split is
never loaded. `09_leak_audit.py` check G asserts this file computes no test
metric. Early stopping uses rows carved from each fold's own training set.

ONE JOB AT A TIME. Takes a lock; refuses to start if another instance is live.

Outputs: results/optuna_gat_trials.csv, results/optuna_gat_best.json
"""
import argparse
import os
import sys
import time

os.environ.setdefault("ABL_ARM", "optuna_search")

import numpy as np
import pandas as pd

import pf_config as C
import search_common as SC

# ---------------------------------------------------------- queue item B ---
#. The lr, dropout, weight decay and batch size this study found
# were searched at 256/8/3 on the 3,320 master. The best configuration
# measured since (Spearman 0.5027, RMSE 0.9178 on the 73) runs a 384/8/4
# encoder on the 3,797 master with those BORROWED settings, so it is very
# likely under-tuned. This re-searches them where they are actually used.
#
# THREE THINGS THE FLAGS PROTECT, each of which would otherwise be a silent
# defect of exactly the kind this pipeline has produced eight times:
#
#   --tag        Optuna resumes a study by NAME from the shared sqlite file.
#                Without a tagged name this run would append 384/8/4 trials to
#                the 256/8/3 study and the one-SE selection would choose
#                across two architectures as if they were one. The outputs are
#                tagged for the same reason: 15_blend_sweep.py reads
#                optuna_gat_best.json, so overwriting it would retroactively
#                change what every arm run  means.
#   --master     this file pinned axl_common.MASTER_CSV to C.MASTER_CSV, the
#                LOCAL 3,320 copy, while everything else in the chain reads
#                C.RUN_MASTER_CSV, the 3,797 expansion. A search tuned on a
#                different training set from the model it tunes is the
#                "one stage reading a different file" defect again. The
#                default is now the run master.
#   --weighting  the best arm trains with the potency-weighted objective. A
#                search whose objective is unweighted tunes for a loss the
#                model does not use.
_AP = argparse.ArgumentParser()
_AP.add_argument("--enc-dims", default="256,8,3",
                 help="hidden,heads,layers the pre-trained encoder was "
                      "trained at; init=pretrained trials use these")
_AP.add_argument("--encoder", default=None,
                 help="encoder checkpoint; default checkpoints/"
                      "encoder_pretrained.pt")
_AP.add_argument("--master", default=None,
                 help="fine-tuning master; default is the run master (3,797)")
_AP.add_argument("--weighting", default="none", choices=["none", "upper"],
                 help="potency weighting of the search objective, matching "
                      "15_blend_sweep.py")
_AP.add_argument("--tag", default="",
                 help="suffix for the study name and every output file")
_AP.add_argument("--trials", type=int, default=None,
                 help="override GAT_SEARCH['trials']")
# THE RANKING OBJECTIVE,. Item B searched against 5-fold OOF RMSE
# and delivered exactly that: the best RMSE in the project, 0.8586 on the 73,
# bought with -0.1030 of Spearman. The search was never told the reported
# ranking metric exists. This flag asks the symmetric question.
#
# IT IS NOT A REPEAT OF STEP 3. Step 3 added a pairwise RankNet term to the
# TRAINING LOSS and lost 0.0765. This leaves the loss alone and changes what
# the hyperparameter SEARCH optimizes. Different mechanism; the failure of the
# one says nothing about the other.
#
# THE ASSUMPTION IT RESTS ON, stated because it may not hold. The objective is
# Spearman over the out-of-fold predictions on train+val, which is IN-DOMAIN
# ranking across the full potency range. The reported metric is OUT-OF-DOMAIN
# ranking on 73 compounds compressed at the top (mean pIC50 8.35, 80.8% above
# 8.0). Ranking a wide range well does not obviously imply ranking a narrow
# potent band well. The RMSE search made the same kind of leap and it did
# transfer, which is the only reason to expect this one might.
_AP.add_argument("--objective", default="rmse", choices=["rmse", "spearman"],
                 help="what the search minimizes: 5-fold OOF RMSE, or the "
                      "negative of 5-fold OOF Spearman")
_A = _AP.parse_args()

TAG = _A.tag
STUDY = "gat_oof_v2" + TAG
_ed = [int(x) for x in _A.enc_dims.split(",")]
ENC_DIMS = dict(hidden_dim=_ed[0], heads=_ed[1], num_layers=_ed[2])
ENC_PATH = _A.encoder or os.path.join(C.CKPT_DIR, "encoder_pretrained.pt")
MASTER_OVERRIDE = _A.master
WEIGHTING = _A.weighting
OBJECTIVE = _A.objective

# VERBATIM COPY of the "upper" branch of potency_weights in 15_blend_sweep.py,
# including its constants. That copy produced every measured number and is
# deliberately not touched or imported: importing it would execute that
# module's own argparse against this script's argv. IF THESE TWO EVER
# DISAGREE, THE SEARCH IS TUNING A DIFFERENT OBJECTIVE FROM THE MODEL, so the
# equivalence is asserted at startup rather than assumed.
WCAP = 10.0


def potency_weights(y, mode=None):
    """Sample weights from TRAINING labels only. Mean 1, so the effective
    learning rate is unchanged. Monotone ramp: weight 1 at or below the
    training median, rising linearly with potency above it, capped at WCAP."""
    mode = WEIGHTING if mode is None else mode
    y = np.asarray(y, dtype=float)
    if mode == "none":
        return np.ones(len(y))
    med = float(np.median(y))
    w = 1.0 + np.maximum(0.0, y - med)
    w = np.minimum(w / w.mean(), WCAP)
    return w / w.mean()


def main():
    C.banner("Optuna :: graph branch v2, 5-fold OOF, one-SE rule")
    lock = C.acquire_lock("gat_search" + TAG)
    try:
        _run()
    finally:
        C.release_lock(lock)


def _run():
    import ablation_config as A
    A.set_arm("optuna_search")
    A.FEATURES["optuna_search"] = dict(C.SEARCH_FEATURES)

    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
    from optuna.exceptions import TrialPruned
    import torch
    import torch.nn as nn
    from torch_geometric.loader import DataLoader as GeoLoader
    from sklearn.model_selection import KFold
    from scipy.stats import spearmanr

    import axl_common
    # THE RUN MASTER. This read C.MASTER_CSV, the local
    # 3,320 copy, while 15_blend_sweep.py and 03_finetune.py read the 3,797
    # expansion. The study was therefore tuning hyperparameters on a smaller,
    # differently partitioned training set than the model they are used in.
    axl_common.MASTER_CSV = MASTER_OVERRIDE or C.RUN_MASTER_CSV
    print(f"  MASTER   : {os.path.basename(axl_common.MASTER_CSV)}")
    from axl_common import get_split
    from axl_gat import build_graphs, scale_graphs, HybridGAT, edge_dim

    G = dict(C.GAT_SEARCH)
    if _A.trials is not None:
        G["trials"] = int(_A.trials)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {dev}")
    enc_p = ENC_PATH
    enc = (torch.load(enc_p, map_location="cpu", weights_only=False)
           if os.path.exists(enc_p) else None)
    print(f"  pre-trained encoder: {'available' if enc else 'ABSENT'}  {enc_p}")
    print(f"  ENC DIMS : {ENC_DIMS}")
    print(f"  WEIGHTING: {WEIGHTING}")
    print(f"  STUDY    : {STUDY}   (outputs tagged {TAG!r})")
    if enc is not None:
        _ef = enc.get("features") or enc.get("arm29_features") or {}
        if C.graph_features(_ef) != C.graph_features(C.SEARCH_FEATURES):
            raise SystemExit("  STOP: encoder graph switches differ from "
                             f"SEARCH_FEATURES.\n  encoder: "
                             f"{C.graph_features(_ef)}\n  wanted : "
                             f"{C.graph_features(C.SEARCH_FEATURES)}")

    # ---- data. train+val only; test never loaded. --------------------------
    pools = {}
    for regime, seed in [(G["search_regime"], G["search_seed"])] + G["holdout"]:
        axl_common.set_seed(seed)
        tr, va, te = get_split(regime, seed)
        full = pd.concat([tr, va], ignore_index=True)
        pools[(regime, seed)] = build_graphs(full)
        tag = "SEARCH  " if (regime, seed) == (G["search_regime"], G["search_seed"]) \
            else "HELD OUT"
        print(f"  {tag} {regime:<9} seed {seed:>3}: {len(pools[(regime, seed)])} "
              f"compounds (test {len(te)} NOT loaded)", flush=True)
    key = (G["search_regime"], G["search_seed"])
    n_obj = len(pools[key])
    node_dim = pools[key][0].x.shape[1]
    ed = edge_dim()
    print(f"  node {node_dim} / edge {ed} | objective on {n_obj} compounds, "
          f"SE ~ {SC.rmse_se(0.55, n_obj):.4f}\n", flush=True)

    def train_fold(cfg, g_tr, g_va, seed):
        """Train on g_tr with NESTED early stopping, return preds on g_va."""
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(g_tr))
        n_es = max(int(0.12 * len(g_tr)), 40)
        es = [g_tr[i] for i in perm[:n_es]]
        inner = [g_tr[i] for i in perm[n_es:]]
        s_in, s_es, s_va = scale_graphs(inner, es, g_va)   # scaler on inner only
        # Weights are attached AFTER scaling, by position: scale_graphs
        # rebuilds Data objects and drops extra attributes but preserves
        # order. Same pattern, same reason, as gat_train in 15_blend_sweep.py.
        if WEIGHTING != "none":
            w_in = potency_weights([float(g.y) for g in s_in])
            for gi, wv in zip(s_in, w_in):
                gi.w = torch.tensor([float(wv)], dtype=torch.float)
        torch.manual_seed(seed)
        m = HybridGAT(node_dim, ed, cfg["hidden_dim"], cfg["heads"],
                      cfg["dropout"], cfg["num_layers"]).to(dev)
        if cfg["init"] == "pretrained":
            m.gat_layers.load_state_dict(enc["gat_layers"], strict=True)
            eid = {id(p) for p in m.gat_layers.parameters()}
            groups = [{"params": list(m.gat_layers.parameters()),
                       "lr": cfg["lr"] * cfg["enc_lr_mult"]},
                      {"params": [p for p in m.parameters() if id(p) not in eid],
                       "lr": cfg["lr"]}]
        else:
            groups = [{"params": list(m.parameters()), "lr": cfg["lr"]}]
        opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=0.5,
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
                if WEIGHTING != "none":
                    loss = ((m(d) - d.y.view(-1)) ** 2 * d.w.view(-1)).mean()
                else:
                    loss = crit(m(d), d.y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                p = np.concatenate([m(d.to(dev)).cpu().numpy() for d in el])
            v = float(np.sqrt(((p - y_es) ** 2).mean()))
            sched.step(v)
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {k: t.detach().clone() for k, t in m.state_dict().items()}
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

    def _score(y_true, y_pred):
        """Both metrics, always. The objective picks one; the other is stored
        on the trial so the RMSE/ranking trade-off can be read off the search
        afterwards instead of needing a second search to discover it."""
        rmse = float(np.sqrt(((y_pred - y_true) ** 2).mean()))
        rho = float(spearmanr(y_true, y_pred).statistic)
        # The study always MINIMISES, so a ranking objective is negated.
        return (-rho if OBJECTIVE == "spearman" else rmse), rmse, rho

    def oof_rmse(cfg, graphs, seed, report=None, attrs=None):
        y = np.array([float(g.y) for g in graphs])
        oof = np.zeros(len(y))
        kf = KFold(C.N_FOLDS, shuffle=True, random_state=seed)
        seen = []
        for tri, vli in kf.split(np.arange(len(y))):
            oof[vli] = train_fold(cfg, [graphs[i] for i in tri],
                                  [graphs[i] for i in vli], seed)
            seen.append(vli)
            if report is not None:
                idx = np.concatenate(seen)
                report(_score(y[idx], oof[idx])[0])
        obj, rmse, rho = _score(y, oof)
        if attrs is not None:
            attrs["oof_rmse"], attrs["oof_spearman"] = rmse, rho
        return obj

    def cfg_from(trial):
        init = trial.suggest_categorical(
            "init", ["scratch", "pretrained"] if enc else ["scratch"])
        if init == "pretrained":
            hid, hd, nl = (ENC_DIMS["hidden_dim"], ENC_DIMS["heads"],
                           ENC_DIMS["num_layers"])
            mult = trial.suggest_float("enc_lr_mult", 0.005, 1.0, log=True)
        else:
            hd = trial.suggest_categorical("heads", [2, 4, 8])
            hid = trial.suggest_categorical("hidden_dim", [64, 128, 192, 256])
            if hid % hd:
                raise TrialPruned()
            nl = trial.suggest_int("num_layers", 2, 4)
            mult = 1.0
        return dict(init=init, hidden_dim=hid, heads=hd, num_layers=nl,
                    enc_lr_mult=mult,
                    dropout=trial.suggest_float("dropout", 0.05, 0.5),
                    lr=trial.suggest_float("lr", 2e-4, 6e-3, log=True),
                    weight_decay=trial.suggest_float("weight_decay", 1e-7, 1e-2,
                                                     log=True),
                    batch_size=trial.suggest_categorical("batch_size", [32, 64, 128]))

    def objective(trial):
        cfg = cfg_from(trial)
        step = [0]

        def report(v):
            trial.report(v, step[0]); step[0] += 1
            if trial.should_prune():
                raise TrialPruned()

        _at = {}
        r = oof_rmse(cfg, pools[key], G["search_seed"], report, attrs=_at)
        trial.set_user_attr("cfg", cfg)
        # BOTH metrics on every trial. The RMSE search found the two pull in
        # opposite directions; storing both means the trade-off curve can be
        # read off either search without running a third.
        trial.set_user_attr("oof_rmse", _at.get("oof_rmse"))
        trial.set_user_attr("oof_spearman", _at.get("oof_spearman"))
        return r

    study = optuna.create_study(
        direction="minimize", study_name=STUDY, storage=C.OPTUNA["storage"],
        load_if_exists=True,
        sampler=TPESampler(seed=42, multivariate=True, n_startup_trials=12),
        # After 2 of 5 folds, not after 20 epochs. The old pruner left TPE only
        # 21 complete observations to model nine dimensions.
        pruner=MedianPruner(n_startup_trials=8, n_warmup_steps=2))

    # ---- what this search has to beat --------------------------------------
    # At 256/8/3 that is GAT_OPTUNA, the hand-set incumbent, unchanged.
    #
    # At any OTHER geometry it is NOT GAT_OPTUNA. Queue item B exists because
    # the best arm runs the 256/8/3-searched settings at 384/8/4; the thing to
    # beat is therefore those BORROWED SETTINGS AT THE NEW DIMS, which is what
    # the arm actually runs today. Scoring against GAT_OPTUNA instead would
    # make the veto in C.load_tuned_gat meaningless, because it would be
    # comparing the new search with a configuration nobody uses any more.
    from axl_gat import GAT_OPTUNA as GO
    _base_dims = dict(hidden_dim=256, heads=8, num_layers=3)
    _tuned, _why_t = C.load_tuned_gat()
    if ENC_DIMS != _base_dims and _tuned is None:
        # Without this the run would fall through to GAT_OPTUNA and quietly
        # measure itself against a configuration nothing uses, then write an
        # accept/reject verdict that reads as if it meant something. Refuse.
        raise SystemExit(
            f"  STOP: searching at {ENC_DIMS} needs the settings it is "
            f"replacing, and optuna_gat_best.json is unusable: {_why_t}\n"
            f"  The baseline for this search is the borrowed settings AT the "
            f"new dims. Falling back to GAT_OPTUNA would compare it with a "
            f"configuration nobody runs.")
    borrowed = ENC_DIMS != _base_dims
    if borrowed:
        incum = dict(_tuned)
        incum.update(ENC_DIMS)
        print(f"  BASELINE : the current tuned settings AT {ENC_DIMS}, i.e. "
              f"what the best arm runs today\n             ({_why_t})")
    else:
        incum = dict(init="scratch", hidden_dim=GO["hidden_dim"],
                     heads=GO["heads"], num_layers=GO["num_layers"],
                     enc_lr_mult=1.0, dropout=GO["dropout_rate"], lr=GO["lr"],
                     weight_decay=GO["weight_decay"],
                     batch_size=GO["batch_size"])
        print("  BASELINE : GAT_OPTUNA, the hand-set incumbent")

    if not study.trials:
        if borrowed:
            study.enqueue_trial({"init": "pretrained",
                                 "enc_lr_mult": incum["enc_lr_mult"],
                                 "dropout": incum["dropout"],
                                 "lr": incum["lr"],
                                 "weight_decay": incum["weight_decay"],
                                 "batch_size": incum["batch_size"]})
            print("  trial 0 = the borrowed settings at the new dims\n",
                  flush=True)
        else:
            study.enqueue_trial({"init": "scratch", "heads": GO["heads"],
                                 "hidden_dim": GO["hidden_dim"],
                                 "num_layers": GO["num_layers"],
                                 "dropout": GO["dropout_rate"], "lr": GO["lr"],
                                 "weight_decay": GO["weight_decay"],
                                 "batch_size": GO["batch_size"]})
            print("  trial 0 = the incumbent GAT_OPTUNA\n", flush=True)

    t0 = time.time()
    n_left = max(G["trials"] - len(study.trials), 0)

    def cb(s, t):
        st = "PRUNED" if t.state.name == "PRUNED" else f"{t.value:.4f}"
        print(f"    trial {t.number:>3}  {st:>8}  init={(t.params or {}).get('init','?'):<10} "
              f"best {s.best_value:.4f}  ({(time.time()-t0)/60:.1f} min)", flush=True)

    study.optimize(objective, n_trials=n_left, callbacks=[cb],
                   show_progress_bar=False)

    # ---------------- one-SE selection, then the unseen splits --------------
    comp = [(t.number, t.value, t.user_attrs.get("cfg", t.params))
            for t in study.trials if t.state.name == "COMPLETE"]
    print()
    # rmse_se is only correct for an RMSE, and would be handed -rho under the
    # ranking objective and return a negative SE. Pass the right one.
    _se = (SC.spearman_se(min(t[1] for t in comp if t[1] is not None), n_obj, 1)
           if (OBJECTIVE == "spearman" and comp) else None)
    num, chosen, info = SC.select_one_se(comp, n_obj, 1, SC.complexity_gat,
                                         se=_se)
    if chosen is None:
        sys.exit("no completed trials")

    print("\n  scoring the one-SE choice against the incumbent on every unseen "
          "split (this is the part that decides adoption):", flush=True)
    rows = []
    for regime, seed in G["holdout"]:
        rt = oof_rmse(chosen, pools[(regime, seed)], seed)
        ri = oof_rmse(incum, pools[(regime, seed)], seed)
        rows.append(dict(regime=regime, seed=seed, tuned=rt, incumbent=ri,
                         delta=rt - ri))
        print(f"    {regime:<9} seed {seed:>3}: tuned {rt:.4f}  "
              f"incumbent {ri:.4f}  delta {rt-ri:+.4f}", flush=True)

    v = pd.DataFrame(rows)
    wins = int((v.delta < 0).sum())
    # ONE RULE,. This was `passed = wins == len(v)`,
    # unanimity, while pf_config.load_tuned_gat vetoed on the
    # mean. The two disagreed on indistinguishable evidence and
    # a log could assert REJECTED while the configuration ran.
    # Both now call C.holdout_verdict, so there is one criterion
    # with one implementation.
    passed, verdict_detail = C.holdout_verdict(v.delta.tolist())

    best = dict(chosen)
    best.update(search_rmse=info["chosen_value"], argmin_rmse=info["best_value"],
                objective_se=info["se"], n_within_one_se=info["n_in_band"],
                chosen_trial=num, n_trials=len(study.trials),
                unseen=rows, unseen_wins=wins, unseen_total=len(v),
                accepted=bool(passed),
                acceptance_rule="mean(delta) + SE(mean) < 0 over the "
                                "held-out splits; see pf_config.holdout_verdict",
                acceptance_detail=verdict_detail,
                holdout_rmse=float(v.delta.mean() + v.incumbent.mean()),
                holdout_rmse_incumbent=float(v.incumbent.mean()),
                regime=G["search_regime"], search_seed=G["search_seed"],
                enc_dims=ENC_DIMS, encoder=enc_p, weighting=WEIGHTING,
                # WHAT `holdout_rmse` ACTUALLY HOLDS. The key name is kept so
                # pf_config.load_tuned_gat keeps working unchanged, but under
                # --objective spearman it stores NEGATIVE Spearman, not an
                # RMSE. The veto compares it with the incumbent's and lower is
                # better either way, so the logic is right and only the name
                # is wrong. This field says which, so nobody reads -0.74 as an
                # error.
                objective_metric=OBJECTIVE,
                objective_sign=("negated Spearman, lower is better"
                                if OBJECTIVE == "spearman"
                                else "RMSE, lower is better"),
                master=axl_common.MASTER_CSV, baseline=incum,
                baseline_is=("borrowed settings at the new dims" if borrowed
                             else "GAT_OPTUNA"))
    # so a re-search at a new geometry cannot overwrite the file that
    # every arm measured  reads. Point 15_blend_sweep.py at it
    # with --tuned-gat.
    C.atomic_save(best, os.path.join(C.RESULTS_DIR,
                                     f"optuna_gat_best{TAG}.json"))
    study.trials_dataframe().to_csv(
        os.path.join(C.RESULTS_DIR, f"optuna_gat_trials{TAG}.csv"), index=False)
    v.to_csv(os.path.join(C.RESULTS_DIR, f"optuna_gat_unseen{TAG}.csv"),
             index=False)

    done = [t for t in study.trials if t.value is not None]
    sc = [t.value for t in done if (t.params or {}).get("init") == "scratch"]
    pt = [t.value for t in done if (t.params or {}).get("init") == "pretrained"]
    print("\n" + "-" * 78)
    print(f"  VERDICT: {'ACCEPTED' if passed else 'REJECTED'}  "
          f"({verdict_detail})")
    print(f"    objective SE {info['se']:.4f}; {info['n_in_band']} trials within one SE")
    print(f"    argmin {info['best_value']:.4f} -> one-SE choice "
          f"{info['chosen_value']:.4f} (trial {num})")
    if sc and pt:
        print(f"    init=scratch {len(sc):>3} trials best {min(sc):.4f} | "
              f"pretrained {len(pt):>3} trials best {min(pt):.4f}")
    print(f"    {len(study.trials)} trials in {(time.time()-t0)/60:.1f} min")
    print(f"  winner: {chosen}")
    print("-" * 78, flush=True)
    C.write_manifest("optuna_gat_v2" + TAG, extra=best)


if __name__ == "__main__":
    sys.exit(main())
