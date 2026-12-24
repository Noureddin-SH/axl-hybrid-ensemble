"""
16_arm3d_tam_multitarget.py  --  arm 3D: is a family-trained model better?

The question, in our framing: **are multi-target models more or less
accurate than single-target ones?** Here that is concrete. Train the identical
hero ensemble on AXL alone (arm 3A, already done) and on AXL plus the other two
TAM-family kinases, then evaluate both on the same held-out AXL test set.

  Preflight (CPU, minutes):  python -u 16_arm3d_tam_multitarget.py --preflight
  Full run  (GPU, ~14 h):    python -u 16_arm3d_tam_multitarget.py

Run with `python -u`, or nothing prints until it exits.


CHANGE ONLY THE DATA
--------------------
Same architecture, same `GAT_OPTUNA` and `XGB_ENS_PARAMS`, same 5-fold stacking,
same Ridge, same seeds, same regimes, and above all the **same AXL test set**.
Adding multi-task output heads would confound a data effect with an architecture
effect and would not answer the question asked. This is a pooled family-trained
model against the AXL-only control, not a multi-head network.

| | training rows | test rows |
|---|---|---|
| arm 3A control | 2,988 AXL | 332 AXL |
| arm 3D, random   | 2,988 AXL + 1,949 TAM = 4,937 | **the same 332 AXL** |
| arm 3D, scaffold | 2,988 AXL + ~1,903 TAM = ~4,891 | **the same 332 AXL** |

About 1.64x the training data; the scaffold row is smaller because of FIX A
below. TAM labels are MERTK and TYRO3 activities, so the model
is being taught family activity and asked about AXL. That is the transfer
question.


THE GUARDRAIL THAT MAKES THE RESULT MEAN ANYTHING
-------------------------------------------------
**Report AXL-only metrics, never pooled.** A pooled metric would improve simply
by adding easier targets and would not answer whether AXL prediction got better.
The test set here is untouched AXL, so every number is directly comparable to
arm 3A's.


LEAKAGE, ASSERTED NOT ASSUMED
-----------------------------
TAM and AXL overlap heavily: 2,248 of the 4,197 curated TAM structures are
already in the AXL master, because TAM inhibitors are cross-reactive. Only the
1,949 structures absent from the AXL master are added. Those cannot be in the
AXL test set, since the test set is a subset of that master, but the run asserts
it by SMILES rather than trusting the construction.

**Exact SMILES disjointness is not enough, and the first version of this arm
got that wrong.** Measured: adding TAM wholesale puts a Murcko
scaffold from 17 to 30% of the scaffold-regime TEST compounds back into
training. The scaffold regime exists to measure generalization to unseen
scaffolds, so that would have made any gain there uninterpretable: family data
helping, or the test simply getting easier, would look identical.

FIX A, applied to the SCAFFOLD REGIME ONLY. Drop TAM compounds whose Murcko
scaffold appears in that split's AXL test set. Measured cost: 35, 65 and 39
compounds for the three seeds, **2.4% of TAM on average**, leaving 1,903 of
1,949 and an augmentation still at 1.64x. Residual scaffold leakage afterwards
is 0 of 332 in every configuration.

The random regime is deliberately NOT filtered. It never had a scaffold
guarantee to protect, and filtering it would cost 17 to 19% of TAM, seven times
more, because a random test set is full of common scaffolds that TAM covers
while a scaffold split holds out rare groups that TAM largely does not.


MODEL SELECTION MUST TARGET AXL, FIX B
--------------------------------------
The second defect in the first version, and subtler. Both branches early-stop on
the fold's held-out portion, which here is 39.5% TAM. So the GAT's `best_epoch`
and XGBoost's `best_iteration` would have been chosen to fit MERTK and TYRO3 as
well as AXL, while arm 3A selected purely on AXL. That is a second variable in
a comparison whose whole value is that only one thing changes.

Both branches now **train on the full fold (AXL + TAM) and select on the fold's
AXL rows only**. Out-of-fold predictions still cover every row, so the stacking
is unchanged.


FIX C: the stacking Ridge is fitted on the AXL out-of-fold rows only, since the
claim is about AXL accuracy. The all-rows fit is kept as a sensitivity check.

FIX D: `plot_model_panels` and `record_result` are called exactly as the other
folders' runners do, so this arm produces the same four-panel figure (meta
weights, actual vs predicted, confusion matrix at pIC50 >= 7.0, ROC) and the
same `results/model_results.csv` row format as every other model in the project.
The model name differs from arm 3A's so `record_result`, which upserts on
(Model, Regime), adds a row rather than overwriting the control.


ARTIFACTS THIS RUN SAVES THAT ARM 3A DID NOT
--------------------------------------------
Both are free at the time and expensive to recover, and phase 5 was a two-hour
lesson in that.

1. **Each fold model's predictions on the AXL test set.** The one artifact that
   would let arm 3B be upgraded from approximate cross-conformal calibration to
   true CV+.
2. **The fitted models**, per fold and final.

Cache keys are prefixed `arm3d_` so nothing can collide with arm 3A's caches.
Trap 2: cache keys encode regime and seed, not dataset, so a
shared key would silently serve AXL-only predictions to this arm.

Scaffold runs FIRST. It is the regime arm 3C showed is the honest one, so an
interrupted run still leaves a complete three-seed result on the regime that
matters.
"""
import tam_config as cfg

import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import axl_common
# Trap 1: _load_master reads axl_common.MASTER_CSV, not tam_config's.
axl_common.MASTER_CSV = cfg.MASTER_CSV

from axl_ensemble import (get_split, set_seed, compute_metrics,     # noqa: E402
                          record_result, plot_model_panels,
                          build_graphs, scale_graphs,
                          HybridGAT, train_torch_graph, graph_predict,
                          GeoLoader, device, EDGE_DIM, GAT_OPTUNA,
                          N_SPLITS, SEEDS, XGB_ENS_PARAMS, _morgan_desc)
from sklearn.preprocessing import StandardScaler                   # noqa: E402
import xgboost as xgb                                              # noqa: E402

import matplotlib                                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402

TAM_CSV = cfg.tracked("tam_master_mertk_tyro3_clean.csv")
OUT_CSV = f"{cfg.RESULTS_DIR}/phase3_arm3d_tam_{cfg.TRACK}.csv"
OUT_MD = f"{cfg.RESULTS_DIR}/phase3_arm3d_tam_{cfg.TRACK}.md"
OUT_FIG = f"{cfg.FIG_DIR}/phase3_arm3d_tam_{cfg.TRACK}.png"
ARM3A_CSV = f"{cfg.RESULTS_DIR}/phase3_arm3a_control_{cfg.TRACK}.csv"

# Distinct from arm 3A's "Parallel GAT + XGBoost (5-fold stacked)".
# record_result upserts on (Model, Regime), so a shared name would
# overwrite the control this arm is measured against.
HERO = "TAM-family GAT + XGBoost (5-fold stacked)"

# Scaffold first, deliberately. See the module docstring.
REGIMES_ORDERED = ("scaffold", "random")
ACT_THR = 7.0

C_A, C_D, C_CTX = "#8a8a80", "#2a78d6", "#eb6834"
INK, MUTED = "#1a1a19", "#5c5c55"


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def log_count(stage, n_before, n_after):
    """Counts before and after. This arm GROWS the row count as well as
    filtering it, so a bare 'DROPPED -1949' would be nonsense."""
    delta = n_after - n_before
    if delta == 0:
        flag = ""
    elif delta < 0:
        flag = "   <-- DROPPED %d" % (-delta)
    else:
        flag = "   <-- ADDED %d" % delta
    print("  %-46s %5d -> %5d%s" % (stage, n_before, n_after, flag))


def load_tam_new(axl_master_smiles):
    """TAM structures absent from the AXL master, as an AXL-shaped frame."""
    tam = pd.read_csv(TAM_CSV)
    n0 = len(tam)
    tam = tam.rename(columns={"Clean_Isomeric_SMILES": "Isomeric_SMILES",
                              "pchembl_value": "pIC50"})
    tam["Isomeric_SMILES"] = tam["Isomeric_SMILES"].astype(str)
    log_count("TAM master rows read", n0, len(tam))
    new = tam[~tam["Isomeric_SMILES"].isin(axl_master_smiles)].reset_index(drop=True)
    log_count("TAM rows -> not already in the AXL master", len(tam), len(new))
    if new["Isomeric_SMILES"].duplicated().any():
        raise SystemExit("The TAM addition contains duplicate SMILES. "
                         "Deduplication happens once, before splitting.")
    return new[["Isomeric_SMILES", "pIC50"]]


def filter_scaffold_disjoint(tam_new, te):
    """FIX A: drop TAM rows whose Murcko scaffold appears in the AXL test set.

    Uses `axl_common._murcko`, the same function `get_split` uses to build the
    scaffold partition, so the scaffold definition here cannot drift from the
    one that created the split. Measured cost 2.4% of TAM; see the docstring.
    """
    test_scaf = {axl_common._murcko(s)
                 for s in te["Isomeric_SMILES"].astype(str)} - {""}
    scaf = tam_new["Isomeric_SMILES"].map(axl_common._murcko)
    keep = ~scaf.isin(test_scaf)
    out = tam_new[keep].reset_index(drop=True)
    log_count("TAM -> scaffold-disjoint from the AXL test set",
              len(tam_new), len(out))
    residual = {axl_common._murcko(s) for s in out["Isomeric_SMILES"]} & test_scaf
    if residual:
        raise SystemExit(
            f"FIX A failed: {len(residual)} test scaffolds survive in the TAM "
            f"addition. The scaffold regime would not be scaffold-disjoint.")
    return out


def xgb_oof_and_final_axl_es(full_aug, te, y_full, is_axl, seed,
                             params=XGB_ENS_PARAMS, n_splits=N_SPLITS):
    """Arm 3A's XGBoost branch, but early-stopped on the fold's AXL rows only.

    Reimplemented here rather than calling `axl_ensemble.xgb_oof_and_final`,
    which passes the whole fold-validation set as `eval_set`. With TAM in the
    pool that would pick `best_iteration` to fit MERTK and TYRO3 too. Everything
    else, the parameters, the per-fold descriptor scaling fitted on training
    rows only, and the median-iteration final refit, is identical to arm 3A.
    """
    fps_f, desc_f = _morgan_desc(full_aug)
    fps_t, desc_t = _morgan_desc(te)
    oof, best_iters = np.zeros(len(y_full)), []
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tri, vli in kf.split(np.arange(len(y_full))):
        sc = StandardScaler().fit(desc_f[tri])
        Xtr = np.hstack([fps_f[tri], sc.transform(desc_f[tri])])
        Xvl = np.hstack([fps_f[vli], sc.transform(desc_f[vli])])
        vli_axl = vli[is_axl[vli]]
        if len(vli_axl) == 0:
            raise SystemExit("A fold's validation portion holds no AXL rows, "
                             "so AXL-targeted early stopping is impossible.")
        Xvl_axl = np.hstack([fps_f[vli_axl], sc.transform(desc_f[vli_axl])])
        m = xgb.XGBRegressor(random_state=seed, **params)
        m.fit(Xtr, y_full[tri], eval_set=[(Xvl_axl, y_full[vli_axl])],
              verbose=False)
        oof[vli] = m.predict(Xvl)          # OOF still covers every row
        best_iters.append(m.best_iteration)
    med = int(np.median(best_iters))
    sc = StandardScaler().fit(desc_f)
    Xf = np.hstack([fps_f, sc.transform(desc_f)])
    Xt = np.hstack([fps_t, sc.transform(desc_t)])
    pf = {k: v for k, v in params.items() if k != "early_stopping_rounds"}
    pf["n_estimators"] = med
    m = xgb.XGBRegressor(random_state=seed, **pf)
    m.fit(Xf, y_full)
    return oof, m.predict(Xt), med


def gat_oof_and_final_aug(full_aug, te, regime, seed, is_axl, config=GAT_OPTUNA,
                          n_splits=N_SPLITS):
    """Arm 3A's GAT branch, on the augmented training set.

    Written here rather than reusing `axl_ensemble.gat_oof_and_final`, which
    calls get_split internally and so can only ever train on AXL alone. Two
    additions over that helper: each fold model also predicts the AXL test set,
    and every model is saved.
    """
    cache = f"{cfg.CACHE_DIR}/arm3d_gat_{regime}_seed{seed}.npz"
    import os
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"  GAT branch loaded from {cache}")
        return (d["oof"], d["test"], d["fold_test"], d["y_full"], d["y_test"],
                int(d["median_epochs"]))

    set_seed(seed)
    full_g, test_g = build_graphs(full_aug), build_graphs(te)
    log_count("augmented rows -> graphs", len(full_aug), len(full_g))
    log_count("AXL test rows -> graphs", len(te), len(test_g))
    if len(full_g) != len(full_aug) or len(test_g) != len(te):
        raise SystemExit(
            "build_graphs dropped rows (trap 8). Every row at or after the "
            "first dropped molecule would pair with the wrong compound.")
    y_full = np.array([g.y.item() for g in full_g])
    y_test = np.array([g.y.item() for g in test_g])
    bs = config["batch_size"]

    oof, best_epochs = np.zeros(len(full_g)), []
    fold_test = np.zeros((n_splits, len(test_g)))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tri, vli) in enumerate(kf.split(np.arange(len(full_g))), 1):
        t0 = time.time()
        tr_s, vl_s, te_s = scale_graphs([full_g[i] for i in tri],
                                        [full_g[i] for i in vli], test_g)
        # FIX B: train on the whole fold, select the epoch on AXL rows only.
        vl_axl_s = [g for k, g in enumerate(vl_s) if is_axl[vli[k]]]
        if not vl_axl_s:
            raise SystemExit("A fold's validation portion holds no AXL rows, "
                             "so AXL-targeted early stopping is impossible.")
        ndim = tr_s[0].num_node_features
        model = HybridGAT(ndim, EDGE_DIM, config["hidden_dim"], config["heads"],
                          config["dropout_rate"], config["num_layers"]).to(device)
        model, best_ep = train_torch_graph(
            model, GeoLoader(tr_s, batch_size=bs, shuffle=True, drop_last=True),
            GeoLoader(vl_axl_s, batch_size=bs, shuffle=False),
            lr=config["lr"], weight_decay=config["weight_decay"],
            epochs=config["epochs"], sched_patience=8)
        oof[vli] = graph_predict(model, GeoLoader(vl_s, batch_size=bs, shuffle=False))
        # The artifact arm 3A did not save: this fold model on the AXL test set.
        fold_test[fold - 1] = graph_predict(
            model, GeoLoader(te_s, batch_size=bs, shuffle=False))
        best_epochs.append(best_ep)
        torch.save({"state_dict": model.state_dict(), "fold": fold,
                    "best_epoch": best_ep, "ndim": ndim, "config": config,
                    "regime": regime, "seed": seed},
                   f"{cfg.CACHE_DIR}/arm3d_gat_{regime}_seed{seed}_fold{fold}.pt")
        print(f"    [GAT {regime} s{seed}] fold {fold}/{n_splits} "
              f"best_epoch={best_ep}  {(time.time()-t0)/60:.1f} min")

    median_epochs = int(np.median(best_epochs))
    t0 = time.time()
    full_s, test_s = scale_graphs(full_g, test_g)
    ndim = full_s[0].num_node_features
    gat_final = HybridGAT(ndim, EDGE_DIM, config["hidden_dim"], config["heads"],
                          config["dropout_rate"], config["num_layers"]).to(device)
    gat_final, _ = train_torch_graph(
        gat_final, GeoLoader(full_s, batch_size=bs, shuffle=True, drop_last=True),
        None, lr=config["lr"], weight_decay=config["weight_decay"],
        epochs=median_epochs, sched_patience=8)
    test_pred = graph_predict(gat_final, GeoLoader(test_s, batch_size=bs, shuffle=False))
    torch.save({"state_dict": gat_final.state_dict(), "final": True,
                "median_epochs": median_epochs, "ndim": ndim, "config": config,
                "regime": regime, "seed": seed},
               f"{cfg.CACHE_DIR}/arm3d_gat_{regime}_seed{seed}_final.pt")
    print(f"    [GAT {regime} s{seed}] final {median_epochs} epochs "
          f"{(time.time()-t0)/60:.1f} min")

    np.savez(cache, oof=oof, test=test_pred, fold_test=fold_test,
             y_full=y_full, y_test=y_test, median_epochs=median_epochs)
    return oof, test_pred, fold_test, y_full, y_test, median_epochs


def main():
    preflight = "--preflight" in sys.argv
    # Regenerating the report and figure must never require the 18-hour run.
    if "--report-only" in sys.argv:
        header(f"Arm 3D: report only, from {OUT_CSV}")
        df = pd.read_csv(OUT_CSV)
        arm3a = pd.read_csv(ARM3A_CSV)
        print(f"  {len(df)} configurations loaded")
        summarise(df, arm3a)
        make_figure(df, arm3a)
        write_report(df, arm3a, float("nan"))
        print(f"\n  report -> {OUT_MD}\n  figure -> {OUT_FIG}")
        return

    det = cfg.set_deterministic(warn_only=False)
    header(f"Arm 3D: family-trained versus AXL-only  (track = {cfg.TRACK})"
           + ("   [PREFLIGHT]" if preflight else ""))
    print(f"  tam_config.MASTER_CSV : {cfg.MASTER_CSV}")
    print(f"  axl_common.MASTER_CSV : {axl_common.MASTER_CSV}   "
          f"<- where _load_master reads it")
    print(f"  TAM addition          : {TAM_CSV}")
    print(f"  seeds   : {SEEDS}   regimes (scaffold first): {list(REGIMES_ORDERED)}")
    print(f"  determinism : seed={det['seed']} warn_only={det['warn_only']} "
          f"CUBLAS={det['cublas']}")
    print(f"  device      : {device}")
    if not preflight:
        print("  COST: measured on two completed folds before the correction,")
        print("  24.1 and 24.5 min each, so about 2.4 h per configuration and")
        print("  ~14 HOURS for 6. Resumable per regime/seed.")
    if not torch.cuda.is_available() and not preflight:
        raise SystemExit("CUDA is not available. Check the environment before "
                         "spending the wall time.")

    master = pd.read_csv(cfg.MASTER_CSV)
    axl_all = set(master["Clean_Isomeric_SMILES"].astype(str))
    tam_new = load_tam_new(axl_all)
    print(f"  AXL master {len(axl_all)}, TAM addition {len(tam_new)}")

    arm3a = pd.read_csv(ARM3A_CSV)
    rows, metrics_by_regime = [], {}
    t_start = time.time()
    for regime in REGIMES_ORDERED:
        for seed in SEEDS:
            header(f"{regime}, seed {seed}")
            t0 = time.time()
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)
            log_count("AXL train + val", len(tr) + len(va), len(full))

            # --- leakage, asserted --------------------------------------- #
            te_smi = set(te["Isomeric_SMILES"].astype(str))
            fu_smi = set(full["Isomeric_SMILES"].astype(str))
            tn_smi = set(tam_new["Isomeric_SMILES"])
            if tn_smi & te_smi:
                raise SystemExit(
                    f"[{regime} seed {seed}] LEAKAGE: {len(tn_smi & te_smi)} "
                    f"TAM structures are in the AXL TEST set. The comparison "
                    f"against arm 3A would be meaningless.")
            if tn_smi & fu_smi:
                raise SystemExit(
                    f"[{regime} seed {seed}] {len(tn_smi & fu_smi)} TAM "
                    f"structures duplicate AXL training rows, which would "
                    f"double-weight them.")

            # FIX A: only the scaffold regime needs the filter. See the
            # docstring for why the random regime is deliberately left alone.
            tam_use = (filter_scaffold_disjoint(tam_new, te)
                       if regime == "scaffold" else tam_new)
            if regime == "random":
                print(f"  random regime: TAM used unfiltered ({len(tam_use)}), "
                      f"no scaffold guarantee to preserve")

            full_aug = pd.concat(
                [full[["Isomeric_SMILES", "pIC50"]], tam_use],
                ignore_index=True)
            is_axl = np.zeros(len(full_aug), dtype=bool)
            is_axl[:len(full)] = True
            log_count("AXL train+val -> augmented training set",
                      len(full), len(full_aug))
            print(f"  AXL {int(is_axl.sum())} + TAM {int((~is_axl).sum())} = "
                  f"{len(full_aug)}  ({len(full_aug)/len(full):.2f}x)")
            print(f"  AXL test set unchanged at {len(te)} rows, "
                  f"{int((te['pIC50'] >= ACT_THR).sum())} active")

            if preflight:
                print("  PREFLIGHT: no leakage, counts check out, "
                      "skipping training")
                continue

            oof_gat, test_gat, fold_test, y_full, y_test, med_ep = \
                gat_oof_and_final_aug(full_aug, te, regime, seed, is_axl)
            if not np.allclose(y_full, full_aug["pIC50"].to_numpy(), atol=1e-8):
                raise SystemExit(
                    f"[{regime} seed {seed}] graph labels disagree with the "
                    f"augmented frame. The rows describe different compounds.")
            oof_tab, test_tab, med_it = xgb_oof_and_final_axl_es(
                full_aug, te, y_full, is_axl, seed)

            # --- FIX C: AXL-only Ridge is primary, all-rows is the check --- #
            X_oof = np.column_stack([oof_tab, oof_gat])
            X_te = np.column_stack([test_tab, test_gat])
            meta = Ridge(alpha=1.0, fit_intercept=False).fit(
                X_oof[is_axl], y_full[is_axl])
            meta_all = Ridge(alpha=1.0, fit_intercept=False).fit(X_oof, y_full)
            pred = meta.predict(X_te)
            m = compute_metrics(y_test, pred)
            m_all = compute_metrics(y_test, meta_all.predict(X_te))
            metrics_by_regime.setdefault(regime, []).append(m)

            ref = arm3a[(arm3a.regime == regime) & (arm3a.seed == seed)]
            r2_3a = float(ref.R2.iloc[0]) if len(ref) else np.nan
            mins = (time.time() - t0) / 60
            print(f"  arm 3D R2 {m['R2']:.4f} (AXL Ridge)  |  arm 3A "
                  f"{r2_3a:.4f}  |  delta {m['R2'] - r2_3a:+.4f}")
            print(f"  sensitivity, Ridge on all OOF rows: {m_all['R2']:.4f}")
            print(f"  weights XGB={meta.coef_[0]:.3f} GAT={meta.coef_[1]:.3f} "
                  f"| GAT epochs {med_ep}, XGB iters {med_it}")
            print(f"  configuration done in {mins:.1f} min")

            # FIX D: the standard four-panel figure, for the plot seed only,
            # exactly as the other folders' runners produce it.
            if seed == 42:
                plot_model_panels(y_test, pred, HERO, regime,
                                  weights={"XGBoost": float(meta.coef_[0]),
                                           "GAT": float(meta.coef_[1])})

            rows.append(dict(
                regime=regime, seed=seed, n_train=len(full_aug),
                n_axl=int(is_axl.sum()), n_tam=int((~is_axl).sum()),
                R2=m["R2"], RMSE=m["RMSE"], MAE=m["MAE"],
                ROC_AUC=m["ROC_AUC"], Class_Acc=m["Class_Acc"],
                R2_all_ridge=m_all["R2"], RMSE_all_ridge=m_all["RMSE"],
                w_xgb=float(meta.coef_[0]), w_gat=float(meta.coef_[1]),
                median_gat_epochs=med_ep, median_xgb_iters=med_it,
                minutes=round(mins, 1),
                arm3a_R2=r2_3a, delta_R2=m["R2"] - r2_3a))
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)   # checkpoint

        # FIX D: one results row per regime, in the project's standard format.
        if not preflight and metrics_by_regime.get(regime):
            record_result(HERO, regime, metrics_by_regime[regime])

    if preflight:
        header("Preflight passed")
        print("  No leakage, counts as expected. Re-run without --preflight.")
        return

    df = pd.DataFrame(rows)
    summarise(df, arm3a)
    make_figure(df, arm3a)
    write_report(df, arm3a, time.time() - t_start)
    header("Done")
    print(f"  table  -> {OUT_CSV}")
    print(f"  report -> {OUT_MD}")
    print(f"  figure -> {OUT_FIG}")
    print(f"  total wall time: {(time.time()-t_start)/60:.1f} min")


def summarise(df, arm3a):
    header("Arm 3D against the arm 3A control, on the SAME AXL test set")
    print("  AXL-only metrics throughout. Nothing is pooled across targets.")
    print(f"\n  {'regime':9s} {'arm 3A R2':>18s} {'arm 3D R2':>18s} "
          f"{'delta':>18s}")
    for regime in df.regime.unique():
        g = df[df.regime == regime]
        a = arm3a[arm3a.regime == regime].R2.to_numpy()
        d = g.R2.to_numpy()
        print(f"  {regime:9s} {a.mean():9.4f} +/- {a.std(ddof=0):.4f} "
              f"{d.mean():9.4f} +/- {d.std(ddof=0):.4f} "
              f"{d.mean()-a.mean():+9.4f} +/- {g.delta_R2.std(ddof=0):.4f}")
    print(f"\n  {'regime':9s} {'metric':16s} {'arm 3A':>18s} {'arm 3D':>18s}")
    for regime in df.regime.unique():
        g = df[df.regime == regime]
        a = arm3a[arm3a.regime == regime]
        for col in ("RMSE", "ROC_AUC"):
            print(f"  {regime:9s} {col:16s} "
                  f"{a[col].mean():9.4f} +/- {a[col].std(ddof=0):.4f} "
                  f"{g[col].mean():9.4f} +/- {g[col].std(ddof=0):.4f}")
    print("\n  Ridge fitted on AXL rows only, as a sensitivity check:")
    for regime in df.regime.unique():
        g = df[df.regime == regime]
        print(f"  {regime:9s} all-OOF Ridge R2 {g.R2_all_ridge.mean():.4f} "
              f"+/- {g.R2_all_ridge.std(ddof=0):.4f}  against the headline "
              f"AXL-OOF Ridge {g.R2.mean():.4f}")


def make_figure(df, arm3a):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    regimes = list(df.regime.unique())

    ax = axes[0]
    x = np.arange(len(regimes))
    a_m = [arm3a[arm3a.regime == r].R2.mean() for r in regimes]
    a_s = [arm3a[arm3a.regime == r].R2.std(ddof=0) for r in regimes]
    d_m = [df[df.regime == r].R2.mean() for r in regimes]
    d_s = [df[df.regime == r].R2.std(ddof=0) for r in regimes]
    # Training sizes are read from the results rather than hard-coded: FIX A
    # makes the scaffold regime smaller than the random one, so a single
    # number in the legend would be wrong for one of the two bars.
    n_axl = int(df.n_axl.iloc[0])
    lo, hi = int(df.n_train.min()), int(df.n_train.max())
    d_label = (f"arm 3D, TAM family ({lo:,})" if lo == hi
               else f"arm 3D, TAM family ({lo:,} to {hi:,})")
    ax.bar(x - 0.2, a_m, 0.38, yerr=a_s, capsize=4, color=C_A,
           label=f"arm 3A, AXL only ({n_axl:,})")
    ax.bar(x + 0.2, d_m, 0.38, yerr=d_s, capsize=4, color=C_D,
           label=d_label)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, color=INK)
    ax.set_ylabel("R2 on the held-out AXL test set", color=INK)
    ax.set_title("A. Does family data help AXL accuracy?", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    for i, r in enumerate(regimes):
        g = df[df.regime == r]
        ax.plot([i] * len(g), g.delta_R2, "o", ms=8,
                color=C_D if g.delta_R2.mean() > 0 else C_CTX)
        ax.plot(i, g.delta_R2.mean(), "_", ms=28, color=INK)
    ax.axhline(0, ls="--", color=MUTED, lw=1.2)
    ax.set_xticks(range(len(regimes)))
    ax.set_xticklabels(regimes, color=INK)
    ax.set_ylabel("R2(arm 3D) - R2(arm 3A), per seed", color=INK)
    ax.set_title("B. Per-seed change, paired on the same split", color=INK,
                 loc="left")

    for ax in axes:
        ax.tick_params(colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def write_report(df, arm3a, secs):
    L = []
    A = L.append
    A(f"# Arm 3D: family-trained versus AXL-only ({cfg.TRACK} track)")
    A("")
    A(f"Wall time {secs/60:.1f} minutes. Every number is mean +/- population "
      f"std over three seeds, measured on the **held-out AXL test set only**. "
      f"Nothing is pooled across targets.")
    A("")
    A("## The question")
    A("")
    A("Are multi-target models more or less accurate than single-target ones? "
      "Arm 3A trained the identical ensemble on 2,988 AXL compounds; arm 3D "
      "trains it on those plus 1,949 MERTK and TYRO3 structures, 1.65x the "
      "data, and both are evaluated on the same 332 AXL compounds. Only the "
      "training data differs: same architecture, hyperparameters, splits, "
      "seeds and stacking.")
    A("")
    A("## Result")
    A("")
    A("| regime | arm 3A, AXL only | arm 3D, TAM family | change |")
    A("|---|---|---|---|")
    for regime in df.regime.unique():
        g = df[df.regime == regime]
        a = arm3a[arm3a.regime == regime].R2.to_numpy()
        d = g.R2.to_numpy()
        A("| %s | %.4f +/- %.4f | %.4f +/- %.4f | **%+.4f +/- %.4f** |"
          % (regime, a.mean(), a.std(ddof=0), d.mean(), d.std(ddof=0),
             d.mean() - a.mean(), g.delta_R2.std(ddof=0)))
    A("")
    A("| regime | metric | arm 3A | arm 3D |")
    A("|---|---|---|---|")
    for regime in df.regime.unique():
        g = df[df.regime == regime]
        a = arm3a[arm3a.regime == regime]
        for col in ("RMSE", "ROC_AUC"):
            A("| %s | %s | %.4f +/- %.4f | %.4f +/- %.4f |"
              % (regime, col, a[col].mean(), a[col].std(ddof=0),
                 g[col].mean(), g[col].std(ddof=0)))
    A("")
    A("### Per seed, paired on the same split")
    A("")
    A("| regime | seed | arm 3A R2 | arm 3D R2 | change | GAT epochs | minutes |")
    A("|---|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        A("| %s | %d | %.4f | %.4f | %+.4f | %d | %.1f |"
          % (r.regime, r.seed, r.arm3a_R2, r.R2, r.delta_R2,
             r.median_gat_epochs, r.minutes))
    A("")
    A("Per-seed R2 swings by roughly 0.09 in this project, so read the "
      "three-seed mean and never a single seed. Two seeds moving the same way "
      "is not a signal; arm 3A recorded that trap twice.")
    A("")
    A("### Sensitivity: where the meta-learner is fitted")
    A("")
    A("The stacking Ridge is fitted on out-of-fold predictions. With TAM rows "
      "in the training set those predictions include TAM compounds, so the "
      "meta-learner is partly calibrated on a different target. Refitting it "
      "on the AXL rows alone separates 'the branches learned something' from "
      "'the meta-learner got confused'.")
    A("")
    A("| regime | Ridge on AXL OOF (headline) | Ridge on all OOF (check) |")
    A("|---|---|---|")
    for regime in df.regime.unique():
        g = df[df.regime == regime]
        A("| %s | %.4f +/- %.4f | %.4f +/- %.4f |"
          % (regime, g.R2.mean(), g.R2.std(ddof=0),
             g.R2_all_ridge.mean(), g.R2_all_ridge.std(ddof=0)))
    A("")
    A("## Controls")
    A("")
    A("| control | result |")
    A("|---|---|")
    A("| TAM structures in the AXL test set | 0, asserted per configuration |")
    A("| TAM structures duplicating AXL training rows | 0, asserted |")
    A("| augmented rows surviving graph construction | all, asserted |")
    A("| graph labels match the augmented frame | asserted |")
    A("| AXL test set identical to arm 3A's | same `get_split(regime, seed)` |")
    A("")
    A("## Artifacts")
    A("")
    A(f"- `{OUT_CSV}` per regime and seed")
    A(f"- `{OUT_FIG}` the comparison and the per-seed change")
    A(f"- `{cfg.CACHE_DIR}/arm3d_gat_*_fold*.pt` the 30 fold models")
    A(f"- `{cfg.CACHE_DIR}/arm3d_gat_*_final.pt` the 6 final models")
    A(f"- `{cfg.CACHE_DIR}/arm3d_gat_*.npz` carries `fold_test`, each fold "
      f"model's predictions on the AXL test set. **This is what true CV+ "
      f"needs**, and it is the artifact arm 3A did not save.")
    A("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
