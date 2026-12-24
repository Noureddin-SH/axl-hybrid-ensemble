"""
13_ensemble_audit.py  --  stages 9.3 and 9.4 of the project notes

TWO QUESTIONS, ONE COMPUTATION. Both sit downstream of the early-stopping leak
that 11_leak_impact.py measures, and both need the same four out-of-fold
vectors, so they are answered in one pass.

  9.3  THE RIDGE BLEND WEIGHTS. The meta-learner is fitted on each branch's
       OOF predictions. If the two branches' OOF are inflated by DIFFERENT
       amounts, the blend is skewed toward whichever branch benefits more from
       the leak. XGBoost early-stops aggressively on the fold it then scores;
       the graph branch selects best_state on that fold, which is milder. That
       is a concrete, testable explanation for the historical w_tab of about
       0.59 to 0.71. Refit the Ridge on nested OOF and report how far the
       weights move.

  9.4  THE CV+ INTERVAL CALIBRATION. Coverage on the 74 published compounds was
       0.548 against a nominal 0.90. The deliverable's interval is the arm 3B
       style symmetric OOF residual quantile, so residuals built from
       optimistic OOF are too small and the interval is too narrow. That is the
       most plausible single explanation and nobody has tested it. Rebuild the
       half-width from NESTED residuals and re-measure coverage on the same 74.

WHAT THIS CANNOT SAY. 9.4 measures the arm 3B style interval, not CV+ proper.
CV+ needs each fold model's predictions on the scored rows and does not extend
to external compounds at all, because exchangeability does not survive the trip
out of domain (`22_arm8_intervals.py`, "WHAT ARM 8 WILL NOT DO"). The standing
wording rule applies to every number here: the interval is approximate and
empirically validated, never finite-sample, and CV+ guarantees 1 - 2*alpha.

CONFIGURATION. SEARCH_FEATURES: 2,048 Morgan bits plus the curated 94, with the
ACCEPTED tuned parameters for both branches. This is the configuration the
pipeline carries forward. It is NOT the submitted paper, which came out of
`code/training/` at 2,048 bits with chirality off and the six descriptors, so
no number here describes the published pipeline. Trap 5 stands: the Ridge stays
alpha=1, fit_intercept=False. Only the OOF it is fitted on is in question.

NO TEST SPLIT IS LOADED. Every OOF vector is built inside train+val. The only
external rows are the 74 published compounds, which are a held-out evaluation
set no model here trains on.

ONE JOB AT A TIME: takes a lock, refuses to start if another is live.

Run:  cd code/pretrain-finetune
      python -u 13_ensemble_audit.py                 # all six splits
      python -u 13_ensemble_audit.py scaffold:42     # one split

Outputs: results/ensemble_audit.csv, results/ensemble_audit.json
"""
import os
import sys
import time

os.environ.setdefault("ABL_ARM", "optuna_search")

import numpy as np
import pandas as pd

import pf_config as C

ENC_DIMS = dict(hidden_dim=256, heads=8, num_layers=3)


def main():
    C.banner("stage 9.3/9.4 :: Ridge weights and interval calibration")
    lock = C.acquire_lock("ensemble_audit")
    try:
        _run()
    finally:
        C.release_lock(lock)


def _run():
    import ablation_config as A
    A.set_arm("optuna_search")
    A.FEATURES["optuna_search"] = dict(C.SEARCH_FEATURES)

    import torch
    import torch.nn as nn
    from torch_geometric.loader import DataLoader as GeoLoader
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    import xgboost as xgb

    import axl_common
    axl_common.MASTER_CSV = C.MASTER_CSV
    from axl_common import get_split, featurize_tabular, n_morgan
    from axl_gat import build_graphs, scale_graphs, HybridGAT, edge_dim

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nb = n_morgan()
    print(f"  device: {dev} | fingerprint {nb} bits + curated 94")

    xgb_p, why_x = C.load_tuned_xgb()
    gat_c, why_g = C.load_tuned_gat()
    if xgb_p is None or gat_c is None:
        raise SystemExit(f"  STOP: tabular {why_x}; graph {why_g}")
    print(f"  tabular: {why_x}\n  graph  : {why_g}")
    gcfg = dict(gat_c)
    gcfg.update(ENC_DIMS)
    enc = torch.load(os.path.join(C.CKPT_DIR, "encoder_pretrained.pt"),
                     map_location="cpu", weights_only=False)

    # ---- which splits ------------------------------------------------------
    splits = []
    for a in sys.argv[1:]:
        r, s = a.split(":")
        splits.append((r, int(s)))
    if not splits:
        splits = [(r, s) for r in C.REGIMES for s in C.SEEDS]
    print(f"  splits: {splits}\n", flush=True)

    # ---- the 74, the only external rows --------------------------------- --
    ext = pd.read_csv(C.EXTERNAL_74_CSV)
    ext = ext[ext["pIC50"].notna()].reset_index(drop=True)
    y_ext = ext["pIC50"].to_numpy(float)
    print(f"  external set: {len(ext)} of 74 rows carry a measured pIC50\n",
          flush=True)

    def scale_tab(A_, B_):
        sc = StandardScaler().fit(A_[:, nb:])
        return (np.hstack([A_[:, :nb], sc.transform(A_[:, nb:])]),
                np.hstack([B_[:, :nb], sc.transform(B_[:, nb:])]))

    def gat_fold(g_tr, g_va, seed, nested):
        """Return predictions on g_va. nested=False reproduces the leak:
        early stopping selects best_state on the very fold being scored."""
        if nested:
            rng = np.random.RandomState(seed)
            perm = rng.permutation(len(g_tr))
            n_es = max(int(0.12 * len(g_tr)), 40)
            es = [g_tr[i] for i in perm[:n_es]]
            inner = [g_tr[i] for i in perm[n_es:]]
        else:
            es, inner = g_va, g_tr
        s_in, s_es, s_va = scale_graphs(inner, es, g_va)
        torch.manual_seed(seed)
        m = HybridGAT(node_dim, ed, gcfg["hidden_dim"], gcfg["heads"],
                      gcfg["dropout"], gcfg["num_layers"]).to(dev)
        m.gat_layers.load_state_dict(enc["gat_layers"], strict=True)
        eid = {id(p) for p in m.gat_layers.parameters()}
        opt = torch.optim.AdamW(
            [{"params": list(m.gat_layers.parameters()),
              "lr": gcfg["lr"] * gcfg["enc_lr_mult"]},
             {"params": [p for p in m.parameters() if id(p) not in eid],
              "lr": gcfg["lr"]}], weight_decay=gcfg["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min",
                                                           factor=0.5,
                                                           patience=6)
        crit = nn.MSELoss()
        tl = GeoLoader(s_in, batch_size=gcfg["batch_size"], shuffle=True)
        el = GeoLoader(s_es, batch_size=256)
        y_es = np.array([float(g.y) for g in s_es])
        best, bad, best_state, best_ep = float("inf"), 0, None, 0
        for epx in range(C.GAT_SEARCH["epoch_cap"]):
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
                best, bad, best_ep = v, 0, epx
                best_state = {k: t.detach().clone()
                              for k, t in m.state_dict().items()}
            else:
                bad += 1
                if bad >= C.GAT_SEARCH["patience"]:
                    break
        if best_state is not None:
            m.load_state_dict(best_state)
        m.eval()
        with torch.no_grad():
            pv = np.concatenate([m(d.to(dev)).cpu().numpy()
                                 for d in GeoLoader(s_va, batch_size=256)])
        return pv, best_ep + 1

    def gat_full(g_full, g_pred, seed, epochs):
        """Refit on ALL of train+val for a fixed number of epochs, then predict
        g_pred. Matches gat_oof_and_final's estimator: a single refit on 100%,
        never an average of fold models (defect 10)."""
        # scale_graphs is variadic: it fits the scaler on its first argument
        # and transforms every other list with it.
        s_full, s_pred = scale_graphs(g_full, g_pred)
        torch.manual_seed(seed)
        m = HybridGAT(node_dim, ed, gcfg["hidden_dim"], gcfg["heads"],
                      gcfg["dropout"], gcfg["num_layers"]).to(dev)
        m.gat_layers.load_state_dict(enc["gat_layers"], strict=True)
        eid = {id(p) for p in m.gat_layers.parameters()}
        opt = torch.optim.AdamW(
            [{"params": list(m.gat_layers.parameters()),
              "lr": gcfg["lr"] * gcfg["enc_lr_mult"]},
             {"params": [p for p in m.parameters() if id(p) not in eid],
              "lr": gcfg["lr"]}], weight_decay=gcfg["weight_decay"])
        crit = nn.MSELoss()
        tl = GeoLoader(s_full, batch_size=gcfg["batch_size"], shuffle=True)
        for _ in range(max(epochs, 1)):
            m.train()
            for d in tl:
                d = d.to(dev)
                opt.zero_grad(set_to_none=True)
                crit(m(d), d.y).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt.step()
        m.eval()
        with torch.no_grad():
            return np.concatenate([m(d.to(dev)).cpu().numpy()
                                   for d in GeoLoader(s_pred, batch_size=256)])

    alpha = C.ALPHA
    q = 1.0 - alpha
    rows, t0 = [], time.time()

    for regime, seed in splits:
        axl_common.set_seed(seed)
        tr, va, te = get_split(regime, seed)
        full = pd.concat([tr, va], ignore_index=True)
        print(f"  {regime} seed {seed}: {len(full)} train+val "
              f"(test {len(te)} NOT loaded)", flush=True)

        X, _ = featurize_tabular(full["Isomeric_SMILES"])
        Xe, _ = featurize_tabular(ext[C.ISO_COL])
        y = full["pIC50"].to_numpy(float)

        g_full = build_graphs(full)
        g_ext = build_graphs(ext.rename(
            columns={C.ISO_COL: "Isomeric_SMILES", "pIC50": "pIC50"}))
        global node_dim, ed
        node_dim = g_full[0].x.shape[1]
        ed = edge_dim()
        C.assert_encoder_compatible(node_dim, ed, where="13_ensemble_audit.py")
        if len(g_full) != len(y):
            raise SystemExit(
                f"  STOP: graph branch has {len(g_full)} rows against "
                f"{len(y)} labels. Trap 8: the two branches disagree about "
                f"unparseable SMILES and the Ridge would silently misalign.")

        kf = KFold(C.N_FOLDS, shuffle=True, random_state=seed)
        oof = {("tab", m): np.zeros(len(y)) for m in ("leaky", "nested")}
        oof.update({("gat", m): np.zeros(len(y)) for m in ("leaky", "nested")})
        t_iters, g_eps = [], []

        for tri, vli in kf.split(np.arange(len(y))):
            # tabular, both modes
            for mode in ("leaky", "nested"):
                if mode == "leaky":
                    Xtr, Xvl = scale_tab(X[tri], X[vli])
                    mm = xgb.XGBRegressor(random_state=seed, **xgb_p)
                    mm.fit(Xtr, y[tri], eval_set=[(Xvl, y[vli])], verbose=False)
                    oof[("tab", mode)][vli] = mm.predict(Xvl)
                    t_iters.append(mm.best_iteration)
                else:
                    rng = np.random.RandomState(seed)
                    perm = rng.permutation(len(tri))
                    n_es = max(int(0.12 * len(tri)), 50)
                    es, inner = tri[perm[:n_es]], tri[perm[n_es:]]
                    Xin, Xes = scale_tab(X[inner], X[es])
                    _, Xvl = scale_tab(X[inner], X[vli])
                    mm = xgb.XGBRegressor(random_state=seed, **xgb_p)
                    mm.fit(Xin, y[inner], eval_set=[(Xes, y[es])], verbose=False)
                    oof[("tab", mode)][vli] = mm.predict(Xvl)
            # graph, both modes
            for mode in ("leaky", "nested"):
                pv, epn = gat_fold([g_full[i] for i in tri],
                                   [g_full[i] for i in vli], seed,
                                   nested=(mode == "nested"))
                oof[("gat", mode)][vli] = pv
                if mode == "nested":
                    g_eps.append(epn)

        # ---- refit both branches on 100% of train+val, predict the 74 ------
        med_t = int(np.median(t_iters))
        pf = {k: v for k, v in xgb_p.items() if k != "early_stopping_rounds"}
        pf["n_estimators"] = med_t
        Xf, Xef = scale_tab(X, Xe)
        tab_ext = xgb.XGBRegressor(random_state=seed, **pf).fit(Xf, y).predict(Xef)
        gat_ext = gat_full(g_full, g_ext, seed, int(np.median(g_eps)))

        for mode in ("leaky", "nested"):
            Z = np.column_stack([oof[("tab", mode)], oof[("gat", mode)]])
            meta = Ridge(alpha=1.0, fit_intercept=False).fit(Z, y)
            w_tab, w_gat = float(meta.coef_[0]), float(meta.coef_[1])
            resid = np.abs(y - meta.predict(Z))
            half = float(np.quantile(resid, q))
            pred_ext = meta.predict(np.column_stack([tab_ext, gat_ext]))
            cov = float(np.mean(np.abs(y_ext - pred_ext) <= half))
            rows.append(dict(
                regime=regime, seed=seed, mode=mode,
                oof_rmse_tab=float(np.sqrt(((oof[("tab", mode)] - y) ** 2).mean())),
                oof_rmse_gat=float(np.sqrt(((oof[("gat", mode)] - y) ** 2).mean())),
                oof_rmse_stacked=float(np.sqrt(((meta.predict(Z) - y) ** 2).mean())),
                w_tab=w_tab, w_gat=w_gat, w_tab_share=w_tab / (w_tab + w_gat),
                half_width=half, coverage_74=cov,
                ext_rmse=float(np.sqrt(((y_ext - pred_ext) ** 2).mean()))))
            print(f"    {mode:<7} w_tab {w_tab:.4f} w_gat {w_gat:.4f} | "
                  f"half {half:.4f} | coverage(74) {cov:.3f} | "
                  f"[{(time.time() - t0) / 60:.1f} min]", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(C.RESULTS_DIR, "ensemble_audit.csv"), index=False)

    print("\n" + "-" * 78)
    piv = d.pivot_table(index="mode",
                        values=["w_tab", "w_gat", "w_tab_share", "half_width",
                                "coverage_74", "oof_rmse_stacked"])
    print(piv.to_string())
    L = d[d["mode"] == "leaky"].set_index(["regime", "seed"])
    N = d[d["mode"] == "nested"].set_index(["regime", "seed"])
    dw = float((N["w_tab_share"] - L["w_tab_share"]).mean())
    dc = float((N["coverage_74"] - L["coverage_74"]).mean())
    v93 = ("MATERIAL: the reported blend weights are affected by the leak"
           if abs(dw) >= 0.05 else
           "SMALL: the leak does not meaningfully skew the blend")
    v94 = ("the leak explains part of the under-coverage"
           if dc >= 0.02 else
           "honest residuals do NOT explain the under-coverage; the cause "
           "is domain shift, not the leak")
    print(f"\n  9.3  mean shift in the tabular share of the blend: {dw:+.4f}")
    print(f"       {v93}")
    print(f"  9.4  mean coverage on the 74: {L['coverage_74'].mean():.3f} "
          f"-> {N['coverage_74'].mean():.3f} ({dc:+.3f}) against nominal "
          f"{1 - alpha:.2f}")
    print(f"       {v94}")
    print("-" * 78)

    C.atomic_save(dict(stage="9.3/9.4", alpha=alpha,
                       d_w_tab_share=dw, d_coverage=dc,
                       coverage_leaky=float(L["coverage_74"].mean()),
                       coverage_nested=float(N["coverage_74"].mean()),
                       splits=[f"{r}:{s}" for r, s in splits],
                       minutes=round((time.time() - t0) / 60, 1)),
                  os.path.join(C.RESULTS_DIR, "ensemble_audit.json"))
    C.write_manifest("ensemble_audit")
    print(f"  -> results/ensemble_audit.csv  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
