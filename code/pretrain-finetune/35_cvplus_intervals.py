"""
35_cvplus_intervals.py  --  REAL CV+ intervals for the 44 and the 73.

WHY THIS EXISTS. Everything this project has called a "CV+ interval" was a
constant-width band: the 90th percentile of the out-of-fold absolute residuals,
applied either side of one final model's prediction. That is a cross-conformal
style interval and it does NOT carry CV+'s guarantee. The name predates (commit
039bae3) and was propagated. We asked for the real thing.

WHAT CV+ ACTUALLY IS (Barber, Candes, Ramdas, Tibshirani, "Predictive inference
with the jackknife+", Ann. Statist. 2021, K-fold version). For a new point x,
with R_i the out-of-fold absolute residual of training point i and mu_-k(i) the
model fitted WITHOUT the fold containing i:

    lower = the floor(alpha * (n+1))-th smallest of  { mu_-k(i)(x) - R_i }
    upper = the ceil((1-alpha) * (n+1))-th smallest of { mu_-k(i)(x) + R_i }

The interval is built from the FOLD models' predictions at x, not from a band
around a separately-fitted final model. That is the whole difference, and the
1 - 2*alpha guarantee is proved for this construction only.

**THE INTERVAL IS NOT SYMMETRIC ABOUT THE REPORTED PREDICTION**, and it is not
meant to be. The point prediction still comes from the final model; the
endpoints come from the five fold models. Both are reported side by side.

NOTHING IS RETRAINED. `04_prediction_model.py` persists the five fold models
per configuration since then, so this is inference only. Nothing is
overwritten either: every output is a new filename and the script refuses to
start if one exists.

THE SELF-CHECK THAT MAKES THIS TRUSTWORTHY. The out-of-fold predictions are
recomputed here from the saved fold models, which means the fold split, the
early-stopping carve and both scalers must be reconstructed exactly. If any of
that is wrong the residuals are wrong and CV+ is wrong. So the script
recomputes the OLD constant half-width from its own residuals and asserts it
matches the value `04` recorded, to 1e-6, before it reports anything.

Outputs
  results/cvplus_novel44_<tag>.csv
  results/cvplus_external74_<tag>.csv
  results/cvplus_comparison.csv       old band against real CV+, and coverage

Run:  conda activate drug_discovery && python 35_cvplus_intervals.py
"""
import os
import sys
from collections import defaultdict

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("ABL_ARM", "pretrained")

import numpy as np
import pandas as pd

import pf_config as C

REPORTED = (("_big", "w000", 0.00, "ranking"),
            ("_384tuned", "w025", 0.25, "accuracy"),
            ("_warmfix2", "w050", 0.50, "general"))

OUT_CMP = os.path.join(C.RESULTS_DIR, "cvplus_comparison.csv")


def scaffold_folds(smiles, n_folds, seed):
    """Identical to 04_prediction_model.py. Must stay identical."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    groups = defaultdict(list)
    for i, s in enumerate(smiles):
        try:
            m = Chem.MolFromSmiles(str(s))
            k = MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else f"_bad{i}"
        except Exception:                                       # noqa: BLE001
            k = f"_bad{i}"
        groups[k or f"_empty{i}"].append(i)
    keys = sorted(groups, key=lambda k: (-len(groups[k]), k))
    rng = np.random.RandomState(seed)
    rng.shuffle(keys)
    folds = [[] for _ in range(n_folds)]
    for k in sorted(keys, key=lambda k: -len(groups[k])):
        folds[int(np.argmin([len(f) for f in folds]))].extend(groups[k])
    return [np.array(sorted(f)) for f in folds]


def cvplus_bounds(mu_fold_at_x, resid, fold_of, alpha):
    """The CV+ endpoints for ONE new point.

    `mu_fold_at_x` is the five fold models' predictions at x; `resid[i]` is
    training point i's out-of-fold residual; `fold_of[i]` says which fold left
    it out. Ranks follow the paper: floor(alpha*(n+1)) and ceil((1-alpha)*(n+1)),
    clipped into range.
    """
    mu_i = mu_fold_at_x[fold_of]                 # mu_-k(i)(x), one per point
    lo_set = np.sort(mu_i - resid)
    hi_set = np.sort(mu_i + resid)
    n = len(resid)
    lo_rank = int(np.floor(alpha * (n + 1)))
    hi_rank = int(np.ceil((1.0 - alpha) * (n + 1)))
    lo_rank = min(max(lo_rank, 1), n)
    hi_rank = min(max(hi_rank, 1), n)
    return float(lo_set[lo_rank - 1]), float(hi_set[hi_rank - 1])


def main():
    C.banner("CV+ :: the real thing, from the saved fold models")
    targets = [OUT_CMP]
    for tag, _, _, _ in REPORTED:
        targets += [os.path.join(C.RESULTS_DIR, f"cvplus_novel44{tag}.csv"),
                    os.path.join(C.RESULTS_DIR, f"cvplus_external74{tag}.csv")]
    clash = [t for t in targets if os.path.exists(t)]
    if clash:
        sys.exit("  STOP: these outputs exist and this script never "
                 "overwrites.\n  " + "\n  ".join(os.path.basename(t)
                                                 for t in clash))

    import ablation_config as A
    A.set_arm("pretrained")
    A.FEATURES["pretrained"] = dict(C.SEARCH_FEATURES)

    import torch
    import xgboost as xgb
    from sklearn.preprocessing import StandardScaler
    from torch_geometric.loader import DataLoader as GeoLoader

    import axl_common
    axl_common.MASTER_CSV = C.RUN_MASTER_CSV
    from axl_common import featurize_tabular, n_morgan
    from axl_gat import build_graphs, scale_graphs, HybridGAT

    sys.path.insert(0, C.HERE)
    from importlib import import_module
    ft = import_module("03_finetune")
    extra_tbl, extra_names = ft.load_extra_features()
    n_extra = len(extra_names)
    nb = n_morgan()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    master = axl_common._load_master()
    novel = pd.read_csv(C.NOVEL_44_CSV)
    ext = pd.read_csv(C.EXTERNAL_74_CSV)
    y = master["pIC50"].to_numpy(float)
    n = len(y)
    print(f"  master {n} | novel {len(novel)} | external {len(ext)}")

    def tab(smiles):
        b, _ = featurize_tabular(smiles)
        if n_extra:
            e, miss = ft.extra_for(smiles, extra_tbl, n_extra)
            if miss:
                sys.exit(f"{miss} compounds lack pre-training features")
        else:
            e = np.zeros((len(smiles), 0), dtype=np.float32)
        return np.hstack([b, e]).astype(np.float32)

    X = tab(master["Isomeric_SMILES"])
    Xn = tab(novel[C.ISO_COL])
    Xe = tab(ext[C.ISO_COL])

    def as_graph_df(df, col):
        d = df.rename(columns={col: "Isomeric_SMILES"}).copy()
        d["pIC50"] = 0.0
        return d

    g_all = build_graphs(master)
    g_n = build_graphs(as_graph_df(novel, C.ISO_COL))
    g_e = build_graphs(as_graph_df(ext, C.ISO_COL))
    if len(g_all) != n:
        sys.exit(f"  STOP: {n} rows but {len(g_all)} graphs")

    folds = scaffold_folds(master["Isomeric_SMILES"], C.N_FOLDS, 42)
    print(f"  scaffold-grouped folds: {[len(f) for f in folds]}")
    fold_of = np.empty(n, dtype=int)
    for k, iva in enumerate(folds):
        fold_of[iva] = k

    alpha = C.ALPHA
    rows_cmp = []

    for tag, blend, wt, name in REPORTED:
        print(f"\n  --- {name} ({tag}, blend {blend}) ---")
        # per-fold predictions: on the fold's own held-out rows (for the
        # residuals) and on the 44 and the 74 (for the endpoints)
        oof_t, oof_g = np.zeros(n), np.zeros(n)
        mu_n_t = np.zeros((C.N_FOLDS, len(novel)))
        mu_n_g = np.zeros((C.N_FOLDS, len(novel)))
        mu_e_t = np.zeros((C.N_FOLDS, len(ext)))
        mu_e_g = np.zeros((C.N_FOLDS, len(ext)))

        for k, iva in enumerate(folds):
            itr = np.setdiff1d(np.arange(n), iva)
            # the tabular scaler: fitted on the fold's INNER rows, exactly as
            # 04 does (12% carve, min 50, RandomState(42))
            rng = np.random.RandomState(42)
            perm = rng.permutation(len(itr))
            n_es = max(int(0.12 * len(itr)), 50)
            i_in = itr[perm[n_es:]]
            sc = StandardScaler().fit(X[i_in][:, nb:])

            def sc_apply(M):
                return np.hstack([M[:, :nb], sc.transform(M[:, nb:])])

            xm = xgb.XGBRegressor()
            xm.load_model(os.path.join(C.CKPT_DIR,
                                       f"pred_fold{k}_xgb{tag}.json"))
            oof_t[iva] = xm.predict(sc_apply(X[iva]))
            mu_n_t[k] = xm.predict(sc_apply(Xn))
            mu_e_t[k] = xm.predict(sc_apply(Xe))

            # the graph scaler: gat_train fits scale_graphs on its INNER rows,
            # a 12% carve with min 40 over the fold's training graphs
            g_tr = [g_all[i] for i in itr]
            rg = np.random.RandomState(42)
            pg = rg.permutation(len(g_tr))
            n_esg = max(int(0.12 * len(g_tr)), 40)
            g_inner = [g_tr[i] for i in pg[n_esg:]]
            s_in, s_va, s_n, s_e = scale_graphs(
                g_inner, [g_all[i] for i in iva], g_n, g_e)

            ck = torch.load(os.path.join(C.CKPT_DIR,
                                         f"pred_fold{k}_gat{tag}.pt"),
                            map_location="cpu", weights_only=False)
            cfg = ck["cfg"]
            gm = HybridGAT(int(ck["node_dim"]), int(ck["edge_dim"]),
                           cfg["hidden_dim"], cfg["heads"], cfg["dropout"],
                           cfg["num_layers"]).to(dev)
            gm.load_state_dict(ck["model"])
            gm.eval()

            def gpred(gs):
                with torch.no_grad():
                    return np.concatenate([gm(b.to(dev)).cpu().numpy()
                                           for b in GeoLoader(gs,
                                                              batch_size=256)])

            oof_g[iva] = gpred(s_va)
            mu_n_g[k] = gpred(s_n)
            mu_e_g[k] = gpred(s_e)
            print(f"    fold {k}: {len(iva)} held out, models loaded, "
                  f"predicted", flush=True)

        # the configuration's blend, applied everywhere the same way
        def bl(t, g):
            return wt * t + (1.0 - wt) * g

        oof = bl(oof_t, oof_g)
        resid = np.abs(y - oof)

        # ---- THE SELF-CHECK -------------------------------------------------
        # If the fold split, the carves or the scalers were reconstructed
        # wrongly, these residuals are wrong. The old constant half-width is a
        # pure function of them, and 04 recorded it, so recomputing it is an
        # exact test.
        hw_new = float(np.quantile(resid, 1 - alpha))
        hwf = pd.read_csv(os.path.join(
            C.RESULTS_DIR, f"prediction_oof_band{tag}.csv"))
        hw_old = float(hwf[hwf["blend"] == blend]["oof_band_halfwidth"].iloc[0])
        print(f"    self-check: half-width recomputed {hw_new:.6f} against "
              f"recorded {hw_old:.6f}")
        if abs(hw_new - hw_old) > 1e-6:
            sys.exit(
                f"  STOP: the out-of-fold residuals do not reproduce.\n"
                f"  recomputed {hw_new:.8f}, 04 recorded {hw_old:.8f}.\n"
                f"  Something in the fold split, the early-stopping carve or a "
                f"scaler differs from 04, so any CV+ interval built here would "
                f"be wrong. Fix that before trusting anything below.")
        print("    reconstruction is exact; the residuals are 04's own")

        # ---- CV+ for each new compound -------------------------------------
        def do_set(mu_t, mu_g, ids, smiles, point_pred, fname, measured=None):
            mu = bl(mu_t, mu_g)                    # (n_folds, n_points)
            lo, hi = [], []
            for j in range(mu.shape[1]):
                a, b = cvplus_bounds(mu[:, j], resid, fold_of, alpha)
                lo.append(a)
                hi.append(b)
            lo, hi = np.array(lo), np.array(hi)
            d = pd.DataFrame({
                "label": ids, "smiles": smiles,
                "pred_pIC50": np.round(point_pred, 3),
                "cvplus_low": np.round(lo, 3),
                "cvplus_high": np.round(hi, 3),
                "cvplus_width": np.round(hi - lo, 3),
                "old_band_low": np.round(point_pred - hw_old, 3),
                "old_band_high": np.round(point_pred + hw_old, 3),
                "old_band_width": round(2 * hw_old, 3)})
            if measured is not None:
                d.insert(2, "measured_pIC50", measured)
            path = os.path.join(C.RESULTS_DIR, fname)
            d.to_csv(path, index=False, lineterminator="\n")
            print(f"    wrote {fname}")
            return d, lo, hi

        pn = pd.read_csv(os.path.join(C.RESULTS_DIR,
                                      f"prediction_novel44{tag}.csv"))
        pe = pd.read_csv(os.path.join(C.RESULTS_DIR,
                                      f"prediction_external74{tag}.csv"))
        dn, _, _ = do_set(mu_n_t, mu_n_g, pn["label"], pn["smiles"],
                          pn[f"pred_{blend}"].to_numpy(),
                          f"cvplus_novel44{tag}.csv")
        de, lo_e, hi_e = do_set(mu_e_t, mu_e_g, pe["label"], pe["smiles"],
                                pe[f"pred_{blend}"].to_numpy(),
                                f"cvplus_external74{tag}.csv",
                                measured=pe["measured_pIC50"].to_numpy())

        ok = pe["measured_pIC50"].notna().to_numpy()
        ym = pe["measured_pIC50"].to_numpy()[ok]
        pp = pe[f"pred_{blend}"].to_numpy()[ok]
        cov_cv = float(((ym >= lo_e[ok]) & (ym <= hi_e[ok])).mean())
        cov_old = float(((ym >= pp - hw_old) & (ym <= pp + hw_old)).mean())
        rows_cmp.append({
            "configuration": name, "tag": tag, "blend": blend,
            "alpha": alpha,
            "cvplus_guarantee": f"{1 - 2 * alpha:.2f} (1 - 2*alpha)",
            "old_band_halfwidth": round(hw_old, 4),
            "old_band_width": round(2 * hw_old, 4),
            "cvplus_mean_width_73": round(float((hi_e - lo_e)[ok].mean()), 4),
            "cvplus_mean_width_44": round(float((dn["cvplus_high"]
                                                 - dn["cvplus_low"]).mean()), 4),
            "coverage_73_old_band": round(cov_old, 4),
            "coverage_73_cvplus": round(cov_cv, 4),
            "n_73": int(ok.sum())})
        print(f"    coverage on the 73: old band {cov_old * 100:.1f}%  "
              f"CV+ {cov_cv * 100:.1f}%  "
              f"(CV+ guarantees {100 * (1 - 2 * alpha):.0f}%)")

    cmp_df = pd.DataFrame(rows_cmp)
    cmp_df.to_csv(OUT_CMP, index=False, lineterminator="\n")
    print(f"\n  wrote {os.path.basename(OUT_CMP)}")
    print(cmp_df.to_string(index=False))
    print("\n  NOTE: a CV+ interval is NOT symmetric about the point")
    print("  prediction. The endpoints come from the five fold models; the")
    print("  point prediction comes from the final model. Both are reported.")
    print("  CV+ guarantees 1 - 2*alpha coverage, not 1 - alpha.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
