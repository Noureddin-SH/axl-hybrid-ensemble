"""
What does the early-stopping leak actually COST? Re-run of the measurement that
was killed by accident at 2 of 6 splits.

THE LEAK. `fit_tabular` early-stops on the same fold it then scores:
`eval_set=[(Xvl, y_vl)]`, then `oof[vli] = m.predict(Xvl)`. The model picks its
stopping point by looking at the rows it is graded on. `train_torch_graph` does
the equivalent on the graph side. OOF is therefore optimistic in both branches,
which matters because OOF feeds the Ridge blend weights and the CV+ intervals
(stage 9.3 and 9.4 of the project notes).

THE QUESTION THIS ANSWERS, AND THE ONE IT DOES NOT.
  Answers: does honest (nested) early stopping change TEST performance?
  Does not: how much the leak inflates OOF itself. That is stage 9, and it is
  the number that actually matters for the blend weights.

CONFIGURATION, CORRECTED. Runs at SEARCH_FEATURES: 2,048 Morgan bits
plus the curated 94, the configuration the tuned hyperparameters were searched
at and the one the pipeline carries forward.

This file previously ran at ARM29_FEATURES, 8,192 bits, on the stated grounds
that it was "the one that produced every published number". THAT WAS FALSE.
The submitted paper came out of `code/training/`, where
`axl_common.MORGAN_BITS = 2048`. 8,192 bits is arm 29, the ablation's SELECTED
configuration, which is published nowhere and which
`36_config_vs_trainsize.py` measured as the cause of the external-ranking
collapse (Spearman 0.16 at 8,192 against 0.31 at 2,048). Measuring the leak
there described a configuration we have evidence against, under a label
claiming it was the reported one.

Note that SEARCH_FEATURES is not the paper either: the paper has chirality off
and the six descriptors. Nothing in this folder reproduces it exactly, and no
number from here should be called "the published pipeline".

Superseded results, arm 29 / 8,192 bits, 5 of 6 splits, kept only so the
correction is legible: OOF inflation +0.0176 / +0.0177 / +0.0197 on the random
seeds, test R2 -0.0050 / -0.0036 / -0.0001. The finding looked
configuration-insensitive, which is why the rerun is cheap insurance rather
than a reversal.

ONE JOB AT A TIME: takes a lock, refuses to start if another is live.
"""
import os
import sys
import time

os.environ.setdefault("ABL_ARM", "optuna_search")

import numpy as np
import pandas as pd

import pf_config as C


def main():
    C.banner("leak impact :: leaky vs nested early stopping, 2048 + curated94")
    lock = C.acquire_lock("leak_impact")
    try:
        _run()
    finally:
        C.release_lock(lock)


def _run():
    import ablation_config as A
    A.set_arm("optuna_search")
    # 2,048 bits + the curated 94. See the docstring: the earlier 8,192-bit
    # setting was arm 29, not the paper, and was mislabelled as published.
    A.FEATURES["optuna_search"] = dict(C.SEARCH_FEATURES)

    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb

    import axl_common
    axl_common.MASTER_CSV = C.MASTER_CSV
    from axl_common import get_split, featurize_tabular, n_morgan, compute_metrics
    from axl_ensemble import XGB_ENS_PARAMS

    P = dict(XGB_ENS_PARAMS)
    nb = n_morgan()
    print(f"  fingerprint: {nb} bits + curated 94 (SEARCH_FEATURES)\n",
          flush=True)

    def scale(A_, B_):
        sc = StandardScaler().fit(A_[:, nb:])
        return (np.hstack([A_[:, :nb], sc.transform(A_[:, nb:])]),
                np.hstack([B_[:, :nb], sc.transform(B_[:, nb:])]))

    rows, t0 = [], time.time()
    for regime in ("random", "scaffold"):
        for seed in C.SEEDS:
            axl_common.set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va], ignore_index=True)
            X, _ = featurize_tabular(full["Isomeric_SMILES"])
            Xt, _ = featurize_tabular(te["Isomeric_SMILES"])
            y = full["pIC50"].to_numpy(float)
            yt = te["pIC50"].to_numpy(float)
            kf = KFold(C.N_FOLDS, shuffle=True, random_state=seed)
            out = {}
            for mode in ("leaky", "nested"):
                oof, iters = np.zeros(len(y)), []
                for tri, vli in kf.split(np.arange(len(y))):
                    if mode == "leaky":
                        Xtr, Xvl = scale(X[tri], X[vli])
                        m = xgb.XGBRegressor(random_state=seed, **P)
                        m.fit(Xtr, y[tri], eval_set=[(Xvl, y[vli])], verbose=False)
                        oof[vli] = m.predict(Xvl)
                    else:
                        rng = np.random.RandomState(seed)
                        perm = rng.permutation(len(tri))
                        n_es = max(int(0.12 * len(tri)), 50)
                        es, inner = tri[perm[:n_es]], tri[perm[n_es:]]
                        Xin, Xes = scale(X[inner], X[es])
                        _, Xvl = scale(X[inner], X[vli])
                        m = xgb.XGBRegressor(random_state=seed, **P)
                        m.fit(Xin, y[inner], eval_set=[(Xes, y[es])], verbose=False)
                        oof[vli] = m.predict(Xvl)
                    iters.append(m.best_iteration)
                med = int(np.median(iters))
                oof_rmse = float(np.sqrt(((oof - y) ** 2).mean()))
                pf = {k: v for k, v in P.items() if k != "early_stopping_rounds"}
                pf["n_estimators"] = med
                Xf2, Xt2 = scale(X, Xt)
                fin = xgb.XGBRegressor(random_state=seed, **pf).fit(Xf2, y)
                mm = compute_metrics(yt, fin.predict(Xt2))
                out[mode] = (med, oof_rmse, mm["R2"], mm["RMSE"])
            (ml, ol, rl, el), (mn, on, rn, en) = out["leaky"], out["nested"]
            rows.append(dict(regime=regime, seed=seed,
                             trees_leaky=ml, trees_nested=mn,
                             oof_rmse_leaky=ol, oof_rmse_nested=on,
                             oof_inflation=on - ol,
                             test_r2_leaky=rl, test_r2_nested=rn,
                             d_test_r2=rn - rl))
            print(f"  {regime:<9} seed {seed:>3} | trees {ml:>5}->{mn:<5} | "
                  f"OOF RMSE {ol:.4f}->{on:.4f} (inflation {on-ol:+.4f}) | "
                  f"test R2 {rl:.4f}->{rn:.4f} ({rn-rl:+.4f}) "
                  f"[{(time.time()-t0)/60:.1f} min]", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(C.RESULTS_DIR, "leak_impact.csv"), index=False)
    print("\n" + "-" * 78)
    print(f"  mean OOF inflation from the leak : {d.oof_inflation.mean():+.4f} RMSE")
    print(f"  mean effect on TEST R2           : {d.d_test_r2.mean():+.4f}")
    print(f"  mean tree-count reduction        : "
          f"{100*(1 - d.trees_nested.mean()/d.trees_leaky.mean()):.0f}%")
    print()
    print("  The OOF inflation is the number that matters: OOF feeds the Ridge")
    print("  blend weights and the CV+ residuals. A large inflation means the")
    print("  reported blend weights and the 0.548 interval coverage are")
    print("  affected. Measured at 2,048 + curated 94, which is NOT the")
    print("  submitted paper's configuration; see the docstring.")
    print("  stage 9.3 and 9.4, the project notes.")
    print("-" * 78, flush=True)
    C.write_manifest("leak_impact", extra=dict(
        mean_oof_inflation=float(d.oof_inflation.mean()),
        mean_d_test_r2=float(d.d_test_r2.mean())))


if __name__ == "__main__":
    sys.exit(main())
