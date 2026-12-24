"""
THE GATE for the warm-start fix. Does descriptor standardization change the
XGBoost tabular branch at all?

WHY THIS EXISTS. The fix for step 8's feature-space mismatch is to feed the
tabular branch RAW descriptors, so the frozen base trees and the new data
share one space (15_blend_sweep.py --xgb-raw-desc). That is only a ONE-FACTOR
change against the existing arms if dropping the scaler does nothing on its
own. Tree splits are invariant to a monotone transform and StandardScaler is
affine with positive scale, so in exact arithmetic the reachable partitions
are identical, and tree_method="hist" builds its bins from a quantile sketch,
which is equivariant too. But that is a claim about an implementation, not a
theorem about this code: floating point can move a bin edge and flip a tie.

So it is measured, COLD, with no warm start anywhere in this script. If the
two agree the fix arm varies one thing. If they do not, the fix arm varies
two and the queue must not pretend otherwise.

THE CRITERION IS FIXED BEFORE THE RUN, which is the point of a gate. Item D is
looking for effects the size of step 8's: ranking -0.0212 and RMSE -0.0784 on
the 74. The gate passes if scaling alone moves either metric by less than
0.0100, averaged over the six splits, i.e. at most about an eighth of the
smallest effect being hunted. It exits non-zero otherwise, and
run_queue_warmfix.sh skips the fix arm when it does.

NO TEST-SPLIT SELECTION HAPPENS HERE. The test split is scored for reporting
only, exactly as 15_blend_sweep.py scores it; nothing is chosen on it.

Writes: results/scale_gate.csv
"""
import os
import sys
import time

os.environ.setdefault("ABL_ARM", "optuna_search")

import numpy as np
import pandas as pd

import pf_config as C

TOL = 0.0100          # the pass threshold, fixed in advance. See the docstring.


def main():
    C.banner("gate :: does descriptor scaling change the tabular branch?")
    import ablation_config as A
    A.set_arm("optuna_search")
    A.FEATURES["optuna_search"] = dict(C.SEARCH_FEATURES)

    from sklearn.preprocessing import StandardScaler
    from scipy.stats import spearmanr
    import xgboost as xgb
    import axl_common
    axl_common.MASTER_CSV = C.RUN_MASTER_CSV
    from axl_common import (get_split, featurize_tabular, n_morgan,
                            compute_metrics)

    print(f"  MASTER   : {os.path.basename(axl_common.MASTER_CSV)}")
    nb = n_morgan()
    tx, why = C.load_tuned_xgb()
    if tx is None:
        raise SystemExit("  STOP: " + str(why))
    print(f"  tuned tabular: {why}")
    print(f"  fingerprint {nb} bits + curated 94")
    print(f"  PASS IF both |delta Spearman| and |delta RMSE| on the 74 are "
          f"< {TOL:.4f}\n", flush=True)

    ext = pd.read_csv(C.EXTERNAL_74_CSV)
    ext = ext[ext["pIC50"].notna()].reset_index(drop=True)
    y_ext = ext["pIC50"].to_numpy(float)

    rows, t0 = [], time.time()
    for regime in C.REGIMES:
        for seed in C.SEEDS:
            axl_common.set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va], ignore_index=True)
            y = full["pIC50"].to_numpy(float)
            y_te = te["pIC50"].to_numpy(float)
            X, _ = featurize_tabular(full["Isomeric_SMILES"])
            Xt, _ = featurize_tabular(te["Isomeric_SMILES"])
            Xe, _ = featurize_tabular(ext[C.ISO_COL])

            # The two feature spaces. "scaled" is what every arm has used;
            # "raw" is what --xgb-raw-desc produces. Morgan bits are identical
            # in both, because only the 94 descriptors are ever scaled.
            sc = StandardScaler().fit(X[:, nb:])
            def _s(M):
                return np.hstack([M[:, :nb], sc.transform(M[:, nb:])])
            spaces = {"scaled": (_s(X), _s(Xt), _s(Xe)), "raw": (X, Xt, Xe)}

            # n_estimators is fixed, not early-stopped, so the two arms cannot
            # differ merely by stopping at different tree counts. That would
            # confound the very thing being measured.
            pf = {k: v for k, v in tx.items() if k != "early_stopping_rounds"}
            pf["n_estimators"] = 600
            got = {}
            for name, (Xf, Xtf, Xef) in spaces.items():
                m = xgb.XGBRegressor(random_state=seed, **pf).fit(Xf, y)
                pe, pt = m.predict(Xef), m.predict(Xtf)
                mt, me = compute_metrics(y_te, pt), compute_metrics(y_ext, pe)
                got[name] = dict(
                    rho=float(spearmanr(y_ext, pe).statistic),
                    rmse=float(me["RMSE"]), r2=float(mt["R2"]), pred=pe)
            d_rho = got["raw"]["rho"] - got["scaled"]["rho"]
            d_rmse = got["raw"]["rmse"] - got["scaled"]["rmse"]
            mx = float(np.abs(got["raw"]["pred"] - got["scaled"]["pred"]).max())
            rows.append(dict(regime=regime, seed=seed,
                             rho_scaled=got["scaled"]["rho"],
                             rho_raw=got["raw"]["rho"], d_rho=d_rho,
                             rmse_scaled=got["scaled"]["rmse"],
                             rmse_raw=got["raw"]["rmse"], d_rmse=d_rmse,
                             r2_scaled=got["scaled"]["r2"],
                             r2_raw=got["raw"]["r2"], max_abs_pred_diff=mx))
            print(f"  {regime:<9} seed {seed:>3}: d_rho {d_rho:+.4f}  "
                  f"d_RMSE {d_rmse:+.4f}  max |pred diff| {mx:.2e}  "
                  f"({(time.time()-t0)/60:.1f} min)", flush=True)

    d = pd.DataFrame(rows)
    p = os.path.join(C.RESULTS_DIR, "scale_gate.csv")
    d.to_csv(p, index=False, lineterminator="\n")

    m_rho = float(d.d_rho.abs().mean())
    m_rmse = float(d.d_rmse.abs().mean())
    worst = float(d.max_abs_pred_diff.max())
    print("\n" + "-" * 78)
    print(f"  mean |delta Spearman| {m_rho:.4f}   "
          f"mean |delta RMSE| {m_rmse:.4f}   worst single prediction "
          f"difference {worst:.2e}")
    ok = m_rho < TOL and m_rmse < TOL
    if ok:
        print(f"  GATE PASSED. Descriptor scaling does not materially change "
              f"this branch,\n  so --xgb-raw-desc is a one-factor change and "
              f"the fix arm is comparable\n  with the arms that came before it.")
    else:
        print(f"  GATE FAILED. Scaling moves the branch by more than {TOL:.4f} "
              f"on its own.\n  The fix arm would then vary TWO things at once "
              f"and its delta could not be\n  attributed to the warm start. "
              f"Do NOT run it; fix the base model's space\n  instead, by "
              f"refitting it per fold inside the scaled space.")
    print(f"  wrote {os.path.basename(p)}")
    print("-" * 78, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
