"""
11_arm3a_control.py  --  phase 3, arm 3A: the control ensemble

Rebuilds the hero model (Parallel GATv2 + XGBoost, 5-fold stacked, Ridge
meta-learner) inside this folder, so every later arm has a baseline measured on
the same splits, the same seeds and the same machine. Without it no improvement
is attributable.

Three differences from `run_ensemble_parallel.py`, all deliberate.

**Determinism is on.** `torch.use_deterministic_algorithms(True)` plus
`CUBLAS_WORKSPACE_CONFIG`, via `tam_config.set_deterministic()`. Verified on
real GAT training with this folder's `axl_gat.py`: it neither raises nor needs
`warn_only`, and two identical runs produced bit-identical losses. This fixes
the defect recorded in the project notes, where the GAT branch moved
predictions by up to 1.04 at a fixed seed.

**Branch alignment is asserted here, not in the helper.** `axl_ensemble.py` in
this folder is byte-identical to `code/training/`, so the check lives in this
runner instead, keeping the shared helper free of divergence. It compares the
GAT branch's `y_full` against the split's own labels by value, before the Ridge
fit, with a length check first. See the trap-8 note in the project notes for why row
counts alone are not a safe check.

**OOF predictions are saved.** Arm 3B builds conformal intervals from the
out-of-fold residuals this run already produces, so they are written to
`cache/arm3a_oof_{regime}_seed{seed}.npz` rather than discarded. That is what
makes CV+ possible without a dedicated calibration split.

Cost: 2 regimes x 3 seeds, and the GAT trains 6 times per configuration on a
cold cache, so 36 GAT trainings. The GAT branch caches to
`cache/gat_ensemble_*.npz`, so an interrupted run resumes at the next
configuration rather than starting over.

  Run:  python 11_arm3a_control.py
"""
import tam_config as cfg

import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

# axl_ensemble pulls in axl_gat -> axl_common: helpers, configs, np, pd
from axl_ensemble import (gat_oof_and_final, xgb_oof_and_final, get_split,
                          compute_metrics, record_result, set_seed,
                          SEEDS, REGIMES)

HERO = "Parallel GAT + XGBoost (5-fold stacked)"
OUT_MD = f"{cfg.RESULTS_DIR}/phase3_arm3a_control_{cfg.TRACK}.md"
OUT_CSV = f"{cfg.RESULTS_DIR}/phase3_arm3a_control_{cfg.TRACK}.csv"

# The submitted paper's numbers, for orientation only. Determinism and a
# different machine mean an exact match is neither expected nor required; the
# point is to notice if something is badly wrong.
PAPER_REF = {"random": 0.8122, "scaffold": None}


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def assert_branches_aligned(y_full, full, regime, seed):
    """Row correspondence between the GAT branch and the tabular split.

    Length first: np.allclose on mismatched shapes raises a broadcast
    ValueError instead of the intended message.
    """
    labels = full["pIC50"].to_numpy()
    if len(y_full) != len(labels):
        raise SystemExit(
            f"[{regime} seed {seed}] BRANCH LENGTH MISMATCH: GAT y_full has "
            f"{len(y_full)} rows, the split has {len(labels)}. A stale cache or "
            f"a dropped SMILES. Delete cache/gat_ensemble_{regime}_seed{seed}.npz.")
    if not np.allclose(y_full, labels, atol=1e-8):
        bad = int((~np.isclose(y_full, labels, atol=1e-8)).sum())
        raise SystemExit(
            f"[{regime} seed {seed}] BRANCH ROW MISMATCH: {bad} of {len(labels)} "
            f"labels differ between the GAT branch and the split. The branches "
            f"describe different compounds; the Ridge fit would be meaningless.")


def main():
    det = cfg.set_deterministic(warn_only=False)
    header(f"Phase 3 arm 3A: control ensemble  (track = {cfg.TRACK})")
    print(f"  master      : {cfg.MASTER_CSV}")
    print(f"  seeds       : {SEEDS}   regimes: {list(REGIMES)}")
    print(f"  determinism : seed={det['seed']} warn_only={det['warn_only']} "
          f"CUBLAS={det['cublas']}")
    print(f"  GAT trainings ahead: {len(SEEDS) * len(REGIMES) * 6} "
          f"(6 per configuration, cold cache)")

    rows = []
    t_start = time.time()
    for regime in REGIMES:
        header(f"regime: {regime}")
        metrics = []
        for seed in SEEDS:
            t0 = time.time()
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)

            oof_gat, test_gat, y_full, y_test, med_ep = gat_oof_and_final(regime, seed)
            assert_branches_aligned(y_full, full, regime, seed)
            oof_tab, test_tab = xgb_oof_and_final(full, te, y_full, seed)

            meta = Ridge(alpha=1.0, fit_intercept=False).fit(
                np.column_stack([oof_tab, oof_gat]), y_full)
            w = meta.coef_
            pred = meta.predict(np.column_stack([test_tab, test_gat]))
            m = compute_metrics(y_test, pred)
            metrics.append(m)

            oof_blend = meta.predict(np.column_stack([oof_tab, oof_gat]))
            np.savez_compressed(
                f"{cfg.CACHE_DIR}/arm3a_oof_{regime}_seed{seed}.npz",
                oof_tab=oof_tab, oof_gat=oof_gat, oof_blend=oof_blend,
                y_full=y_full, oof_resid=y_full - oof_blend,
                test_tab=test_tab, test_gat=test_gat, test_blend=pred,
                y_test=y_test, weights=w, median_epochs=med_ep,
                full_smiles=full["Isomeric_SMILES"].to_numpy(dtype=object),
                test_smiles=te["Isomeric_SMILES"].to_numpy(dtype=object))

            mins = (time.time() - t0) / 60
            print(f"  seed {seed}: R2={m['R2']:.4f}  RMSE={m['RMSE']:.4f}  "
                  f"AUC={m['ROC_AUC']:.3f} | w XGB={w[0]:.3f} GAT={w[1]:.3f} "
                  f"| GAT epochs {med_ep} | {mins:.1f} min")
            rows.append(dict(regime=regime, seed=seed, R2=m["R2"], RMSE=m["RMSE"],
                             MAE=m["MAE"], ROC_AUC=m["ROC_AUC"],
                             w_xgb=float(w[0]), w_gat=float(w[1]),
                             median_gat_epochs=med_ep, minutes=round(mins, 1)))

        record_result(HERO, regime, metrics)
        r2 = np.array([m["R2"] for m in metrics])
        print(f"  -> {regime}: R2 = {r2.mean():.4f} +/- {r2.std():.4f}  "
              f"(population std, n={len(r2)})")
        if PAPER_REF.get(regime) is not None:
            print(f"     submitted paper reports {PAPER_REF[regime]:.4f}; "
                  f"orientation only, not a target")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    write_report(df, time.time() - t_start)
    header("Done")
    print(f"  per-seed table -> {OUT_CSV}")
    print(f"  report         -> {OUT_MD}")
    print(f"  OOF for arm 3B -> {cfg.CACHE_DIR}/arm3a_oof_*.npz")
    print(f"  total wall time: {(time.time() - t_start)/60:.1f} min")


def write_report(df, secs):
    L = []
    A = L.append
    A(f"# Phase 3 arm 3A: control ensemble ({cfg.TRACK} track)")
    A("")
    A(f"Hero model rebuilt in `code/tam-chemberta/` with full determinism, "
      f"{len(SEEDS)} seeds x {len(REGIMES)} regimes. Master `{cfg.MASTER_CSV}`. "
      f"Wall time {secs/60:.1f} minutes.")
    A("")
    A("Every later arm is measured against this, on the same splits and seeds.")
    A("")
    A("## Per regime, mean +/- population std over seeds")
    A("")
    A("| regime | R2 | RMSE | MAE | ROC AUC | w XGB | w GAT |")
    A("|---|---|---|---|---|---|---|")
    for regime, g in df.groupby("regime"):
        A("| %s | %.4f +/- %.4f | %.4f +/- %.4f | %.4f | %.3f +/- %.3f | %.3f | %.3f |"
          % (regime, g.R2.mean(), g.R2.std(ddof=0), g.RMSE.mean(),
             g.RMSE.std(ddof=0), g.MAE.mean(), g.ROC_AUC.mean(),
             g.ROC_AUC.std(ddof=0), g.w_xgb.mean(), g.w_gat.mean()))
    A("")
    A("## Per seed")
    A("")
    A("| regime | seed | R2 | RMSE | ROC AUC | w XGB | w GAT | GAT epochs | minutes |")
    A("|---|---|---|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        A("| %s | %d | %.4f | %.4f | %.3f | %.3f | %.3f | %d | %.1f |"
          % (r.regime, r.seed, r.R2, r.RMSE, r.ROC_AUC, r.w_xgb, r.w_gat,
             r.median_gat_epochs, r.minutes))
    A("")
    A("## Determinism")
    A("")
    A("`torch.use_deterministic_algorithms(True)` with `warn_only=False`, plus "
      "`CUBLAS_WORKSPACE_CONFIG=:4096:8`. Verified 2026-08-25 on real GAT "
      "training: it neither raises nor needs the warn-only escape, and two "
      "identical runs gave bit-identical losses (max abs difference 0.0e+00).")
    A("")
    A("This closes the reproducibility defect in "
      "the project notes, where the GAT branch moved predictions "
      "by up to 1.04 at a fixed seed. Re-running this script should now "
      "reproduce the table above exactly.")
    A("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
