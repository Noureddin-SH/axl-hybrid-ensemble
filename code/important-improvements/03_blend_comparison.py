"""
03_blend_comparison.py  --  the fitted Ridge blend against the fixed 50-50 blend


WHY
---
The hero stacks the XGBoost and GAT out-of-fold predictions with a Ridge
meta-learner (alpha=1, fit_intercept=False). The obvious question is whether
the fitted weights earn their place against simply averaging the two branches.
`axl_ensemble.run_parallel_ensemble` already computes the fixed 50-50 blend as
a second row whenever `also_5050=True`, so the number exists and this item
costs no compute: it is a reporting item, not an experiment.

WHAT IS COMPUTED
----------------
Read-only from `code/training/results/`, which is frozen:
  * the per-seed rows of both blends from `model_results_raw.csv`, so the
    comparison is PAIRED -- the same regime and seed, the same test split, the
    same cached GAT predictions underneath. A paired delta is the right
    comparison here; comparing two means each carrying a seed-to-seed std of
    about 0.03 would hide a consistent effect and invent an inconsistent one.
  * the aggregated rows from `model_results.csv` for the reported table values.

For each metric it reports the paired per-seed delta (stacked minus 50-50), its
mean, and the seed-to-seed std of the stacked model itself, so the size of the
difference can be read against the size of the noise it sits in.

NOTHING IS RETRAINED AND NOTHING IS REFITTED. The Ridge coefficients are not
recomputed here; changing `alpha=1, fit_intercept=False` would invalidate every
published blend weight (trap 5).

  Run:  cd code/important-improvements && python -u 03_blend_comparison.py
        (CPU, seconds)

Outputs (results/):
  blend_comparison_pIC50.csv    paired per-seed deltas, one row per metric
  blend_comparison_pIC50.md     the same, with the verdict written out
"""
import os
import numpy as np
import pandas as pd

import tam_config as C

STACKED = "Parallel GAT + XGBoost (5-fold stacked)"
BLEND50 = "Parallel GAT + XGBoost (5-fold, 50-50)"

# (metric, better)  better in {"max", "min"}
METRICS = [("R2", "max"), ("RMSE", "min"), ("MAE", "min"),
           ("Acc_0.5", "max"), ("Acc_1.0", "max"),
           ("Class_Acc", "max"), ("ROC_AUC", "max")]

OUT_CSV = os.path.join(C.RESULTS_DIR, C.tracked("blend_comparison.csv"))
OUT_MD = os.path.join(C.RESULTS_DIR, C.tracked("blend_comparison.md"))


def main():
    print("=" * 78)
    print("  Fitted Ridge blend against the fixed 50-50 blend  (plan item 1.5)")
    print("=" * 78)

    raw = pd.read_csv(C.published("model_results_raw.csv"))
    n_before = len(raw)
    raw = raw[raw["Model"].isin([STACKED, BLEND50])].copy()
    C.log_count("rows for the two blends", n_before, len(raw))

    regimes = sorted(raw["Regime"].unique())
    rows = []
    for regime in regimes:
        a = raw[(raw["Model"] == STACKED) & (raw["Regime"] == regime)]
        b = raw[(raw["Model"] == BLEND50) & (raw["Regime"] == regime)]
        a = a.set_index("seed").sort_index()
        b = b.set_index("seed").sort_index()
        assert list(a.index) == list(b.index), (
            f"seed sets differ for {regime}: {list(a.index)} vs {list(b.index)}")
        seeds = list(a.index)
        print(f"\n  [{regime}] paired on seeds {seeds}")

        for metric, better in METRICS:
            d = a[metric].to_numpy() - b[metric].to_numpy()
            # "Wins" counts seeds where the fitted blend is the better one.
            wins = int(np.sum(d > 0)) if better == "max" else int(np.sum(d < 0))
            favours = ("stacked" if ((np.mean(d) > 0) == (better == "max"))
                       else "50-50")
            if abs(np.mean(d)) < 1e-12:
                favours = "tie"
            rows.append(dict(
                track=C.TRACK, regime=regime, metric=metric, better=better,
                stacked_mean=float(np.mean(a[metric])),
                blend50_mean=float(np.mean(b[metric])),
                stacked_seed_std=float(np.std(a[metric])),      # population std
                paired_delta_mean=float(np.mean(d)),
                paired_delta_std=float(np.std(d)),
                paired_delta_abs_max=float(np.max(np.abs(d))),
                seeds_favouring_stacked=wins,
                n_seeds=len(seeds),
                favours=favours,
                delta_in_units_of_seed_std=(
                    float(abs(np.mean(d)) / np.std(a[metric]))
                    if np.std(a[metric]) > 0 else float("nan")),
            ))
            print(f"    {metric:10s} stacked {np.mean(a[metric]):8.4f}  "
                  f"50-50 {np.mean(b[metric]):8.4f}  "
                  f"delta {np.mean(d):+8.4f}  "
                  f"({rows[-1]['delta_in_units_of_seed_std']:.2f} seed-std)  "
                  f"favours {favours}  {wins}/{len(seeds)} seeds")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n  wrote {OUT_CSV}")

    # ---- the verdict, stated rather than implied ---------------------------- #
    print("\n" + "-" * 78)
    for regime in regimes:
        s = df[df["regime"] == regime]
        n_stacked = int((s["favours"] == "stacked").sum())
        n_50 = int((s["favours"] == "50-50").sum())
        within = int((s["delta_in_units_of_seed_std"] < 1.0).sum())
        print(f"  [{regime}] fitted blend better on {n_stacked} of "
              f"{len(s)} metrics, 50-50 better on {n_50}; "
              f"{within} of {len(s)} differences are smaller than one "
              f"seed-to-seed std")
    print("-" * 78)

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# Fitted Ridge blend against the fixed 50-50 blend\n\n")
        f.write("Both rows are already published "
                "(`code/training/results/model_results.csv`); this compares "
                "them seed by seed. The comparison is paired: same regime, "
                "same seed, same test split, same cached GAT predictions.\n\n")
        f.write("`delta` is stacked minus 50-50. `seed-std` is the "
                "seed-to-seed population std of the stacked model on that "
                "metric, which is the noise the delta has to be read "
                "against.\n\n")
        for regime in regimes:
            s = df[df["regime"] == regime]
            f.write(f"## {regime} split\n\n")
            f.write("| metric | stacked | 50-50 | delta | delta / seed-std | "
                    "favours | seeds favouring stacked |\n")
            f.write("|---|---|---|---|---|---|---|\n")
            for _, r in s.iterrows():
                f.write(f"| {r['metric']} | {r['stacked_mean']:.4f} | "
                        f"{r['blend50_mean']:.4f} | "
                        f"{r['paired_delta_mean']:+.4f} | "
                        f"{r['delta_in_units_of_seed_std']:.2f} | "
                        f"{r['favours']} | "
                        f"{int(r['seeds_favouring_stacked'])}/"
                        f"{int(r['n_seeds'])} |\n")
            f.write("\n")
    print(f"  wrote {OUT_MD}")
    print("\nDone. Nothing was retrained and no meta-learner was refitted.")


if __name__ == "__main__":
    main()
