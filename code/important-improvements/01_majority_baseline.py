"""
01_majority_baseline.py  --  the majority-class baseline for every
                             classification number in the paper


WHY
---
The secondary task is binary: active at pIC50 >= 7.0. Every model in the roster
reports `Class_Acc`, and the conference paper states the majority baseline
(53.6%) in exactly one place, the y-randomization section. An accuracy quoted
without its baseline is the single easiest thing to be caught on, and
`Khan2021AXLML` is the cautionary case: 0.85 accuracy on a split whose majority
baseline is about 0.75, never stated.

The number is NOT one number. The random split inherits the master's 46/54
ratio at every seed, so its baseline is flat. The scaffold split pours whole
Murcko groups into one partition at a time, so its test-set class ratio swings
by seed and its baseline does too. Quoting 53.6% against a scaffold accuracy
would understate the bar.

WHAT IS COMPUTED
----------------
For each regime and seed:
  * `train_pool_active_pct`  -- % active in train+val, the pool the models fit
  * `test_active_pct`        -- % active in the held-out test split
  * `baseline_from_train`    -- accuracy on test of the classifier that always
                                predicts the majority class OF THE TRAINING
                                POOL. This is the honest baseline: it uses no
                                test-set information.
  * `baseline_test_majority` -- accuracy of always predicting the test split's
                                own majority class. An upper bound on the
                                above, reported only to show whether the two
                                agree. They agree whenever both pools have the
                                same majority class.

Then every model's published `Class_Acc` is annotated with `Class_Acc` minus
the regime's mean baseline, so the margin over chance is visible per model.

NO TRAINING. NO GPU. The splits are recomputed from the locked master by the
same `get_split` the models used, so the baseline is derived, not transcribed.

  Run:  cd code/important-improvements && python -u 01_majority_baseline.py
        (CPU, seconds)

Outputs (results/):
  majority_class_baseline_pIC50.csv       per regime and seed
  majority_class_baseline_pIC50.md        the same, readable
  class_acc_vs_baseline_pIC50.csv         every model, margin over baseline
  majority_baseline_pIC50.tex             drop-in LaTeX rows and caption text
"""
import os
import numpy as np
import pandas as pd

import tam_config as C
import axl_common
from axl_common import get_split, REGIMES, SEEDS, ACT_THR

# Trap 1: MASTER_CSV must be set ON THE MODULE, because that is where
# _load_master reads it. A bare local assignment here would do nothing.
axl_common.MASTER_CSV = C.MASTER_CSV

OUT_CSV = os.path.join(C.RESULTS_DIR, C.tracked("majority_class_baseline.csv"))
OUT_MD = os.path.join(C.RESULTS_DIR, C.tracked("majority_class_baseline.md"))
OUT_MODELS = os.path.join(C.RESULTS_DIR, C.tracked("class_acc_vs_baseline.csv"))
OUT_TEX = os.path.join(C.RESULTS_DIR, C.tracked("majority_baseline.tex"))


def pct_active(df):
    """Percentage of rows at or above the activity threshold."""
    y = df["pIC50"].to_numpy(dtype=float)
    return float(np.mean(y >= ACT_THR) * 100.0)


def main():
    print("=" * 78)
    print("  Majority-class baseline  (plan item 1.1)")
    print("=" * 78)
    C.assert_same_master()
    print(f"  activity threshold  pIC50 >= {ACT_THR}")
    print(f"  regimes {list(REGIMES)}   seeds {list(SEEDS)}")

    rows = []
    for regime in REGIMES:
        for seed in SEEDS:
            tr, va, te = get_split(regime, seed)
            pool = pd.concat([tr, va]).reset_index(drop=True)
            C.log_count(f"[{regime} s{seed}] train+val pool",
                        len(tr) + len(va), len(pool))

            pool_act = pct_active(pool)
            test_act = pct_active(te)

            # The majority class of the TRAINING pool, as a label.
            train_majority = "active" if pool_act > 50.0 else "inactive"
            # Accuracy on test of always predicting that label.
            base_train = test_act if train_majority == "active" else 100.0 - test_act
            # Accuracy of always predicting the test split's own majority.
            base_test = max(test_act, 100.0 - test_act)

            rows.append(dict(
                track=C.TRACK, regime=regime, seed=seed,
                n_train=len(tr), n_val=len(va), n_test=len(te),
                train_pool_active_pct=pool_act,
                test_active_pct=test_act,
                train_majority_class=train_majority,
                baseline_from_train=base_train,
                baseline_test_majority=base_test,
                majorities_agree=bool(abs(base_train - base_test) < 1e-9),
            ))
            print(f"  [{regime} s{seed}] pool active {pool_act:6.2f}%  "
                  f"test active {test_act:6.2f}%  majority={train_majority:8s}  "
                  f"baseline {base_train:6.2f}%")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n  wrote {OUT_CSV}")

    # ---- per-regime summary: mean +/- POPULATION std, matching record_result -- #
    summary = []
    for regime in REGIMES:
        s = df[df["regime"] == regime]
        summary.append(dict(
            regime=regime,
            n_seeds=len(s),
            baseline_mean=float(np.nanmean(s["baseline_from_train"])),
            baseline_std=float(np.nanstd(s["baseline_from_train"])),   # ddof=0
            baseline_min=float(s["baseline_from_train"].min()),
            baseline_max=float(s["baseline_from_train"].max()),
            test_active_mean=float(np.nanmean(s["test_active_pct"])),
            test_active_std=float(np.nanstd(s["test_active_pct"])),
            all_majorities_agree=bool(s["majorities_agree"].all()),
        ))
    sm = pd.DataFrame(summary)
    print("\n  per-regime baseline (mean +/- population std over "
          f"{len(SEEDS)} seeds):")
    for _, r in sm.iterrows():
        print(f"    {r['regime']:9s} {r['baseline_mean']:6.2f} +/- "
              f"{r['baseline_std']:.2f} %   (range {r['baseline_min']:.2f} to "
              f"{r['baseline_max']:.2f})")

    # ---- annotate the published per-model numbers ------------------------- #
    pub = pd.read_csv(C.published("model_results.csv"))
    n_before = len(pub)
    pub = pub[pub["Regime"].isin(list(REGIMES))].copy()
    C.log_count("published rows kept (random/scaffold)", n_before, len(pub))

    base_by_regime = dict(zip(sm["regime"], sm["baseline_mean"]))
    std_by_regime = dict(zip(sm["regime"], sm["baseline_std"]))
    pub["Baseline_mean"] = pub["Regime"].map(base_by_regime)
    pub["Baseline_std"] = pub["Regime"].map(std_by_regime)
    pub["Class_Acc_over_baseline"] = pub["Class_Acc_mean"] - pub["Baseline_mean"]
    out = pub[["Model", "Regime", "n_seeds", "Class_Acc_mean", "Class_Acc_std",
               "Baseline_mean", "Baseline_std", "Class_Acc_over_baseline"]]
    out = out.sort_values(["Regime", "Class_Acc_over_baseline"],
                          ascending=[True, False])
    out.to_csv(OUT_MODELS, index=False)
    print(f"  wrote {OUT_MODELS}  ({len(out)} model-regime rows)")
    print("\n  margin over baseline, best and worst per regime:")
    for regime in REGIMES:
        s = out[out["Regime"] == regime]
        b, w = s.iloc[0], s.iloc[-1]
        print(f"    {regime:9s} best  {b['Model'][:44]:46s} "
              f"{b['Class_Acc_over_baseline']:+6.2f} pp")
        print(f"    {regime:9s} worst {w['Model'][:44]:46s} "
              f"{w['Class_Acc_over_baseline']:+6.2f} pp")

    # ---- markdown --------------------------------------------------------- #
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# Majority-class baseline\n\n")
        f.write(f"Track `{C.TRACK}`, activity threshold pIC50 >= {ACT_THR}, "
                f"seeds {list(SEEDS)}.\n\n")
        f.write("`baseline_from_train` is the accuracy on the test split of "
                "always predicting the majority class of the train+val pool. "
                "It uses no test-set information and is the number to quote "
                "beside a classification accuracy.\n\n")
        f.write("| regime | seed | pool active % | test active % | majority | "
                "baseline % |\n|---|---|---|---|---|---|\n")
        for _, r in df.iterrows():
            f.write(f"| {r['regime']} | {r['seed']} | "
                    f"{r['train_pool_active_pct']:.2f} | "
                    f"{r['test_active_pct']:.2f} | {r['train_majority_class']} | "
                    f"{r['baseline_from_train']:.2f} |\n")
        f.write("\n## Per regime\n\n")
        f.write("| regime | baseline (mean +/- population std) | range |\n"
                "|---|---|---|\n")
        for _, r in sm.iterrows():
            f.write(f"| {r['regime']} | {r['baseline_mean']:.2f} +/- "
                    f"{r['baseline_std']:.2f} % | {r['baseline_min']:.2f} to "
                    f"{r['baseline_max']:.2f} |\n")
    print(f"  wrote {OUT_MD}")

    # ---- LaTeX fragment ---------------------------------------------------- #
    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.write("% Auto-generated by 01_majority_baseline.py in "
                "code/important-improvements/.\n"
                "% A drop-in row for any table that reports classification "
                "accuracy, plus caption text.\n\n")
        for _, r in sm.iterrows():
            f.write(f"% {r['regime']} split\n")
            f.write("\\newcommand{\\baseline" + r["regime"].capitalize() +
                    "}{" + f"{r['baseline_mean']:.1f}" +
                    (f" $\\pm$ {r['baseline_std']:.1f}"
                     if r["baseline_std"] > 0.05 else "") + "\\%}\n")
        f.write("\n% Table row: paste under \\midrule so the bar is visible "
                "beside every model.\n")
        for _, r in sm.iterrows():
            cell = (f"{r['baseline_mean']:.1f} $\\pm$ {r['baseline_std']:.1f}"
                    if r["baseline_std"] > 0.05 else f"{r['baseline_mean']:.1f}")
            f.write(f"% {r['regime']}:\n")
            f.write("\\textit{Majority-class baseline} & -- & -- & -- & -- & -- & "
                    + cell + " & 0.500 \\\\\n")
        f.write("\n% Caption sentence.\n")
        parts = [f"{r['regime']} {r['baseline_mean']:.1f}\\%"
                 + (f" $\\pm$ {r['baseline_std']:.1f}"
                    if r["baseline_std"] > 0.05 else "")
                 for _, r in sm.iterrows()]
        f.write("% Classification accuracy is reported against the "
                "majority-class baseline of the train+val pool applied to the "
                "test split: " + ", ".join(parts) + ".\n")
    print(f"  wrote {OUT_TEX}")
    print("\nDone. Nothing was trained; the splits were recomputed from the "
          "locked master.")


if __name__ == "__main__":
    main()
