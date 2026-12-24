"""
31_run_final_hybrid.py  --  arm 29: the best configuration, with the GAT fixed

Reads every arm measured in this folder, picks the best tabular branch and the
best GAT descriptor count, applies the two measured GAT defects as fixes, and
trains the result.

  Run:  cd code/ablation-experiment
        python -u 31_run_final_hybrid.py
        python -u 31_run_final_hybrid.py --dry   (decide and report, run nothing)

WHAT IT DECIDES
---------------
**Tabular branch.** Compared on the tabular-branch R2 of the two arms that
share a six-descriptor GAT head, so the comparison is like for like:
    A  2,048 bits + the published six   (arm 20)
    B  8,192 bits + the curated 94      (arm 25)
That branch is DETERMINISTIC - arms 24 and 25 reproduce each other to
0.00e+00 - so this comparison carries no training noise at all and is the most
trustworthy number in the study.

**GAT descriptor count.** Read off the curve at 0, 6, 12, 24, 48 and 94, all
measured on tabular branch B: arms 24, 25, 26, 27, 28 and 23.

WHAT IT FIXES, AND WHY THESE TWO
-------------------------------- **The epoch cap.** GAT_OPTUNA sets 150.
Measured over 165 fold trainings: 5.5% stopped exactly AT 150 and 25.5% within
ten epochs of it, so a quarter of all folds were being cut off near an
arbitrary boundary. Raised to 300; early stopping decides, and folds that
converge at 90 cost nothing.

**Head averaging.** The published model sets `concat=False` at every layer, so
all 8 attention heads are averaged. E2 measured their atom maps at 0.03 to 0.29
correlation - near-orthogonal - so averaging discards most of what they learn.
Arm 29 concatenates in every layer but the last, giving each head a subspace of
hidden_dim // heads. Every layer still emits hidden_dim, and the parameter
count FALLS from 2.48M to 1.38M, which also helps a model carrying 2,988
training molecules.

WHAT IT DOES NOT FIX, STATED SO IT IS NOT MISTAKEN FOR AN OVERSIGHT
-------------------------------------------------------------------
**Training is not made deterministic.** Determinism costs about 2.75x wall
time and does not make the model better; it makes one draw reproducible.
The measured run-to-run spread on the GAT branch is 0.023 (arms 20 and 25 are
an accidental replicate of an identical GAT configuration), so **any GAT-side
difference below that is not resolvable by this run** and the write-up must say
so. Determinism belongs on the final full-data prediction model, where the
printed per-compound numbers have to be reproducible, not here.

NOTHING HERE OVERWRITES ANYTHING
--------------------------------
Arm 29 is a new name with its own cache directory and summary. The preflight in
`21_run_arm_stacked.py` refuses any arm holding a finished result, and
`--rerun` is never passed.
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

RESULTS = "results"
ARM = "arm29_final_hybrid"
CURVE = {0: "arm24_split_gat_nodesc", 6: "arm25_split_gat_six",
         12: "arm26_gatdesc12", 24: "arm27_gatdesc24",
         48: "arm28_gatdesc48", 94: "arm23_candidate_hero"}
TAB_A, TAB_B = "arm20_stereo_ring", "arm25_split_gat_six"
REGIMES = ("random", "scaffold")
SEEDS = (42, 79, 137)
GAT_NOISE = 0.023          # measured, arms 20 vs 25, identical GAT configuration
FIX_EPOCHS = 300


def load(arm):
    p = os.path.join(RESULTS, f"abl_summary_{arm}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def branch(df, regime, br):
    d = df[(df.regime == regime) & (df.branch == br)]
    return d.set_index("seed")["R2"]


def main():
    dry = "--dry" in sys.argv[1:]

    a, b = load(TAB_A), load(TAB_B)
    if a is None or b is None:
        raise SystemExit(f"need both {TAB_A} and {TAB_B} before deciding")
    print("TABULAR BRANCH (deterministic, so these differences are exact):")
    tab = {}
    for name, df in (("A", a), ("B", b)):
        vals = [branch(df, r, "tabular").mean() for r in REGIMES]
        tab[name] = float(np.mean(vals))
        label = "2048 + six" if name == "A" else "8192 + curated 94"
        print(f"   {name}  {label:<20s} random {vals[0]:.4f}  "
              f"scaffold {vals[1]:.4f}  avg {np.mean(vals):.4f}")
    best_tab = max(tab, key=tab.get)
    print(f"   -> tabular {best_tab}")

    print("\nGAT HEAD DESCRIPTOR COUNT (stacked R2, tabular branch B):")
    rows = []
    for n, arm in sorted(CURVE.items()):
        df = load(arm)
        if df is None:
            print(f"   {n:>3d}  {arm:<26s} NOT RUN")
            continue
        st = [branch(df, r, "stacked").mean() for r in REGIMES]
        gt = [branch(df, r, "gat").mean() for r in REGIMES]
        rows.append((float(np.mean(st)), n, arm, st, gt))
        print(f"   {n:>3d}  {arm:<26s} stacked {st[0]:.4f} / {st[1]:.4f}  "
              f"avg {np.mean(st):.4f}   GAT {gt[0]:.4f} / {gt[1]:.4f}")
    if not rows:
        raise SystemExit("no curve points available")
    rows.sort(reverse=True)
    best_avg, best_n, best_arm = rows[0][0], rows[0][1], rows[0][2]
    runner_up = rows[1] if len(rows) > 1 else None
    print(f"   -> best GAT head: {best_n} descriptors ({best_arm}, "
          f"avg {best_avg:.4f})")
    if runner_up and (best_avg - runner_up[0]) < GAT_NOISE:
        print(f"   NOTE: the runner-up ({runner_up[1]} descriptors, "
              f"avg {runner_up[0]:.4f}) is within the measured GAT run-to-run "
              f"spread of {GAT_NOISE:.3f}.")
        print("   The ranking between them is NOT resolved by this data and the "
              "write-up must say so.")

    bits, dblock = (2048, "six") if best_tab == "A" else (8192, "curated94")
    feats = dict(morgan_chirality=True, node_chiral_tag=True, edge_stereo=True,
                 node_ring=True, desc_block=dblock, morgan_bits=bits,
                 morgan_radius=2, gat_desc_block="nested", gat_desc_n=int(best_n),
                 gat_epochs=FIX_EPOCHS, gat_head_concat=True)
    print(f"\nARM 29 configuration:")
    print(f"   tabular : {bits} Morgan bits (chirality on) + "
          f"{'the published six' if dblock == 'six' else 'the curated 94'}")
    print(f"   GAT     : node 36, edge 10, head takes the nested {best_n}")
    print(f"   FIXES   : epoch cap {FIX_EPOCHS} (was 150); "
          f"heads concatenated in all but the final layer")
    print(f"   baseline: arm 20 and arm 25, both already measured")
    if dry:
        print("\n--dry given; nothing run.")
        return

    import ablation_config as A
    A.FEATURES[ARM] = feats
    spec = importlib.util.spec_from_file_location("stacked_runner",
                                                  "21_run_arm_stacked.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.run_arm(ARM, allow_rerun=False)


if __name__ == "__main__":
    main()
