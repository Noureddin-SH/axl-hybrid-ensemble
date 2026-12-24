"""
29_run_split_heroes.py  --  arms 24 and 25, the split-branch heroes

Our design, approved after arm 23 failed. Both arms give
the **tabular** branch 8,192 Morgan bits and the curated 94 descriptors; they
differ only in what the **GAT head** receives.

  arm24_split_gat_nodesc   GAT head takes NO descriptors
  arm25_split_gat_six      GAT head takes the published six

  Run:  cd code/ablation-experiment
        python -u 29_run_split_heroes.py

WHY TWO ARMS RATHER THAN ONE
----------------------------
Arm 24 is the configuration the evidence favours; arm 25 exists to isolate the
one step that has never been measured at the project's own 3-of-3 standard.
The trend across three points is monotone and convincing:

    94 descriptors in the GAT head   -0.0668 / -0.0493, 0 of 3 seeds  (arm 23)
     6 descriptors                    the baseline                    (arm 20)
     0 descriptors                   +0.0079 / +0.0047, 2 of 3 seeds  (arm 6)

Fewer is better, consistently. But "none beats six" has only ever reached 2 of
3, and arm 6 measured it WITHOUT stereochemistry or ring membership present.
Arm 25 re-measures the step on top of arm 20's featurization, so if arm 24
disappoints the cause is attributable instead of ambiguous.

THE FOURTH ARGUMENT, WHICH THIS RUN ALSO TESTS
----------------------------------------------
Both branches currently see the same six descriptors. Under arm 24 only the
tabular branch sees any, so the two branches are **decorrelated**, and a Ridge
over two decorrelated columns is worth more than over two that partly duplicate
each other. **Prediction stated before the run: arm 24's Ridge should shift
weight TOWARD the GAT relative to arm 20, not away from it.** Arm 23 went the
other way, to 0.734 tabular, because its GAT branch had collapsed. If arm 24's
GAT weight rises while its GAT branch holds, the decorrelation argument is
supported; if the weight falls, it is not, whatever the R2 does.

BASELINE AND DECISION RULE
--------------------------
Both are measured against **arm 20**, the best configuration so far, not
against arm 5 and not against the published hero. The rule is unchanged:
stacked delta at or above zero in both regimes with the same sign in 3 of 3
seeds. Report both branches separately and the Ridge weights.

Trains on 2,988 and measures once on the held-out 332, like every other arm.
The full-data refit on all 3,320 is a separate final step that reports no
accuracy number.

NOTHING HERE OVERWRITES ANYTHING
--------------------------------
Two new arm names, so two new cache directories and two new summary CSVs.
`21_run_arm_stacked.preflight` refuses any arm holding a finished result, and
this script never passes `--rerun`.
"""
import os
import subprocess
import sys
import time

ARMS = ["arm24_split_gat_nodesc", "arm25_split_gat_six"]
RUNNER = "21_run_arm_stacked.py"


def main():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available. Each arm trains the GAT 36 times. Exit 127 "
            "with no traceback means the env was not really activated "
            "(trap 10).")
    print(f"[queue] device: {torch.cuda.get_device_name(0)}")
    print(f"[queue] arms, in order: {', '.join(ARMS)}")

    t0 = time.time()
    done, failed = [], []
    for arm in ARMS:
        print("\n" + "#" * 78)
        print(f"#  {arm}   ({len(done) + len(failed) + 1} of {len(ARMS)})")
        print("#" * 78, flush=True)
        t1 = time.time()
        r = subprocess.run([sys.executable, "-u", RUNNER, arm])
        mins = (time.time() - t1) / 60
        if r.returncode == 0:
            done.append((arm, mins))
            print(f"[queue] {arm} finished in {mins:.1f} min", flush=True)
        else:
            failed.append((arm, r.returncode, mins))
            print(f"[queue] !! {arm} exited {r.returncode} after {mins:.1f} min"
                  + (" (the process died; trap 10)"
                     if r.returncode == 127 else ""), flush=True)

    print("\n" + "#" * 78)
    print("#  figures, refreshed with arms 24 and 25")
    print("#" * 78, flush=True)
    subprocess.run([sys.executable, "-u", "25_make_ablation_figures.py", "--force"])

    print("\n" + "=" * 78)
    print(f"[queue] total {(time.time() - t0) / 60:.1f} min")
    for arm, mins in done:
        print(f"  ok      {arm:<26s} {mins:>6.1f} min")
    for arm, code, mins in failed:
        print(f"  FAILED  {arm:<26s} {mins:>6.1f} min  exit {code}")
    if failed:
        raise SystemExit(1)
    print("\n[queue] both arms done. Compare against ARM 20, and check whether "
          "arm 24's\n[queue] Ridge weight moved toward the GAT as predicted.")


if __name__ == "__main__":
    main()
