"""
30_run_gat_desc_sweep.py  --  how many descriptors does the GAT head want?

Arms 26, 27 and 28: the GAT head takes the nested 12, 24 and 48 descriptors.
The tabular branch is held FIXED at 8,192 bits plus the curated 94, identical
to arms 24 and 25, so the only thing changing across the whole curve is the
size of the GAT's descriptor input.

  Run:  cd code/ablation-experiment
        python -u 30_run_gat_desc_sweep.py

WHY THIS IS A REAL QUESTION AND NOT A FISHING TRIP
--------------------------------------------------
Three points are already measured on this same tabular branch and they do not
lie on a line:

    GAT head descriptors      delta vs arm 20's GAT, random / scaffold
    0   (arm 24)              -0.0141 (0/3)  /  -0.0320 (1/3)
    6   (arm 20, arm 25)      baseline
    94  (arm 23)              -0.0668 (0/3)  /  -0.0493 (0/3)

Six beats nothing and six beats ninety-four. **Everything between 7 and 93 is
unsampled**, and there is no reason to assume the curve is smooth. Arms 26 to
28 fill the gap at 12, 24 and 48, giving a six-point dose-response.

WHY THE SETS ARE NESTED AND CHOSEN WITHOUT LOOKING AT THE DATA
--------------------------------------------------------------
The GAT head needs a fixed width, so its descriptor set cannot be chosen by the
fold-internal filter the tabular branch uses. Choosing it by any relationship
to the target would leak the test rows into the feature set. The ordering in
`descriptor_blocks.nested_gat_names` is therefore purely structural: the
published six first, then round-robin across the nine physicochemical axes.
Every prefix is maximally diverse and every set contains the smaller ones, so
this sweep measures **how many**, not **which**.

RESERVATION TO CARRY INTO THE VERDICT
--------------------------------
Every effect in this region is small and the seed spread is 0.03 to 0.05. Arm
24 produced a -0.1019 outlier on scaffold seed 79, which is an order above
anything else in the study and looks like instability rather than signal.
**Read the curve for its shape, not for a winner decided by two decimal
places**, and apply the usual rule: a non-negative stacked delta in both
regimes with the same sign in 3 of 3 seeds.

NOTHING HERE OVERWRITES ANYTHING
--------------------------------
Three new arm names, three new cache directories, three new summary CSVs.
`21_run_arm_stacked.preflight` refuses any arm that already holds a finished
result, and this script never passes `--rerun`.
"""
import os
import subprocess
import sys
import time

ARMS = ["arm26_gatdesc12", "arm27_gatdesc24", "arm28_gatdesc48"]
RUNNER = "21_run_arm_stacked.py"


def main():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available. Exit 127 with no traceback means the env "
            "was not really activated (trap 10).")
    import descriptor_blocks as DB
    print(f"[sweep] device: {torch.cuda.get_device_name(0)}")
    for n in (12, 24, 48):
        print(f"[sweep] nested {n}: {', '.join(DB.nested_gat_names(n)[:8])} ...")

    t0 = time.time()
    done, failed, skipped = [], [], []
    for arm in ARMS:
        # Idempotent: an arm with a finished summary is left alone, so this
        # script can be relaunched after a failure without the preflight
        # refusing the arms that already succeeded and marking them FAILED.
        if os.path.exists(os.path.join("results", f"abl_summary_{arm}.csv")):
            print(f"[sweep] {arm} already has a summary; skipping", flush=True)
            skipped.append(arm)
            continue
        print("\n" + "#" * 78)
        print(f"#  {arm}   ({len(done) + len(failed) + 1} of {len(ARMS)})")
        print("#" * 78, flush=True)
        t1 = time.time()
        r = subprocess.run([sys.executable, "-u", RUNNER, arm])
        mins = (time.time() - t1) / 60
        if r.returncode == 0:
            done.append((arm, mins))
            print(f"[sweep] {arm} finished in {mins:.1f} min", flush=True)
        else:
            failed.append((arm, r.returncode, mins))
            print(f"[sweep] !! {arm} exited {r.returncode} after {mins:.1f} min",
                  flush=True)

    print("\n" + "=" * 78)
    print(f"[sweep] total {(time.time() - t0) / 60:.1f} min")
    for arm, mins in done:
        print(f"  ok      {arm:<22s} {mins:>6.1f} min")
    for arm, code, mins in failed:
        print(f"  FAILED  {arm:<22s} {mins:>6.1f} min  exit {code}")
    for arm in skipped:
        print(f"  skipped {arm:<22s} (already had a summary)")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
