"""
24_run_gat_feature_arms.py  --  stage 5.1 / item 20, arms 19 to 21

Queues the three GAT feature arms as separate processes, in order, and stops
only if the environment is wrong. Each arm trains the GAT six times per
configuration over two regimes and three seeds, so each is its own GPU sitting
of roughly two and a half hours and the three together are most of a day.

  Run:  cd code/ablation-experiment
        python -u 24_run_gat_feature_arms.py

WHAT THIS MEASURES, AND WHY THE BASELINE IS ARM 7
-------------------------------------------------
Our feature policy  is to keep any feature that improves
the result or leaves it unchanged, in both branches, and to drop only what
makes it worse. Three features were open:

  chiral tag              already measured. Arm 7: +0.0041 random, +0.0053
                          scaffold on the stacked model, 3 of 3 seeds in both
                          regimes. It passes, so it STAYS.
  hybridization (M5)      never retrained. Refuted as an INFORMATION gain:
                          fully determined by element, charge and incident
                          bond orders, determinacy 1.0000.
  atom ring membership    never retrained. Refuted as an identity: an atom is
  (M6)                    in a ring exactly when one of its bonds is, and the
                          edge vector already carries IsInRing.

**Refuted as an information gain is not the same as measured to be no worse in
a retrain**, which is the whole reason these arms exist. A GAT is not invariant
to a redundant re-encoding of what it already has: the extra columns change the
optimization whether or not they change the information.

**The baseline is arm 7, not arm 5.** The chiral tag is staying, so a delta
against arm 5 would confound the feature under test with a feature already
decided. Arms 19 to 21 are arm 7's exact switches plus the columns named.

  arm21_stereo_hybrid_ring   node 42.  both features. RUN FIRST: it is the
                             package the policy actually decides on, so if the
                             queue is cut short the decisive arm exists.
  arm19_stereo_hybrid        node 41.  hybridization alone, for attribution.
  arm20_stereo_ring          node 36.  ring membership alone, for attribution.

THE TEST APPLIED TO THE RESULT
------------------------------
At three seeds with an R2 spread of 0.035 to 0.046, a delta of 0.005 is not
resolvable in either direction, so "no measurable harm" would otherwise admit
every feature by default. The standard adopted is the one arm 7 passed on its
own merits: **stacked delta at or above zero in BOTH regimes, with the same
sign in 3 of 3 seeds.** A 2-of-3 result is not a pass. This is an inclusion
rule, not a claim of significance, and the arm 7 wording rule is unchanged:
a measured bound with a consistent direction, never an improvement.

NOTHING HERE OVERWRITES ANYTHING
--------------------------------
All three arms are new names, so each gets its own `cache/<arm>/` and its own
`results/abl_summary_<arm>.csv`. `21_run_arm_stacked.preflight` additionally
refuses to start any arm that already has a cache file or a summary, which is
what protects arms 5, 6 and 7 and their 7 h 43 m of GPU time. Overwriting one
requires typing `--rerun`, which this script never passes.

The featurizer smoke test run before this was queued, on an enantiomer pair, an
E/Z pair and a ring-versus-chain pair:

    arm 5, published    node 31  edge 6   enantiomers identical, E/Z identical
    arm 7               node 35  edge 10  enantiomers differ, E/Z on the bond
    arm19               node 41  edge 10  as arm 7, plus 6 hybridization columns
    arm20               node 36  edge 10  as arm 7, plus 1 ring column
    arm21               node 42  edge 10  as arm 7, plus both
"""
import os
import subprocess
import sys
import time

ARMS = ["arm21_stereo_hybrid_ring", "arm19_stereo_hybrid", "arm20_stereo_ring"]
RUNNER = "21_run_arm_stacked.py"


def main():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available. These arms train the GAT 36 times each; "
            "check the environment before spending the wall time. Exit 127 "
            "with no traceback means the env was not really activated "
            "(trap 10).")
    print(f"[queue] device ok: {torch.cuda.get_device_name(0)}")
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
            # The arms are independent, so one failure does not cancel the
            # rest. Exit 127 is the case worth naming: it is a dead process,
            # not a finished one.
            failed.append((arm, r.returncode, mins))
            print(f"[queue] !! {arm} exited {r.returncode} after {mins:.1f} min"
                  + (" (the process died; trap 10)"
                     if r.returncode == 127 else ""), flush=True)

    print("\n" + "=" * 78)
    print(f"[queue] total {(time.time() - t0) / 60:.1f} min")
    for arm, mins in done:
        print(f"  ok      {arm:<28s} {mins:>6.1f} min")
    for arm, code, mins in failed:
        print(f"  FAILED  {arm:<28s} {mins:>6.1f} min  exit {code}")
    if failed:
        raise SystemExit(1)
    print("\n[queue] all three arms done. Compare each against arm 7, not "
          "arm 5, and apply the 3-of-3 sign test described at the top.")


if __name__ == "__main__":
    main()
