"""
27_run_candidate_hero.py  --  arm 23, the candidate hero

The configuration the ablation programme selected, trained once as a stacked
ensemble so the gains measured on single branches are finally measured on the
model the paper would actually report.

  Run:  cd code/ablation-experiment
        python -u 27_run_candidate_hero.py

WHAT IS IN IT, AND WHY EACH PIECE
---------------------------------
  chirality: Morgan, atom chiral tag, bond E/Z   arm 7, +0.0041 / +0.0053
                                                 stacked, 3 of 3 seeds in both
                                                 regimes, the only arm to do it
  atom ring membership (M6)                      arm 20, GAT branch +0.0206
                                                 random and +0.0184 scaffold,
                                                 3 of 3 seeds in BOTH regimes
  hybridization (M5)                             OUT. Arm 19's GAT branch is
                                                 -0.0009 on scaffold, and arm
                                                 21 shows the two together are
                                                 worse than either alone
  curated 94 descriptors, both branches          arm 13; our decision

  fingerprint                                    whatever arm 22 chose, read
                                                 from its choice file

**The baseline is arm 20**, because arm 23 is arm 20 plus the descriptor block
and the fingerprint. Arm 7 and arm 5 are also worth quoting, but the clean
one-variable-at-a-time comparison is against arm 20.

WHY RING IS IN WHEN M6 CALLED IT AN IDENTITY
--------------------------------------------
M6 showed an atom is in a ring exactly when one of its bonds is, with zero
counterexamples in 128,149 atoms, and concluded the feature was redundant.
Arm 20 says it helps anyway, 3 of 3 seeds in both regimes on the branch that
receives it. Both are true: the information was present but only reachable by
pooling a node's edges, and handing it to the atom directly saves the network
from having to learn that. **This is a counterexample to treating "derivable
from existing inputs" as "will not help", and it is worth saying so in the
write-up** rather than quietly adopting the feature.

TRAINING SET: 2,988, NOT 3,320
------------------------------
This is an experiment, so it trains on the train+val pool and measures on the
held-out 332, like every other arm. The full-data refit on all 3,320 is a
separate, final step that reports no accuracy number at all; see
the project notes, "The two-model retraining protocol".

NOTHING HERE OVERWRITES ANYTHING
--------------------------------
New arm name, so a new `cache/arm23_candidate_hero/` and a new summary CSV.
`21_run_arm_stacked.preflight` refuses any arm that already holds a finished
result, and this script never passes `--rerun`.
"""
import importlib.util
import json
import os
import sys

ARM = "arm23_candidate_hero"
CHOICE = os.path.join("results", "abl_fp_sweep_choice.json")
RUNNER = "21_run_arm_stacked.py"


def load_runner():
    """Import 21_run_arm_stacked.py, whose name cannot be a module identifier."""
    spec = importlib.util.spec_from_file_location("stacked_runner", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    import ablation_config as A

    # The fingerprint comes from arm 22. Patch it onto FEATURES BEFORE anything
    # imports axl_gat or axl_common, because both read the switches at the
    # moment they featurize and axl_gat binds CACHE_DIR at import (trap 1).
    if os.path.exists(CHOICE):
        with open(CHOICE) as fh:
            choice = json.load(fh)
        A.FEATURES[ARM]["morgan_bits"] = int(choice["size"])
        A.FEATURES[ARM]["morgan_radius"] = int(choice["radius"])
        print(f"[hero] fingerprint from arm 22: {choice['variant']} "
              f"({choice['size']} bits, radius {choice['radius']}, "
              f"avg R2 {choice['r2_avg']:.4f})")
        if choice["kind"] != "morgan":
            # The GAT branch is unaffected either way, but the tabular branch
            # would need a different generator. Refuse rather than silently
            # running Morgan while the log claims otherwise.
            raise SystemExit(
                f"arm 22 chose {choice['kind']}, which this runner cannot "
                f"build: axl_common.featurize_tabular is Morgan-only. Either "
                f"extend it deliberately or pin the Morgan runner-up here.")
    else:
        print(f"[hero] {CHOICE} not found; falling back to the published "
              f"2,048 bits at radius 2. Run 26_run_fingerprint_sweep.py first "
              f"if that is not what you want.")

    print(f"[hero] features: {A.FEATURES[ARM]}")
    runner = load_runner()
    if ARM not in runner.STACKED_ARMS:
        raise SystemExit(f"{ARM} is not declared in {RUNNER}.STACKED_ARMS")
    runner.run_arm(ARM, allow_rerun=False)


if __name__ == "__main__":
    main()
