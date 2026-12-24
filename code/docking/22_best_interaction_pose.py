"""
22_best_interaction_pose.py  --  select each compound's pose by INTERACTION
quality, not by Vina score.

  Run:  cd code/docking
        conda activate docking
        python -u 22_best_interaction_pose.py
        python -u 22_best_interaction_pose.py results/poses_pad12_all \\
                 results/best_interaction_pad12

WHY THIS EXISTS. On the Everything until now
read interactions off MODEL 1, Vina's best-SCORING pose. That is energy-ranked
selection followed by an interaction readout, and it answers the wrong question
when interaction quality is what matters. Vina's score is 92.6% heavy atoms plus
rotatable bonds across this set, so the pose it ranks first is the one that
fills the pocket best, not the one that binds best.

**The case that forced it: Br-1.** Its MODEL 1 puts a carbonyl oxygen 2.96 A
from the Met623 backbone N-H at 155 degrees, just outside the 2.50 A gate, and
reads as no interaction. MODELS 2, 3 and 4 put the SAME oxygen at 1.92, 2.24 and
2.16 A. Vina ranks MODEL 1 first by **0.061 kcal/mol** over MODEL 2, which is a
quarter of the 0.240 that re-docking in a larger box moved scores, and a
fortieth of Vina's own stated accuracy. The program cannot tell those poses
apart; reporting MODEL 1 as "the" pose attributes to it a decision it did not
make.

THE SELECTION RULE, APPLIED UNIFORMLY TO EVERY COMPOUND.
  1. score every pose by the chemistry laboratory's own rule:
        Met623 or Asp690 bonded -> Active
        Asp627 bonded           -> Moderate
        none of the three       -> Inactive
  2. keep the strongest tier any pose achieves
  3. break ties by Vina rank, LOWEST rank wins
Step 3 is deliberately conservative: among equally good interactions it prefers
the pose Vina liked best, so the method never reaches further down the list than
it has to.

WHY THIS IS NOT CHERRY-PICKING, AND HOW TO KEEP IT THAT WAY. One rule, applied
to all 46 variants including the ones it will not help. The rule was NOT fixed
in advance of examining the poses, so what defends it is the uniformity and the
disclosure, not priority in time. Every row reports **which rank was selected**
and **how much affinity was given up**
against MODEL 1, so a reader can see the cost of every choice and discount it.
A compound whose Active pose sits 3 kcal/mol down the list deserves less
credence than one whose sits 0.06 down, and this file lets that be judged
instead of hidden.

WHAT IT DOES NOT DO. It does not change any reported affinity: the affinity of a
compound remains MODEL 1's, and `affinity_selected` is reported separately and
must never be quoted as the compound's docking score. It invents no tier for any
residue outside his three. It reads poses that already exist and docks nothing.

OUTPUTS, into results/best_interaction/
  by_variant.csv   one row per variant: rank-1 tier, best-interaction tier,
                   which rank, the residue, the geometry, the affinity cost
  summary.txt      the tier counts both ways, side by side
"""
import csv
import os
import sys
from importlib import import_module

import numpy as np

S5 = import_module("05_interactions")

# CUTOFFS OVERRIDABLE. A table compared against someone else's analysis
# must be computed with THEIR criterion, not ours. Dr Nafie's is
# "less than 3.0 Angstrom", which on the conventional heavy-atom reading is
# AXL_DA_MAX=3.00 with AXL_HA_MAX left wide. Unset, the defaults are 05's
# own and nothing changes.
if os.environ.get("AXL_HA_MAX"):
    S5.H_A_MAX = float(os.environ["AXL_HA_MAX"])
if os.environ.get("AXL_DA_MAX"):
    S5.DA_MAX = float(os.environ["AXL_DA_MAX"])
if os.environ.get("AXL_ANGLE_MIN"):
    S5.ANGLE_MIN = float(os.environ["AXL_ANGLE_MIN"])

RECEPTOR = "structures/receptor_chainB.pdbqt"
POSES = "results/poses"
OUTDIR = "results/best_interaction"
KEY = {623: "Met623", 627: "Asp627", 690: "Asp690"}
ORDER = {"Active": 2, "Moderate": 1, "Inactive": 0}


def main():
    args = sys.argv[1:]
    poses = args[0] if args else POSES
    outdir = args[1] if len(args) > 1 else OUTDIR
    for p in (RECEPTOR, poses):
        if not os.path.exists(p):
            sys.exit(f"STOP: {p} is missing. Run this from code/docking/")
    os.makedirs(outdir, exist_ok=True)

    print("=" * 70)
    print("  pose selected by INTERACTION quality, not by Vina score")
    print("=" * 70)
    print(f"  poses    : {poses}")
    print(f"  criteria : H...A <= {S5.H_A_MAX} A, D...A <= {S5.DA_MAX} A, "
          f"angle >= {S5.ANGLE_MIN} deg   (identical to 05)")
    print("  rule     : Met623 or Asp690 -> Active; Asp627 -> Moderate")
    print("  tie-break: lowest Vina rank wins, so it never reaches further "
          "than it must")
    print()

    rec = S5.read_pdbqt(RECEPTOR)
    key_at = {nm: [a for a in rec if a["resnum"] == n] for n, nm in KEY.items()}
    rec_pairs = {nm: S5.attach_hydrogens(v) for nm, v in key_at.items()}
    rec_acc = {nm: [a for a in v if a["type"] in S5.ACCEPTORS]
               for nm, v in key_at.items()}

    aff_of = {}
    rows = []
    files = sorted(f for f in os.listdir(poses) if f.endswith("_out.pdbqt"))
    for f in files:
        variant = f[:-len("_out.pdbqt")]
        path = os.path.join(poses, f)
        aff = [float(l.split()[3]) for l in open(path)
               if l.startswith("REMARK VINA RESULT:")]
        models = S5.read_pdbqt(path, models=True)
        if not models:
            continue
        aff_of[variant] = aff[0] if aff else float("nan")

        per_pose = []
        for rank, mdl in enumerate(models, 1):
            lp = S5.attach_hydrogens(mdl)
            lacc = [a for a in mdl if a["type"] in S5.ACCEPTORS]
            found, detail = set(), {}
            for nm in KEY.values():
                hits = (S5.hbonds(rec_pairs[nm], lacc)
                        + S5.hbonds(lp, rec_acc[nm]))
                if hits:
                    found.add(nm)
                    detail[nm] = min(hits, key=lambda h: h["h_a"])
            per_pose.append((rank, S5.tier_of(found), found, detail))

        rank1 = per_pose[0]
        # strongest tier, then lowest rank
        best = sorted(per_pose, key=lambda t: (-ORDER[t[1]], t[0]))[0]
        r, tier, found, detail = best
        d = detail.get("Met623") or detail.get("Asp690") or detail.get("Asp627")
        rows.append({
            "variant": variant,
            "tier_model1": rank1[1],
            "residues_model1": ";".join(sorted(rank1[2])) or "none",
            "tier_best_interaction": tier,
            "selected_rank": r,
            "residues_selected": ";".join(sorted(found)) or "none",
            "h_a": round(d["h_a"], 2) if d else "",
            "d_a": round(d["d_a"], 2) if d else "",
            "angle": round(d["ang"], 1) if d else "",
            "affinity_model1": round(aff[0], 3) if aff else "",
            "affinity_selected": round(aff[r - 1], 3) if aff else "",
            "affinity_cost": round(aff[r - 1] - aff[0], 3) if aff else "",
            "n_poses": len(models),
        })
        print(f"    {variant:<22s} MODEL1 {rank1[1]:<9s} -> "
              f"{tier:<9s} at rank {r}  "
              f"{';'.join(sorted(found)) or 'none':<16s} "
              f"cost {rows[-1]['affinity_cost']:+.3f}"
              if aff else f"    {variant}")

    out = os.path.join(outdir, "by_variant.csv")
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def counts(col):
        c = {"Active": 0, "Moderate": 0, "Inactive": 0}
        for r in rows:
            c[r[col]] += 1
        return c
    c1, c2 = counts("tier_model1"), counts("tier_best_interaction")
    moved = [r for r in rows if r["tier_model1"] != r["tier_best_interaction"]]
    costs = [r["affinity_cost"] for r in moved if r["affinity_cost"] != ""]

    lines = []
    lines.append("pose selected by interaction quality, not by Vina score")
    lines.append("")
    lines.append(f"{'tier':<10s} {'MODEL 1 only':>13s} {'best interaction':>18s}")
    for t in ("Active", "Moderate", "Inactive"):
        lines.append(f"{t:<10s} {c1[t]:>13d} {c2[t]:>18d}")
    lines.append("")
    lines.append(f"variants whose tier improves: {len(moved)} of {len(rows)}")
    if costs:
        lines.append(f"affinity given up, median {sorted(costs)[len(costs)//2]:+.3f}, "
                     f"worst {max(costs):+.3f} kcal/mol")
        lines.append(f"within 0.25 kcal/mol of MODEL 1: "
                     f"{sum(1 for c in costs if c <= 0.25)} of {len(costs)}")
    lines.append("")
    lines.append("The affinity of a compound is still MODEL 1's. "
                 "affinity_selected is the")
    lines.append("cost disclosure for the pose shown, and is not that "
                 "compound's docking score.")
    txt = "\n".join(lines) + "\n"
    open(os.path.join(outdir, "summary.txt"), "w", newline="\n").write(txt)
    print()
    print(txt)
    print(f"  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
