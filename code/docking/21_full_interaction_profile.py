"""
21_full_interaction_profile.py  --  every hydrogen bond every compound makes,
to every residue, not just to the three in Dr Nafie's rule.

  Run:  cd code/docking
        conda activate docking
        python -u 21_full_interaction_profile.py                  # the 46
        python -u 21_full_interaction_profile.py results/poses_pad12_all \\
                 results/full_profile_pad12                        # another set

WHY THIS EXISTS. On the report the residue,
or the absence of one, for every compound, whatever that residue turns out to
be. `05_interactions.py` scores only Met623, Asp627 and Asp690, because those
are the three in his rule, so its `Inactive` means "no bond to those three" and
never "no hydrogen bonds". That is a reasonable thing for a comparison against
his labels and a misleading thing to report on its own. **Lys567, the beta3
catalytic lysine, is bonded by 12 of 46 variants and is invisible to that rule.**

IT INVENTS NO CLASSIFICATION. There is no Active/Moderate/Inactive here. A tier
for a residue outside his three is a medicinal-chemistry judgement nobody has
made, and this script will not make one by implication. It reports what is
there, with geometry, and leaves the interpretation to the chapter.

THE SAME CRITERIA AS 05, DELIBERATELY. H...A <= 2.50 A, D...A <= 3.50 A,
D-H...A >= 120 deg, and the same AutoDock typing. So any number here that
overlaps `interactions_44.csv` must agree with it, and the two are comparable.
The helper functions are IMPORTED from 05 rather than reimplemented.

BOTH DIRECTIONS ARE REPORTED, which 05 also does: the receptor can donate to a
ligand acceptor, or the ligand can donate to a receptor acceptor. The column
says which.

HALOGENS ARE DETECTED AND FLAGGED, NOT SILENTLY DROPPED. The default acceptor
set is {OA, NA, SA} and excludes bromine, which is why the Br series records no
hinge bond even though 10 of 12 sit 2.56 to 3.00 A from the Met623 backbone N-H.
Here bromine is admitted as an acceptor during detection and every row carries
`in_default_acceptor_set`, so the default-rule numbers are recovered by
filtering on that column and the halogen contacts are visible rather than
absent. the project notes,.

OUTPUTS, into results/full_profile/ by default
  contacts_long.csv    one row per (variant, pose rank, residue, direction)
  by_variant.csv       one row per variant: the residues at the best pose
  by_residue.csv       how often each residue is engaged, split by series
"""
import csv
import os
import sys
from collections import defaultdict
from importlib import import_module

import numpy as np

S5 = import_module("05_interactions")

RECEPTOR = "structures/receptor_chainB.pdbqt"
POSES = "results/poses"
OUTDIR = "results/full_profile"

# Bromine admitted for DETECTION; every row says whether it counts under the
# default set, so nothing is hidden and nothing is silently promoted.
ACCEPTORS_EXT = {"OA", "NA", "SA", "Br"}
DEFAULT_ACCEPTORS = {"OA", "NA", "SA"}

TOP_POSES = 5          # matches 05's top-5 convention
NEAR = 8.0             # A, receptor residues this close to the pose are tested


def series_of(variant):
    v = variant.split("_")[0]
    if v.startswith("Br-"):
        return "Br"
    if v.startswith("B") or v.startswith("Start"):
        return "B"
    return "f"


def residue_label(a):
    return f"{a['resname']}{a['resnum']}"


def main():
    args = sys.argv[1:]
    poses = args[0] if len(args) > 0 else POSES
    outdir = args[1] if len(args) > 1 else OUTDIR
    for p in (RECEPTOR, poses):
        if not os.path.exists(p):
            sys.exit(f"STOP: {p} is missing. Run this from code/docking/")
    os.makedirs(outdir, exist_ok=True)

    print("=" * 70)
    print("  full interaction profile :: every residue, not only the three")
    print("=" * 70)
    print(f"  receptor : {RECEPTOR}")
    print(f"  poses    : {poses}")
    print(f"  criteria : H...A <= {S5.H_A_MAX} A, D...A <= {S5.DA_MAX} A, "
          f"angle >= {S5.ANGLE_MIN} deg   (identical to 05)")
    print(f"  acceptors: {sorted(ACCEPTORS_EXT)}, with "
          f"in_default_acceptor_set marking {sorted(DEFAULT_ACCEPTORS)}")
    print()

    rec = S5.read_pdbqt(RECEPTOR)
    rec_xyz = np.array([a["xyz"] for a in rec])

    files = sorted(f for f in os.listdir(poses) if f.endswith("_out.pdbqt"))
    print(f"  {len(files)} pose files")

    long_rows = []
    for f in files:
        variant = f[:-len("_out.pdbqt")]
        models = S5.read_pdbqt(os.path.join(poses, f), models=True)
        if not models:
            print(f"    {variant}: no models, skipped")
            continue
        for rank, model in enumerate(models[:TOP_POSES], start=1):
            lig_xyz = np.array([a["xyz"] for a in model])
            # receptor atoms near this pose, so the search stays small
            d = np.linalg.norm(rec_xyz[:, None, :] - lig_xyz[None, :, :],
                               axis=2).min(axis=1)
            near = [rec[i] for i in np.where(d <= NEAR)[0]]

            rec_pairs = S5.attach_hydrogens(near)
            rec_acc = [a for a in near if a["type"] in ACCEPTORS_EXT]
            lig_pairs = S5.attach_hydrogens(model)
            lig_acc = [a for a in model if a["type"] in ACCEPTORS_EXT]

            hits = []
            for h in S5.hbonds(rec_pairs, lig_acc):
                hits.append(("receptor donates", h, h["donor"], h["acc"]))
            for h in S5.hbonds(lig_pairs, rec_acc):
                hits.append(("ligand donates", h, h["acc"], h["donor"]))

            for direction, h, rec_at, lig_at in hits:
                acc = h["acc"]
                long_rows.append({
                    "variant": variant,
                    "series": series_of(variant),
                    "pose_rank": rank,
                    "residue": residue_label(rec_at),
                    "direction": direction,
                    "receptor_atom": rec_at["name"],
                    "ligand_atom": lig_at["name"],
                    "acceptor_type": acc["type"],
                    "in_default_acceptor_set":
                        "yes" if acc["type"] in DEFAULT_ACCEPTORS else "no",
                    "h_a": round(h["h_a"], 2),
                    "d_a": round(h["d_a"], 2),
                    "angle": round(h["ang"], 1),
                })

    # de-duplicate: the same residue can be hit by several atom pairs
    seen = set()
    uniq = []
    for r in long_rows:
        k = (r["variant"], r["pose_rank"], r["residue"], r["direction"],
             r["receptor_atom"], r["ligand_atom"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    long_rows = uniq

    lp = os.path.join(outdir, "contacts_long.csv")
    with open(lp, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(long_rows[0].keys()))
        w.writeheader()
        w.writerows(long_rows)
    print(f"  {len(long_rows)} contacts over {len({r['variant'] for r in long_rows})} "
          f"variants -> {lp}")

    # ---- one row per variant, the best pose ----------------------------
    best = defaultdict(lambda: {"default": set(), "halogen": set()})
    for r in long_rows:
        if r["pose_rank"] != 1:
            continue
        key = "default" if r["in_default_acceptor_set"] == "yes" else "halogen"
        best[r["variant"]][key].add(r["residue"])
    vp = os.path.join(outdir, "by_variant.csv")
    with open(vp, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "series", "n_residues_default",
                    "residues_default", "residues_halogen_only"])
        for v in sorted({r["variant"] for r in long_rows} |
                        {f[:-len('_out.pdbqt')] for f in files}):
            d = best.get(v, {"default": set(), "halogen": set()})
            halo = d["halogen"] - d["default"]
            w.writerow([v, series_of(v), len(d["default"]),
                        ";".join(sorted(d["default"])) or "none",
                        ";".join(sorted(halo)) or "none"])
    print(f"  per-variant best-pose residues -> {vp}")

    # ---- how often each residue is engaged, by series -------------------
    counts = defaultdict(lambda: defaultdict(set))
    for r in long_rows:
        if r["pose_rank"] == 1 and r["in_default_acceptor_set"] == "yes":
            counts[r["residue"]][r["series"]].add(r["variant"])
    totals = defaultdict(set)
    for f in files:
        v = f[:-len("_out.pdbqt")]
        totals[series_of(v)].add(v)
    rp = os.path.join(outdir, "by_residue.csv")
    with open(rp, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["residue", "n_total"] +
                   [f"n_{s}" for s in ("f", "B", "Br")] +
                   [f"of_{s}" for s in ("f", "B", "Br")])
        rows = sorted(counts.items(),
                      key=lambda kv: -sum(len(x) for x in kv[1].values()))
        for res, per in rows:
            w.writerow([res, sum(len(x) for x in per.values())] +
                       [len(per.get(s, set())) for s in ("f", "B", "Br")] +
                       [len(totals[s]) for s in ("f", "B", "Br")])
    print(f"  per-residue frequency -> {rp}")

    print()
    print("  residues engaged at the best pose, most often first:")
    print(f"    {'residue':<12s} {'total':>5s}  {'f':>7s} {'B':>7s} {'Br':>7s}")
    for res, per in rows[:14]:
        n = sum(len(x) for x in per.values())
        print(f"    {res:<12s} {n:5d}  "
              f"{len(per.get('f', set())):3d}/{len(totals['f']):<3d} "
              f"{len(per.get('B', set())):3d}/{len(totals['B']):<3d} "
              f"{len(per.get('Br', set())):3d}/{len(totals['Br']):<3d}")
    nores = [v for v in sorted({f[:-len('_out.pdbqt')] for f in files})
             if not best.get(v, {}).get("default")]
    print()
    print(f"  variants with NO hydrogen bond to any residue at the best pose: "
          f"{len(nores)}")
    if nores:
        print("    " + ", ".join(nores))
    return 0


if __name__ == "__main__":
    sys.exit(main())
