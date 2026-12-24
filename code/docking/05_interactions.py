"""
05_interactions.py  --  hydrogen-bond analysis of the 46 docked poses, and the
interaction tier that follows from it.

WHY. Dr Nafie's Active / Moderate / Inactive labels are an INTERACTION
classification, not an energy ranking. Our Vina output is affinities only, so
every comparison drawn so far has set an affinity ordering against an
interaction classification: two different quantities. This computes the same
quantity he reports, for all 44 compounds, so the two can finally be compared
like with like.

HIS RULE, which this applies rather than invents. Recorded in
the project notes section 7: his tiers are a deterministic function of which
residue the hydrogen bond is with.

    Met623 or Asp690  ->  Active
    Asp627            ->  Moderate
    none of the three ->  Inactive

Where a pose bonds more than one key residue the stronger tier wins, which is
the natural reading of a rule written for single bonds. The per-residue columns
are kept so any other reading can be recomputed without re-running this.

METHOD. A hydrogen bond needs a donor heavy atom, its polar hydrogen, and an
acceptor. PDBQT carries polar hydrogens as type HD, so real geometry is
available rather than a heavy-atom distance alone:

    donor      N / NA / O / OA / S / SA carrying an HD within COV_H
    acceptor   OA / NA / SA
    criterion  H...acceptor <= H_A_MAX and angle(D-H...A) >= ANGLE_MIN

Both directions are tested: ligand donating to the residue, and the residue
donating to the ligand. The heavy-atom D...A distance is recorded beside every
hit so a reader can apply a different cutoff.

**THE LIMITATION, STATED BECAUSE IT IS REAL.** PDBQT carries only POLAR
hydrogens. Non-polar hydrogens are absent by design, which is correct for
hydrogen bonding but means this cannot see C-H...O contacts, and it means a
donor whose polar hydrogen was not placed during preparation is invisible. This
is the same information Dr Nafie's tiers rest on, and the
cutoffs are stated rather than tuned.

WHICH POSE. The tier is taken from MODEL 1, the best-scoring pose, which is
what a docking report quotes. Whether any of the top POSE_SENS poses makes the
bond is reported separately, because a contact that appears only in pose 5 is a
different claim from one in the best pose.

READ-ONLY on everything it touches. Writes one new file and overwrites nothing.

  Run:  conda activate docking          (NOT drug_discovery)
        cd code/docking
        python 05_interactions.py

Output: results/interactions_44.csv
"""
import io
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RECEPTOR = os.path.join(HERE, "structures", "receptor_chainB.pdbqt")
POSES = os.path.join(HERE, "results", "poses")
BYCOMP = os.path.join(HERE, "results", "docking_novel_44_by_compound.csv")
OUT = os.path.join(HERE, "results", "interactions_44.csv")

# Dr Nafie's three residues, numbering confirmed to match his report
# (PROTOCOL.md, "Residue numbering matches Dr Nafie's report").
KEY = {623: "Met623", 627: "Asp627", 690: "Asp690"}
CHAIN = "B"

# Geometry. Stated, not tuned: these are the conventional values.
COV_H = 1.25       # A, heavy atom to its own polar hydrogen
H_A_MAX = 2.50     # A, hydrogen to acceptor: the STRICT end of the range
# CUTOFF SENSITIVITY, added after the first run,. At 2.50 A not
# one Br compound formed a hydrogen bond, yet their best poses sit 2.5 to
# 3.7 A from all three key residues and the closest contacts are exactly
# the expected chemistry: Met623 backbone amide H to a ligand acceptor,
# the classic hinge bond, at H...A about 2.9 to 3.2 A. That is a long or
# weak hydrogen bond, inside the permissive convention and outside the
# strict one. Reporting one cutoff would therefore be reporting a choice,
# so every cutoff in this list gets its own tier column and the reader
# can see how much the answer depends on it.
# The sweep is TWO dimensional. The first version varied H...A alone and
# found nothing, because the binding constraint was the heavy-atom D...A:
# Br-1's Met623 contact has a good angle (155 deg) and H...A 2.96 A, but
# D...A 3.92 A. Varying one cutoff would have hidden that.
SWEEP = [(2.50, 3.50), (3.00, 3.50), (3.00, 4.00), (3.50, 4.00)]
ANGLE_MIN = 120.0  # degrees, donor-hydrogen-acceptor
DA_MAX = 3.50      # A, heavy-atom donor to acceptor, recorded and also required

ACCEPTORS = {"OA", "NA", "SA"}
DONOR_HEAVY = {"N", "NA", "O", "OA", "S", "SA"}
POSE_SENS = 5      # how many top poses the sensitivity column looks at


def read_pdbqt(path, models=False):
    """Fixed-column PDBQT parse. Whitespace splitting is unsafe here because
    coordinates can run together when a value needs all eight columns."""
    out, cur = [], []
    with io.open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            rec = ln[:6].strip()
            if rec == "MODEL":
                cur = []
            elif rec == "ENDMDL":
                out.append(cur)
                cur = []
            elif rec in ("ATOM", "HETATM"):
                try:
                    a = dict(
                        name=ln[12:16].strip(),
                        resname=ln[17:20].strip(),
                        chain=ln[21:22].strip(),
                        resnum=int(ln[22:26]),
                        xyz=np.array([float(ln[30:38]), float(ln[38:46]),
                                      float(ln[46:54])]),
                        type=ln.split()[-1].strip())
                except (ValueError, IndexError):
                    continue
                cur.append(a)
    if cur:
        out.append(cur)
    if not models:
        return [a for m in out for a in m]
    return out


def attach_hydrogens(atoms):
    """Map each polar hydrogen (HD) to its donor heavy atom, by distance."""
    heavy = [a for a in atoms if a["type"] in DONOR_HEAVY]
    hyd = [a for a in atoms if a["type"] == "HD"]
    if not heavy or not hyd:
        return []
    H = np.array([a["xyz"] for a in heavy])
    pairs = []
    for h in hyd:
        d = np.linalg.norm(H - h["xyz"], axis=1)
        j = int(np.argmin(d))
        if d[j] <= COV_H:
            pairs.append((heavy[j], h))
    return pairs


def angle(a, b, c):
    """Angle a-b-c in degrees, b the vertex."""
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def hbonds(donor_pairs, acceptors):
    """Every (donor heavy, H, acceptor) triple meeting all three criteria."""
    hits = []
    for d, h in donor_pairs:
        for acc in acceptors:
            ha = float(np.linalg.norm(acc["xyz"] - h["xyz"]))
            if ha > H_A_MAX:
                continue
            da = float(np.linalg.norm(acc["xyz"] - d["xyz"]))
            if da > DA_MAX:
                continue
            ang = angle(d["xyz"], h["xyz"], acc["xyz"])
            if ang < ANGLE_MIN:
                continue
            hits.append(dict(donor=d, h=h, acc=acc, h_a=ha, d_a=da, ang=ang))
    return hits


def tier_of(residues):
    """His rule. Stronger tier wins when more than one key residue is bonded."""
    if "Met623" in residues or "Asp690" in residues:
        return "Active"
    if "Asp627" in residues:
        return "Moderate"
    return "Inactive"


def main():
    global H_A_MAX, DA_MAX
    if os.path.exists(OUT):
        sys.exit(f"  STOP: {OUT} exists and this script never overwrites.")
    for p in (RECEPTOR, POSES, BYCOMP):
        if not os.path.exists(p):
            sys.exit(f"  STOP: missing {p}")

    print("=" * 70)
    print("  docking :: hydrogen bonds at Met623 / Asp627 / Asp690")
    print("=" * 70)
    print(f"  receptor : {os.path.relpath(RECEPTOR, HERE)}")
    print(f"  criteria : H...A <= {H_A_MAX} A, D-H...A >= {ANGLE_MIN} deg, "
          f"D...A <= {DA_MAX} A")
    print(f"  rule     : Met623 or Asp690 -> Active; Asp627 -> Moderate; "
          f"none -> Inactive")

    rec = read_pdbqt(RECEPTOR)
    key_atoms = defaultdict(list)
    for a in rec:
        if a["chain"] == CHAIN and a["resnum"] in KEY:
            key_atoms[KEY[a["resnum"]]].append(a)
    for nm in KEY.values():
        if not key_atoms[nm]:
            sys.exit(f"  STOP: {nm} not found in the receptor")
        print(f"  {nm}: {len(key_atoms[nm])} atoms")

    rec_pairs = {nm: attach_hydrogens(v) for nm, v in key_atoms.items()}
    rec_acc = {nm: [a for a in v if a["type"] in ACCEPTORS]
               for nm, v in key_atoms.items()}

    rows = []
    files = sorted(f for f in os.listdir(POSES) if f.endswith("_out.pdbqt"))
    print(f"\n  {len(files)} pose files\n")

    for f in files:
        variant = f[:-len("_out.pdbqt")]
        models = read_pdbqt(os.path.join(POSES, f), models=True)
        if not models:
            print(f"    {variant}: no models, skipped")
            continue

        def residues_for(model):
            lp = attach_hydrogens(model)
            lacc = [a for a in model if a["type"] in ACCEPTORS]
            found, detail = set(), {}
            for nm in KEY.values():
                hits = (hbonds(lp, rec_acc[nm])          # ligand donates
                        + hbonds(rec_pairs[nm], lacc))   # residue donates
                if hits:
                    found.add(nm)
                    best = min(hits, key=lambda h: h["h_a"])
                    detail[nm] = best
            return found, detail

        res1, det1 = residues_for(models[0])
        sens = set()
        for m in models[:POSE_SENS]:
            sens |= residues_for(m)[0]
        sweep = {}
        _keep = H_A_MAX
        _keepd = DA_MAX
        for ha, da in SWEEP:
            H_A_MAX, DA_MAX = ha, da
            k = f"HA{ha:.2f}_DA{da:.2f}"
            sweep[f"tier_best_{k}"] = tier_of(residues_for(models[0])[0])
            u = set()
            for m in models[:POSE_SENS]:
                u |= residues_for(m)[0]
            sweep[f"tier_top5_{k}"] = tier_of(u)
        H_A_MAX, DA_MAX = _keep, _keepd

        row = {"variant": variant, "n_models": len(models),
               "tier_best_pose": tier_of(res1),
               "residues_best_pose": ";".join(sorted(res1)) or "none",
               "residues_top5_any": ";".join(sorted(sens)) or "none",
               "tier_top5_any": tier_of(sens)}
        row.update(sweep)
        # KEY.values(), not a hardcoded tuple. Fixed: the literal
        # ("Met623", "Asp627", "Asp690") meant that adding a residue to KEY
        # detected its bonds and silently dropped its columns, so an extended
        # run looked like it had found nothing. The default KEY yields these
        # same three names in this same order, so no reported file changes.
        for nm in KEY.values():
            row[f"hbond_{nm}"] = "yes" if nm in res1 else "no"
            row[f"{nm}_H_A"] = round(det1[nm]["h_a"], 2) if nm in det1 else ""
            row[f"{nm}_D_A"] = round(det1[nm]["d_a"], 2) if nm in det1 else ""
            row[f"{nm}_angle"] = round(det1[nm]["ang"], 1) if nm in det1 else ""
        rows.append(row)
        print(f"    {variant:12s} {row['tier_best_pose']:9s} "
              f"{row['residues_best_pose']}")

    d = pd.DataFrame(rows)

    # one row per COMPOUND: the variant Vina scored best, matching
    # docking_novel_44_by_compound.csv's own choice
    by = pd.read_csv(BYCOMP)
    # `safe` is the pose-file stem in docking_novel_44.csv; `variant` there is
    # the human label ("as supplied", "R", "S"), so the join key is `safe`.
    allv = pd.read_csv(os.path.join(HERE, "results", "docking_novel_44.csv"))
    d = d.merge(allv[["safe", "label", "variant", "affinity_best",
                      "n_heavy", "n_rot"]].rename(
                    columns={"safe": "variant", "variant": "variant_label",
                             "affinity_best": "affinity_this_variant"}),
                on="variant", how="left")
    # and the compound-level best, so a reader can see which variant won
    d = d.merge(by[["label", "affinity_best"]].rename(
                    columns={"affinity_best": "affinity_best_of_compound"}),
                on="label", how="left")

    d.to_csv(OUT, index=False, lineterminator="\n")
    print(f"\n  wrote {os.path.relpath(OUT, HERE)}: {len(d)} variants")
    print("\n  TIER COUNTS, best pose, per variant:")
    print(d["tier_best_pose"].value_counts().to_string())
    print("\n  NOTE: PDBQT carries POLAR hydrogens only, so C-H...O contacts")
    print("  are invisible by construction. Cutoffs are stated above, not")
    print("  tuned. The control set is still not run, so nothing here should")
    print("  be read as a validated ranking.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
