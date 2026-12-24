"""
17_box_probe.py  --  does the grid box clip the larger ligands, and does it
change their scores?

  Run:  cd code/docking
        conda activate docking
        python -u 17_box_probe.py

WHY THIS EXISTS. The audit found that the box was sized from the
CRYSTAL ligand (32 heavy atoms, 7.1 A narrow extent) and then used for
compounds up to 38 atoms in the pose. Two of the 46 novel poses sit within 1 A
of a box face and six within 2 A, all of them on the z axis, while the 7YS
redock that validated the protocol sits 8.10 A clear. So the validation never
tested whether a larger ligand had room. This measures the consequence instead
of arguing about it, the way 11_exhaustiveness_probe.py settled exhaustiveness.

WHAT CHANGES, AND IT IS ONE PARAMETER. Padding 12 instead of 8, around the same
reference ligand, by the same mk_prepare_receptor --box_enveloping route. Same
centre, every face 4 A further out. THE RECEPTOR PDBQT IS BYTE-IDENTICAL to the
validated one and the md5 is asserted below, so the box is the only difference.
Everything else is held: exhaustiveness 100, energy_range 3, num_modes 9,
seed 42, cpu 8.

THE PROBE SET IS NOT ONLY THE AFFECTED LIGANDS. A bigger box is a bigger search
space, so scores could move for reasons unrelated to clipping. Four ligands that
already had room are included as negative controls: if their scores move too,
then the box change itself perturbs the search and the comparison says nothing
about clipping.

IT WRITES TO ITS OWN POSE DIRECTORY AND LEAVES A SIGNATURE. The audit also
found that 04_dock_novel.py skips any pose file that parses and records no
settings anywhere, so a settings change rerun into the same directory would
silently mix two protocols. This script writes results/poses_box12/ and drops a
_SETTINGS.txt beside the poses naming every value that produced them.

NOTHING REPORTED IS OVERWRITTEN. The validated receptor, its box, the 46 poses
and every results CSV are left untouched.
"""
import csv
import hashlib
import os
import subprocess
import sys
import time

from rdkit import Chem
from rdkit.Chem import rdMolAlign
from meeko import PDBQTMolecule, RDKitMolCreate

VINA = "D:/tools/vina/vina.exe"

# the validated setup, read only
RECEPTOR_REF = "structures/receptor_chainB.pdbqt"
BOX_REF = "structures/receptor_chainB.box.txt"
POSES_REF = "results/poses"
VARIANT_CSV = "results/docking_novel_44.csv"

# the probe setup
RECEPTOR = "structures/receptor_chainB_pad12.pdbqt"
BOX = "structures/receptor_chainB_pad12.box.txt"
POSE_DIR = "results/poses_box12"
LIG_DIR = "ligands"

# the redock that has to hold in the new box before anything else is believed
REDOCK_LIG = "structures/ligand_7YS_chainB.pdbqt"
REDOCK_REF_SDF = "structures/ligand_7YS_chainB.sdf"
REDOCK_OUT = "results/redock_7YS_pad12.pdbqt"
RMSD_BAR = 2.0

OUT_CSV = "results/box_probe.csv"
OUT_TXT = "results/box_probe_summary.txt"

EXHAUSTIVENESS = 100
ENERGY_RANGE = 3
NUM_MODES = 9
SEED = 42
CPU = 8

# Six affected, one borderline, three with room. The groups are the test.
PROBE = [("B4", "affected"), ("B1", "affected"), ("Br-12", "affected"),
         ("Br-4", "affected"), ("Br-11", "affected"), ("B5", "affected"),
         ("Br-8", "borderline"), ("Br-7", "has room"), ("Br-1", "has room"),
         ("2f", "has room")]

# Vina's own stated accuracy is roughly 2 to 3 kcal/mol, but the question here
# is whether a score moved at all beyond run-to-run jitter at a fixed seed, and
# 11_exhaustiveness_probe.py measured that jitter at a maximum of 0.037.
JITTER = 0.05


def read_box(path):
    v = {}
    for line in open(path):
        if "=" in line:
            k, x = line.split("=")
            v[k.strip()] = float(x)
    lo = tuple(v["center_" + a] - v["size_" + a] / 2 for a in "xyz")
    hi = tuple(v["center_" + a] + v["size_" + a] / 2 for a in "xyz")
    return lo, hi


def pose_atoms(path):
    """MODEL 1 only, which is Vina's best-scoring pose."""
    pts = []
    for line in open(path):
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM", "HETATM")):
            pts.append((float(line[30:38]), float(line[38:46]),
                        float(line[46:54])))
    return pts


def clearance(path, box):
    """Smallest distance from any MODEL 1 atom to any box face. Negative means
    an atom lies outside the box."""
    lo, hi = box
    pts = pose_atoms(path)
    mn = [min(q[i] for q in pts) for i in range(3)]
    mx = [max(q[i] for q in pts) for i in range(3)]
    per = [min(mn[i] - lo[i], hi[i] - mx[i]) for i in range(3)]
    worst = min(per)
    return worst, "xyz"[per.index(worst)]


def affinities(path):
    return [float(l.split()[3]) for l in open(path)
            if l.startswith("REMARK VINA RESULT:")]


def run_vina(ligand, out):
    cmd = [VINA, "--receptor", RECEPTOR, "--ligand", ligand, "--config", BOX,
           "--exhaustiveness", str(EXHAUSTIVENESS),
           "--energy_range", str(ENERGY_RANGE),
           "--num_modes", str(NUM_MODES), "--seed", str(SEED),
           "--cpu", str(CPU), "--out", out]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    dt = time.time() - t0
    if p.returncode != 0:
        return None, dt, "vina exited %d: %s" % (
            p.returncode, (p.stderr or "").strip()[:200])
    if not os.path.exists(out) or not affinities(out):
        return None, dt, "no VINA RESULT remark in the output"
    return affinities(out), dt, ""


def write_signature():
    sig = os.path.join(POSE_DIR, "_SETTINGS.txt")
    with open(sig, "w", newline="\n") as fh:
        fh.write("Poses here were produced by 17_box_probe.py.\n")
        fh.write("They are NOT the reported poses. results/poses/ is.\n\n")
        for k, v in (("receptor", RECEPTOR), ("box", BOX),
                     ("exhaustiveness", EXHAUSTIVENESS),
                     ("energy_range", ENERGY_RANGE), ("num_modes", NUM_MODES),
                     ("seed", SEED), ("cpu", CPU)):
            fh.write("%-16s %s\n" % (k, v))
        fh.write("%-16s %s\n" % (
            "receptor md5", hashlib.md5(open(RECEPTOR, "rb").read()).hexdigest()))
        for line in open(BOX):
            fh.write("box: %s\n" % line.strip())
    print("    signature -> %s" % sig)


def validate_redock():
    """The new box has to reproduce the crystal pose too, or it is not a
    protocol, it is a bigger guess."""
    print("  STEP 1: redock the crystal ligand in the pad-12 box")
    if os.path.exists(REDOCK_OUT) and affinities(REDOCK_OUT):
        print("    pose already present, reusing it")
        aff, dt = affinities(REDOCK_OUT), 0.0
    else:
        aff, dt, err = run_vina(REDOCK_LIG, REDOCK_OUT)
        if aff is None:
            sys.exit("STOP: the redock failed: %s" % err)
    pmol = PDBQTMolecule.from_file(REDOCK_OUT, skip_typing=True)
    built = RDKitMolCreate.from_pdbqt_mol(pmol)
    if not built or built[0] is None:
        sys.exit("STOP: Meeko could not rebuild the redocked pose")
    pose = Chem.RemoveHs(built[0])
    ref = Chem.MolFromMolFile(REDOCK_REF_SDF, removeHs=False)
    if ref is None:
        sys.exit("STOP: could not read %s" % REDOCK_REF_SDF)
    ref = Chem.RemoveHs(ref)
    if pose.GetNumAtoms() != ref.GetNumAtoms():
        sys.exit("STOP: heavy-atom count differs, %d vs %d"
                 % (pose.GetNumAtoms(), ref.GetNumAtoms()))
    if Chem.MolToSmiles(pose) != Chem.MolToSmiles(ref):
        sys.exit("STOP: the redocked pose is not the reference molecule")
    rmsd = rdMolAlign.CalcRMS(pose, ref, prbId=0, refId=0)
    print("    affinity %.3f kcal/mol, %.1f s" % (aff[0], dt))
    print("    identity OK, %d heavy atoms" % ref.GetNumAtoms())
    print("    RMSD (symmetry aware, no re-alignment): %.3f A" % rmsd)
    if rmsd > RMSD_BAR:
        sys.exit("STOP: RMSD %.3f A is above the %.1f A bar. The pad-12 box is "
                 "NOT validated and nothing else should be docked into it."
                 % (rmsd, RMSD_BAR))
    print("    VALIDATED in the new box: %.3f A, against 0.213 A at padding 8"
          % rmsd)
    return aff[0], rmsd


def main():
    for p in (VINA, RECEPTOR, BOX, RECEPTOR_REF, BOX_REF, VARIANT_CSV):
        if not os.path.exists(p):
            sys.exit("STOP: %s is missing. Run this from code/docking/" % p)

    # The box must be the ONLY difference, so prove it rather than trust it.
    m_ref = hashlib.md5(open(RECEPTOR_REF, "rb").read()).hexdigest()
    m_new = hashlib.md5(open(RECEPTOR, "rb").read()).hexdigest()
    if m_ref != m_new:
        sys.exit("STOP: the pad-12 receptor is not byte-identical to the "
                 "validated one (%s vs %s), so this probe would be changing "
                 "two things at once." % (m_ref[:12], m_new[:12]))
    print("  receptor md5 %s, identical to the validated one" % m_ref[:12])

    box_old, box_new = read_box(BOX_REF), read_box(BOX)
    for tag, bx in (("padding 8 ", box_old), ("padding 12", box_new)):
        print("  box %s -> %s" % (tag, " ".join(
            "%s[%.2f,%.2f]" % ("xyz"[i], bx[0][i], bx[1][i])
            for i in range(3))))

    os.makedirs(POSE_DIR, exist_ok=True)
    write_signature()
    print("")
    aff_redock, rmsd_redock = validate_redock()
    print("")

    rows = {r["safe"]: r for r in csv.DictReader(open(VARIANT_CSV))}
    print("  STEP 2: redock %d ligands in the pad-12 box" % len(PROBE))
    out = []
    for i, (safe, group) in enumerate(PROBE, 1):
        if safe not in rows:
            sys.exit("STOP: %s is not in %s" % (safe, VARIANT_CSV))
        lig = os.path.join(LIG_DIR, safe + ".pdbqt")
        if not os.path.exists(lig):
            sys.exit("STOP: %s is missing. The probe docks the SAME input "
                     "ligand file, never a rebuilt one." % lig)
        old_pose = os.path.join(POSES_REF, safe + "_out.pdbqt")
        if not os.path.exists(old_pose):
            sys.exit("STOP: %s is missing, so there is nothing to compare "
                     "against." % old_pose)
        new_pose = os.path.join(POSE_DIR, safe + "_out.pdbqt")
        print("  [%2d/%2d] %-10s %-11s" % (i, len(PROBE), safe, group), end=" ")
        if os.path.exists(new_pose) and affinities(new_pose):
            aff, dt, err = affinities(new_pose), 0.0, ""
            print("SKIP, already present", end="")
        else:
            aff, dt, err = run_vina(lig, new_pose)
        if aff is None:
            print("FAILED: %s" % err)
            out.append(dict(safe=safe, group=group, error=err))
            continue
        a_old = float(rows[safe]["affinity_best"])
        c_old, ax_old = clearance(old_pose, box_old)
        c_new, ax_new = clearance(new_pose, box_new)
        # The new pose judged against the OLD box is the direct question: did
        # the ligand go somewhere the old box would not have let it?
        c_cross, _ = clearance(new_pose, box_old)
        d = aff[0] - a_old
        print(" %8.3f -> %8.3f  (%+.3f)  clearance %5.2f -> %5.2f  %6.1f s"
              % (a_old, aff[0], d, c_old, c_new, dt))
        out.append(dict(
            safe=safe, group=group, label=rows[safe]["label"],
            n_heavy=rows[safe]["n_heavy"],
            affinity_pad8="%.3f" % a_old, affinity_pad12="%.3f" % aff[0],
            delta="%+.3f" % d,
            clearance_pad8="%.2f" % c_old, axis_pad8=ax_old,
            clearance_pad12="%.2f" % c_new, axis_pad12=ax_new,
            newpose_in_old_box="%.2f" % c_cross,
            escaped_old_box="yes" if c_cross < 0 else "no",
            seconds="%.1f" % dt, error=""))

    cols = ["safe", "label", "group", "n_heavy", "affinity_pad8",
            "affinity_pad12", "delta", "clearance_pad8", "axis_pad8",
            "clearance_pad12", "axis_pad12", "newpose_in_old_box",
            "escaped_old_box", "seconds", "error"]
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in out:
            w.writerow(r)

    # ---- the verdict ----------------------------------------------------
    ok = [r for r in out if not r.get("error")]
    lines = ["17_box_probe.py, padding 12 against the reported padding 8", ""]
    lines.append("redock of the crystal ligand in the pad-12 box: RMSD %.3f A, "
                 "affinity %.3f kcal/mol" % (rmsd_redock, aff_redock))
    lines.append("padding 8 gave RMSD 0.213 A and -9.334 kcal/mol")
    lines.append("")
    for g in ("affected", "borderline", "has room"):
        v = [float(r["delta"]) for r in ok if r["group"] == g]
        if not v:
            continue
        moved = [x for x in v if abs(x) > JITTER]
        lines.append("%-11s n=%d  mean delta %+.3f  max |delta| %.3f  "
                     "moved beyond %.2f: %d of %d"
                     % (g, len(v), sum(v) / len(v), max(abs(x) for x in v),
                        JITTER, len(moved), len(v)))
    esc = [r for r in ok if r["escaped_old_box"] == "yes"]
    lines.append("")
    lines.append("pad-12 poses that lie OUTSIDE the old box: %d of %d"
                 % (len(esc), len(ok)))
    for r in esc:
        lines.append("  %-10s %s A past the old face" % (r["safe"],
                                                         r["newpose_in_old_box"]))
    tight = [r for r in ok if float(r["clearance_pad12"]) < 2.0]
    lines.append("")
    lines.append("still within 2 A of a face in the pad-12 box: %d of %d"
                 % (len(tight), len(ok)))
    for r in tight:
        lines.append("  %-10s %s A on %s" % (r["safe"], r["clearance_pad12"],
                                             r["axis_pad12"]))
    txt = "\n".join(lines) + "\n"
    open(OUT_TXT, "w", newline="\n").write(txt)
    print("")
    print(txt)
    print("  -> %s" % OUT_CSV)
    print("  -> %s" % OUT_TXT)
    failed = [r for r in out if r.get("error")]
    if failed:
        print("  FAILURES: %s" % ", ".join(r["safe"] for r in failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
