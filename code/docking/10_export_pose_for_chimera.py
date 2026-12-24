"""
10_export_pose_for_chimera.py  --  export one docked pose as SDF, with the
contacts a figure should label, so a visualization can be made without
re-deriving anything by hand.

WHY THIS EXISTS. Chimera and ChimeraX both read PDB and SDF. Neither reads
`.pdbqt` reliably: the file is PDB-like but columns 77 to 79 carry AutoDock
atom types (`A`, `NA`, `OA`, `HD`), which are not element symbols, so a viewer
either guesses the elements or refuses the file. Meeko rebuilds the pose with
real bond orders, which is also what `02_redock_validate.py` does, so this
script copies that route rather than inventing a second one.

WHAT IT WRITES, into results/chimera/:
  <label>_best.sdf     the best-scoring pose (MODEL 1), bond orders restored
  <label>_contacts.txt the measured contacts, each with the atom names a viewer
                       shows, so every distance in a figure caption can be
                       checked against this file

IT TRAINS NOTHING, DOCKS NOTHING AND OVERWRITES NOTHING. A pose that already
exists is left alone and the script stops.

THE CONTACT LIST IS NOT A RE-ANALYSIS. `05_interactions.py` owns the
interaction verdicts and this script does not second-guess them. It reports
raw distances to the three residues that analysis uses, plus the nearest
receptor atoms, and it prints the bromine distance separately because the
default acceptor set excludes bromine. A distance
here is a measurement; whether it counts as a hydrogen bond is that script's
question, not this one's.

Run:  conda activate docking && python 10_export_pose_for_chimera.py Br-7
"""
import math
import os
import sys

from rdkit import Chem
from meeko import PDBQTMolecule, RDKitMolCreate

# Overridable by environment variable so a SECOND pose set, such as the
# padding-12 redock, can be exported without touching the
# reported one. Unset, every default below is the reported path, so existing
# use is unchanged.
RECEPTOR_PDB = os.environ.get("AXL_RECEPTOR_PDB",
                              "structures/receptor_chainB.pdb")
RECEPTOR_PDBQT = os.environ.get("AXL_RECEPTOR_PDBQT",
                                "structures/receptor_chainB.pdbqt")
POSES = os.environ.get("AXL_POSES", "results/poses")
OUTDIR = os.environ.get("AXL_CHIMERA_OUT", "results/chimera")

# The three residues 05_interactions.py scores, which are Dr Nafie's own.
KEY_RESIDUES = ("623", "627", "690")


def dist(a, b):
    return math.dist(a, b)


def read_receptor(path, with_h):
    """(name, resname, resnum, type, xyz) for every receptor atom."""
    out = []
    for line in open(path):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        t = line[77:79].strip() if len(line) > 78 else ""
        if not with_h and t == "HD":
            continue
        out.append((line[12:16].strip(), line[17:20].strip(),
                    line[22:26].strip(), t,
                    (float(line[30:38]), float(line[38:46]),
                     float(line[46:54]))))
    return out


def main():
    # RANK ADDED. Until now this exported MODEL 1 only, which is a
    # trap: the interaction a compound is interesting for is often NOT in its
    # best-scoring pose. Br-1 makes no hydrogen bond at all at MODEL 1 and
    # makes a 1.92 A Met623 bond at MODEL 2, so a figure built from MODEL 1
    # shows an empty site and looks like a negative result.
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python 10_export_pose_for_chimera.py <label> [rank]\n"
                 "  e.g. Br-7        the best-scoring pose, MODEL 1\n"
                 "       Br-1 2      MODEL 2, where Br-1's Met623 bond is")
    label = sys.argv[1]
    try:
        rank = int(sys.argv[2]) if len(sys.argv) == 3 else 1
    except ValueError:
        sys.exit("  STOP: rank must be a whole number, e.g. 2")
    if rank < 1:
        sys.exit("  STOP: rank is 1-based; MODEL 1 is the best-scoring pose")
    pose_pdbqt = os.path.join(POSES, f"{label}_out.pdbqt")
    if not os.path.exists(pose_pdbqt):
        sys.exit(f"  STOP: {pose_pdbqt} not found. Available poses are in "
                 f"{POSES}/")
    os.makedirs(OUTDIR, exist_ok=True)
    suffix = "best" if rank == 1 else f"pose{rank}"
    sdf = os.path.join(OUTDIR, f"{label}_{suffix}.sdf")
    txt = os.path.join(OUTDIR, f"{label}_{suffix}_contacts.txt"
                       if rank != 1 else f"{label}_contacts.txt")
    clash = [p for p in (sdf, txt) if os.path.exists(p)]
    if clash:
        sys.exit("  STOP: these outputs exist and this script never "
                 "overwrites:\n  " + "\n  ".join(clash))

    # ---- the pose, rebuilt with real bond orders -------------------------
    pmol = PDBQTMolecule.from_file(pose_pdbqt, skip_typing=True)
    built = RDKitMolCreate.from_pdbqt_mol(pmol, only_cluster_leads=False)
    if not built or built[0] is None:
        sys.exit("  STOP: Meeko could not rebuild this pose as an RDKit mol")
    mol = built[0]
    # Conformer 0 is MODEL 1, which is Vina's best-scoring pose, so the
    # requested rank is conformer rank-1.
    n_conf = mol.GetNumConformers()
    if rank > n_conf:
        sys.exit(f"  STOP: asked for MODEL {rank} but this ligand has only "
                 f"{n_conf} poses")
    best = Chem.Mol(mol)
    best.RemoveAllConformers()
    best.AddConformer(mol.GetConformer(rank - 1), assignId=True)
    w = Chem.SDWriter(sdf)
    best.SetProp("_Name", f"{label} MODEL {rank} of {n_conf}")
    w.write(best)
    w.close()
    print(f"  wrote {sdf}  ({best.GetNumAtoms()} atoms, "
          f"{n_conf} poses in the pdbqt, MODEL {rank} exported)")

    # ---- contacts, measured against the H-bearing receptor ---------------
    conf = best.GetConformer(0)
    lig = []
    for at in best.GetAtoms():
        p = conf.GetAtomPosition(at.GetIdx())
        lig.append((at.GetSymbol(), at.GetIdx(), (p.x, p.y, p.z)))
    rec_h = read_receptor(RECEPTOR_PDBQT, with_h=True)

    lines = [f"{label}: contacts of MODEL {rank} of {n_conf}"
             + (" (the best-scoring pose)" if rank == 1 else
                "  <- NOT the best-scoring pose"),
             f"receptor {RECEPTOR_PDBQT} (chain B, polar hydrogens present)",
             "",
             "Distances are in Angstrom. Atom names are the ones a viewer "
             "displays.",
             "A distance is a measurement; 05_interactions.py decides what "
             "counts as a bond.",
             ""]

    # nearest ligand atom to each key residue's backbone N and its amide H
    for rn in KEY_RESIDUES:
        res = [r for r in rec_h if r[2] == rn]
        if not res:
            lines.append(f"residue {rn}: not present in this chain")
            continue
        rname = res[0][1]
        lines.append(f"-- {rname}{rn} --")
        for aname in ("N", "H", "OD1", "OD2", "O"):
            tgt = [r for r in res if r[0] == aname]
            if not tgt:
                continue
            near = sorted(lig, key=lambda L: dist(L[2], tgt[0][4]))[:3]
            for sym, idx, xyz in near:
                lines.append(f"   {rname}{rn} {aname:4s} ... ligand "
                             f"{sym}{idx:<3d} = {dist(xyz, tgt[0][4]):5.2f}")
        lines.append("")

    # the bromine, separately and by name, because the default acceptor set
    # excludes it
    brs = [L for L in lig if L[0] == "Br"]
    if brs:
        lines.append("-- the bromine, which ACCEPTORS = {OA, NA, SA} excludes "
                     "--")
        for sym, idx, xyz in brs:
            near = sorted(rec_h, key=lambda r: dist(xyz, r[4]))[:6]
            lines.append(f"   ligand Br{idx}: six nearest receptor atoms")
            for nm, rnm, rnum, t, p in near:
                lines.append(f"      {rnm}{rnum:>4} {nm:4s} (type {t:2s}) = "
                             f"{dist(xyz, p):5.2f}")
        lines.append("")

    open(txt, "w", newline="\n").write("\n".join(lines) + "\n")
    print(f"  wrote {txt}")
    print("")
    print("  Open in ChimeraX with:")
    print(f"    open {RECEPTOR_PDB}")
    print(f"    open {sdf}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
