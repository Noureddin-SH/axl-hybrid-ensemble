"""
02_redock_validate.py  --  redock the crystal ligand at the proposal's settings.

  Run:  cd code/docking
        conda activate docking
        python -u 02_redock_validate.py

WHY THIS EXISTS AS A SCRIPT. The validation was run by hand at exhaustiveness
32 and its RMSD was computed ad hoc, so there is no reproducible record of how
0.211 A was obtained. Dr Nafie confirmed exhaustiveness 100,
which is what the paper proposal specifies, so the validation is redone at 100
and this time it is a script.

WHAT IT PRODUCES
  results/redock_7YS_chainB_exh100.pdbqt   the docked poses
  the RMSD and the top affinity on stdout

THE EXHAUSTIVENESS-32 OUTPUT IS NOT TOUCHED. results/redock_7YS_chainB.pdbqt
and the 0.211 A recorded in PROTOCOL.md stay as they are. This writes a new
filename so the two settings can be compared rather than one replacing the
other.

RMSD CONVENTION. Symmetry aware, heavy atoms only, and computed WITHOUT
re-alignment: rdMolAlign.CalcRMS, never GetBestRMS. Both molecules are already
in the crystal frame, so aligning them first would remove the very displacement
being measured and flatter the result.

--cpu IS FIXED AT 8 and the novel-compound run uses the same value. That is
half of 16 logical processors and equal to the 8 physical cores. Vina's
parallel decomposition can perturb the search even at a fixed seed, so
validation and production are kept on one value rather than assuming it cannot.
"""
import os
import subprocess
import sys
import time

from rdkit import Chem
from rdkit.Chem import rdMolAlign

from meeko import PDBQTMolecule
from meeko import RDKitMolCreate

VINA = "D:/tools/vina/vina.exe"
RECEPTOR = "structures/receptor_chainB.pdbqt"
LIGAND = "structures/ligand_7YS_chainB.pdbqt"
REF_SDF = "structures/ligand_7YS_chainB.sdf"
BOX = "structures/receptor_chainB.box.txt"
OUT = "results/redock_7YS_chainB_exh100.pdbqt"

EXHAUSTIVENESS = 100
ENERGY_RANGE = 3
NUM_MODES = 9
SEED = 42
CPU = 8

RMSD_BAR = 2.0


def top_affinity(pdbqt_path):
    """First REMARK VINA RESULT line, which is pose 1, the best scored."""
    with open(pdbqt_path) as fh:
        for line in fh:
            if line.startswith("REMARK VINA RESULT:"):
                return float(line.split()[3])
    sys.exit(f"STOP: no VINA RESULT remark in {pdbqt_path}")


def main():
    for p in (VINA, RECEPTOR, LIGAND, REF_SDF, BOX):
        if not os.path.exists(p):
            sys.exit(f"STOP: {p} is missing")
    os.makedirs("results", exist_ok=True)

    cmd = [
        VINA,
        "--receptor", RECEPTOR,
        "--ligand", LIGAND,
        "--config", BOX,
        "--exhaustiveness", str(EXHAUSTIVENESS),
        "--energy_range", str(ENERGY_RANGE),
        "--num_modes", str(NUM_MODES),
        "--seed", str(SEED),
        "--cpu", str(CPU),
        "--out", OUT,
    ]
    print("  command:")
    print("    " + " ".join(cmd))

    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    dt = time.time() - t0
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        sys.exit(f"STOP: vina exited {r.returncode}")
    print(f"  vina: {dt:.1f} s at exhaustiveness {EXHAUSTIVENESS}, cpu {CPU}")

    aff = top_affinity(OUT)
    print(f"  top affinity: {aff:.3f} kcal/mol")
    print(f"    -> {OUT}")

    # ---- the docked pose, back to RDKit with real bond orders -----------
    pmol = PDBQTMolecule.from_file(OUT, skip_typing=True)
    built = RDKitMolCreate.from_pdbqt_mol(pmol)
    if not built or built[0] is None:
        sys.exit("STOP: Meeko could not rebuild the docked pose as an RDKit mol")
    pose = Chem.RemoveHs(built[0])

    ref = Chem.MolFromMolFile(REF_SDF, removeHs=False)
    if ref is None:
        sys.exit(f"STOP: RDKit could not read {REF_SDF}")
    ref = Chem.RemoveHs(ref)

    # The one silent failure here is comparing two different molecules, so the
    # identity is asserted before any number is believed.
    if pose.GetNumAtoms() != ref.GetNumAtoms():
        sys.exit(f"STOP: heavy-atom count differs, pose {pose.GetNumAtoms()} "
                 f"vs reference {ref.GetNumAtoms()}")
    if Chem.MolToSmiles(pose) != Chem.MolToSmiles(ref):
        sys.exit("STOP: the docked pose and the crystal reference are not the "
                 "same molecule; the RMSD would be meaningless.\n"
                 f"  pose: {Chem.MolToSmiles(pose)}\n"
                 f"  ref : {Chem.MolToSmiles(ref)}")
    print(f"  identity: OK, {ref.GetNumAtoms()} heavy atoms, SMILES match")

    rmsd = rdMolAlign.CalcRMS(pose, ref, prbId=0, refId=0)
    print(f"  RMSD (pose 1, symmetry aware, no re-alignment): {rmsd:.3f} A")

    if rmsd > RMSD_BAR:
        sys.exit(f"STOP: RMSD {rmsd:.3f} A is above the {RMSD_BAR} A bar. The "
                 "protocol is NOT validated at these settings and nothing "
                 "else should be docked until this is understood.")
    print(f"  VALIDATED: {rmsd:.3f} A is inside the {RMSD_BAR} A bar")
    return 0


if __name__ == "__main__":
    sys.exit(main())
