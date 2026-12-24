"""
01_split_structure.py  --  split 5U6B into a receptor and the crystal ligand.

  Run:  cd code/docking
        conda activate docking
        python -u 01_split_structure.py

WHY THIS EXISTS AS A SCRIPT. The paper has to state exactly which structure,
which chain and what was removed. A GUI session cannot be written into a
methods section; this can.

WHAT IT PRODUCES
  structures/receptor_chainB.pdb      protein only, chain B, no ligand, no
                                      waters, no other chains
  structures/ligand_7YS_chainB.sdf    the crystal ligand at its crystal
                                      coordinates, with bond orders taken from
                                      the chemical component definition

WHY THE BOND ORDERS COME FROM ELSEWHERE. A PDB file stores coordinates and
element names, not bond orders, so a ligand read straight from it has no idea
which bonds are aromatic or double. Meeko needs that to assign torsions and
atom types. The component definition (7YS_ideal.sdf) carries the chemistry; the
crystal file carries the geometry. This matches one onto the other.

CHAIN CHOICE. 5U6B holds four copies of the kinase domain (A to D), each with
one 7YS. B and D are modelled over 512-811 at 291 residues; A and C over
521-813 at 270. the four do NOT share the same
disordered regions, and the ranges once quoted here were the flanking
residues rather than the missing ones. B and D are missing 9 residues in
three breaks (558-559, 606-609, 705-707); A and C are missing 23 in two
longer ones (607-613, 696-711). None touches the binding site: the nearest
gap-flanking residue is 14.3 A from the crystal ligand and all 20 residues
within 4.5 A of it are modelled in chain B. B is taken as the first of the
complete pair. Changing this means redoing the box and the validation, so it
is recorded rather than left implicit.
"""
import os
import sys

import gemmi
from rdkit import Chem
from rdkit.Chem import AllChem

PDB_IN = "structures/5U6B.pdb"
TEMPLATE = "structures/7YS_ideal.sdf"
CHAIN = "B"
LIGAND = "7YS"
REC_OUT = f"structures/receptor_chain{CHAIN}.pdb"
LIG_OUT = f"structures/ligand_{LIGAND}_chain{CHAIN}.sdf"


def main():
    for p in (PDB_IN, TEMPLATE):
        if not os.path.exists(p):
            sys.exit(f"STOP: {p} is missing")

    st = gemmi.read_structure(PDB_IN)
    st.setup_entities()
    print(f"  {PDB_IN}: resolution {st.resolution} A, {len(st[0])} chains")

    # ---- receptor: chain B, polymer only -------------------------------
    keep = gemmi.Structure()
    keep.spacegroup_hm = st.spacegroup_hm
    keep.cell = st.cell
    model = gemmi.Model("1")
    src = st[0][CHAIN]
    ch = gemmi.Chain(CHAIN)
    n_drop_het = n_drop_wat = 0
    for r in src:
        if r.name == "HOH":
            n_drop_wat += 1
            continue
        if r.het_flag == "H":
            n_drop_het += 1
            continue
        ch.add_residue(r)
    model.add_chain(ch)
    keep.add_model(model)
    keep.setup_entities()
    keep.write_pdb(REC_OUT)
    print(f"  receptor: chain {CHAIN}, {len(ch)} residues kept, "
          f"{n_drop_het} hetero and {n_drop_wat} waters dropped, "
          f"{len(st[0]) - 1} other chains dropped")
    print(f"    -> {REC_OUT}")

    # ---- ligand: crystal coordinates + template bond orders -------------
    lig = [r for r in src if r.name == LIGAND]
    if len(lig) != 1:
        sys.exit(f"STOP: expected one {LIGAND} in chain {CHAIN}, found {len(lig)}")
    lig = lig[0]

    # Write the crystal ligand alone, then let RDKit read the geometry.
    tmp = gemmi.Structure()
    m2 = gemmi.Model("1")
    c2 = gemmi.Chain(CHAIN)
    c2.add_residue(lig)
    m2.add_chain(c2)
    tmp.add_model(m2)
    tmp_path = f"structures/_tmp_{LIGAND}_{CHAIN}.pdb"
    tmp.write_pdb(tmp_path)

    crystal = Chem.MolFromPDBFile(tmp_path, removeHs=False, sanitize=False)
    if crystal is None:
        sys.exit("STOP: RDKit could not read the extracted ligand")
    template = Chem.MolFromMolFile(TEMPLATE)
    if template is None:
        sys.exit(f"STOP: RDKit could not read {TEMPLATE}")

    mol = AllChem.AssignBondOrdersFromTemplate(template, crystal)
    Chem.SanitizeMol(mol)
    mol.SetProp("_Name", f"{LIGAND}_chain{CHAIN}_crystal")

    # Hydrogens, placed on the crystal heavy-atom frame. Heavy atoms do not
    # move, so this stays the crystal pose and remains a valid RMSD reference.
    mol_h = Chem.AddHs(mol, addCoords=True)

    w = Chem.SDWriter(LIG_OUT)
    w.write(mol_h)
    w.close()
    os.remove(tmp_path)

    print(f"  ligand: {mol.GetNumHeavyAtoms()} heavy atoms, "
          f"{mol_h.GetNumAtoms() - mol.GetNumHeavyAtoms()} hydrogens added")
    print(f"    SMILES: {Chem.MolToSmiles(mol)}")
    print(f"    -> {LIG_OUT}")

    # A template mismatch is the one silent failure here, so check it.
    if Chem.MolToSmiles(mol) != Chem.MolToSmiles(template):
        sys.exit("STOP: the bonded ligand does not match the template SMILES; "
                 "the mapping is wrong and the pose cannot be trusted.")
    print("  template match: OK, the crystal ligand and the definition agree")


if __name__ == "__main__":
    sys.exit(main())
