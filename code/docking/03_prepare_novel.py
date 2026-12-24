"""
03_prepare_novel.py  --  build docking-ready 3D ligands for the 44 novel compounds.

  Run:  cd code/docking
        conda activate docking
        python -u 03_prepare_novel.py

WHAT IT PRODUCES
  ligands/<safe>.sdf     3D, hydrogens added, force-field minimized
  ligands/<safe>.pdbqt   Meeko output, ready for Vina
  results/ligand_manifest_44.csv   one row per docked VARIANT, the audit trail

THE INPUT IS READ ONLY.../novel-compound-scoring/Novel_compounds_corrected_br.csv
is the curated 44 (22 f-series, 8 B-series plus 2 precursors, 12 Br-series).
Nothing here writes to that folder. The Isomeric Canonical SMILES column is the
one used, not the RCSB column, because it carries the stereochemistry.

44 COMPOUNDS, MORE THAN 44 LIGANDS, AND WHY. Two compounds, 13f and 21f, carry a
tetrahedral stereocentre that the supplied SMILES leaves UNSPECIFIED: both are
amino-acid-derived amides (valine and phenylalanine methyl esters) whose alpha
carbon has no configuration given. Embedding such a molecule forces a choice,
because a 3D conformer necessarily has one configuration, and enantiomers can
dock and score differently. Rather than let ETKDG pick one silently, every
unspecified stereo element is ENUMERATED and each isomer is docked. The set is
still the 44; two of them contribute two ligands each. 04_dock_novel.py reports
per variant and then per compound.

Discovered by the stereo guard below. Searching the SMILES for "@"
does not find this: absence of "@" means absence of SPECIFIED stereo, not
absence of stereocentres.

MMFF94s, WITH A LOGGED UFF FALLBACK. One compound, Start 1 (B-series), is an
acyl azide, [N-]=[N+]=NC(=O)..., and MMFF94 may have no parameters for the
charge-separated azide. If MMFF setup fails the compound falls back to UFF and
the manifest says so. It is never silently skipped.

PROTONATION IS TAKEN AS SUPPLIED. Meeko does not adjust it and neither does
this. One compound is affected: Br-11 carries a free carboxylic acid that would
be ionized at physiological pH and is docked neutral. Br-4's nitro group is
already correctly charge-separated in the input. This is a declared choice, not
an oversight, and PROTOCOL.md records it.

THE STEREO GUARD, THREE WAY. After embedding, the 3D molecule is read back to
SMILES and compared with the variant it came from. Because every variant is
fully specified by construction, the comparison is an exact canonical-SMILES
match and anything else is a failure:
  preserved              the 3D molecule is the variant it was built from
  CHANGED                the skeleton matches but a specified centre flipped
  CONNECTIVITY CHANGED   it is not the same molecule at all
The second and third stop the script. Nothing is prepared unless every variant
passes, because the scored set is exactly 44 and quietly docking 43 is the
silent-loss failure this project has been bitten by before.
"""
import csv
import os
import re
import subprocess
import sys
import time

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers
from rdkit.Chem.EnumerateStereoisomers import StereoEnumerationOptions

NOVEL_CSV = os.path.join("..", "novel-compound-scoring",
                         "Novel_compounds_corrected_br.csv")
LABEL_COL = "Graph label in document"
SMILES_COL = "Isomeric Canonical SMILES"

LIG_DIR = "ligands"
MANIFEST = "results/ligand_manifest_44.csv"

EXPECTED_N = 44
EMBED_SEED = 42
MMFF_VARIANT = "MMFF94s"
MAX_ITERS = 2000

# More than this many unspecified stereo elements on one compound and the
# enumeration stops being a refinement and starts being a different experiment.
MAX_UNSPECIFIED = 2

MANIFEST_COLS = ["label", "variant", "safe", "smiles_in", "smiles_variant",
                 "smiles_3d", "n_unspecified", "n_heavy", "n_rot", "forcefield",
                 "converged", "stereo", "sdf", "pdbqt", "error"]


def safe_name(label):
    """A filename that survives Windows and stays recognisable. Recorded in the
    manifest so every pdbqt can be traced back to the document label."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", label.strip())
    return re.sub(r"_+", "_", s).strip("_")


def unspecified_stereo(mol):
    """The stereo elements RDKit can see that the input does not pin down."""
    out = []
    for e in Chem.FindPotentialStereo(mol):
        if str(e.specified) != "Specified":
            out.append("%s@%s" % (e.type, e.centeredOn))
    return out


def variant_tag(mol, n_unspecified, index):
    """R or S when one centre was left open, otherwise iso1, iso2,... Named
    from the CIP code so the paper can say which enantiomer was docked."""
    if n_unspecified == 1:
        probe = Chem.Mol(mol)
        Chem.AssignStereochemistry(probe, cleanIt=True, force=True)
        codes = [a.GetPropsAsDict()["_CIPCode"] for a in probe.GetAtoms()
                 if a.HasProp("_CIPCode")]
        if len(codes) == 1:
            return codes[0]
    return "iso%d" % (index + 1)


def embed_and_minimise(variant_mol, rec):
    """3D coordinates and a force-field minimum. Mutates rec, returns the mol
    with hydrogens or None."""
    molh = Chem.AddHs(variant_mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = EMBED_SEED
    if AllChem.EmbedMolecule(molh, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(molh, params) != 0:
            rec["error"] = "ETKDG could not embed, even with random coords"
            return None
        rec["forcefield"] = "randomcoords+"

    props = AllChem.MMFFGetMoleculeProperties(molh, mmffVariant=MMFF_VARIANT)
    if props is None:
        rec["forcefield"] += "UFF (MMFF94s has no parameters)"
        code = AllChem.UFFOptimizeMolecule(molh, maxIters=MAX_ITERS)
    else:
        rec["forcefield"] += MMFF_VARIANT
        code = AllChem.MMFFOptimizeMolecule(molh, mmffVariant=MMFF_VARIANT,
                                            maxIters=MAX_ITERS)
    rec["converged"] = "yes" if code == 0 else "NO (rc=%s)" % code
    return molh


def build_variants(label, smiles):
    """One CSV row in, one record per isomer out, each with its 3D molecule."""
    base = {"label": label, "smiles_in": smiles}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        rec = dict(base, variant="-", safe=safe_name(label), smiles_variant="",
                   smiles_3d="", n_unspecified="", n_heavy="", n_rot="",
                   forcefield="", converged="", stereo="", sdf="", pdbqt="",
                   error="SMILES did not parse")
        return [(None, rec)]

    open_elements = unspecified_stereo(mol)
    n_open = len(open_elements)
    if n_open > MAX_UNSPECIFIED:
        rec = dict(base, variant="-", safe=safe_name(label), smiles_variant="",
                   smiles_3d="", n_unspecified=n_open, n_heavy="", n_rot="",
                   forcefield="", converged="", stereo="", sdf="", pdbqt="",
                   error="%d unspecified stereo elements (%s); above the cap of "
                         "%d, so we decide rather than the script"
                         % (n_open, "; ".join(open_elements), MAX_UNSPECIFIED))
        return [(None, rec)]

    if n_open == 0:
        variants = [mol]
    else:
        opts = StereoEnumerationOptions(onlyUnassigned=True, unique=True,
                                        tryEmbedding=False)
        variants = list(EnumerateStereoisomers(mol, options=opts))

    out = []
    for i, v in enumerate(variants):
        tag = "" if n_open == 0 else variant_tag(v, n_open, i)
        safe = safe_name(label) + (("_" + tag) if tag else "")
        canon_v = Chem.MolToSmiles(v)
        rec = dict(base, variant=tag or "as supplied", safe=safe,
                   smiles_variant=canon_v, smiles_3d="", n_unspecified=n_open,
                   n_heavy=v.GetNumHeavyAtoms(),
                   n_rot=rdMolDescriptors.CalcNumRotatableBonds(v),
                   forcefield="", converged="", stereo="", sdf="", pdbqt="",
                   error="")

        molh = embed_and_minimise(v, rec)
        if molh is None:
            out.append((None, rec))
            continue

        probe = Chem.Mol(molh)
        Chem.AssignStereochemistryFrom3D(probe)
        canon_3d = Chem.MolToSmiles(Chem.RemoveHs(probe))
        rec["smiles_3d"] = canon_3d
        if canon_3d == canon_v:
            rec["stereo"] = "preserved"
        else:
            # isomericSmiles=False gives a canonical skeleton with no stereo, so
            # this tells a flipped centre apart from a different molecule.
            skel_3d = Chem.MolToSmiles(Chem.RemoveHs(probe), isomericSmiles=False)
            skel_v = Chem.MolToSmiles(v, isomericSmiles=False)
            if skel_3d == skel_v:
                rec["stereo"] = "CHANGED"
                rec["error"] = ("a specified stereocentre flipped during "
                                "embedding")
            else:
                rec["stereo"] = "CONNECTIVITY CHANGED"
                rec["error"] = "the 3D molecule is not the input molecule"
        out.append((molh, rec))
    return out


def write_manifest(recs):
    with open(MANIFEST, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLS, extrasaction="ignore")
        w.writeheader()
        for r in recs:
            w.writerow(r)


def main():
    if not os.path.exists(NOVEL_CSV):
        sys.exit("STOP: %s not found (abs %s)"
                 % (NOVEL_CSV, os.path.abspath(NOVEL_CSV)))
    os.makedirs(LIG_DIR, exist_ok=True)
    os.makedirs("results", exist_ok=True)
    print("  input: %s  (READ ONLY)" % NOVEL_CSV)

    with open(NOVEL_CSV, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    print("  compounds read                     %5d" % len(rows))
    if len(rows) != EXPECTED_N:
        sys.exit("STOP: expected %d compounds, read %d. A short read is a bug, "
                 "not a smaller experiment." % (EXPECTED_N, len(rows)))

    # ---- phase A: build and check every variant before preparing any -----
    mols, recs = {}, []
    for row in rows:
        for molh, rec in build_variants(row[LABEL_COL], row[SMILES_COL]):
            recs.append(rec)
            if molh is not None:
                mols[rec["safe"]] = molh

    names = [r["safe"] for r in recs]
    if len(set(names)) != len(names):
        dupes = sorted(set(n for n in names if names.count(n) > 1))
        sys.exit("STOP: safe_name collision: %s" % dupes)

    enumerated = sorted(set(r["label"] for r in recs if r["n_unspecified"]))
    print("  ligand variants built              %5d" % len(recs))
    if enumerated:
        print("  stereocentre left open by the supplied SMILES, so both isomers"
              " are docked:")
        for lab in enumerated:
            tags = [r["variant"] for r in recs if r["label"] == lab]
            print("    %-24s %s" % (lab, ", ".join(tags)))
    n_mmff = sum(1 for r in recs if r["forcefield"].endswith(MMFF_VARIANT))
    n_uff = sum(1 for r in recs if "UFF" in r["forcefield"])
    print("  force field: %s %d, UFF fallback %d" % (MMFF_VARIANT, n_mmff, n_uff))
    n_ok = sum(1 for r in recs if r["stereo"] == "preserved")
    print("  stereo preserved through embedding %5d of %d" % (n_ok, len(recs)))
    nonconv = [r["label"] for r in recs if r["converged"].startswith("NO")]
    if nonconv:
        print("  NOT converged in %d iters: %s" % (MAX_ITERS, ", ".join(nonconv)))

    failed = [r for r in recs if r["error"]]
    if failed:
        print("\n  FAILURES, nothing was prepared:")
        for r in failed:
            print("    %-24s %s" % (r["label"], r["error"]))
        write_manifest(recs)
        sys.exit("STOP: %d variants failed. This script will not prepare a "
                 "subset. The manifest at %s says which and why."
                 % (len(failed), MANIFEST))

    # ---- phase B: SDF then Meeko, for every variant ----------------------
    t0 = time.time()
    n_sdf = n_pdbqt = 0
    for r in recs:
        sdf = os.path.join(LIG_DIR, r["safe"] + ".sdf")
        pdbqt = os.path.join(LIG_DIR, r["safe"] + ".pdbqt")
        molh = mols[r["safe"]]
        molh.SetProp("_Name", "%s [%s]" % (r["label"], r["variant"]))
        w = Chem.SDWriter(sdf)
        w.write(molh)
        w.close()
        n_sdf += 1

        # The same CLI that prepared the validated crystal ligand.
        p = subprocess.run(["mk_prepare_ligand", "-i", sdf, "-o", pdbqt],
                           capture_output=True, text=True, timeout=300)
        if (p.returncode != 0 or not os.path.exists(pdbqt)
                or os.path.getsize(pdbqt) == 0):
            print(p.stdout)
            print(p.stderr, file=sys.stderr)
            sys.exit("STOP: mk_prepare_ligand failed on %s [%s]"
                     % (r["label"], r["variant"]))
        n_pdbqt += 1
        r["sdf"] = sdf
        r["pdbqt"] = pdbqt

    print("  SDF written                        %5d" % n_sdf)
    print("  pdbqt written                      %5d   (%.1f s)"
          % (n_pdbqt, time.time() - t0))
    if n_pdbqt != len(recs):
        sys.exit("STOP: %d pdbqt files, expected %d" % (n_pdbqt, len(recs)))

    write_manifest(recs)
    print("    -> %s" % MANIFEST)
    rot = sorted((r["n_rot"], r["label"]) for r in recs)
    print("  rotatable bonds: min %d (%s), max %d (%s); crystal ligand 7YS has 4"
          % (rot[0][0], rot[0][1], rot[-1][0], rot[-1][1]))
    print("  ALL %d VARIANTS OF %d COMPOUNDS PREPARED" % (len(recs), EXPECTED_N))
    return 0


if __name__ == "__main__":
    sys.exit(main())
