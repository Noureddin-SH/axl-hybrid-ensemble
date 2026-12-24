"""35_candidate_leak_check.py  --  vet a candidate compound table before it
goes anywhere near the external validation set.

  cd code/novel-compound-scoring
  conda activate drug_discovery
  python 35_candidate_leak_check.py <file.csv> [--smiles-col NAME] [--ic50-col NAME]

WHY THIS EXISTS. Adding a published compound to the external set is only safe
if the compound is absent from everything the model has ever trained on. A
compound that is in the training data and also in the set used to measure
generalization makes that measurement meaningless, and the failure is silent:
nothing errors, the numbers simply come out better than they should.

WHAT IT CHECKS, and it is deliberately stricter than an equality test on the
SMILES string:

  flat canonical SMILES   stereochemistry stripped, so the master holding one
                          enantiomer and the paper reporting the racemate is
                          still caught. This is not hypothetical: every one of
                          the 32 scored compounds in the AB801 paper is in the
                          master, and most are caught only this way.
  InChIKey skeleton       the first block, so a tautomer pair is caught.
                          33_external_set_build.py records AB801 itself as a
                          case where the master holds one NH tautomer of a
                          7-azaindazole and ChEMBL holds the other.

Three reference sets are checked, because a leak into any one of them is fatal:
the locked 3,320-compound master, the expanded 3,797-compound master that the
reported configurations train on, and the 74 compounds already in the external
set (a duplicate there is not a leak but it is still an error).

The script writes nothing. It prints a verdict and exits non-zero if anything
overlaps, so it can gate a pipeline.
"""
import argparse
import csv
import math
import os
import sys

from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))

REFERENCES = [
    ("locked 3,320 master",
     os.path.join(HERE, "axl_master_isomeric_clean.csv")),
    ("expanded 3,797 master",
     os.path.join(REPO, "code", "data-expansion", "axl_master_expanded.csv")),
    ("external set already built",
     os.path.join(HERE, "external_axl_combined_scored.csv")),
]


def read_rows(path):
    """CSV reader that tolerates the cp1252 bytes publishers put in headers."""
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path, encoding=enc) as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise SystemExit("cannot decode %s as utf-8, cp1252 or latin-1" % path)


def pick(fieldnames, explicit, needle):
    if explicit:
        if explicit not in fieldnames:
            raise SystemExit("column %r not in %s" % (explicit, fieldnames))
        return explicit
    hit = [c for c in fieldnames if needle in c.lower()]
    if not hit:
        raise SystemExit("no column matching %r in %s" % (needle, fieldnames))
    return hit[0]


def fingerprints(smiles):
    """(flat canonical SMILES, InChIKey first block); either may be None."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None, None
    flat = Chem.MolToSmiles(mol, isomericSmiles=False)
    try:
        skeleton = inchi.MolToInchiKey(mol).split("-")[0]
    except Exception:
        skeleton = None
    return flat, skeleton


def build_index(path):
    rows = read_rows(path)
    col = pick(list(rows[0]), None, "smiles")
    flats, skeletons = set(), set()
    for row in rows:
        flat, skeleton = fingerprints(row[col])
        if flat:
            flats.add(flat)
        if skeleton:
            skeletons.add(skeleton)
    return flats, skeletons, len(rows), col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates")
    ap.add_argument("--smiles-col", default=None)
    ap.add_argument("--ic50-col", default=None,
                    help="IC50 column. Values in molar unless --nanomolar.")
    ap.add_argument("--nanomolar", action="store_true",
                    help="the IC50 column is in nM, not M")
    args = ap.parse_args()

    print("REFERENCE SETS")
    index = []
    for name, path in REFERENCES:
        if not os.path.exists(path):
            raise SystemExit("missing reference set: %s" % path)
        flats, skeletons, n, col = build_index(path)
        index.append((name, flats, skeletons))
        print("  %-28s %5d rows -> %5d flat, %5d skeleton   [%s]"
              % (name, n, len(flats), len(skeletons), col))

    rows = read_rows(args.candidates)
    smi_col = pick(list(rows[0]), args.smiles_col, "smiles")
    ic_col = pick(list(rows[0]), args.ic50_col, "ic50") if (
        args.ic50_col or any("ic50" in c.lower() for c in rows[0])) else None
    id_col = next((c for c in rows[0] if c.lower() in
                   ("compound", "id", "name", "label")), None)

    print("\nCANDIDATES  %s" % os.path.basename(args.candidates))
    print("  %d rows   SMILES column [%s]   IC50 column [%s]"
          % (len(rows), smi_col, ic_col or "none"))

    unseen, overlaps, unparseable, no_value = [], [], [], []
    for i, row in enumerate(rows):
        label = row.get(id_col) if id_col else str(i + 1)
        flat, skeleton = fingerprints(row[smi_col])
        if flat is None:
            unparseable.append(label)
            continue
        value = (row.get(ic_col) or "").strip() if ic_col else ""
        if ic_col and not value:
            no_value.append(label)
            continue
        where = [name for name, flats, skeletons in index
                 if flat in flats or (skeleton and skeleton in skeletons)]
        if where:
            overlaps.append((label, where))
        else:
            unseen.append((label, value))

    print("\nVERDICT")
    print("  unparseable structures      %3d  %s"
          % (len(unparseable), unparseable[:10]))
    if ic_col:
        print("  no IC50 reported            %3d  %s"
              % (len(no_value), no_value[:10]))
    print("  ALREADY SEEN (do not add)   %3d" % len(overlaps))
    for label, where in overlaps[:40]:
        print("      %-12s in %s" % (label, ", ".join(where)))
    if len(overlaps) > 40:
        print("      ... and %d more" % (len(overlaps) - 40))
    print("  USABLE AND UNSEEN           %3d" % len(unseen))

    if unseen and ic_col:
        scale = 1e-9 if args.nanomolar else 1.0
        pic50 = []
        for label, value in unseen:
            try:
                molar = float(value) * scale
                if molar > 0:
                    pic50.append(-math.log10(molar))
            except ValueError:
                pass
        if pic50:
            pic50.sort()
            print("      pIC50 %.2f to %.2f, median %.2f"
                  % (pic50[0], pic50[-1], pic50[len(pic50) // 2]))
    if unseen:
        print("      %s" % ", ".join(label for label, _ in unseen[:40]))

    print("\n%s" % ("NOTHING LEAKS. The unseen rows above may be added."
                    if not overlaps else
                    "LEAK. Remove the overlapping rows before adding any of this."))
    return 1 if overlaps else 0


if __name__ == "__main__":
    sys.exit(main())
