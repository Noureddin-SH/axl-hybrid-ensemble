"""
21_br_prepare.py  --  put the Br series into the novel-compound file format

`Book1-Br Series-MSN.csv` arrived with two columns, `Compound` and
`Smiles`. Every script in the novel-compound chain (14, 18, 19, 20) reads the
three columns named in `tam_config`, from a UTF-8-BOM file. This converts it,
and writes a second file that appends the Br series to the corrected 32 so the
whole set can be scored in one pass and ranked against each other.

  Run:  python -u 21_br_prepare.py        (CPU, seconds)

Writes two NEW files and modifies nothing:

  Novel_compounds_br.csv             12 rows, the Br series alone
  Novel_compounds_corrected_br.csv   44 rows, the corrected 32 then the Br 12


THE CANONICALISATION CONVENTION, AND WHY SALT STRIPPING IS NOT APPLIED
-----------------------------------------------------------------------
`Isomeric Canonical SMILES` in the existing novel files is produced by the bare
call in `6-combine.py:33`:

    Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=True, canonical=True)

NOT by `7-clean.py:60`. That one additionally strips salts and applies a PAINS
filter, and it is for the master dataset only. Running it here would risk
deleting a compound from a deliverable the chemists are waiting on, which is why
the project notes records salt stripping as a measured no-op that
must not be added to this path.

This script checks rather than assumes: it counts multi-fragment SMILES, and if
any Br compound were a salt it stops and says so instead of quietly stripping.
Measured: 0 of 12 are multi-fragment, so the question is moot for
this set.


WHAT IS CHECKED BEFORE A FILE IS WRITTEN
----------------------------------------
1. Every SMILES parses.
2. No multi-fragment (salt or mixture) inputs.
3. Canonicalization is idempotent: re-canonicalizing the output reproduces it.
4. No duplicates inside the Br set, by canonical SMILES and by InChIKey.
5. No overlap with the corrected 32, or with either master, by InChIKey.
6. The 32 corrected rows are copied through byte-identically.
"""
import tam_config as cfg

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

SRC = "Book1-Br Series-MSN.csv"
CORRECTED = "Novel_compounds_corrected.csv"
OUT_BR = "Novel_compounds_br.csv"
OUT_ALL = "Novel_compounds_corrected_br.csv"

AXL_PIC50 = "axl_master_isomeric_clean.csv"
AXL_PCHEMBL = "axl_master_pchembl_clean.csv"

COLS = [cfg.NOVEL_LABEL_COL, cfg.NOVEL_OBT_COL, cfg.NOVEL_ISO_COL]


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def log_count(stage, n_before, n_after):
    dropped = n_before - n_after
    flag = "" if dropped == 0 else "   <-- DROPPED %d" % dropped
    print("  %-46s %5d -> %5d%s" % (stage, n_before, n_after, flag))


def canonical(smi):
    """The 6-combine.py:33 convention. No salt stripping, no PAINS filter."""
    m = Chem.MolFromSmiles(str(smi))
    return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True) if m else None


def main():
    header(f"Reading {SRC}")
    src = pd.read_csv(SRC)
    print(f"  {len(src)} rows, columns {src.columns.tolist()}")

    header("Checks")
    bad = [str(l) for l, s in zip(src.Compound, src.Smiles)
           if Chem.MolFromSmiles(str(s)) is None]
    log_count("SMILES that parse", len(src), len(src) - len(bad))
    if bad:
        raise SystemExit(f"unparseable SMILES: {bad}")

    salts = [str(l) for l, s in zip(src.Compound, src.Smiles) if "." in str(s)]
    print(f"  multi-fragment (salt or mixture) inputs: {len(salts)}")
    if salts:
        raise SystemExit(
            f"{len(salts)} multi-fragment SMILES: {salts}. Salt stripping is "
            f"deliberately NOT applied on this path (see the docstring); "
            f"decide with the chemistry side before proceeding.")

    can = [canonical(s) for s in src.Smiles]
    again = [canonical(c) for c in can]
    n_stable = sum(1 for a, b in zip(can, again) if a == b)
    print(f"  canonicalization idempotent: {n_stable} of {len(can)}")
    if n_stable != len(can):
        raise SystemExit("canonicalization is not idempotent; investigate")

    n_changed = sum(1 for a, b in zip(src.Smiles, can) if str(a) != b)
    print(f"  strings changed by canonicalization: {n_changed} of {len(can)} "
          f"(expected: the input is not canonical, the features are unaffected)")

    ik = [Chem.MolToInchiKey(Chem.MolFromSmiles(c)) for c in can]
    print(f"  unique canonical SMILES: {len(set(can))} of {len(can)}")
    print(f"  unique InChIKeys:        {len(set(ik))} of {len(ik)}")
    if len(set(ik)) != len(ik):
        raise SystemExit("duplicate compounds inside the Br set")

    old = pd.read_csv(CORRECTED, encoding="utf-8-sig")
    old_ik = {Chem.MolToInchiKey(Chem.MolFromSmiles(s))
              for s in old[cfg.NOVEL_ISO_COL]}
    overlap = sorted(set(ik) & old_ik)
    print(f"  overlap with the corrected {len(old)}: {len(overlap)}")
    if overlap:
        raise SystemExit(f"Br compounds already in the scored set: {overlap}")

    for master in (AXL_PIC50, AXL_PCHEMBL):
        m = pd.read_csv(master)
        seen = set()
        for s in m["Clean_Isomeric_SMILES"]:
            mol = Chem.MolFromSmiles(str(s))
            if mol is not None:
                seen.add(Chem.MolToInchiKey(mol))
        hit = sorted(set(ik) & seen)
        print(f"  overlap with {master}: {len(hit)}")
        if hit:
            raise SystemExit(
                f"a Br compound is already in {master}: {hit}. It is then not "
                f"a novel compound and scoring it is not external validation.")

    header(f"Writing {OUT_BR}")
    br = pd.DataFrame({COLS[0]: src.Compound.astype(str),
                       COLS[1]: src.Smiles.astype(str),
                       COLS[2]: can})
    # utf-8-sig: the existing novel files carry a BOM and are read back with
    # encoding="utf-8-sig". Writing without it would still load, but the two
    # files would differ in a way nothing documents.
    br.to_csv(OUT_BR, index=False, encoding="utf-8-sig")
    print(f"  {len(br)} rows, columns {COLS}")

    header(f"Writing {OUT_ALL}")
    both = pd.concat([old[COLS], br[COLS]], ignore_index=True)
    log_count("corrected + Br", len(old) + len(br), len(both))
    both.to_csv(OUT_ALL, index=False, encoding="utf-8-sig")

    check = pd.read_csv(OUT_ALL, encoding="utf-8-sig")
    same = (check[COLS].head(len(old)).reset_index(drop=True)
            .equals(old[COLS].reset_index(drop=True)))
    print(f"  first {len(old)} rows identical to {CORRECTED}: {same}")
    if not same:
        raise SystemExit("the corrected rows changed on the way through")
    print(f"  series labels: "
          f"{check[COLS[0]].map(cfg.series_of).value_counts().to_dict()}")
    print(f"\n  wrote {OUT_BR} and {OUT_ALL}")


if __name__ == "__main__":
    main()
