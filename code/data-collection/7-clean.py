"""Standardizes the pooled set: salts off, interference filters, re-dedup.

Per molecule: strip salts and counterions, keeping the last fragment rather
than emptying the record; where a multi-fragment mixture survives, keep the
largest organic fragment; drop pan-assay interference matches; re-canonicalize.
Salt removal can merge two rows into one structure, so the median
deduplication runs again afterwards.

The value and metadata columns are detected from the schema, so this runs
unchanged on either master.

Writes axl_master_isomeric_clean.csv, the locked 3,320-compound master.
"""
import os
import pandas as pd
from rdkit import Chem
from rdkit.Chem import SaltRemover, FilterCatalog
from rdkit import RDLogger
from curation_log import clog, reset_stage
RDLogger.DisableLog("rdApp.*")

DATASETS = [
    ("axl_master_isomeric_dataset.csv", "axl_master_isomeric_clean.csv"),
    ("axl_master_pchembl_dataset.csv",  "axl_master_pchembl_clean.csv"),
]
NUM_COLS = ["IC50_nM", "pIC50", "pchembl_value"]
STR_COLS = ["Activity_Type", "Source"]

_remover = SaltRemover.SaltRemover()
_p = FilterCatalog.FilterCatalogParams()
_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_catalog = FilterCatalog.FilterCatalog(_p)


def largest_fragment(mol):
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    return mol if len(frags) <= 1 else max(frags, key=lambda m: m.GetNumHeavyAtoms())


def clean_one(in_path, out_path):
    df = pd.read_csv(in_path)
    stage = "Clean-" + ("pchembl" if "pchembl" in out_path else "isomeric")
    reset_stage(stage)
    smi_col = ("Canonical_Isomeric_SMILES" if "Canonical_Isomeric_SMILES" in df.columns
               else next(c for c in df.columns if "smiles" in c.lower()))
    num = [c for c in NUM_COLS if c in df.columns]
    strc = [c for c in STR_COLS if c in df.columns]
    print(f"\n=== {in_path} ===")
    print(f"  rows: {len(df)} | value cols: {num} | meta: {strc}")
    clog(stage, "rows in", len(df))

    rows, n_invalid, n_pains = [], 0, 0
    for _, r in df.iterrows():
        mol = Chem.MolFromSmiles(str(r[smi_col]))
        if mol is None:
            n_invalid += 1; continue
        mol = largest_fragment(_remover.StripMol(mol, dontRemoveEverything=True))
        if _catalog.HasMatch(mol):
            n_pains += 1; continue
        rec = {"Clean_Isomeric_SMILES": Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)}
        for c in num + strc:
            rec[c] = r[c]
        rows.append(rec)

    cleaned = pd.DataFrame(rows)
    print(f"  invalid SMILES: {n_invalid} | PAINS dropped: {n_pains} | kept: {len(cleaned)}")
    clog(stage, "drop invalid SMILES", len(df) - n_invalid, n_in=len(df))
    clog(stage, "drop PAINS", len(cleaned), n_in=len(df) - n_invalid)

    agg = {c: "median" for c in num}
    for c in strc:
        agg[c] = lambda x: " + ".join(sorted(set(map(str, x))))
    final = cleaned.groupby("Clean_Isomeric_SMILES", as_index=False).agg(agg)
    final.to_csv(out_path, index=False)
    print(f"  after post-clean dedup: {len(final)}  -> {out_path}")
    clog(stage, "post-salt re-dedup (final)", len(final), n_in=len(cleaned))


def main():
    for ip, op in DATASETS:
        clean_one(ip, op) if os.path.exists(ip) else print(f"[skip] {ip} not found")


if __name__ == "__main__":
    main()
