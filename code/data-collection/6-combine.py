"""Pools the five source files into one deduplicated set. Run after 1 to 5.

Reads every axl_*_exact.csv present, canonicalizes the structures in RDKit
keeping stereochemistry, and reports each source's raw and net-new
contribution, which is where the retrieval-coverage figures come from.

Deduplication happens once, here, by canonical structure, taking the median
across all measurements of a compound rather than a median of per-source
medians.

Writes axl_master_isomeric_dataset.csv, which 7-clean.py then standardizes.
"""
import os
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
from curation_log import clog, reset_stage
RDLogger.DisableLog("rdApp.*")

SOURCES = [
    "axl_chembl_exact.csv",
    "axl_bindingdb_exact.csv",
    "axl_pubchem_exact.csv",
    "axl_papyrus_exact.csv",
    "axl_gtopdb_exact.csv",
]
OUT = "axl_master_isomeric_dataset.csv"


def canonical(smi):
    m = Chem.MolFromSmiles(str(smi))
    return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True) if m else None


def main():
    frames = []
    reset_stage("Combine")
    for f in SOURCES:
        if not os.path.exists(f):
            print(f"  [skip] {f} not found"); continue
        d = pd.read_csv(f)
        smi_col = "Isomeric_SMILES" if "Isomeric_SMILES" in d.columns else d.columns[0]
        d = d.rename(columns={smi_col: "Isomeric_SMILES"})[
            ["Isomeric_SMILES", "IC50_nM", "pIC50", "Source"]]
        print(f"  loaded {f}: {len(d)} records")
        clog("Combine", "raw: " + f.replace("axl_", "").replace("_exact.csv", ""), len(d))
        frames.append(d)
    if not frames:
        raise SystemExit("No source files found. Run the collection scripts (1-5) first.")

    df = pd.concat(frames, ignore_index=True).dropna(subset=["Isomeric_SMILES", "pIC50"])

    df["Canonical_Isomeric_SMILES"] = df["Isomeric_SMILES"].apply(canonical)
    bad = df["Canonical_Isomeric_SMILES"].isna().sum()
    df = df.dropna(subset=["Canonical_Isomeric_SMILES"])
    print(f"\n  total parsed records: {len(df)}  (dropped {bad} unparseable SMILES)")
    clog("Combine", "pooled & parsed", len(df), n_in=len(df) + bad, note=f"-{bad} unparseable")

    # per-source unique + net-new (structures found in that source ONLY)
    by_struct = df.groupby("Canonical_Isomeric_SMILES")["Source"].agg(lambda s: frozenset(s))
    print("\n  per-source contribution:")
    for src in sorted(df["Source"].unique()):
        uniq = df.loc[df["Source"] == src, "Canonical_Isomeric_SMILES"].nunique()
        netnew = int((by_struct == frozenset({src})).sum())
        print(f"    {src:12s} unique: {uniq:6d}  |  net-new (only here): {netnew:6d}")
        clog("Combine", "net-new: " + src, netnew, note=f"{uniq} unique")

    # single median dedup across ALL measurements per structure
    master = df.groupby("Canonical_Isomeric_SMILES", as_index=False).agg(
        IC50_nM=("IC50_nM", "median"),
        pIC50=("pIC50", "median"),
        Source=("Source", lambda x: " + ".join(sorted(set(x)))),
    )
    master.to_csv(OUT, index=False)
    print(f"\n  master set: {len(master)} unique structures -> {OUT}")
    clog("Combine", "master (median dedup)", len(master))


if __name__ == "__main__":
    main()
