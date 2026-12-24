"""PubChem to exact AXL IC50 values. Third of the five source pulls.

Reads the per-gene bioactivity export for gene 558. That export has no units
column; PubChem documents its values as micromolar, so they are converted to
nanomolar unconditionally. A median magnitude is printed each run as a
diagnostic, and source_agreement_check.py tests the assumption against the
sources that do state their units.

Needs a CID-to-SMILES map, smile_map.txt with one 'CID<TAB>SMILES' per line,
because the export carries identifiers but no structures.

Writes axl_pubchem_exact.csv: Isomeric_SMILES, IC50_nM, pIC50, Source.
"""
import math
import os
import sys
import pandas as pd
from curation_log import clog, reset_stage

IN         = "pubchem_geneid_558_bioactivity_gene.csv"
SMILES_MAP = "smile_map.txt"
OUT        = "axl_pubchem_exact.csv"
ACCESSION  = "P30530"          # human AXL (UniProt)
UM_TO_NM   = 1000.0            # PubChem reports this export in uM


def main():
    df = pd.read_csv(IN, low_memory=False)
    print(f"rows: {len(df)}")
    reset_stage("PubChem")
    clog("PubChem", "raw rows", len(df))

    # 1. AXL only, IC50 only
    df = df[df["Protein_Accession"].astype(str).eq(ACCESSION)]
    df = df[df["Activity_Type"].astype(str).str.upper().eq("IC50")]
    print(f"  AXL IC50 rows:                 {len(df)}")
    clog("PubChem", "AXL + IC50", len(df))

    # 2. exact only: keep '=' and blank, drop '<' and '>'
    q = df["Activity_Qualifier"].fillna("=").astype(str).str.strip()
    df = df[q.isin(["=", ""])]
    print(f"  after dropping censored (<,>): {len(df)}")
    clog("PubChem", "exact relation (drop <,>)", len(df))

    # 3. numeric, positive
    df = df.assign(v=pd.to_numeric(df["Activity_Value"], errors="coerce"))
    df = df[df["v"] > 0].dropna(subset=["v"])

    # 3b. units are uM by definition of this export -> convert unconditionally.
    #     The median is printed only as a diagnostic; it does not gate anything.
    med = df["v"].median()
    print(f"  treating values as uM (per PubChem); IC50 median {med:g} uM ({med*1000:g} nM)")
    df["IC50_nM"] = df["v"] * UM_TO_NM

    # 4. attach SMILES via CID map
    if not os.path.exists(SMILES_MAP):
        sys.exit(f"Need {SMILES_MAP} (CID<TAB>SMILES) to resolve structures.")
    smap = pd.read_csv(SMILES_MAP, sep="\t", header=None,
                       names=["Compound_CID", "Isomeric_SMILES"])
    smap["Compound_CID"] = pd.to_numeric(smap["Compound_CID"], errors="coerce").astype("Int64")
    smap = smap.dropna(subset=["Compound_CID"]).drop_duplicates(subset=["Compound_CID"])  # one SMILES per CID
    df["Compound_CID"] = pd.to_numeric(df["Compound_CID"], errors="coerce").astype("Int64")
    df = df.merge(smap, on="Compound_CID", how="inner").dropna(subset=["Isomeric_SMILES"])
    print(f"  after CID->SMILES merge:       {len(df)}")
    clog("PubChem", "CID->SMILES merge", len(df))

    # 5. pIC50 + output
    df["pIC50"] = df["IC50_nM"].apply(lambda x: -math.log10(x * 1e-9))
    out = df[["Isomeric_SMILES", "IC50_nM", "pIC50"]].copy()
    out["Source"] = "PubChem"
    out.to_csv(OUT, index=False)
    print(f"  saved {len(out)} records ({out['Isomeric_SMILES'].nunique()} unique) -> {OUT}")
    clog("PubChem", "saved (exact file)", len(out), note=f"{out['Isomeric_SMILES'].nunique()} unique")


if __name__ == "__main__":
    main()