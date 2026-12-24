"""Guide to PHARMACOLOGY to AXL IC50 values. Last of the five source pulls.

Download interactions.csv and ligands.csv from
https://www.guidetopharmacology.org/download.jsp first.

Keeps human AXL IC50 interactions with an exact relation, takes the affinity in
nanomolar from the median affinity column and falls back to the pIC50 column
where that is blank, then attaches structures from ligands.csv.

Writes axl_gtopdb_exact.csv: Isomeric_SMILES, IC50_nM, pIC50, Source.
"""
import math
import pandas as pd
from curation_log import clog, reset_stage

INTERACTIONS = "interactions.csv"
LIGANDS      = "ligands.csv"
OUT          = "axl_gtopdb_exact.csv"
ACCESSION    = "P30530"


def read_gtopdb(path):
    df = pd.read_csv(path, low_memory=False)
    if not any(("uniprot" in c.lower()) or ("smiles" in c.lower()) for c in df.columns):
        df = pd.read_csv(path, skiprows=1, low_memory=False)   # skip a banner line if present
    return df


def find(cols, *cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    raise SystemExit(f"none of {cands} found in {list(cols)}")


def main():
    inter = read_gtopdb(INTERACTIONS)
    lig   = read_gtopdb(LIGANDS)

    tcol  = find(inter.columns, "Target UniProt ID", "target_uniprot")
    typ   = find(inter.columns, "Original Affinity Units", "Affinity Units")
    rel   = find(inter.columns, "Original Affinity Relation")
    nmcol = find(inter.columns, "Original Affinity Median nm")
    pxcol = find(inter.columns, "Affinity Median")
    lid   = find(inter.columns, "Ligand ID")

    axl = inter[inter[tcol].astype(str).str.contains(ACCESSION, na=False)].copy()
    axl = axl[axl[typ].astype(str).str.upper().str.strip().eq("IC50")]
    print(f"  AXL IC50 interactions: {len(axl)}")
    reset_stage("GtoPdb")
    clog("GtoPdb", "AXL IC50 interactions", len(axl))

    relation = axl[rel].fillna("=").astype(str).str.strip()
    axl = axl[relation.isin(["=", ""])]
    print(f"  after dropping censored (<,>): {len(axl)}")
    clog("GtoPdb", "exact relation (drop <,>)", len(axl))

    # value: prefer the direct nM column; fall back to pIC50 -> nM
    nm = pd.to_numeric(axl[nmcol], errors="coerce")
    px = pd.to_numeric(axl[pxcol], errors="coerce")
    axl["IC50_nM"] = nm.fillna(10 ** (9 - px))
    axl = axl[axl["IC50_nM"] > 0]

    lkey = find(lig.columns, "Ligand ID")
    lsmi = find(lig.columns, "SMILES")
    axl = axl.merge(lig[[lkey, lsmi]], left_on=lid, right_on=lkey, how="left")

    out = pd.DataFrame({"Isomeric_SMILES": axl[lsmi], "IC50_nM": axl["IC50_nM"]}) \
            .dropna(subset=["Isomeric_SMILES", "IC50_nM"])
    out["pIC50"] = out["IC50_nM"].apply(lambda x: -math.log10(x * 1e-9))
    out["Source"] = "GtoPdb"
    out = out[["Isomeric_SMILES", "IC50_nM", "pIC50", "Source"]]
    out.to_csv(OUT, index=False)
    print(f"  saved {len(out)} records ({out['Isomeric_SMILES'].nunique()} unique) -> {OUT}")
    clog("GtoPdb", "saved (exact file)", len(out), note=f"{out['Isomeric_SMILES'].nunique()} unique")


if __name__ == "__main__":
    main()