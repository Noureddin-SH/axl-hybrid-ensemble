"""ChEMBL to exact AXL IC50 values. First of the five source pulls.

Keeps only human AXL and only exact relations, since a censored record maps to
no point value. Records ChEMBL has flagged for quality are dropped, and units
are converted to nanomolar explicitly rather than by discarding whatever is not
already in them.

No deduplication here. One row per measurement; 6-combine.py deduplicates once,
across all five sources.

Writes axl_chembl_exact.csv: Isomeric_SMILES, IC50_nM, pIC50, Source.
"""
import math
import pandas as pd
from chembl_webresource_client.new_client import new_client
from curation_log import clog, reset_stage

AXL_TARGET = "CHEMBL4895"          # human Tyrosine-protein kinase receptor UFO (AXL), single protein
OUT = "axl_chembl_exact.csv"

# IC50 unit -> nM factor. Anything not listed is dropped, never assumed.
UNIT_TO_NM = {"nm": 1.0, "um": 1e3, "µm": 1e3, "μm": 1e3,
              "mm": 1e6, "m": 1e9, "pm": 1e-3}


def to_nm(value, unit):
    if pd.isna(value) or pd.isna(unit):
        return None
    factor = UNIT_TO_NM.get(str(unit).strip().lower())
    if factor is None:
        return None
    try:
        v = float(value) * factor
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def is_flagged(comment):
    if pd.isna(comment):
        return False
    c = str(comment).lower()
    return any(k in c for k in ("error", "outside", "non standard", "missing"))


def main():
    print(f"Querying ChEMBL for IC50 against {AXL_TARGET} ...")
    reset_stage("ChEMBL")
    cols = ["molecule_chembl_id", "canonical_smiles", "standard_value",
            "standard_units", "standard_relation", "data_validity_comment"]
    res = (new_client.activity
           .filter(target_chembl_id=AXL_TARGET, standard_type="IC50")
           .only(cols))
    df = pd.DataFrame(list(res))
    n = len(df)
    print(f"  raw IC50 records:                         {n}")
    clog("ChEMBL", "raw IC50 records", n)

    # 1. exact only (ChEMBL leaves standard_relation blank for exact values)
    rel = df["standard_relation"].fillna("=").astype(str).str.strip()
    df = df[rel.isin(["=", ""])]
    print(f"  after dropping censored (<,>,>=,<=,~):    {len(df)}  (-{n-len(df)})")
    clog("ChEMBL", "exact relation (=)", len(df), n_in=n)

    # 2. drop ChEMBL quality flags
    n = len(df)
    df = df[~df["data_validity_comment"].apply(is_flagged)]
    print(f"  after dropping data_validity flags:       {len(df)}  (-{n-len(df)})")
    clog("ChEMBL", "drop ChEMBL quality flags", len(df), n_in=n)

    # 3. need structure + value
    df = df.dropna(subset=["canonical_smiles", "standard_value"])

    # 4. explicit unit conversion to nM
    n = len(df)
    df["IC50_nM"] = [to_nm(v, u) for v, u in zip(df["standard_value"], df["standard_units"])]
    df = df.dropna(subset=["IC50_nM"])
    print(f"  after unit conversion to nM:              {len(df)}  (-{n-len(df)})")
    clog("ChEMBL", "unit conversion -> nM", len(df), n_in=n)

    # 5. pIC50
    df["pIC50"] = df["IC50_nM"].apply(lambda x: -math.log10(x * 1e-9))

    out = (df[["canonical_smiles", "IC50_nM", "pIC50"]]
           .rename(columns={"canonical_smiles": "Isomeric_SMILES"}))
    out["Source"] = "ChEMBL"
    out.to_csv(OUT, index=False)
    print(f"  saved {len(out)} records ({out['Isomeric_SMILES'].nunique()} unique structures) -> {OUT}")
    clog("ChEMBL", "saved (exact file)", len(out), note=f"{out['Isomeric_SMILES'].nunique()} unique")


if __name__ == "__main__":
    main()
