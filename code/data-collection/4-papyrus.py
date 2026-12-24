"""Papyrus to AXL IC50 values. Fourth of the five source pulls.

Papyrus already integrates ChEMBL, ExCAPE-DB and several curated sets. Only the
bioactivity table of the high-quality Papyrus++ subset is pulled, filtered to
human AXL and IC50.

Needs papyrus-scripts, tested against 2.1.3.

The download passes descriptors=None, so it fetches the bioactivity table alone
and not Papyrus's precomputed descriptor files, which run to about 13.6 GB and
are not used here. The stereochemistry-resolved set is requested so the SMILES
are isomeric and match the other four sources.

Writes axl_papyrus_exact.csv: Isomeric_SMILES, IC50_nM, pIC50, Source.
"""
import pandas as pd
from papyrus_scripts import PapyrusDataset, download_papyrus
from curation_log import clog, reset_stage

ACCESSION = "P30530"
OUT = "axl_papyrus_exact.csv"


def main():
    # Fetch bioactivities ONLY (no descriptors, no structures, Papyrus++ subset).
    download_papyrus(version="latest", only_pp=False, nostereo=False, stereo=True,
                     structures=False, descriptors=None, progress=True)

    ds = PapyrusDataset(version="latest", plusplus=False, is3d=True,
                        chunksize=1_000_000, download_progress=True)
    df = (ds.keep_accession(ACCESSION)
            .keep_quality("high")
            .keep_activity_type("ic50")
            .to_dataframe(progress=True))

    print(f"Papyrus AXL IC50 rows: {len(df)}")
    reset_stage("Papyrus")
    clog("Papyrus", "AXL IC50 (high quality)", len(df))
    if df.empty:
        print("Nothing returned - check the download completed and the accession.")
        return
    print("available columns:", list(df.columns))

    val = next((c for c in ("pchembl_value_Median", "pchembl_value_Mean", "pchembl_value")
                if c in df.columns), None)
    smi = "SMILES" if "SMILES" in df.columns else next(c for c in df.columns if "smiles" in c.lower())
    if val is None:
        raise SystemExit(f"No pchembl value column in {list(df.columns)}")

    out = (df[[smi, val]]
           .rename(columns={smi: "Isomeric_SMILES", val: "pIC50"})
           .dropna(subset=["Isomeric_SMILES", "pIC50"]))
    out["IC50_nM"] = 10 ** (9 - out["pIC50"])
    out["Source"] = "Papyrus"
    out = out[["Isomeric_SMILES", "IC50_nM", "pIC50", "Source"]]
    out.to_csv(OUT, index=False)
    print(f"saved {len(out)} records ({out['Isomeric_SMILES'].nunique()} unique) -> {OUT}")
    clog("Papyrus", "saved (exact file)", len(out), note=f"{out['Isomeric_SMILES'].nunique()} unique")


if __name__ == "__main__":
    main()