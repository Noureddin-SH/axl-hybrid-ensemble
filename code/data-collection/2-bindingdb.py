"""BindingDB to exact AXL IC50 values. Second of the five source pulls.

Keeps only rows whose primary target chain is human AXL, UniProt P30530: the
per-target download also carries TYRO3 and multi-kinase panel rows. Censored
values are dropped. The delimiter is sniffed, because BindingDB ships TSV and
the download is sometimes saved with a.csv extension, and skipped rows are
reported rather than swallowed.

No deduplication here; that happens once in 6-combine.py.

Reads BindingDB_AXL.csv, writes axl_bindingdb_exact.csv.
"""
import math
import pandas as pd
from curation_log import clog, reset_stage

IN  = "BindingDB_AXL.csv"
OUT = "axl_bindingdb_exact.csv"
SMILES_COL = "Ligand SMILES"
IC50_COL   = "IC50 (nM)"          # BindingDB reports this column already in nM
ACCESSION  = "P30530"             # human AXL (UniProt)


def main():
    with open(IN, encoding="utf-8", errors="replace") as fh:
        data_lines = sum(1 for _ in fh) - 1
    df = pd.read_csv(IN, sep=None, engine="python", on_bad_lines="skip")
    print(f"  data lines: {data_lines} | parsed rows: {len(df)} "
          f"(skipped {data_lines - len(df)}) | columns: {df.shape[1]}")
    reset_stage("BindingDB")
    clog("BindingDB", "parsed rows", len(df), n_in=data_lines, note="skipped unparsable lines")

    # AXL-only: keep rows whose PRIMARY target chain is human AXL (P30530).
    ucol = next((c for c in df.columns
                 if "uniprot" in c.lower() and "primary id of target chain 1" in c.lower()), None)
    if ucol:
        n = len(df)
        df = df[df[ucol].astype(str).str.strip().eq(ACCESSION)]
        print(f"  AXL-only (P30530 primary target):        {len(df)}  (-{n-len(df)})")
        clog("BindingDB", "AXL-only (P30530)", len(df), n_in=n)
    else:
        print("  [warn] UniProt Chain-1 column not found; AXL target filter skipped")

    df = (df[[SMILES_COL, IC50_COL]]
          .rename(columns={SMILES_COL: "Isomeric_SMILES", IC50_COL: "raw"})
          .dropna(subset=["Isomeric_SMILES", "raw"]))
    n = len(df)

    s = df["raw"].astype(str).str.strip()
    keep = ~s.str.contains(r"[<>]")
    df, s = df[keep], s[keep]
    print(f"  after dropping censored (<,>):            {len(df)}  (-{n-len(df)})")
    clog("BindingDB", "exact relation (drop <,>)", len(df), n_in=n)
    s = s.str.replace("=", "", regex=False).str.strip()

    n = len(df)
    df["IC50_nM"] = pd.to_numeric(s, errors="coerce").values
    df = df[(df["IC50_nM"].notna()) & (df["IC50_nM"] > 0)]
    print(f"  after numeric coercion (>0 nM):           {len(df)}  (-{n-len(df)})")
    clog("BindingDB", "numeric coercion (>0 nM)", len(df), n_in=n)

    df["pIC50"] = df["IC50_nM"].apply(lambda x: -math.log10(x * 1e-9))
    out = df[["Isomeric_SMILES", "IC50_nM", "pIC50"]].copy()
    out["Source"] = "BindingDB"
    out.to_csv(OUT, index=False)
    print(f"  saved {len(out)} records ({out['Isomeric_SMILES'].nunique()} unique) -> {OUT}")
    clog("BindingDB", "saved (exact file)", len(out), note=f"{out['Isomeric_SMILES'].nunique()} unique")


if __name__ == "__main__":
    main()