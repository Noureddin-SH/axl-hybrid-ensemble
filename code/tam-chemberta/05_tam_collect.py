"""
05_tam_collect.py  --  phase 2, step 1: collect TAM-family bioactivity

AXL is one of three TAM-family receptor tyrosine kinases. The other two, MER
(MERTK) and TYRO3, share chemistry with it, so their inhibitors are a plausible
source of scaffolds the AXL-only master lacks.

Sources. The AXL master was built from five: ChEMBL, BindingDB, PubChem,
Papyrus and Guide to Pharmacology. Only three of those can be reproduced for new
targets on this machine:

  ChEMBL   yes, web API, target id is the only thing that changes
  Papyrus  yes, the 3D/stereo set is already downloaded locally
  GtoPdb   yes, the local dump is the full 2026.1 release, not an AXL extract
  BindingDB  NO, needs a per-target download that is not present
  PubChem    NO, needs a per-gene bioactivity export that is not present

Missing two sources weakens the count but not the gate: gate 2 asks whether TAM
chemistry contains anything closer to B1-B8 than the AXL master does, and a
partial TAM set can answer that. If three sources yield nothing closer, the two
missing ones are very unlikely to.

AXL is pulled too, purely as a CONTROL. It is not added to any master here (the
AXL master is locked). Its ChEMBL row count is compared against the existing
`axl_chembl_pchembl.csv` to confirm this collection code behaves like the
original pipeline.

Output: tam_{chembl,papyrus,gtopdb}_pchembl.csv
        [Isomeric_SMILES, pchembl_value, Activity_Type, Source, Target]

  Run:  python 05_tam_collect.py
"""
import tam_config as cfg

import os
import numpy as np
import pandas as pd

# Resolved from the ChEMBL API by UniProt accession, SINGLE PROTEIN
# only, matching what 1-chembl.py uses for AXL (CHEMBL4895 reproduced exactly).
TARGETS = {
    "AXL":   dict(accession="P30530", chembl="CHEMBL4895", control=True),
    "MERTK": dict(accession="Q12866", chembl="CHEMBL5331", control=False),
    "TYRO3": dict(accession="Q06418", chembl="CHEMBL5314", control=False),
}
ACTIVITY_TYPES = cfg.ACTIVITY_TYPES     # set by the track, see tam_config

GTOPDB_INTERACTIONS = "gtopdb_interactions.csv"
GTOPDB_LIGANDS = "gtopdb_ligands.csv"
OUT_CHEMBL = cfg.tracked("tam_chembl.csv")
OUT_PAPYRUS = cfg.tracked("tam_papyrus.csv")
OUT_GTOPDB = cfg.tracked("tam_gtopdb.csv")

# control reference: the existing AXL ChEMBL extract from the locked pipeline
AXL_CHEMBL_REFERENCE = os.path.join(
    "..", "pchembl-data-and-test", "axl_chembl_pchembl.csv")


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def is_flagged(comment):
    """Same ChEMBL quality filter as 1-chembl.py."""
    if pd.isna(comment):
        return False
    c = str(comment).lower()
    return any(k in c for k in ("error", "outside", "non standard", "missing"))


# --------------------------------------------------------------------------- #
def _fetch_chembl_target(gene, chembl_id, attempts=5):
    """Fetch one target's activities, with retries, cached to disk.

    The ChEMBL client paginates, and a single dropped page aborts the whole
    iteration with RemoteDisconnected. requests_cache keeps the pages that did
    succeed, so a retry resumes cheaply rather than starting over. The raw pull
    is cached per target so a later failure never costs the earlier targets.
    """
    import time
    from chembl_webresource_client.new_client import new_client

    raw_path = os.path.join(cfg.CACHE_DIR, f"chembl_raw_{gene}.csv")
    if os.path.exists(raw_path):
        df = pd.read_csv(raw_path)
        print(f"\n  {gene} ({chembl_id})  [cached: {raw_path}]")
        return df

    cols = ["molecule_chembl_id", "canonical_smiles", "pchembl_value",
            "standard_type", "data_validity_comment"]
    last = None
    for attempt in range(1, attempts + 1):
        try:
            res = (new_client.activity
                   .filter(target_chembl_id=chembl_id, pchembl_value__isnull=False)
                   .only(cols))
            df = pd.DataFrame(list(res))
            df.to_csv(raw_path, index=False)
            print(f"\n  {gene} ({chembl_id})  [fetched on attempt {attempt}]")
            return df
        except Exception as e:
            last = e
            wait = 5 * attempt
            print(f"    attempt {attempt}/{attempts} failed ({type(e).__name__}); "
                  f"retrying in {wait}s")
            time.sleep(wait)
    raise SystemExit(f"ChEMBL fetch for {gene} failed after {attempts} attempts: {last}")


def collect_chembl():
    header("ChEMBL")
    frames = []
    for gene, meta in TARGETS.items():
        df = _fetch_chembl_target(gene, meta["chembl"])
        n0 = len(df)
        cfg.log_count("raw pchembl records", n0, n0)
        if n0 == 0:
            continue

        n = len(df)
        df = df[df["standard_type"].astype(str).str.strip().isin(ACTIVITY_TYPES)]
        cfg.log_count(f"keep {ACTIVITY_TYPES}", n, len(df))

        n = len(df)
        df = df[~df["data_validity_comment"].apply(is_flagged)]
        cfg.log_count("drop quality-flagged", n, len(df))

        n = len(df)
        df = df.dropna(subset=["canonical_smiles", "pchembl_value"])
        cfg.log_count("require SMILES + value", n, len(df))

        out = pd.DataFrame({
            "Isomeric_SMILES": df["canonical_smiles"].astype(str),
            "pchembl_value": pd.to_numeric(df["pchembl_value"], errors="coerce"),
            "Activity_Type": df["standard_type"].astype(str),
            "Source": "ChEMBL",
            "Target": gene,
        }).dropna(subset=["pchembl_value"])
        frames.append(out)

    res = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    res.to_csv(OUT_CHEMBL, index=False)
    print(f"\n  wrote {OUT_CHEMBL}: {len(res)} rows")

    # CONTROL: does the AXL pull resemble the locked pipeline's extract?
    if os.path.exists(AXL_CHEMBL_REFERENCE):
        ref = pd.read_csv(AXL_CHEMBL_REFERENCE)
        got = int((res["Target"] == "AXL").sum()) if len(res) else 0
        print(f"\n  CONTROL, AXL ChEMBL rows")
        print(f"    existing pipeline ({AXL_CHEMBL_REFERENCE}): {len(ref)}")
        print(f"    this script                               : {got}")
        print("    ChEMBL grows over time, so an exact match is not expected;")
        print("    a similar magnitude is what confirms the query is right.")
    return res


# --------------------------------------------------------------------------- #
def collect_papyrus():
    header("Papyrus")
    try:
        from papyrus_scripts import PapyrusDataset
    except Exception as e:
        print(f"  papyrus_scripts unavailable ({e}); skipping")
        return pd.DataFrame()

    frames = []
    for gene, meta in TARGETS.items():
        try:
            ds = (PapyrusDataset(version="latest", plusplus=False, is3d=True,
                                 chunksize=1_000_000, download_progress=False)
                  .keep_accession(meta["accession"])
                  .keep_quality("high"))
            if [t.upper() for t in ACTIVITY_TYPES] == ["IC50"]:
                ds = ds.keep_activity_type("ic50")
            df = ds.to_dataframe(progress=False)
        except Exception as e:
            print(f"  {gene}: failed ({type(e).__name__}: {e}); skipping")
            continue

        print(f"\n  {gene} ({meta['accession']})")
        cfg.log_count("high-quality rows", len(df), len(df))
        if df.empty:
            continue

        val = next((c for c in ("pchembl_value_Median", "pchembl_value_Mean",
                                "pchembl_value") if c in df.columns), None)
        smi = ("SMILES" if "SMILES" in df.columns
               else next(c for c in df.columns if "smiles" in c.lower()))
        if val is None:
            print(f"    no pchembl column in {list(df.columns)[:8]}...; skipping")
            continue

        n = len(df)
        sub = df[[smi, val]].dropna()
        cfg.log_count("require SMILES + value", n, len(sub))
        frames.append(pd.DataFrame({
            "Isomeric_SMILES": sub[smi].astype(str),
            "pchembl_value": pd.to_numeric(sub[val], errors="coerce"),
            "Activity_Type": ("IC50" if [t.upper() for t in ACTIVITY_TYPES] == ["IC50"] else "pooled"),
            "Source": "Papyrus",
            "Target": gene,
        }).dropna(subset=["pchembl_value"]))

    res = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    res.to_csv(OUT_PAPYRUS, index=False)
    print(f"\n  wrote {OUT_PAPYRUS}: {len(res)} rows")
    return res


# --------------------------------------------------------------------------- #
def collect_gtopdb():
    header("Guide to Pharmacology")
    inter = pd.read_csv(GTOPDB_INTERACTIONS, skiprows=1, low_memory=False)
    lig = pd.read_csv(GTOPDB_LIGANDS, skiprows=1, low_memory=False)
    print(f"  interactions: {len(inter)} | ligands: {len(lig)}")

    acc2gene = {m["accession"]: g for g, m in TARGETS.items()}
    n = len(inter)
    d = inter[inter["Target UniProt ID"].astype(str).isin(acc2gene)].copy()
    cfg.log_count("rows for TAM UniProt IDs", n, len(d))

    n = len(d)
    d = d[d["Target Species"].astype(str).str.strip().str.lower() == "human"]
    cfg.log_count("human only", n, len(d))

    # 'Affinity Median' is already -log10(M); its type is in 'Affinity Units'
    n = len(d)
    d = d[d["Affinity Units"].astype(str).str.replace("p", "", n=1,
          regex=False).str.upper().isin([t.upper() for t in ACTIVITY_TYPES])]
    cfg.log_count(f"keep {ACTIVITY_TYPES}", n, len(d))

    n = len(d)
    rel = d.get("Original Affinity Relation")
    if rel is not None:
        d = d[rel.reindex(d.index).isna() | (rel.reindex(d.index).astype(str).str.strip() == "=")]
    cfg.log_count("exact ('=') only", n, len(d))

    n = len(d)
    d = d.dropna(subset=["Affinity Median"])
    cfg.log_count("require an affinity value", n, len(d))

    smiles = lig.set_index("Ligand ID")["SMILES"] if "Ligand ID" in lig.columns else None
    d["Isomeric_SMILES"] = d["Ligand ID"].map(smiles) if smiles is not None else np.nan
    n = len(d)
    d = d.dropna(subset=["Isomeric_SMILES"])
    cfg.log_count("resolved a SMILES", n, len(d))

    res = pd.DataFrame({
        "Isomeric_SMILES": d["Isomeric_SMILES"].astype(str),
        "pchembl_value": pd.to_numeric(d["Affinity Median"], errors="coerce"),
        "Activity_Type": d["Affinity Units"].astype(str),
        "Source": "GtoPdb",
        "Target": d["Target UniProt ID"].astype(str).map(acc2gene),
    }).dropna(subset=["pchembl_value"])
    res.to_csv(OUT_GTOPDB, index=False)
    print(f"\n  wrote {OUT_GTOPDB}: {len(res)} rows")
    return res


def main():
    header("Phase 2 step 1: TAM-family collection (MERTK, TYRO3, +AXL control)")
    parts = [collect_chembl(), collect_papyrus(), collect_gtopdb()]

    header("Summary by target and source")
    all_df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    print(pd.crosstab(all_df["Target"], all_df["Source"], margins=True).to_string())
    print("\n  AXL rows are a control and are NOT carried into the TAM master.")
    print("  next: python 06_tam_curate.py")


if __name__ == "__main__":
    main()
