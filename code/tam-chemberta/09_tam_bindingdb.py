"""
09_tam_bindingdb.py  --  phase 2b, step 2: BindingDB for the TAM family

Mirrors `2-bindingdb.py`: keep rows whose PRIMARY target chain is the wanted
human accession, then read each comparable affinity column (already in nM),
drop censored values, and convert to the pchembl scale as 9 - log10(nM).

Sources, after the rename. Only the three UniProt-ID downloads are
read:

    bindingdb_P30530_AXL.csv      AXL,   control only
    bindingdb_Q12866_MERTK.csv    MERTK
    bindingdb_Q06418_TYRO3.csv    TYRO3

The two keyword-search downloads are deliberately NOT read. A containment test
showed `unused_keyword_BindingDB_TAM_mixed.csv` contributes 0 records the three
above do not already have, and `unused_keyword_BindingDB_MERTK.csv` contributes
34, all of them Q60805, mouse Mertk. Excluding them removes the only non-human
data at source. The accession whitelist below stays as a second line of defense.

All three downloads are cross-contaminated with each other's targets, which is
normal for BindingDB. Pooling then deduplicating on `Reactant_set_id` handles it
and recovers every record exactly once.

Output: tam_bindingdb_{TRACK}.csv
        [Isomeric_SMILES, pchembl_value, Activity_Type, Source, Target]

  Run:  python 09_tam_bindingdb.py
"""
import tam_config as cfg

import math
import os
import pandas as pd

FILES = ["bindingdb_P30530_AXL.csv", "bindingdb_Q12866_MERTK.csv",
         "bindingdb_Q06418_TYRO3.csv"]
ACC2GENE = {"P30530": "AXL", "Q12866": "MERTK", "Q06418": "TYRO3"}
SMILES_COL = "Ligand SMILES"
UCOL = "UniProt (SwissProt) Primary ID of Target Chain 1"
NM_COL = {"IC50": "IC50 (nM)", "Ki": "Ki (nM)", "Kd": "Kd (nM)", "EC50": "EC50 (nM)"}
OUT = cfg.tracked("tam_bindingdb.csv")


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def load(f):
    """BindingDB pads the first column name with a leading space; strip them."""
    d = pd.read_csv(f, sep=None, engine="python", on_bad_lines="skip")
    d.columns = [c.strip() for c in d.columns]
    return d


def main():
    header(f"Phase 2b step 2: BindingDB  (track = {cfg.TRACK}, "
           f"types = {cfg.ACTIVITY_TYPES})")

    frames = []
    for f in FILES:
        if not os.path.exists(f):
            print(f"  [skip] {f} not found")
            continue
        d = load(f)
        print(f"  loaded {f}: {len(d)} rows, {d.shape[1]} cols")
        frames.append(d)
    if not frames:
        raise SystemExit("No BindingDB files found.")

    pool = pd.concat(frames, ignore_index=True)
    rid = next(c for c in pool.columns if "Reactant_set_id" in c)
    n = len(pool)
    pool = pool.drop_duplicates(subset=[rid])
    cfg.log_count("dedup on Reactant_set_id", n, len(pool))

    n = len(pool)
    pool["acc"] = pool[UCOL].astype(str).str.strip()
    pool = pool[pool["acc"].isin(ACC2GENE)]
    cfg.log_count("keep the 3 human TAM accessions", n, len(pool))
    print("  per accession:", {ACC2GENE[a]: int(c) for a, c
                               in pool["acc"].value_counts().items()})

    frames = []
    for atype in cfg.ACTIVITY_TYPES:
        col = NM_COL.get(atype)
        if col is None or col not in pool.columns:
            print(f"  [skip] {atype}: column '{col}' not present")
            continue
        sub = (pool[[SMILES_COL, col, "acc"]]
               .rename(columns={SMILES_COL: "Isomeric_SMILES", col: "raw"})
               .dropna(subset=["Isomeric_SMILES", "raw"]))
        n_struct = len(sub)
        s = sub["raw"].astype(str).str.strip()
        keep = ~s.str.contains(r"[<>]")            # drop censored, keep exact
        sub, s = sub[keep], s[keep]
        s = s.str.replace("=", "", regex=False).str.strip()
        sub = sub.assign(nM=pd.to_numeric(s, errors="coerce").values)
        sub = sub[(sub["nM"].notna()) & (sub["nM"] > 0)]
        sub["pchembl_value"] = sub["nM"].apply(lambda x: 9.0 - math.log10(x))
        sub["Activity_Type"] = atype
        sub["Source"] = "BindingDB"
        sub["Target"] = sub["acc"].map(ACC2GENE)
        cfg.log_count(f"{atype}: structure+value -> exact, >0 nM", n_struct, len(sub))
        frames.append(sub[["Isomeric_SMILES", "pchembl_value", "Activity_Type",
                           "Source", "Target"]])

    if not frames:
        raise SystemExit("No affinity columns found to extract.")
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT, index=False)

    header("Summary")
    print(pd.crosstab(out["Target"], out["Activity_Type"], margins=True).to_string())
    print(f"\n  wrote {OUT}: {len(out)} rows, "
          f"{out['Isomeric_SMILES'].nunique()} unique SMILES")
    print("  AXL rows are a control and are dropped by 06_tam_curate.py.")
    print("  next: python 10_tam_pubchem.py")


if __name__ == "__main__":
    main()
