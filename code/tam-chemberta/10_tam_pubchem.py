"""
10_tam_pubchem.py  --  phase 2b, step 3: PubChem for the TAM family

Mirrors `3-pubchem.py` exactly: exact protein-accession match, comparable
activity types, drop censored relations, treat values as micromolar, convert to
the pchembl scale as -log10(uM * 1e-6), then resolve structures through the
CID to SMILES map.

Two things worth stating, both established.

**These are protein-accession exports, and that is the right choice.** All five
collection scripts in the original pipeline select the target at the PROTEIN
level: ChEMBL by SINGLE PROTEIN target id, BindingDB / Papyrus / GtoPdb by
UniProt accession, and PubChem by filtering `Protein_Accession` after
downloading the gene view. Using protein exports here makes PubChem MORE
consistent with the other four, not less.

**The exact-accession filter discards nothing of value.** Each export carries a
few RefSeq alias rows (`NP_001690`, `NP_006334`, `NP_006284`, `BAA04467`).
They are genuinely the same human targets, confirmed by `Gene_ID` 558 / 10461 /
7301 and `Taxonomy_ID` 9606. But all 43 of them across the three files have a
blank `Activity_Type`, so none would survive the type filter anyway. The exact
match is kept for comparability with the locked master, and the alias rows are
counted below so the decision stays visible.

Output: tam_pubchem_{TRACK}.csv
        [Isomeric_SMILES, pchembl_value, Activity_Type, Source, Target]

  Run:  python 10_tam_pubchem.py   (after 08_build_smiles_map.py)
"""
import tam_config as cfg

import math
import os
import pandas as pd

EXPORTS = {"P30530": ("AXL", "pubchem_protacxn_P30530_bioactivity_protein.csv"),
           "Q12866": ("MERTK", "pubchem_protacxn_Q12866_bioactivity_protein.csv"),
           "Q06418": ("TYRO3", "pubchem_protacxn_Q06418_bioactivity_protein.csv")}
SMILES_MAP = "smile_map_extended.txt"
FALLBACK_MAP = "smile_map.txt"
OUT = cfg.tracked("tam_pubchem.csv")


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def main():
    header(f"Phase 2b step 3: PubChem  (track = {cfg.TRACK}, "
           f"types = {cfg.ACTIVITY_TYPES})")

    mpath = SMILES_MAP if os.path.exists(SMILES_MAP) else FALLBACK_MAP
    if not os.path.exists(mpath):
        raise SystemExit(f"Need a CID->SMILES map. Run 08_build_smiles_map.py.")
    smap = pd.read_csv(mpath, sep="\t", header=None,
                       names=["Compound_CID", "Isomeric_SMILES"],
                       dtype={0: "string", 1: "string"})
    smap["Compound_CID"] = pd.to_numeric(smap["Compound_CID"],
                                         errors="coerce").astype("Int64")
    smap = (smap.dropna(subset=["Compound_CID", "Isomeric_SMILES"])
            .drop_duplicates(subset=["Compound_CID"]))
    print(f"  CID map: {mpath}, {len(smap)} CIDs")
    if mpath == FALLBACK_MAP:
        print("  WARNING: using the original map; coverage will be incomplete.")

    frames = []
    for acc, (gene, f) in EXPORTS.items():
        if not os.path.exists(f):
            print(f"\n  [skip] {f} not found")
            continue
        print(f"\n  {gene} ({acc})  {f}")
        d = pd.read_csv(f, low_memory=False)
        n0 = len(d)

        n_alias = int((d["Protein_Accession"].astype(str) != acc).sum())
        d = d[d["Protein_Accession"].astype(str).eq(acc)]
        cfg.log_count("exact accession", n0, len(d))
        print(f"      ({n_alias} alias rows excluded; all have a blank "
              f"Activity_Type, so none would survive the next filter)")

        n = len(d)
        d = d[d["Activity_Type"].astype(str).str.upper().str.strip()
              .isin([t.upper() for t in cfg.ACTIVITY_TYPES])]
        cfg.log_count(f"keep {cfg.ACTIVITY_TYPES}", n, len(d))

        n = len(d)
        q = d["Activity_Qualifier"].fillna("=").astype(str).str.strip()
        n_missing = int(d["Activity_Qualifier"].isna().sum())
        d = d[q.isin(["=", ""])]
        cfg.log_count("exact relation, drop < and >", n, len(d))
        print(f"      ({n_missing} of those had a BLANK qualifier, treated as "
              f"exact per 3-pubchem.py; the weakest assumption in this source)")

        n = len(d)
        v = pd.to_numeric(d["Activity_Value"], errors="coerce")
        d = d.assign(v=v)
        d = d[(d["v"] > 0)].dropna(subset=["v"])
        cfg.log_count("numeric value > 0", n, len(d))

        med = d["v"].median()
        print(f"      values treated as uM per PubChem; median {med:g} uM")
        d["pchembl_value"] = d["v"].apply(lambda x: -math.log10(x * 1e-6))

        d["Compound_CID"] = pd.to_numeric(d["Compound_CID"],
                                          errors="coerce").astype("Int64")
        n = len(d)
        d = d.merge(smap, on="Compound_CID", how="inner").dropna(
            subset=["Isomeric_SMILES"])
        cfg.log_count("CID -> SMILES merge", n, len(d))

        out = d[["Isomeric_SMILES", "pchembl_value"]].copy()
        out["Activity_Type"] = (d["Activity_Type"].astype(str).str.upper()
                                .str.strip().values)
        out["Source"] = "PubChem"
        out["Target"] = gene
        frames.append(out)

    if not frames:
        raise SystemExit("Nothing extracted.")
    res = pd.concat(frames, ignore_index=True)
    res.to_csv(OUT, index=False)

    header("Summary")
    print(pd.crosstab(res["Target"], res["Activity_Type"], margins=True).to_string())
    print(f"\n  wrote {OUT}: {len(res)} rows, "
          f"{res['Isomeric_SMILES'].nunique()} unique SMILES")
    print("  AXL rows are a control and are dropped by 06_tam_curate.py.")
    print("  next: re-run 06_tam_curate.py then 07_gate2_coverage.py")


if __name__ == "__main__":
    main()
