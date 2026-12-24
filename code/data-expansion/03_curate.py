"""
Stage C: curate the pulled records into the corpus.

Mirrors the locked master's protocol exactly, because a corpus curated
differently from the fine-tuning set widens the pre-train / fine-tune seam for
no reason:

  1 activity type     -> IC50 headline, all four kept with the type labelled
  2 exact relations   -> standard_relation '=' only
  3 median            -> median of the raw nM value, then converted
  4 standardization   -> SaltRemover, largest fragment, canonical isomeric SMILES
  5 PAINS             -> flagged first, then dropped; both files kept
  6 dedup             -> after canonicalization, per (target, structure, type)
  7 p-value           -> 9 - log10(value in nM), cross-checked against ChEMBL's
                         own pchembl_value

Three additions beyond the master's protocol: a target column, an activity-type
column, and the removal of every AXL record.

Outputs (results/ for logs, folder root for data):
  kinase_corpus_all_types_pains_flagged.csv   everything, PAINS_flag column
  kinase_corpus_all_types.csv                 PAINS dropped
  kinase_corpus_ic50.csv                      HEADLINE: IC50 only, PAINS-free
  rtk_corpus_ic50.csv                         RTK subset of the headline
  results/expansion_curation_counts.csv
"""
import os
import sys
import glob
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import SaltRemover, FilterCatalog

import expansion_config as cfg

RDLogger.DisableLog("rdApp.*")

TARGETS = os.path.join(cfg.RESULTS_DIR, "targets_resolved.csv")
COUNTS = os.path.join(cfg.RESULTS_DIR, "expansion_curation_counts.csv")

_remover = SaltRemover.SaltRemover()
_p = FilterCatalog.FilterCatalogParams()
_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_catalog = FilterCatalog.FilterCatalog(_p)

_counts = []


def clog(step, n_out, n_in=None):
    """Every filter, merge and dropna prints before and after.."""
    delta = "" if n_in is None else f"  ({n_out - n_in:+,})"
    print(f"  {step:<48} {n_out:>10,}{delta}", flush=True)
    _counts.append({"step": step, "n_in": n_in, "n_out": n_out})


def is_flagged(comment):
    if pd.isna(comment):
        return False
    c = str(comment).lower()
    return any(k in c for k in ("error", "outside", "non standard", "missing"))


def largest_fragment(mol):
    """Largest fragment by heavy-atom count, as 7-clean.py picks it.

    The fragment MUST be re-sanitized before use. GetMolFrags(sanitizeFrags=False)
    returns fragments with no ring perception, and the PAINS catalog needs it:
    without this, HasMatch raises "RingInfo not initialized". 7-clean.py carries
    the same latent bug and never hit it, because StripMol leaves the AXL master's
    compounds single-fragment and the len<=1 branch returns the sanitized input
    untouched. Over 198,509 kinase compounds it fires. Do NOT propagate this fix
    to 7-clean.py: that pipeline is frozen and its master is locked.
    """
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) <= 1:
        return mol
    frag = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    try:
        Chem.SanitizeMol(frag)
    except Exception:                                           # noqa: BLE001
        return None
    return frag


def standardise(smi):
    """-> (clean isomeric smiles, pains_flag) or (None, None) if unusable.

    One unparseable molecule must not kill a 30-minute pass over 198,509."""
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            return None, None
        mol = largest_fragment(_remover.StripMol(mol, dontRemoveEverything=True))
        if mol is None or mol.GetNumHeavyAtoms() == 0:
            return None, None
        return (Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True),
                bool(_catalog.HasMatch(mol)))
    except Exception:                                           # noqa: BLE001
        return None, None


def main():
    cfg.banner("stage C :: curate")
    t0 = time.time()

    files = sorted(glob.glob(os.path.join(cfg.RAW_DIR, "*.csv")))
    if not files:
        sys.exit(f"no raw files in {cfg.RAW_DIR}; run 02_pull.py first")
    print(f"  raw files: {len(files)}\n")

    filled = {"n": 0}

    def read_raw(f):
        """The API's `only=` projection intermittently omits target_chembl_id:
        21,656 rows of 539,312 came back with it null. The
        filename records which target was queried, so those rows are recovered
        here rather than silently lost at the merge below."""
        d = pd.read_csv(f)
        tid = os.path.splitext(os.path.basename(f))[0]
        if "target_chembl_id" not in d.columns:
            d["target_chembl_id"] = tid
            filled["n"] += len(d)
        else:
            miss = d["target_chembl_id"].isna()
            filled["n"] += int(miss.sum())
            d.loc[miss, "target_chembl_id"] = tid
        return d

    df = pd.concat([read_raw(f) for f in files], ignore_index=True)
    clog("raw records pulled", len(df))
    print(f"  recovered target id from filename for {filled['n']:,} rows "
          f"({100.0*filled['n']/max(len(df),1):.1f}%) the API left null",
          flush=True)

    # --- target metadata, and the AXL removal -------------------------------
    tg = pd.read_csv(TARGETS)[["target_chembl_id", "gene", "target_type",
                               "is_rtk", "is_axl"]].drop_duplicates("target_chembl_id")
    # is_rtk is re-derived from the curated 58-gene list, never from the UniProt
    # keyword rule, which misses the pseudokinase RTKs. expansion_config.py.
    kw_rtk = set(tg.loc[tg["is_rtk"].astype(bool), "gene"].dropna())
    tg["is_rtk"] = tg["gene"].isin(cfg.RTK_GENES)
    curated = set(tg.loc[tg["is_rtk"], "gene"].dropna())
    print(f"  RTK tagging: curated list {len(curated)} genes, "
          f"keyword rule would have given {len(kw_rtk)}; "
          f"recovered {sorted(curated - kw_rtk)}")
    n = len(df)
    df = df.merge(tg, on="target_chembl_id", how="inner")
    clog("after target metadata merge", len(df), n)

    n = len(df)
    n_axl = int(df["is_axl"].sum())
    df = df[~df["is_axl"]].copy()
    clog(f"drop ALL AXL records ({n_axl:,} removed)", len(df), n)
    assert not df["is_axl"].any(), "AXL survived the exclusion"
    assert cfg.AXL_TARGET not in set(df["target_chembl_id"]), "AXL target id survived"

    # --- the master's rules, in order ---------------------------------------
    n = len(df)
    df = df[df["standard_type"].astype(str).str.strip().isin(cfg.ACTIVITY_TYPES)]
    clog(f"keep activity types {cfg.ACTIVITY_TYPES}", len(df), n)

    n = len(df)
    df = df[~df["data_validity_comment"].apply(is_flagged)]
    clog("drop ChEMBL data_validity flags", len(df), n)

    n = len(df)
    df = df[df["standard_relation"].astype(str).str.strip() == "="]
    clog("keep exact relations only ('=')", len(df), n)

    n = len(df)
    df = df[df["standard_units"].astype(str).str.strip() == "nM"]
    clog("keep units nM", len(df), n)

    n = len(df)
    df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
    df = df[df["standard_value"] > 0]
    clog("drop non-positive / unparseable values", len(df), n)

    n = len(df)
    df = df.dropna(subset=["canonical_smiles"])
    clog("drop missing SMILES", len(df), n)

    # --- p-value, and the cross-check against ChEMBL's own pchembl_value ----
    df["p_value"] = 9.0 - np.log10(df["standard_value"].astype(float))
    pch = pd.to_numeric(df["pchembl_value"], errors="coerce")
    both = df["p_value"].notna() & pch.notna()
    diff = (df.loc[both, "p_value"] - pch[both]).abs()
    n_bad = int((diff > 0.01).sum())
    print(f"\n  pIC50 cross-check against ChEMBL pchembl_value:")
    print(f"    compared        : {int(both.sum()):,}")
    print(f"    differ > 0.01   : {n_bad:,} ({100.0*n_bad/max(int(both.sum()),1):.2f}%)")
    print(f"    max |difference|: {diff.max():.4f}" if len(diff) else "")
    _counts.append({"step": "pchembl cross-check differ>0.01", "n_in": int(both.sum()),
                    "n_out": n_bad})

    # --- standardization, once per unique input SMILES ----------------------
    uniq = df["canonical_smiles"].astype(str).unique()
    print(f"\n  standardizing {len(uniq):,} unique input SMILES "
          f"(salt strip, largest fragment, PAINS, canonicalize) ...", flush=True)
    cache, t1 = {}, time.time()
    for i, s in enumerate(uniq, 1):
        cache[s] = standardise(s)
        if i % 25000 == 0:
            print(f"    {i:,}/{len(uniq):,}  {(time.time()-t1)/60:.1f} min",
                  flush=True)
    df["Clean_Isomeric_SMILES"] = df["canonical_smiles"].astype(str).map(
        lambda s: cache[s][0])
    df["PAINS_flag"] = df["canonical_smiles"].astype(str).map(lambda s: cache[s][1])

    n = len(df)
    df = df.dropna(subset=["Clean_Isomeric_SMILES"])
    clog("drop unparseable / empty after salt strip", len(df), n)

    out = df.rename(columns={"target_chembl_id": "Target_ChEMBL_ID",
                             "gene": "Target_Gene",
                             "target_type": "Target_Type",
                             "standard_type": "Activity_Type",
                             "standard_value": "value_nM"})
    keep = ["Clean_Isomeric_SMILES", "p_value", "value_nM", "Activity_Type",
            "Target_ChEMBL_ID", "Target_Gene", "Target_Type", "is_rtk",
            "PAINS_flag", "molecule_chembl_id"]
    out = out[keep]

    # --- dedup: median of the raw nM value, then convert --------------------
    def collapse(frame):
        g = (frame.groupby(["Target_ChEMBL_ID", "Clean_Isomeric_SMILES",
                            "Activity_Type"], as_index=False)
             .agg(value_nM=("value_nM", "median"),
                  n_records=("value_nM", "size"),
                  Target_Gene=("Target_Gene", "first"),
                  Target_Type=("Target_Type", "first"),
                  is_rtk=("is_rtk", "first"),
                  PAINS_flag=("PAINS_flag", "first"),
                  molecule_chembl_id=("molecule_chembl_id", "first")))
        g["p_value"] = 9.0 - np.log10(g["value_nM"].astype(float))
        return g

    flagged = collapse(out)
    clog("after median dedup (target, structure, type)", len(flagged), len(out))
    flagged.to_csv(os.path.join(cfg.HERE,
                   "kinase_corpus_all_types_pains_flagged.csv"), index=False)

    n_pains = int(flagged["PAINS_flag"].sum())
    clean = flagged[~flagged["PAINS_flag"]].copy()
    clog(f"drop PAINS ({n_pains:,} rows, "
         f"{100.0*n_pains/max(len(flagged),1):.2f}%)", len(clean), len(flagged))
    clean.to_csv(os.path.join(cfg.HERE, "kinase_corpus_all_types.csv"), index=False)

    ic50 = clean[clean["Activity_Type"] == cfg.HEADLINE_TYPE].copy()
    ic50 = ic50.rename(columns={"p_value": "pIC50", "value_nM": "IC50_nM"})
    clog("HEADLINE: IC50 only, PAINS-free", len(ic50), len(clean))
    ic50.to_csv(os.path.join(cfg.HERE, "kinase_corpus_ic50.csv"), index=False)

    rtk = ic50[ic50["is_rtk"]].copy()
    clog("RTK subset of the headline", len(rtk), len(ic50))
    rtk.to_csv(os.path.join(cfg.HERE, "rtk_corpus_ic50.csv"), index=False)

    pd.DataFrame(_counts).to_csv(COUNTS, index=False)

    # ------------------------------------------------------------- report --
    def uniq_c(f):
        return f["Clean_Isomeric_SMILES"].nunique()

    print("\n" + "-" * 78)
    print("  STAGE C REPORT  (rows = target-compound pairs; compounds = unique)")
    print("-" * 78)
    for label, f in (("all types, PAINS flagged", flagged),
                     ("all types, PAINS-free", clean),
                     ("IC50 only, PAINS-free  <-- HEADLINE", ic50),
                     ("  of which RTK targets", rtk)):
        print(f"  {label:<38} {len(f):>9,} rows   {uniq_c(f):>9,} compounds "
              f"  {f['Target_ChEMBL_ID'].nunique():>4} targets")
    print()
    print(f"  PAINS rate in this corpus : {100.0*n_pains/max(len(flagged),1):.2f}%")
    print(f"  (the locked master's rate was 1.9%, 62 of 3,384)")
    print()
    print("  activity types present, all-types PAINS-free file:")
    for t, c in clean["Activity_Type"].value_counts().items():
        print(f"    {t:<8} {c:>9,}")
    print()
    print("  top 10 targets in the headline corpus:")
    top = ic50.groupby(["Target_Gene", "Target_ChEMBL_ID"]).size() \
              .sort_values(ascending=False).head(10)
    for (g, tid), c in top.items():
        print(f"    {str(g):<10} {tid:<15} {c:>7,}")
    print("-" * 78)
    print(f"  stage C took {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
