"""
Stage F: BindingDB, curated to the SAME protocol as the ChEMBL corpus.

WHY. `03_curate.py` produced 261,453 IC50 rows / 171,429 unique compounds from
ChEMBL 37. BindingDB holds roughly 2.9M measurements and, critically, indexes
**patent-derived data that ChEMBL does not**, so it is additive rather than a
re-pull of the same records. This stage curates its kinase subset and merges.

THE PROTOCOL IS NOT RE-INVENTED. `standardise`, `largest_fragment` and the
PAINS catalog are IMPORTED from `03_curate.py`, so the two sources cannot drift
apart. The filter order mirrors it exactly:

  1 kinase targets only  -> join on UniProt accession, results/targets_resolved.csv
  2 drop ALL AXL         -> P30530, asserted afterwards
  3 activity types       -> IC50, Ki, Kd, EC50 (expansion_config.ACTIVITY_TYPES)
  4 exact relations only -> BindingDB writes ">100", "<10" for censored values;
                            those are the equivalent of a non-"=" relation and
                            are dropped, with counts logged
  5 units nM             -> BindingDB's activity columns are already nM
  6 value > 0
  7 drop missing SMILES
  8 standardise          -> salt strip, largest fragment, canonical isomeric
  9 PAINS                -> flagged first, then dropped; both files kept
 10 median dedup         -> per (target, structure, type), median of raw nM

RTK FILTERING IS PRESERVED. `is_rtk` is re-derived from the curated 58-gene
list in `expansion_config.RTK_GENES`, never from a keyword rule, matching
`03_curate.py`. Every output carries `is_rtk`, `Target_Gene` and
`Activity_Type`, so RTK-only and single-metric subsets are one filter away.

OUTPUTS (the "multiple versions" we wanted)
  bindingdb_kinase_all_types_pains_flagged.csv   everything, PAINS_flag column
  bindingdb_kinase_all_types.csv                 PAINS dropped, all 4 metrics
  bindingdb_kinase_ic50.csv                      IC50 only, PAINS-free
  merged_kinase_all_types.csv                    ChEMBL + BindingDB, deduped
  merged_kinase_ic50.csv                         ChEMBL + BindingDB, IC50 only
  results/bindingdb_curation_counts.csv          every before/after count

DECONTAMINATION IS A SEPARATE STAGE. `05_decontaminate.py` removes the master,
the 44 and the 74. Run it on the merged files before any model sees them.

Run:  cd code/data-expansion
      python -u 06_bindingdb.py
"""
import csv
import importlib.util
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd

import expansion_config as cfg

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(cfg.RAW_DIR, "BindingDB_All_202609_tsv.zip")
TARGETS = os.path.join(cfg.RESULTS_DIR, "targets_resolved.csv")
CHUNK = 200_000

# BindingDB column names. Verified against the file's own header at run time;
# the script fails loudly if any are missing rather than silently producing an
# empty corpus.
COL_SMILES = "Ligand SMILES"
# BindingDB numbers its target chains: the file has 640 columns covering up to
# 50 chains. Nearly every kinase entry is single-chain, but a kinase can sit in
# chain 2+ of a complex. Scanning the first N chains costs four extra columns
# and makes the omission measured rather than assumed - the run logs how many
# rows matched on a chain other than 1.
N_CHAINS = 4
ACC_COLS = [f"UniProt (SwissProt) Primary ID of Target Chain {i}"
            for i in range(1, N_CHAINS + 1)]
COL_ORG = "Target Source Organism According to Curator or DataSource"
ACT_COLS = {"IC50": "IC50 (nM)", "Ki": "Ki (nM)",
            "Kd": "Kd (nM)", "EC50": "EC50 (nM)"}

COUNTS = []


def clog(step, n_out, n_in=None):
    msg = (f"  {step:<52} {n_out:>10,}"
           + (f"   (from {n_in:,}, -{n_in - n_out:,})" if n_in is not None else ""))
    print(msg, flush=True)
    COUNTS.append(dict(step=step, n_in=n_in, n_out=n_out))


def _load_curate_module():
    """Import 03_curate.py by path: its name starts with a digit, so the normal
    import statement cannot reach it. This is deliberate - the standardization
    must be the SAME code, not a copy that can drift."""
    p = os.path.join(HERE, "03_curate.py")
    spec = importlib.util.spec_from_file_location("curate03", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def numeric_exact(s):
    """BindingDB writes censored values as '>1000', '<0.5', sometimes with
    whitespace. Those carry a relation other than '=' and are dropped, matching
    `03_curate.py`'s `standard_relation == '='` filter. Returns NaN for them."""
    s = s.astype(str).str.strip()
    censored = s.str.startswith((">", "<", "~")) | s.str.contains(">|<", regex=True)
    out = pd.to_numeric(s.where(~censored), errors="coerce")
    return out, int(censored.sum())


def main():
    cfg.banner("stage F :: BindingDB, curated to the ChEMBL protocol")
    t0 = time.time()
    if not os.path.exists(ZIP):
        sys.exit(f"  STOP: {ZIP} not found. Download it first.")

    C = _load_curate_module()
    print("  standardization imported from 03_curate.py (same code, not a copy)")

    tg = pd.read_csv(TARGETS)
    tg["is_rtk"] = tg["gene"].isin(cfg.RTK_GENES)
    acc2gene = dict(zip(tg["accession"], tg["gene"]))
    acc2rtk = dict(zip(tg["accession"], tg["is_rtk"]))
    kinase_acc = set(tg["accession"].dropna())
    print(f"  kinase accessions: {len(kinase_acc)} "
          f"({int(tg['is_rtk'].sum())} RTK rows) | AXL = {cfg.AXL_ACCESSION}\n")

    with zipfile.ZipFile(ZIP) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".tsv"))
        print(f"  reading {name} from the archive in {CHUNK:,}-row chunks",
              flush=True)
        with z.open(name) as fh:
            hdr = fh.readline().decode("utf-8", errors="replace").rstrip(
                "\r\n").split("\t")
        missing = [c for c in [COL_SMILES] + ACC_COLS[:1] + list(ACT_COLS.values())
                   if c not in hdr]
        if missing:
            sys.exit(f"  STOP: BindingDB columns missing: {missing}\n"
                     f"  first 12 columns present: {hdr[:12]}")
        acc_cols = [c for c in ACC_COLS if c in hdr]
        usecols = [COL_SMILES] + acc_cols + list(ACT_COLS.values())
        if COL_ORG in hdr:
            usecols.append(COL_ORG)
        print(f"  {len(hdr)} columns in the file; scanning "
              f"{len(acc_cols)} target chains for a kinase accession")

        parts, n_raw, n_cens, n_notchain1 = [], 0, 0, 0
        with z.open(name) as fh:
            # C engine, not python: this file is 8.98 GB and the python parser
            # would take hours on it. QUOTE_NONE because BindingDB's free-text
            # fields contain unbalanced quotes that would otherwise swallow
            # whole rows.
            for ch in pd.read_csv(fh, sep="\t", usecols=usecols, chunksize=CHUNK,
                                  quoting=csv.QUOTE_NONE, on_bad_lines="skip",
                                  dtype=str, low_memory=False):
                n_raw += len(ch)
                hit = pd.Series(False, index=ch.index)
                acc = pd.Series(pd.NA, index=ch.index, dtype="object")
                for j, c in enumerate(acc_cols):
                    m = ch[c].isin(kinase_acc) & ~hit
                    if m.any():
                        acc.loc[m] = ch.loc[m, c]
                        hit |= m
                        if j > 0:
                            n_notchain1 += int(m.sum())
                if hit.any():
                    sub = ch.loc[hit, [COL_SMILES] + list(ACT_COLS.values())].copy()
                    sub["Target_Accession"] = acc.loc[hit]
                    parts.append(sub)
                if n_raw % (CHUNK * 5) == 0:
                    print(f"    {n_raw:,} rows scanned, "
                          f"{sum(len(p) for p in parts):,} kinase rows kept "
                          f"[{(time.time()-t0)/60:.1f} min]", flush=True)
        print(f"  kinase rows matched on a chain other than 1: {n_notchain1:,}")

    clog("BindingDB rows scanned", n_raw)
    if not parts:
        sys.exit("  STOP: no kinase rows matched. Check the accession column.")
    df = pd.concat(parts, ignore_index=True)
    del parts
    clog("rows on a human kinase target", len(df), n_raw)

    n = len(df)
    df = df[df["Target_Accession"] != cfg.AXL_ACCESSION].copy()
    clog(f"drop ALL AXL records ({cfg.AXL_ACCESSION})", len(df), n)
    assert cfg.AXL_ACCESSION not in set(df["Target_Accession"]), "AXL survived"

    # --- melt the four activity columns into long form ----------------------
    long = []
    for typ, col in ACT_COLS.items():
        if col not in df.columns:
            continue
        sub = df[[COL_SMILES, "Target_Accession", col]].copy()
        vals, ncens = numeric_exact(sub[col])
        n_cens += ncens
        sub["value_nM"] = vals
        sub["Activity_Type"] = typ
        sub = sub.drop(columns=[col]).dropna(subset=["value_nM"])
        long.append(sub)
        print(f"    {typ:<5} {len(sub):>9,} exact values "
              f"({ncens:,} censored dropped)", flush=True)
    df = pd.concat(long, ignore_index=True)
    del long
    clog(f"long form, exact relations only ({n_cens:,} censored dropped)", len(df))

    n = len(df)
    df = df[df["value_nM"] > 0]
    clog("drop non-positive values", len(df), n)

    n = len(df)
    df = df.dropna(subset=[COL_SMILES])
    df = df[df[COL_SMILES].astype(str).str.len() > 0]
    clog("drop missing SMILES", len(df), n)

    # --- standardization, cached per unique SMILES --------------------------
    uniq = df[COL_SMILES].astype(str).unique()
    print(f"\n  standardizing {len(uniq):,} unique SMILES "
          f"(salt strip, largest fragment, PAINS, canonicalize) ...", flush=True)
    cache = {}
    for i, s in enumerate(uniq, 1):
        cache[s] = C.standardise(s)
        if i % 25_000 == 0:
            print(f"    {i:,} / {len(uniq):,}  "
                  f"[{(time.time()-t0)/60:.1f} min]", flush=True)
    df["Clean_Isomeric_SMILES"] = df[COL_SMILES].astype(str).map(
        lambda s: cache[s][0])
    df["PAINS_flag"] = df[COL_SMILES].astype(str).map(lambda s: cache[s][1])
    n = len(df)
    # dropna, NOT a string-length test: standardise returns None for an
    # unparseable SMILES, and `.astype(str)` would turn that into the literal
    # "None" and keep the row. This is how 03_curate.py does it.
    df = df.dropna(subset=["Clean_Isomeric_SMILES"])
    clog("drop unparseable / empty after salt strip", len(df), n)

    df["Target_Gene"] = df["Target_Accession"].map(acc2gene)
    df["is_rtk"] = df["Target_Accession"].map(acc2rtk).fillna(False).astype(bool)
    df["Source"] = "BindingDB"

    # --- median dedup per (target, structure, type) -------------------------
    n = len(df)
    flagged = (df.groupby(["Target_Accession", "Clean_Isomeric_SMILES",
                           "Activity_Type"], as_index=False)
               .agg(value_nM=("value_nM", "median"),
                    n_records=("value_nM", "size"),
                    Target_Gene=("Target_Gene", "first"),
                    is_rtk=("is_rtk", "first"),
                    PAINS_flag=("PAINS_flag", "first"),
                    Source=("Source", "first")))
    clog("after median dedup (target, structure, type)", len(flagged), n)
    flagged["p_value"] = 9.0 - np.log10(flagged["value_nM"].astype(float))
    flagged = cfg.clip_implausible(flagged, label="BindingDB ")

    n_pains = int(flagged["PAINS_flag"].sum())
    out_all = flagged[~flagged["PAINS_flag"].astype(bool)].copy()
    clog(f"drop PAINS ({n_pains:,} flagged)", len(out_all), len(flagged))
    out_ic50 = out_all[out_all["Activity_Type"] == cfg.HEADLINE_TYPE].copy()
    clog(f"{cfg.HEADLINE_TYPE}-only subset", len(out_ic50), len(out_all))

    def w(frame, fn):
        p = os.path.join(HERE, fn)
        frame.to_csv(p, index=False)
        print(f"    -> {fn:<48} {len(frame):>9,} rows, "
              f"{frame['Clean_Isomeric_SMILES'].nunique():>8,} compounds")

    print("\n  BindingDB outputs:")
    w(flagged, "bindingdb_kinase_all_types_pains_flagged.csv")
    w(out_all, "bindingdb_kinase_all_types.csv")
    w(out_ic50, "bindingdb_kinase_ic50.csv")

    # --- merge with the ChEMBL corpus ---------------------------------------
    print("\n  merging with the ChEMBL corpus ...")
    for chembl_fn, merged_fn in (("kinase_corpus_all_types.csv",
                                  "merged_kinase_all_types.csv"),
                                 ("kinase_corpus_ic50.csv",
                                  "merged_kinase_ic50.csv")):
        cp = os.path.join(HERE, chembl_fn)
        if not os.path.exists(cp):
            print(f"    SKIP {chembl_fn}: not found")
            continue
        ce = pd.read_csv(cp)
        # COLUMN-NAME MISMATCH. `kinase_corpus_ic50.csv`
        # names its activity columns IC50_nM and pIC50; every other corpus in
        # this folder uses value_nM and p_value. The reindex below silently
        # turned the missing names into ALL-NaN for every ChEMBL IC50 row, the
        # groupby median then skipped them, and ChEMBL's ~26,900 exclusive IC50
        # records were lost from merged_/merged3_/merged4_kinase_ic50.csv
        # without a single warning. The all-types chain was never affected
        # because kinase_corpus_all_types.csv already uses the right names.
        ce = ce.rename(columns={"IC50_nM": "value_nM", "pIC50": "p_value"})
        missing = [c for c in ("value_nM", "p_value") if c not in ce.columns]
        if missing:
            raise SystemExit(
                f"  STOP: {chembl_fn} has no {missing} column after renaming. "
                f"Merging it would produce NaN activity values for every "
                f"ChEMBL row. Columns present: {list(ce.columns)}")
        ce["Source"] = "ChEMBL"
        ce["Target_Accession"] = ce.get("Target_ChEMBL_ID")
        bd = out_all if "all_types" in chembl_fn else out_ic50
        keep = ["Clean_Isomeric_SMILES", "Activity_Type", "value_nM",
                "n_records", "Target_Gene", "is_rtk", "PAINS_flag",
                "p_value", "Source", "Target_Accession"]
        m = pd.concat([ce.reindex(columns=keep), bd.reindex(columns=keep)],
                      ignore_index=True)
        # reindex() SILENTLY creates an all-NaN column for any name the frame
        # does not have, and the groupby median below then skips those rows
        # without a word. That is how ChEMBL's ~26,900 exclusive IC50 records
        # were lost. Never let a NaN activity reach the merge.
        _bad = int(m["value_nM"].isna().sum())
        if _bad:
            raise SystemExit(
                f"  STOP: {_bad:,} of {len(m):,} rows have NaN value_nM after "
                f"the concat. A source frame is missing that column under that "
                f"name - check for IC50_nM / pIC50 instead of value_nM / "
                f"p_value. Merging would drop those rows silently.")
        n = len(m)
        # Dedup across sources on GENE + structure + type: the two databases
        # identify the same target by different keys, so the accession cannot
        # be the join. Median again, so a compound measured in both is one row.
        m = (m.groupby(["Target_Gene", "Clean_Isomeric_SMILES", "Activity_Type"],
                       as_index=False)
             .agg(value_nM=("value_nM", "median"),
                  n_records=("n_records", "sum"),
                  is_rtk=("is_rtk", "first"),
                  PAINS_flag=("PAINS_flag", "first"),
                  Source=("Source", lambda s: "+".join(sorted(set(s))))))
        m["p_value"] = 9.0 - np.log10(m["value_nM"].astype(float))
        m = cfg.clip_implausible(m, label="merged ")
        clog(f"merged {merged_fn} after cross-source dedup", len(m), n)
        print(f"      sources: "
              f"{m['Source'].value_counts().to_dict()}")
        w(m, merged_fn)

    pd.DataFrame(COUNTS).to_csv(
        os.path.join(cfg.RESULTS_DIR, "bindingdb_curation_counts.csv"),
        index=False)
    print(f"\n  total {(time.time()-t0)/60:.1f} min")
    print("  NEXT: run 05_decontaminate.py on the merged files before any "
          "model sees them.")


if __name__ == "__main__":
    main()
