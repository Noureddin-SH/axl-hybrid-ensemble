"""
Stage G: Papyrus 05.6, curated to the SAME protocol, then merged three ways.

WHY. After stage F the merged ChEMBL+BindingDB kinase corpus is 216,088
compounds on the IC50 track. Papyrus aggregates ChEMBL, ExCAPE-DB and others
into roughly 60M bioactivity points, so its kinase slice brings ExCAPE and
PubChem-derived records that neither prior source indexes.

THE PROTOCOL IS NOT RE-INVENTED. `standardise` and the PAINS catalog are
IMPORTED from `03_curate.py`, exactly as `06_bindingdb.py` does, so all three
sources pass through one standardizer.

FOUR THINGS SPECIFIC TO PAPYRUS, EACH OF WHICH WOULD CORRUPT THE CORPUS IF
HANDLED CARELESSLY.

  1 UNITS. Papyrus stores pchembl (log molar), not nM. The other two corpora
    store `value_nM` and derive `p_value` from it. Converted here with
    nM = 10 ** (9 - pchembl) so every corpus carries both columns on the same
    definition.

  2 THE SMILES ARE NOT STANDARDISED. The README says so explicitly for the
    with-stereochemistry file and recommends standardizing before use. That is
    exactly what this stage does. The with-stereochemistry file is the right
    one regardless, because the master is built on isomeric SMILES.

  3 MIXED ACTIVITY TYPES PER ROW. `type_IC50`, `type_EC50`, `type_KD`,
    `type_Ki` and `type_other` are binary indicators that become
    semicolon-separated lists when one compound-protein pair aggregates
    several assay types. A row reading "1;0;1" is part IC50 and part something
    else, and calling it IC50 would silently mislabel it. Only rows with a
    single unambiguous type are kept; the mixed ones are counted and dropped.

  4 MUTANTS. `Protein_Type` is "WT" or an underscore-separated mutation list.
    ChEMBL and BindingDB rows in this project carry no mutation distinction,
    so a mutant row would collapse into the wild-type median at the merge and
    mix different biology under one gene. WT only; mutants counted and dropped.

Censored values are dropped on `relation == "="`, matching the master's rule
and the other two stages.

OUTPUTS
  papyrus_kinase_all_types_pains_flagged.csv
  papyrus_kinase_all_types.csv
  papyrus_kinase_ic50.csv
  merged3_kinase_all_types.csv     ChEMBL + BindingDB + Papyrus
  merged3_kinase_ic50.csv          ChEMBL + BindingDB + Papyrus, IC50 only
  results/papyrus_curation_counts.csv

Run 05_decontaminate.py on the merged3 files before any model sees them.

Run:  cd code/data-expansion
      python -u 07_papyrus.py
"""
import csv
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

import expansion_config as cfg

HERE = os.path.dirname(os.path.abspath(__file__))
ACT = os.path.join(cfg.RAW_DIR, "05.6_combined_set_with_stereochemistry.tsv.xz")
CHUNK = 250_000

TYPE_COLS = {"IC50": "type_IC50", "EC50": "type_EC50",
             "Kd": "type_KD", "Ki": "type_Ki"}
COUNTS = []


def clog(step, n_out, n_in=None):
    print(f"  {step:<52} {n_out:>10,}"
          + (f"   (from {n_in:,}, -{n_in - n_out:,})" if n_in is not None else ""),
          flush=True)
    COUNTS.append(dict(step=step, n_in=n_in, n_out=n_out))


def _load_curate_module():
    """03_curate.py cannot be imported by name (leading digit). Same code, not
    a copy, so the three sources cannot drift apart."""
    spec = importlib.util.spec_from_file_location(
        "curate03", os.path.join(HERE, "03_curate.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def single_type(frame):
    """Return the unambiguous activity type per row, or NA.

    A Papyrus row aggregates several measurements. Its type_* columns are '1'
    or '0', or a semicolon-separated list when the aggregate mixes types. Only
    rows where exactly one of the four types is uniformly 1, type_other is
    uniformly 0, and no column carries a ';' are typed. Everything else is
    ambiguous and is dropped rather than guessed."""
    cols = list(TYPE_COLS.values()) + ["type_other"]
    mixed = pd.Series(False, index=frame.index)
    for c in cols:
        mixed |= frame[c].astype(str).str.contains(";", na=False)
    other = frame["type_other"].astype(str).str.strip() == "1"
    out = pd.Series(pd.NA, index=frame.index, dtype="object")
    n_hot = pd.Series(0, index=frame.index)
    for typ, c in TYPE_COLS.items():
        hot = frame[c].astype(str).str.strip() == "1"
        n_hot += hot.astype(int)
        out = out.mask(hot & out.isna(), typ)
    ok = (~mixed) & (~other) & (n_hot == 1)
    return out.where(ok), int(mixed.sum()), int((n_hot != 1).sum())


def main():
    cfg.banner("stage G :: Papyrus 05.6, curated to the ChEMBL protocol")
    t0 = time.time()
    if not os.path.exists(ACT):
        sys.exit(f"  STOP: {ACT} not found. Download it first.")

    C = _load_curate_module()
    print("  standardization imported from 03_curate.py (same code, not a copy)")

    tg = pd.read_csv(os.path.join(cfg.RESULTS_DIR, "targets_resolved.csv"))
    tg["is_rtk"] = tg["gene"].isin(cfg.RTK_GENES)
    acc2gene = dict(zip(tg["accession"], tg["gene"]))
    acc2rtk = dict(zip(tg["accession"], tg["is_rtk"]))
    kinase_acc = set(tg["accession"].dropna())
    print(f"  kinase accessions: {len(kinase_acc)} | AXL = {cfg.AXL_ACCESSION}\n")

    usecols = (["SMILES", "accession", "Protein_Type", "relation",
                "pchembl_value_Median", "pchembl_value_Mean", "source"]
               + list(TYPE_COLS.values()) + ["type_other"])
    parts, n_raw, n_mut, n_mixed, n_multi = [], 0, 0, 0, 0
    print(f"  streaming {os.path.basename(ACT)} in {CHUNK:,}-row chunks",
          flush=True)
    for ch in pd.read_csv(ACT, sep="\t", compression="xz", usecols=usecols,
                          chunksize=CHUNK, dtype=str, quoting=csv.QUOTE_NONE,
                          on_bad_lines="skip", low_memory=False):
        n_raw += len(ch)
        ch = ch[ch["accession"].isin(kinase_acc)]
        if len(ch):
            n = len(ch)
            ch = ch[ch["Protein_Type"].astype(str).str.strip() == "WT"]
            n_mut += n - len(ch)
        if len(ch):
            typ, nm, nx = single_type(ch)
            n_mixed += nm
            n_multi += nx
            ch = ch.assign(Activity_Type=typ).dropna(subset=["Activity_Type"])
        if len(ch):
            parts.append(ch)
        if n_raw % (CHUNK * 8) == 0:
            print(f"    {n_raw:,} rows scanned, "
                  f"{sum(len(p) for p in parts):,} kept "
                  f"[{(time.time()-t0)/60:.1f} min]", flush=True)

    clog("Papyrus rows scanned", n_raw)
    if not parts:
        sys.exit("  STOP: no kinase rows matched.")
    df = pd.concat(parts, ignore_index=True)
    del parts
    clog("kinase + WT + unambiguously typed", len(df), n_raw)
    print(f"    mutant rows dropped                 {n_mut:,}")
    print(f"    rows with mixed (';') type lists    {n_mixed:,}")
    print(f"    rows not exactly one activity type  {n_multi:,}")

    n = len(df)
    df = df[df["accession"] != cfg.AXL_ACCESSION].copy()
    clog(f"drop ALL AXL records ({cfg.AXL_ACCESSION})", len(df), n)
    assert cfg.AXL_ACCESSION not in set(df["accession"]), "AXL survived"

    n = len(df)
    df = df[df["relation"].astype(str).str.strip() == "="]
    clog("keep exact relations only ('=')", len(df), n)

    # pchembl -> nM, so every corpus carries value_nM and p_value identically
    p = pd.to_numeric(df["pchembl_value_Median"], errors="coerce")
    p = p.fillna(pd.to_numeric(df["pchembl_value_Mean"], errors="coerce"))
    df["p_value"] = p
    n = len(df)
    df = df[df["p_value"].notna() & np.isfinite(df["p_value"])]
    clog("drop rows with no usable pchembl", len(df), n)
    df["value_nM"] = 10.0 ** (9.0 - df["p_value"].astype(float))

    n = len(df)
    df = df.dropna(subset=["SMILES"])
    df = df[df["SMILES"].astype(str).str.len() > 0]
    clog("drop missing SMILES", len(df), n)

    uniq = df["SMILES"].astype(str).unique()
    print(f"\n  standardizing {len(uniq):,} unique SMILES "
          f"(the README says this file is NOT standardized) ...", flush=True)
    cache = {}
    for i, s in enumerate(uniq, 1):
        cache[s] = C.standardise(s)
        if i % 25_000 == 0:
            print(f"    {i:,} / {len(uniq):,}  [{(time.time()-t0)/60:.1f} min]",
                  flush=True)
    df["Clean_Isomeric_SMILES"] = df["SMILES"].astype(str).map(lambda s: cache[s][0])
    df["PAINS_flag"] = df["SMILES"].astype(str).map(lambda s: cache[s][1])
    n = len(df)
    df = df.dropna(subset=["Clean_Isomeric_SMILES"])   # dropna, not str.len
    clog("drop unparseable / empty after salt strip", len(df), n)

    df["Target_Gene"] = df["accession"].map(acc2gene)
    df["is_rtk"] = df["accession"].map(acc2rtk).fillna(False).astype(bool)
    df["Source"] = "Papyrus"

    n = len(df)
    flagged = (df.groupby(["accession", "Clean_Isomeric_SMILES", "Activity_Type"],
                          as_index=False)
               .agg(value_nM=("value_nM", "median"),
                    n_records=("value_nM", "size"),
                    Target_Gene=("Target_Gene", "first"),
                    is_rtk=("is_rtk", "first"),
                    PAINS_flag=("PAINS_flag", "first"),
                    Source=("Source", "first")))
    clog("after median dedup (target, structure, type)", len(flagged), n)
    flagged["p_value"] = 9.0 - np.log10(flagged["value_nM"].astype(float))
    flagged = cfg.clip_implausible(flagged, label="Papyrus ")
    flagged = flagged.rename(columns={"accession": "Target_Accession"})

    n_pains = int(flagged["PAINS_flag"].sum())
    out_all = flagged[~flagged["PAINS_flag"].astype(bool)].copy()
    clog(f"drop PAINS ({n_pains:,} flagged)", len(out_all), len(flagged))
    out_ic50 = out_all[out_all["Activity_Type"] == cfg.HEADLINE_TYPE].copy()
    clog(f"{cfg.HEADLINE_TYPE}-only subset", len(out_ic50), len(out_all))

    def w(frame, fn):
        frame.to_csv(os.path.join(HERE, fn), index=False)
        print(f"    -> {fn:<48} {len(frame):>9,} rows, "
              f"{frame['Clean_Isomeric_SMILES'].nunique():>8,} compounds")

    print("\n  Papyrus outputs:")
    w(flagged, "papyrus_kinase_all_types_pains_flagged.csv")
    w(out_all, "papyrus_kinase_all_types.csv")
    w(out_ic50, "papyrus_kinase_ic50.csv")

    # --- three-way merge ----------------------------------------------------
    print("\n  merging ChEMBL + BindingDB + Papyrus ...")
    keep = ["Clean_Isomeric_SMILES", "Activity_Type", "value_nM", "n_records",
            "Target_Gene", "is_rtk", "PAINS_flag", "p_value", "Source"]
    for base_fn, pap, merged_fn in (
            ("merged_kinase_all_types.csv", out_all, "merged3_kinase_all_types.csv"),
            ("merged_kinase_ic50.csv", out_ic50, "merged3_kinase_ic50.csv")):
        bp = os.path.join(HERE, base_fn)
        if not os.path.exists(bp):
            print(f"    SKIP {base_fn}: not found; run 06_bindingdb.py first")
            continue
        base = pd.read_csv(bp)
        m = pd.concat([base.reindex(columns=keep), pap.reindex(columns=keep)],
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
        m = (m.groupby(["Target_Gene", "Clean_Isomeric_SMILES", "Activity_Type"],
                       as_index=False)
             .agg(value_nM=("value_nM", "median"),
                  n_records=("n_records", "sum"),
                  is_rtk=("is_rtk", "first"),
                  PAINS_flag=("PAINS_flag", "first"),
                  Source=("Source", lambda s: "+".join(
                      sorted({x for v in s for x in str(v).split("+")})))))
        m["p_value"] = 9.0 - np.log10(m["value_nM"].astype(float))
        m = cfg.clip_implausible(m, label="merged ")
        clog(f"merged {merged_fn} after cross-source dedup", len(m), n)
        vc = m["Source"].value_counts()
        print(f"      sources: {vc.head(8).to_dict()}")
        w(m, merged_fn)

    pd.DataFrame(COUNTS).to_csv(
        os.path.join(cfg.RESULTS_DIR, "papyrus_curation_counts.csv"), index=False)
    print(f"\n  total {(time.time()-t0)/60:.1f} min")
    print("  NEXT: add the merged3_* files to 05_decontaminate.py and re-run, "
          "then run 04_similarity.py against them.")


if __name__ == "__main__":
    main()
