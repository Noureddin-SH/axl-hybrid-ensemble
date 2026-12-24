"""
Stage H2: curate the PubChem kinase pull and merge four sources.

INPUT: raw/pubchem/<accession>.csv, one file per kinase target, written by
08a_pubchem_pull.py. The filename IS the UniProt accession - the endpoint was
queried per accession, so target identity never has to be inferred from the
assay text.

THREE THINGS SPECIFIC TO PUBCHEM.

  1 UNITS ARE MICROMOLAR. Every other corpus in this folder is nM.
    nM = uM * 1000. the project notes has a section titled "The PubChem
    unit assumption is verified" for the master; the same assumption is applied
    here and is the reason this conversion is stated rather than buried.

  2 NO SMILES COLUMN. Rows carry a CID. CIDs are resolved to isomeric SMILES
    in batches of 200 through PUG-REST, cached to raw/pubchem_cid_smiles.csv so
    a re-run costs nothing.

  3 IT IS THE NOISIEST SOURCE. PubChem carries single-concentration screens and
    inconsistent assay protocols alongside good dose-response work. The
    `Source` column keeps it separable, and `merged3_*` (without PubChem) is
    kept beside `merged4_*` (with it) so the choice stays ours rather
    than being baked into one file.

`Activity Qualifier` is filtered to '=', matching the master's
`standard_relation == '='` rule, and the standardizer is imported from
03_curate.py like every other stage.

OUTPUTS
  pubchem_kinase_all_types.csv, pubchem_kinase_ic50.csv
  merged4_kinase_all_types.csv, merged4_kinase_ic50.csv
  results/pubchem_curation_counts.csv

Run:  cd code/data-expansion
      python -u 08b_pubchem_curate.py
"""
import glob
import importlib.util
import io
import os
import sys
import time

import numpy as np
import pandas as pd

import expansion_config as cfg

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(cfg.RAW_DIR, "pubchem")
CID_CACHE = os.path.join(cfg.RAW_DIR, "pubchem_cid_smiles.csv")
TYPES = {"IC50": "IC50", "KI": "Ki", "KD": "Kd", "EC50": "EC50"}
COUNTS = []


def clog(step, n_out, n_in=None):
    print(f"  {step:<52} {n_out:>10,}"
          + (f"   (from {n_in:,}, -{n_in - n_out:,})" if n_in is not None else ""),
          flush=True)
    COUNTS.append(dict(step=step, n_in=n_in, n_out=n_out))


def _curate():
    spec = importlib.util.spec_from_file_location(
        "curate03", os.path.join(HERE, "03_curate.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def resolve_cids(cids):
    """CID -> isomeric SMILES, cached on disk."""
    import requests
    known = {}
    if os.path.exists(CID_CACHE):
        c = pd.read_csv(CID_CACHE, dtype=str)
        known = dict(zip(c["CID"], c["SMILES"]))
        print(f"  CID cache: {len(known):,} already resolved")
    todo = [c for c in cids if c not in known]
    print(f"  resolving {len(todo):,} new CIDs in batches of 200 ...", flush=True)
    t0 = time.time()
    for i in range(0, len(todo), 200):
        batch = todo[i:i + 200]
        # 502 Bad Gateway and 503 ServerBusy are both transient and both
        # occurred on the first run. Retry either, geometrically; only a
        # persistent failure drops the batch, and because the cache stores
        # successes only, a re-run retries exactly the dropped batches.
        try:
            t = None
            for attempt in range(5):
                r = requests.post(
                    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
                    "property/IsomericSMILES/CSV",
                    data={"cid": ",".join(batch)}, timeout=300)
                if r.status_code in (502, 503, 504):
                    time.sleep(3 * (attempt + 1))
                    continue
                r.raise_for_status()
                t = pd.read_csv(io.StringIO(r.text), dtype=str)
                break
            if t is None:
                raise RuntimeError("still failing after 5 attempts")
            col = ("IsomericSMILES" if "IsomericSMILES" in t.columns
                   else ("SMILES" if "SMILES" in t.columns else t.columns[-1]))
            known.update(dict(zip(t["CID"].astype(str), t[col])))
        except Exception as e:                                  # noqa: BLE001
            print(f"    [warn] batch {i}: {type(e).__name__} {e}", flush=True)
        time.sleep(0.25)
        if (i // 200) % 25 == 0 and i:
            print(f"    {i:,}/{len(todo):,}  [{(time.time()-t0)/60:.1f} min]",
                  flush=True)
        if (i // 200) % 100 == 0:
            pd.DataFrame({"CID": list(known), "SMILES": list(known.values())}
                         ).to_csv(CID_CACHE, index=False)
    pd.DataFrame({"CID": list(known), "SMILES": list(known.values())}
                 ).to_csv(CID_CACHE, index=False)
    return known


def main():
    cfg.banner("stage H2 :: PubChem curation and the four-way merge")
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(RAW, "*.csv")))
    files = [f for f in files if os.path.getsize(f) > 0]
    if not files:
        sys.exit(f"  STOP: no files in {RAW}; run 08a_pubchem_pull.py first")
    print(f"  {len(files)} non-empty target files")

    C = _curate()
    tg = pd.read_csv(os.path.join(cfg.RESULTS_DIR, "targets_resolved.csv"))
    tg["is_rtk"] = tg["gene"].isin(cfg.RTK_GENES)
    acc2gene = dict(zip(tg["accession"], tg["gene"]))
    acc2rtk = dict(zip(tg["accession"], tg["is_rtk"]))

    parts = []
    for f in files:
        acc = os.path.splitext(os.path.basename(f))[0]
        try:
            d = pd.read_csv(f, dtype=str, on_bad_lines="skip", low_memory=False)
        except Exception:                                       # noqa: BLE001
            continue
        need = {"Activity Name", "Activity Qualifier",
                "Activity Value [uM]", "CID"}
        if not need.issubset(d.columns):
            continue
        d = d[list(need)].copy()
        d["Target_Accession"] = acc
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    del parts
    clog("PubChem rows read", len(df))

    n = len(df)
    df = df[df["Target_Accession"] != cfg.AXL_ACCESSION]
    clog(f"drop AXL ({cfg.AXL_ACCESSION}) if present", len(df), n)
    assert cfg.AXL_ACCESSION not in set(df["Target_Accession"]), "AXL survived"

    n = len(df)
    df["Activity_Type"] = (df["Activity Name"].astype(str).str.strip()
                           .str.upper().map(TYPES))
    df = df.dropna(subset=["Activity_Type"])
    clog(f"keep activity types {sorted(set(TYPES.values()))}", len(df), n)

    n = len(df)
    q = df["Activity Qualifier"].astype(str).str.strip()
    df = df[(q == "=") | (q == "") | (q == "nan")]
    clog("keep exact relations only ('=')", len(df), n)

    n = len(df)
    df["value_nM"] = pd.to_numeric(df["Activity Value [uM]"],
                                   errors="coerce") * 1000.0   # uM -> nM
    df = df[df["value_nM"] > 0]
    clog("uM -> nM, drop non-positive / unparseable", len(df), n)

    n = len(df)
    df = df.dropna(subset=["CID"])
    df["CID"] = df["CID"].map(
        lambda c: str(int(float(c))) if str(c).strip() not in ("", "nan") else None)
    df = df.dropna(subset=["CID"])
    clog("drop rows with no CID", len(df), n)

    smi = resolve_cids(sorted(set(df["CID"])))
    n = len(df)
    df["SMILES"] = df["CID"].map(smi)
    df = df.dropna(subset=["SMILES"])
    clog("after CID -> SMILES resolution", len(df), n)

    uniq = df["SMILES"].astype(str).unique()
    print(f"\n  standardizing {len(uniq):,} unique SMILES ...", flush=True)
    cache = {}
    for i, s in enumerate(uniq, 1):
        cache[s] = C.standardise(s)
        if i % 25_000 == 0:
            print(f"    {i:,}/{len(uniq):,}  [{(time.time()-t0)/60:.1f} min]",
                  flush=True)
    df["Clean_Isomeric_SMILES"] = df["SMILES"].astype(str).map(lambda s: cache[s][0])
    df["PAINS_flag"] = df["SMILES"].astype(str).map(lambda s: cache[s][1])
    n = len(df)
    df = df.dropna(subset=["Clean_Isomeric_SMILES"])
    clog("drop unparseable / empty after salt strip", len(df), n)

    df["Target_Gene"] = df["Target_Accession"].map(acc2gene)
    df["is_rtk"] = df["Target_Accession"].map(acc2rtk).fillna(False).astype(bool)
    df["Source"] = "PubChem"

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
    flagged = cfg.clip_implausible(flagged, label="PubChem ")

    n_p = int(flagged["PAINS_flag"].sum())
    out_all = flagged[~flagged["PAINS_flag"].astype(bool)].copy()
    clog(f"drop PAINS ({n_p:,} flagged)", len(out_all), len(flagged))
    out_ic50 = out_all[out_all["Activity_Type"] == cfg.HEADLINE_TYPE].copy()
    clog(f"{cfg.HEADLINE_TYPE}-only subset", len(out_ic50), len(out_all))

    def w(frame, fn):
        frame.to_csv(os.path.join(HERE, fn), index=False)
        print(f"    -> {fn:<48} {len(frame):>9,} rows, "
              f"{frame['Clean_Isomeric_SMILES'].nunique():>8,} compounds")

    print("\n  PubChem outputs:")
    w(flagged.rename(columns={}), "pubchem_kinase_all_types_pains_flagged.csv")
    w(out_all, "pubchem_kinase_all_types.csv")
    w(out_ic50, "pubchem_kinase_ic50.csv")

    print("\n  four-way merge (ChEMBL + BindingDB + Papyrus + PubChem) ...")
    keep = ["Clean_Isomeric_SMILES", "Activity_Type", "value_nM", "n_records",
            "Target_Gene", "is_rtk", "PAINS_flag", "p_value", "Source"]
    for base_fn, pc, merged_fn in (
            ("merged3_kinase_all_types.csv", out_all, "merged4_kinase_all_types.csv"),
            ("merged3_kinase_ic50.csv", out_ic50, "merged4_kinase_ic50.csv")):
        bp = os.path.join(HERE, base_fn)
        if not os.path.exists(bp):
            print(f"    SKIP {base_fn}: not found; run 07_papyrus.py first")
            continue
        base = pd.read_csv(bp)
        m = pd.concat([base.reindex(columns=keep), pc.reindex(columns=keep)],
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
        print(f"      sources: {m['Source'].value_counts().head(10).to_dict()}")
        w(m, merged_fn)

    pd.DataFrame(COUNTS).to_csv(
        os.path.join(cfg.RESULTS_DIR, "pubchem_curation_counts.csv"), index=False)
    print(f"\n  total {(time.time()-t0)/60:.1f} min")
    print("  NEXT: 05_decontaminate.py (already extended), then 04_similarity.py")


if __name__ == "__main__":
    main()
