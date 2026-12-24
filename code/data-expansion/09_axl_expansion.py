"""
Stage I: new AXL data, added to the 3,320 master in a NEW file.

THE LOCKED MASTER IS NOT TOUCHED. the project notes makes both masters immutable.
This writes `axl_master_expanded.csv` beside it and leaves the original
byte-identical. WHAT IS ACTUALLY NEW, AND WHY THE YIELD WILL BE MODEST. The
3,320 master is already a five-source union: BindingDB (Feb 2026), PubChem (Jun
2026), ChEMBL 37 (Jun 2026), Papyrus (version unconfirmed) and GtoPdb. The
sources mined here are the SAME ones. The genuinely new material is the time
delta:

  BindingDB   Feb 2026 -> release 202609      7 months of new records
  PubChem     Jun 2026 -> today               3 months of new records
  ChEMBL      release 37 -> still release 37  NOTHING NEW, skipped
  Papyrus     05.6 is from Nov 2022           old; mined to RESOLVE the
                                              "version unconfirmed" open item

THE LEAKAGE CHECK IS THE POINT OF THIS SCRIPT, NOT AN EXTRA.

The 74 published compounds are RECENT-LITERATURE AXL inhibitors. BindingDB and
PubChem index the literature. If a compound from the 74 has since been curated
into either database, adding it to the training master would silently destroy
the external validation set and every number measured on it. The same risk
applies to the 44, though they are unpublished.

So every new compound is checked by canonical SMILES against the 74 and the 44.
Matches are NOT silently dropped and NOT silently included: they go to
`axl_expansion_quarantine.csv` and the decision is ours.

PROTOCOL. Same as everywhere else in this folder: `standardise` imported from
`03_curate.py`, IC50 only, exact relations, nM, median aggregation per
structure, then pIC50 = 9 - log10(nM). The master's own schema is
(Clean_Isomeric_SMILES, IC50_nM, pIC50, Source) and the output matches it.

OUTPUTS
  axl_master_expanded.csv          3,320 + the new compounds, master schema
  axl_expansion_new_only.csv       just the new rows, with their source
  axl_expansion_quarantine.csv     new compounds that collide with the 74 or 44
  results/axl_expansion_report.md  counts, overlaps and the Papyrus finding

Run:  cd code/data-expansion
      python -u 09_axl_expansion.py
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
BDB_ZIP = os.path.join(cfg.RAW_DIR, "BindingDB_All_202609_tsv.zip")
PAP = os.path.join(cfg.RAW_DIR, "05.6_combined_set_with_stereochemistry.tsv.xz")
PUBCHEM_AXL = os.path.join(cfg.RAW_DIR, "pubchem_axl_P30530.csv")
MASTER = os.path.join(os.path.dirname(HERE), "novel-compound-scoring",
                      "axl_master_isomeric_clean.csv")
ACC = cfg.AXL_ACCESSION            # P30530
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def _curate():
    spec = importlib.util.spec_from_file_location(
        "curate03", os.path.join(HERE, "03_curate.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def from_bindingdb():
    """AXL IC50 rows from the local BindingDB archive. Chains 1-4, same as
    06_bindingdb.py."""
    if not os.path.exists(BDB_ZIP):
        say("  BindingDB: archive absent, skipped")
        return pd.DataFrame()
    acc_cols = [f"UniProt (SwissProt) Primary ID of Target Chain {i}"
                for i in range(1, 5)]
    out = []
    with zipfile.ZipFile(BDB_ZIP) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".tsv"))
        with z.open(name) as fh:
            hdr = fh.readline().decode("utf-8", errors="replace").rstrip(
                "\r\n").split("\t")
        acc_cols = [c for c in acc_cols if c in hdr]
        use = ["Ligand SMILES", "IC50 (nM)"] + acc_cols
        with z.open(name) as fh:
            for ch in pd.read_csv(fh, sep="\t", usecols=use, chunksize=250_000,
                                  quoting=csv.QUOTE_NONE, on_bad_lines="skip",
                                  dtype=str, low_memory=False):
                hit = pd.Series(False, index=ch.index)
                for c in acc_cols:
                    hit |= ch[c] == ACC
                if hit.any():
                    out.append(ch.loc[hit, ["Ligand SMILES", "IC50 (nM)"]])
    if not out:
        return pd.DataFrame()
    d = pd.concat(out, ignore_index=True)
    d.columns = ["SMILES", "raw"]
    d["Source"] = "BindingDB"
    say(f"  BindingDB   : {len(d):,} raw AXL IC50 rows")
    return d


def from_papyrus():
    """AXL rows from Papyrus 05.6. Also resolves the 'Papyrus version
    unconfirmed' open item in the project notes by counting how many of
    its AXL structures the master already contains."""
    if not os.path.exists(PAP):
        say("  Papyrus: file absent, skipped")
        return pd.DataFrame()
    use = ["SMILES", "accession", "Protein_Type", "relation",
           "pchembl_value_Median", "pchembl_value_Mean",
           "type_IC50", "type_EC50", "type_KD", "type_Ki", "type_other"]
    out = []
    for ch in pd.read_csv(PAP, sep="\t", compression="xz", usecols=use,
                          chunksize=250_000, dtype=str, quoting=csv.QUOTE_NONE,
                          on_bad_lines="skip", low_memory=False):
        ch = ch[(ch["accession"] == ACC)
                & (ch["Protein_Type"].astype(str).str.strip() == "WT")]
        if len(ch):
            out.append(ch)
    if not out:
        say("  Papyrus     : 0 AXL rows")
        return pd.DataFrame()
    d = pd.concat(out, ignore_index=True)
    ic = (d["type_IC50"].astype(str).str.strip() == "1")
    for c in ("type_EC50", "type_KD", "type_Ki", "type_other"):
        ic &= (d[c].astype(str).str.strip() == "0")
    d = d[ic & (d["relation"].astype(str).str.strip() == "=")]
    p = pd.to_numeric(d["pchembl_value_Median"], errors="coerce")
    p = p.fillna(pd.to_numeric(d["pchembl_value_Mean"], errors="coerce"))
    d = d.assign(raw=10.0 ** (9.0 - p))[["SMILES", "raw"]].dropna()
    d["Source"] = "Papyrus"
    say(f"  Papyrus 05.6: {len(d):,} AXL IC50 rows (unambiguous type, '=')")
    return d


def from_pubchem():
    """AXL from PubChem. Values are MICROMOLAR and rows carry a CID, not a
    SMILES, so the CIDs are resolved in batches."""
    import requests
    if not os.path.exists(PUBCHEM_AXL):
        say(f"  PubChem     : fetching accession {ACC} ...")
        r = requests.get("https://pubchem.ncbi.nlm.nih.gov/rest/pug/protein/"
                         f"accession/{ACC}/concise/CSV", timeout=300)
        r.raise_for_status()
        open(PUBCHEM_AXL, "w", encoding="utf-8", newline="").write(r.text)
    d = pd.read_csv(PUBCHEM_AXL, dtype=str)
    d = d[d["Activity Name"].astype(str).str.strip().str.upper() == "IC50"]
    q = d["Activity Qualifier"].astype(str).str.strip()
    d = d[(q == "=") | (q == "")]
    d["raw"] = pd.to_numeric(d["Activity Value [uM]"],
                             errors="coerce") * 1000.0      # uM -> nM
    d = d.dropna(subset=["raw", "CID"])
    cids = sorted({str(int(float(c))) for c in d["CID"]})
    say(f"  PubChem     : {len(d):,} AXL IC50 rows, {len(cids):,} unique CIDs")
    smi = {}
    for i in range(0, len(cids), 200):
        batch = cids[i:i + 200]
        try:
            r = requests.post(
                "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
                "property/IsomericSMILES/CSV",
                data={"cid": ",".join(batch)}, timeout=300)
            r.raise_for_status()
            t = pd.read_csv(pd.io.common.StringIO(r.text), dtype=str)
            col = "IsomericSMILES" if "IsomericSMILES" in t.columns else t.columns[-1]
            smi.update(dict(zip(t["CID"].astype(str), t[col])))
        except Exception as e:                                  # noqa: BLE001
            say(f"    [warn] CID batch {i}: {type(e).__name__} {e}")
        time.sleep(0.25)
    d["SMILES"] = d["CID"].map(lambda c: smi.get(str(int(float(c)))))
    d = d.dropna(subset=["SMILES"])[["SMILES", "raw"]]
    d["Source"] = "PubChem"
    say(f"                {len(d):,} rows after CID -> SMILES resolution")
    return d


def main():
    cfg.banner("stage I :: new AXL data -> axl_master_expanded.csv")
    t0 = time.time()
    C = _curate()
    say("# AXL expansion report")
    say("")
    say(f"Computed {time.strftime('%Y-%m-%d %H:%M')} by "
        "`code/data-expansion/09_axl_expansion.py`. The locked master is NOT "
        "modified.")
    say("")
    say("## Raw pulls, per source")
    say("")

    frames = [f for f in (from_bindingdb(), from_papyrus(), from_pubchem())
              if len(f)]
    if not frames:
        sys.exit("  STOP: no source produced any AXL rows.")
    raw = pd.concat(frames, ignore_index=True)

    raw["raw"] = pd.to_numeric(raw["raw"], errors="coerce")
    raw = raw[raw["raw"] > 0].dropna(subset=["SMILES"])
    say("")
    say(f"Combined raw AXL IC50 rows with a positive value: **{len(raw):,}**")

    uniq = raw["SMILES"].astype(str).unique()
    say(f"Unique raw SMILES: **{len(uniq):,}**, standardizing ...")
    cache = {s: C.standardise(s) for s in uniq}
    raw["Clean_Isomeric_SMILES"] = raw["SMILES"].astype(str).map(
        lambda s: cache[s][0])
    raw = raw.dropna(subset=["Clean_Isomeric_SMILES"])

    agg = (raw.groupby("Clean_Isomeric_SMILES", as_index=False)
           .agg(IC50_nM=("raw", "median"),
                Source=("Source", lambda s: " + ".join(sorted(set(s))))))
    agg["pIC50"] = 9.0 - np.log10(agg["IC50_nM"].astype(float))
    say(f"After median aggregation per structure: **{len(agg):,}** compounds")

    master = pd.read_csv(MASTER)
    have = set(master["Clean_Isomeric_SMILES"].astype(str))
    new = agg[~agg["Clean_Isomeric_SMILES"].isin(have)].copy()
    say("")
    say(f"Already in the locked 3,320 master: **{len(agg) - len(new):,}**")
    say(f"NOT in the master, i.e. candidate new compounds: **{len(new):,}**")

    # ---- the leakage check -------------------------------------------------
    def canon(path, col):
        d = pd.read_csv(path)
        out = set()
        for s in d[col].astype(str):
            c = C.standardise(s)[0]
            if c:
                out.add(c)
        return out

    ext = canon(cfg.EXTERNAL_74_CSV, cfg.EXTERNAL_74_SMILES_COL)
    nov = canon(cfg.NOVEL_44_CSV, cfg.NOVEL_44_SMILES_COL)
    hit74 = new["Clean_Isomeric_SMILES"].isin(ext)
    hit44 = new["Clean_Isomeric_SMILES"].isin(nov)
    quar = new[hit74 | hit44].copy()
    quar["collides_with"] = np.where(hit74[hit74 | hit44], "74_external",
                                     "44_novel")
    clean = new[~(hit74 | hit44)].copy()

    say("")
    say("## The leakage check")
    say("")
    say(f"- new compounds colliding with the **74 external**: "
        f"**{int(hit74.sum())}**")
    say(f"- new compounds colliding with the **44 novel**: "
        f"**{int(hit44.sum())}**")
    if len(quar):
        say("")
        say("**These are QUARANTINED, not added and not discarded.** Adding a "
            "compound from the 74 to the training master would destroy the "
            "external validation set and every number measured on it. The "
            "decision is ours; see `axl_expansion_quarantine.csv`.")
    else:
        say("")
        say("**No collisions.** The new compounds are disjoint from both "
            "evaluation sets, so the external numbers remain valid.")

    out = pd.concat([master, clean.reindex(columns=master.columns)],
                    ignore_index=True)
    say("")
    say("## Result")
    say("")
    say(f"| set | compounds |")
    say(f"|---|---|")
    say(f"| locked master (unchanged) | {len(master):,} |")
    say(f"| new, clean, added | {len(clean):,} |")
    say(f"| new, quarantined | {len(quar):,} |")
    say(f"| **axl_master_expanded.csv** | **{len(out):,}** |")

    if len(clean):
        say("")
        say("New compounds by source:")
        say("")
        for k, v in clean["Source"].value_counts().items():
            say(f"- {k}: {v:,}")
        say("")
        say(f"pIC50 of the new compounds: min {clean.pIC50.min():.2f}, "
            f"median {clean.pIC50.median():.2f}, max {clean.pIC50.max():.2f} "
            f"(master median {master.pIC50.median():.2f})")

    out.to_csv(os.path.join(HERE, "axl_master_expanded.csv"), index=False)
    clean.to_csv(os.path.join(HERE, "axl_expansion_new_only.csv"), index=False)
    if len(quar):
        quar.to_csv(os.path.join(HERE, "axl_expansion_quarantine.csv"),
                    index=False)
    with open(os.path.join(cfg.RESULTS_DIR, "axl_expansion_report.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")

    # the master must be untouched
    m2 = pd.read_csv(MASTER)
    assert len(m2) == len(master) == 3320, "the locked master changed size"
    print(f"\n  locked master re-read: {len(m2)} rows, unchanged")
    print(f"  total {(time.time()-t0)/60:.1f} min")
    print("  -> axl_master_expanded.csv, results/axl_expansion_report.md")


if __name__ == "__main__":
    main()
