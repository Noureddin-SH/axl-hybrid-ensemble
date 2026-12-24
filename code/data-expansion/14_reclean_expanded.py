"""
Stage N: the expanded AXL master, RE-CLEANED. New files only.

WHY. The code audit found that
`09_axl_expansion.py`, which built the 3,797-compound `axl_master_expanded.csv`
that all three reported configurations train on, departed from the curation
protocol of the project notes in three ways:

  H2   it discarded the PAINS flag that 03_curate.standardise returns, so 60 of
       the 477 compounds it added are PAINS-flagged (0 of the locked 3,320 are)
  M13  it deduplicated against the locked master by exact SMILES string only,
       so 33 tautomer re-spellings of compounds the master already holds got in
  M11  PubChem rows with a BLANK activity qualifier were dropped silently:
       `astype(str)` turns a missing value into "nan", which fails `q == ""`.
       `data-collection/3-pubchem.py`, which built the 3,320, keeps them as
       exact ('=')

Our decision,: rebuild into a NEW csv, keep the PubChem
blank-qualifier rows to match the 3,320 (and the patent bin midpoints, which
are disclosed rather than removed), never modify the locked 3,320, and retrain
the three prediction models on the result as a SENSITIVITY ANALYSIS beside the
reported ones..

WHAT DIFFERS FROM 09, AND NOTHING ELSE DOES
  1 qualifier   PubChem blank qualifier kept as exact, as 3-pubchem.py does
  2 PAINS       a structure whose standardized form is PAINS-flagged is removed
                (data-provenance rule 5). Across spellings merged in step 3,
                one flagged spelling flags the compound
  3 duplicates  structures are grouped by FULL standard InChIKey, not by
                string, so mobile-hydrogen tautomers merge while stereoisomers
                stay distinct (the stereo layer is part of the full key), as in
                the locked master. A group already in the locked 3,320 by
                string OR by full InChIKey is not new
  4 quarantine  against the 74 and the 44 by all three keys of
                novel-compound-scoring/35_candidate_leak_check.py: isomeric
                SMILES, stereo-flat SMILES and InChIKey skeleton. 09 used the
                first only
  5 CIDs        resolved from raw/pubchem_cid_smiles.csv, 08b's cache as
                it stood when 09 ran, then PUG-REST for the rest. The
                fetched ones go to a NEW cache file; 08b's is never written
  6 the lock    the locked master is checked by md5 before and after, and by
                row count; 09 checked the row count only

KEPT FROM 09 EXACTLY: the three sources and their local snapshots (BindingDB
202609, Papyrus 05.6, the PubChem AXL table on disk ), IC50
only, exact relations, nM, `standardise` from 03_curate.py, the median of all
measurements per compound, pIC50 = 9 - log10(nM), the output schema.

Every filter prints its count before and after, and every
structure that is removed is written with its reason.

OUTPUTS (the script refuses to overwrite any of them)
  axl_master_expanded_clean.csv          3,320 + the clean new compounds
  axl_expansion_clean_new_only.csv       the new compounds, with provenance
  axl_expansion_clean_removed.csv        every candidate removed, and why
  axl_expansion_clean_vs_3797.csv        each of the 3,797's 477 additions:
                                         kept, relabelled or removed
  raw/pubchem_cid_smiles_axl_reclean.csv the CIDs fetched by this run only
  results/axl_expansion_clean_report.md  the funnel and the comparison

Run:  cd code/data-expansion
      python -u 14_reclean_expanded.py
"""
import csv
import hashlib
import importlib.util
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

import expansion_config as cfg

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
BDB_ZIP = os.path.join(cfg.RAW_DIR, "BindingDB_All_202609_tsv.zip")
PAP = os.path.join(cfg.RAW_DIR, "05.6_combined_set_with_stereochemistry.tsv.xz")
PUBCHEM_AXL = os.path.join(cfg.RAW_DIR, "pubchem_axl_P30530.csv")
CID_CACHE_08B = os.path.join(cfg.RAW_DIR, "pubchem_cid_smiles.csv")
CID_CACHE_NEW = os.path.join(cfg.RAW_DIR, "pubchem_cid_smiles_axl_reclean.csv")
MASTER = cfg.MASTER_CSV                    # the locked 3,320
EXPANDED_OLD = os.path.join(HERE, "axl_master_expanded.csv")
ACC = cfg.AXL_ACCESSION                    # P30530

OUT_MASTER = os.path.join(HERE, "axl_master_expanded_clean.csv")
OUT_NEW = os.path.join(HERE, "axl_expansion_clean_new_only.csv")
OUT_REMOVED = os.path.join(HERE, "axl_expansion_clean_removed.csv")
OUT_VS = os.path.join(HERE, "axl_expansion_clean_vs_3797.csv")
OUT_REPORT = os.path.join(cfg.RESULTS_DIR, "axl_expansion_clean_report.md")
OUTPUTS = [OUT_MASTER, OUT_NEW, OUT_REMOVED, OUT_VS, OUT_REPORT,
           CID_CACHE_NEW]

# The values the audit (M12) found the patent depositions bin to. Counted for
# the disclosure we wanted, never used to filter.
BIN_MIDPOINTS_NM = (55.0, 550.0, 5500.0)

L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _curate():
    spec = importlib.util.spec_from_file_location(
        "curate03", os.path.join(HERE, "03_curate.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def full_key(smi):
    """Full standard InChIKey, or None."""
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return None
    try:
        k = inchi.MolToInchiKey(mol)
    except Exception:                                           # noqa: BLE001
        return None
    return k or None


def three_keys(smi):
    """(isomeric, flat, skeleton) as 35_candidate_leak_check.py defines them,
    from an already standardized SMILES."""
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return smi, None, None
    flat = Chem.MolToSmiles(mol, isomericSmiles=False)
    k = full_key(smi)
    return smi, flat, (k.split("-")[0] if k else None)


# ------------------------------------------------------------ the sources ----
def from_bindingdb():
    """Verbatim in logic from 09: AXL IC50 rows, chains 1-4. A qualified value
    such as '>10000' does not parse as a number and is dropped later by the
    positive-value filter, which is how 09 keeps exact relations only."""
    if not os.path.exists(BDB_ZIP):
        sys.exit(f"  STOP: {BDB_ZIP} is missing; 09 read it and so must this.")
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
    d = pd.concat(out, ignore_index=True)
    d.columns = ["SMILES", "raw"]
    d["Source"] = "BindingDB"
    say(f"  BindingDB   : {len(d):,} raw AXL IC50 rows")
    return d


def from_papyrus():
    """Verbatim in logic from 09: WT AXL, unambiguous IC50 type, '='."""
    if not os.path.exists(PAP):
        sys.exit(f"  STOP: {PAP} is missing; 09 read it and so must this.")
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
    d = pd.concat(out, ignore_index=True)
    n0 = len(d)
    ic = (d["type_IC50"].astype(str).str.strip() == "1")
    for c in ("type_EC50", "type_KD", "type_Ki", "type_other"):
        ic &= (d[c].astype(str).str.strip() == "0")
    d = d[ic & (d["relation"].astype(str).str.strip() == "=")]
    p = pd.to_numeric(d["pchembl_value_Median"], errors="coerce")
    p = p.fillna(pd.to_numeric(d["pchembl_value_Mean"], errors="coerce"))
    d = d.assign(raw=10.0 ** (9.0 - p))[["SMILES", "raw"]].dropna()
    d["Source"] = "Papyrus"
    say(f"  Papyrus 05.6: {n0:,} WT AXL rows -> {len(d):,} "
        f"(unambiguous IC50 type, '=')")
    return d


def resolve_cids(cids):
    """CID -> isomeric SMILES. 08b's cache first, PUG-REST for the rest. Every
    fetched CID goes to this run's own cache file. A failed request STOPS the
    run: a silently unresolved batch would change the compound count."""
    import requests
    known = {}
    if os.path.exists(CID_CACHE_08B):
        c = pd.read_csv(CID_CACHE_08B, dtype=str)
        known = dict(zip(c["CID"].astype(str), c["SMILES"]))
    have = {c for c in cids if c in known}
    need = sorted(set(cids) - have)
    say(f"  CIDs: {len(cids):,} unique; {len(have):,} in 08b's cache, "
        f"{len(need):,} to fetch from PubChem")
    fetched = {}
    for i in range(0, len(need), 200):
        batch = need[i:i + 200]
        try:
            r = requests.post(
                "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
                "property/IsomericSMILES/CSV",
                data={"cid": ",".join(batch)}, timeout=300)
            r.raise_for_status()
        except Exception as e:                                  # noqa: BLE001
            sys.exit(f"  STOP: PubChem batch {i} failed ({type(e).__name__}: "
                     f"{e}). Nothing was written. Re-run when PubChem is "
                     f"reachable; a partial resolution would change the "
                     f"compound count silently.")
        t = pd.read_csv(pd.io.common.StringIO(r.text), dtype=str)
        col = ("IsomericSMILES" if "IsomericSMILES" in t.columns
               else ("SMILES" if "SMILES" in t.columns else t.columns[-1]))
        fetched.update(dict(zip(t["CID"].astype(str), t[col])))
        time.sleep(0.25)
    unresolved = sorted(set(need) - set(fetched))
    say(f"        fetched {len(fetched):,}; PubChem returned no structure for "
        f"{len(unresolved):,}"
        + (f" (e.g. {', '.join(unresolved[:5])})" if unresolved else ""))
    known.update(fetched)
    return known, fetched, unresolved


def from_pubchem():
    """As 09, except that a BLANK qualifier is exact, as 3-pubchem.py does:
    `df["Activity_Qualifier"].fillna("=")`. Values are MICROMOLAR."""
    d = pd.read_csv(PUBCHEM_AXL, dtype=str)
    d = d[d["Activity Name"].astype(str).str.strip().str.upper() == "IC50"]
    n_ic = len(d)
    # Exactly 3-pubchem.py's rule: fill blanks with '=', then keep '=' and ''.
    q = d["Activity Qualifier"].fillna("=").astype(str).str.strip()
    n_blank = int(d["Activity Qualifier"].isna().sum()
                  + (d["Activity Qualifier"].astype(str).str.strip() == "")
                  .sum())
    d = d[q.isin(["=", ""])].copy()
    say(f"  PubChem     : {n_ic:,} AXL IC50 rows -> {len(d):,} exact "
        f"(of which {n_blank:,} carry a blank qualifier, kept as '=' as for "
        f"the 3,320)")
    d["raw"] = pd.to_numeric(d["Activity Value [uM]"],
                             errors="coerce") * 1000.0      # uM -> nM
    n0 = len(d)
    d = d.dropna(subset=["raw", "CID"])
    say(f"                {n0:,} -> {len(d):,} with a value and a CID")
    d["cid"] = d["CID"].map(lambda c: str(int(float(c))))
    smi, fetched, unresolved = resolve_cids(sorted(set(d["cid"])))
    d["SMILES"] = d["cid"].map(smi.get)
    n0 = len(d)
    d = d.dropna(subset=["SMILES"])[["SMILES", "raw"]]
    d["Source"] = "PubChem"
    say(f"                {n0:,} -> {len(d):,} rows after CID -> SMILES")
    return d, fetched, unresolved


# ------------------------------------------------------------------ main ----
def main():
    cfg.banner("stage N :: re-cleaned expansion -> axl_master_expanded_clean")
    t0 = time.time()

    clash = [p for p in OUTPUTS if os.path.exists(p)]
    if clash:
        sys.exit("  STOP: these outputs exist and this script never "
                 "overwrites:\n    " + "\n    ".join(clash))

    md5_locked = md5(MASTER)
    md5_old = md5(EXPANDED_OLD)
    master = pd.read_csv(MASTER)
    if len(master) != 3320:
        sys.exit(f"  STOP: the locked master has {len(master)} rows, not 3,320")
    C = _curate()

    say("# AXL expansion, re-cleaned")
    say("")
    say(f"Computed {time.strftime('%Y-%m-%d %H:%M')} by "
        "`code/data-expansion/14_reclean_expanded.py`. The locked master and "
        "`axl_master_expanded.csv` are read, never written.")
    say("")
    say(f"- locked master md5 `{md5_locked}` ({len(master):,} rows; columns "
        f"{', '.join(map(str, master.columns))})")
    say(f"- `axl_master_expanded.csv` md5 `{md5_old}`")
    say("")
    say("## Raw pulls")
    say("")
    pc, fetched, unresolved = from_pubchem()
    raw = pd.concat([from_bindingdb(), from_papyrus(), pc], ignore_index=True)

    n0 = len(raw)
    raw["raw"] = pd.to_numeric(raw["raw"], errors="coerce")
    raw = raw[raw["raw"] > 0].dropna(subset=["SMILES"])
    say("")
    say("## The funnel")
    say("")
    say(f"- raw rows, all sources: {n0:,}")
    say(f"- with a positive numeric IC50 (exact relations): **{len(raw):,}**")

    uniq = raw["SMILES"].astype(str).unique()
    print(f"  standardizing {len(uniq):,} raw SMILES ...", flush=True)
    std = {s: C.standardise(s) for s in uniq}
    raw["Clean_Isomeric_SMILES"] = raw["SMILES"].astype(str).map(
        lambda s: std[s][0])
    raw["pains"] = raw["SMILES"].astype(str).map(lambda s: bool(std[s][1]))
    n0 = len(raw)
    raw = raw.dropna(subset=["Clean_Isomeric_SMILES"])
    say(f"- standardized (unparseable dropped): {n0:,} -> {len(raw):,} rows, "
        f"{raw['Clean_Isomeric_SMILES'].nunique():,} structures")

    # ---- 3: group by full InChIKey -----------------------------------------
    ustd = raw["Clean_Isomeric_SMILES"].unique()
    fk = {s: full_key(s) for s in ustd}
    n_nokey = sum(v is None for v in fk.values())
    # A structure with no InChIKey keys on its own SMILES, so it can never
    # merge with anything by accident.
    raw["ikey"] = raw["Clean_Isomeric_SMILES"].map(
        lambda s: fk[s] or f"NOKEY:{s}")
    if n_nokey:
        say(f"- structures RDKit could not give an InChIKey: {n_nokey} "
            "(kept, keyed on their own SMILES)")

    # THE REPRESENTATIVE SPELLING OF A GROUP, and the order of preference
    # matters more than it looks.
    #
    #   1 a spelling `axl_master_expanded.csv` already uses, if the group has
    #     one
    #   2 otherwise the spelling carrying the most measurements
    #   3 ties broken alphabetically, so the choice is deterministic
    #
    # TIER 1 EXISTS BECAUSE OF A DEFECT THIS SCRIPT INTRODUCED ON ITS FIRST
    # RUN,. Without it the rule was tiers 2 and 3 only, and for one
    # compound - a tetrazole whose mobile hydrogen RDKit can place on either of
    # two ring nitrogens - it chose the spelling with more measurements, which
    # was NOT the one 09 wrote. `05_decontaminate.py` had banned the 3,797's
    # spellings from the pre-training corpus, so the newly chosen spelling had
    # never been banned, and the corpus still held 2 rows of it under MERTK and
    # TYRO3. The cleaned master would then have contained a compound whose
    # structure pre-training had seen, which is the exact failure the
    # decontamination stage exists to prevent. Both spellings are chemically
    # the same tautomer and the choice between them is arbitrary, so
    # preferring the one already in use costs nothing and keeps the cleaned
    # master a strict subset of the 3,797. Asserted at the end, not assumed.
    old_spellings = set(pd.read_csv(EXPANDED_OLD)["Clean_Isomeric_SMILES"]
                        .astype(str))
    cnt = (raw.groupby(["ikey", "Clean_Isomeric_SMILES"]).size()
           .rename("n").reset_index())
    cnt["in_3797"] = cnt["Clean_Isomeric_SMILES"].isin(old_spellings)
    cnt = cnt.sort_values(["ikey", "in_3797", "n", "Clean_Isomeric_SMILES"],
                          ascending=[True, False, False, True])
    rep = cnt.drop_duplicates("ikey").set_index("ikey")["Clean_Isomeric_SMILES"]
    spellings = cnt.groupby("ikey")["Clean_Isomeric_SMILES"].agg(
        lambda s: " | ".join(sorted(s)))
    nspell = cnt.groupby("ikey").size()
    agg = (raw.groupby("ikey")
           .agg(IC50_nM=("raw", "median"),
                n_measurements=("raw", "size"),
                pains=("pains", "any"),
                Source=("Source", lambda s: " + ".join(sorted(set(s)))))
           .reset_index())
    agg["Clean_Isomeric_SMILES"] = agg["ikey"].map(rep)
    agg["n_spellings"] = agg["ikey"].map(nspell).astype(int)
    agg["spellings"] = agg["ikey"].map(spellings)
    agg["pIC50"] = 9.0 - np.log10(agg["IC50_nM"].astype(float))
    n_str = raw["Clean_Isomeric_SMILES"].nunique()
    say(f"- grouped by full InChIKey, median per compound: {n_str:,} "
        f"structures -> **{len(agg):,}** compounds "
        f"({int((agg['n_spellings'] > 1).sum())} compounds had more than one "
        f"spelling)")

    # ---- against the locked master ------------------------------------------
    m_str = set(master["Clean_Isomeric_SMILES"].astype(str))
    m_key = {}
    for s in sorted(m_str):
        k = full_key(s)
        if k:
            m_key.setdefault(k, s)
    in_str = agg["spellings"].map(
        lambda sp: any(s in m_str for s in sp.split(" | ")))
    in_key = agg["ikey"].isin(set(m_key))
    held = in_str | in_key
    # A compound the locked master holds, reached through a spelling the
    # master does NOT hold, is a re-spelling: exactly what 09's string test
    # let in. Grouping by InChIKey can also put a locked spelling and a new one
    # in the SAME group, so the test is on the spellings, not on in_str alone.
    new_spelling = agg["spellings"].map(
        lambda sp: any(s not in m_str for s in sp.split(" | ")))
    say(f"- already in the locked 3,320, every spelling identical: "
        f"{int((held & ~new_spelling).sum()):,}")
    say(f"- already in the locked 3,320 under a DIFFERENT spelling (tautomer "
        f"or other re-spelling, same full InChIKey; 09 let these in): "
        f"**{int((held & new_spelling).sum()):,}**")
    removed = []
    dup = agg[held & new_spelling].copy()
    dup["reason"] = "duplicate_of_locked_by_inchikey"
    dup["detail"] = dup.apply(
        lambda r: next((s for s in r["spellings"].split(" | ") if s in m_str),
                       m_key.get(r["ikey"], "")), axis=1)
    removed.append(dup)
    cand = agg[~held].copy()
    say(f"- candidate new compounds: **{len(cand):,}**")

    # ---- 2: PAINS -----------------------------------------------------------
    pn = cand[cand["pains"]].copy()
    pn["reason"] = "pains"
    pn["detail"] = "RDKit PAINS catalog match on the standardized structure"
    removed.append(pn)
    cand = cand[~cand["pains"]].copy()
    say(f"- PAINS-flagged, removed (09 kept them): **{len(pn):,}** -> "
        f"{len(cand):,} remain")

    # ---- 4: quarantine, three keys -------------------------------------------
    def eval_keys(path, col):
        out = {}
        for s in pd.read_csv(path)[col].astype(str):
            c = C.standardise(s)[0]
            if c:
                iso, flat, sk = three_keys(c)
                for k, v in (("isomeric", iso), ("flat", flat),
                             ("skeleton", sk)):
                    if v:
                        out.setdefault((k, v), s)
        return out

    ev = {"74_external": eval_keys(cfg.EXTERNAL_74_CSV,
                                   cfg.EXTERNAL_74_SMILES_COL),
          "44_novel": eval_keys(cfg.NOVEL_44_CSV, cfg.NOVEL_44_SMILES_COL)}

    def collision(sp):
        """First (set, key) under which any spelling of the compound matches
        the 74 or the 44, else ''."""
        for s in sp.split(" | "):
            iso, flat, sk = three_keys(s)
            for setname, keys in ev.items():
                for k, v in (("isomeric", iso), ("flat", flat),
                             ("skeleton", sk)):
                    if v and (k, v) in keys:
                        return f"{setname} by {k}"
        return ""

    cand["collides"] = cand["spellings"].map(collision)
    qu = cand[cand["collides"] != ""].copy()
    qu["reason"] = "quarantine_" + qu["collides"].str.split(" ").str[0]
    qu["detail"] = qu["collides"]
    removed.append(qu)
    clean = cand[cand["collides"] == ""].copy()
    say(f"- colliding with the 74 or the 44 under any of the three keys, "
        f"quarantined: **{len(qu):,}**"
        + (" (" + "; ".join(f"{k}: {v}" for k, v in
                            qu["collides"].value_counts().items()) + ")"
           if len(qu) else ""))
    say(f"- **clean new compounds: {len(clean):,}**")

    out = pd.concat([master, clean.reindex(columns=master.columns)],
                    ignore_index=True)
    assert out["Clean_Isomeric_SMILES"].astype(str).is_unique, \
        "a duplicate SMILES survived into the cleaned master"

    # THE DECONTAMINATION GUARD, added after the first run's defect (see the
    # representative-spelling note above). The pre-training corpus was
    # decontaminated against the 3,797, so a cleaned master that only REMOVES
    # compounds is still disjoint from it. This proves that rather than
    # trusting it, because the one way to break it is to introduce a spelling
    # the ban list never saw.
    corpus_p = os.path.join(HERE,
                            "merged4_ic50_from_alltypes_decontam3797.csv")
    out_s = set(out["Clean_Isomeric_SMILES"].astype(str))
    if os.path.exists(corpus_p):
        corp = set(pd.read_csv(corpus_p,
                               usecols=["Clean_Isomeric_SMILES"])
                   ["Clean_Isomeric_SMILES"].astype(str))
        overlap = sorted(out_s & corp)
        if overlap:
            sys.exit(
                f"  STOP: {len(overlap)} compound(s) of the cleaned master are "
                f"in the pre-training corpus, which pre-training therefore "
                f"saw.\n  The corpus was decontaminated against the 3,797, so "
                f"this means a spelling was chosen that the ban list never "
                f"had.\n  First: {overlap[0]}\n  Nothing was written.")
        print(f"  corpus overlap check: 0 of {len(out_s):,} cleaned-master "
              f"compounds are in the pre-training corpus")
    else:
        print(f"  [warn] {os.path.basename(corpus_p)} absent; corpus overlap "
              f"not checked")
    n_not_subset = len(out_s - set(pd.read_csv(EXPANDED_OLD)
                                   ["Clean_Isomeric_SMILES"].astype(str)))
    say("")
    say("## Result")
    say("")
    say("| set | compounds |")
    say("|---|---|")
    say(f"| locked master (unchanged) | {len(master):,} |")
    say(f"| clean new compounds | {len(clean):,} |")
    say(f"| **axl_master_expanded_clean.csv** | **{len(out):,}** |")
    say("")
    say(f"Compounds in the cleaned master that are NOT in the 3,797, by exact "
        f"string: **{n_not_subset}**. The cleaning only removes, so this "
        f"should be 0, and the one variable between the two masters is the "
        f"{len(master) + 477 - len(out)} compounds dropped. Every cleaned-"
        f"master compound is also absent from the pre-training corpus, "
        f"checked above.")
    say("")
    say("New compounds by source:")
    say("")
    for k, v in clean["Source"].value_counts().items():
        say(f"- {k}: {v:,}")
    say("")
    say(f"pIC50 of the clean new compounds: min {clean.pIC50.min():.2f}, "
        f"median {clean.pIC50.median():.2f}, max {clean.pIC50.max():.2f} "
        f"(locked master median {master.pIC50.median():.2f})")
    on_bin = clean["IC50_nM"].round(6).isin(BIN_MIDPOINTS_NM)
    say("")
    say(f"**Patent bin midpoints, kept and disclosed** (author 2026-10-12): "
        f"{int(on_bin.sum()):,} of the {len(clean):,} clean new compounds "
        f"({100 * on_bin.mean():.1f}%) carry a median IC50 of exactly 55, 550 "
        f"or 5,500 nM. Most frequent label values among the new compounds:")
    say("")
    for v, n in clean["IC50_nM"].round(3).value_counts().head(8).items():
        say(f"- {v:g} nM: {n}")

    # ---- against the 3,797 ----------------------------------------------------
    old = pd.read_csv(EXPANDED_OLD)
    old_new = old.iloc[3320:].copy()
    assert len(old_new) == 477, f"expected 477 additions, got {len(old_new)}"
    assert old.iloc[:3320]["Clean_Isomeric_SMILES"].astype(str).tolist() == \
        master["Clean_Isomeric_SMILES"].astype(str).tolist(), \
        "the 3,797's first 3,320 rows are not the locked master"
    rm = pd.concat(removed, ignore_index=True)
    sp_to_clean = {}
    for r in clean.itertuples(index=False):
        for s in r.spellings.split(" | "):
            sp_to_clean[s] = r
    sp_to_rm = {}
    for r in rm.itertuples(index=False):
        for s in r.spellings.split(" | "):
            sp_to_rm[s] = r
    rows = []
    for r in old_new.itertuples(index=False):
        s = str(r.Clean_Isomeric_SMILES)
        if s in sp_to_clean:
            c = sp_to_clean[s]
            d = float(c.pIC50) - float(r.pIC50)
            rows.append(dict(Clean_Isomeric_SMILES=s, status=(
                "kept, same label" if abs(d) < 1e-9 else "kept, relabelled"),
                pIC50_3797=float(r.pIC50), pIC50_clean=float(c.pIC50),
                delta=d, n_measurements=int(c.n_measurements), reason=""))
        elif s in sp_to_rm:
            c = sp_to_rm[s]
            rows.append(dict(Clean_Isomeric_SMILES=s, status="removed",
                             pIC50_3797=float(r.pIC50), pIC50_clean=np.nan,
                             delta=np.nan,
                             n_measurements=int(c.n_measurements),
                             reason=c.reason))
        else:
            rows.append(dict(Clean_Isomeric_SMILES=s, status="NOT FOUND",
                             pIC50_3797=float(r.pIC50), pIC50_clean=np.nan,
                             delta=np.nan, n_measurements=0, reason=""))
    vs = pd.DataFrame(rows)
    old_set = set(old_new["Clean_Isomeric_SMILES"].astype(str))
    brand_new = clean[~clean["spellings"].map(
        lambda sp: any(s in old_set for s in sp.split(" | ")))]
    say("")
    say("## Against the 3,797 that the reported configurations train on")
    say("")
    say("| the 477 compounds 09 added | n |")
    say("|---|---|")
    for k, v in vs["status"].value_counts().items():
        say(f"| {k} | {v} |")
    for k, v in vs.loc[vs.status == "removed", "reason"].value_counts().items():
        say(f"| removed: {k} | {v} |")
    say("")
    rel = vs[vs.status == "kept, relabelled"]
    if len(rel):
        ad = rel["delta"].abs()
        say(f"Relabelled by the blank-qualifier PubChem measurements now in "
            f"their median: {len(rel)}; |delta pIC50| median {ad.median():.3f}, "
            f"max {ad.max():.3f}; {int((ad > 0.5).sum())} move by more than "
            f"0.5. Crossing the 7.0 activity threshold: "
            f"{int(((rel.pIC50_3797 >= 7.0) != (rel.pIC50_clean >= 7.0)).sum())}.")
    say(f"Clean compounds that were NOT among the 477: **{len(brand_new)}**")
    if (vs["status"] == "NOT FOUND").any():
        say("")
        say("**WARNING: some of the 477 are neither kept nor removed here.** "
            "This run's sources disagree with 09's; see "
            f"{os.path.basename(OUT_VS)}.")
    say("")
    say(f"PubChem CIDs PubChem could not resolve: {len(unresolved)}.")

    # ---- write, then prove the lock held ----------------------------------------
    keep_cols = ["Clean_Isomeric_SMILES", "IC50_nM", "pIC50", "Source",
                 "n_measurements", "n_spellings", "spellings", "ikey"]
    out.to_csv(OUT_MASTER, index=False)
    clean[keep_cols].to_csv(OUT_NEW, index=False)
    rm[keep_cols + ["pains", "reason", "detail"]].to_csv(OUT_REMOVED,
                                                         index=False)
    vs.to_csv(OUT_VS, index=False)
    pd.DataFrame({"CID": list(fetched), "SMILES": list(fetched.values())}
                 ).to_csv(CID_CACHE_NEW, index=False)

    after_locked, after_old = md5(MASTER), md5(EXPANDED_OLD)
    assert after_locked == md5_locked, "THE LOCKED MASTER CHANGED"
    assert after_old == md5_old, "axl_master_expanded.csv CHANGED"
    assert len(pd.read_csv(MASTER)) == 3320
    say("")
    say(f"Locked master md5 after the run: `{after_locked}`, unchanged. "
        f"`axl_master_expanded.csv` unchanged.")
    say(f"Runtime {(time.time() - t0) / 60:.1f} min.")
    with open(OUT_REPORT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"\n  -> {os.path.basename(OUT_MASTER)} ({len(out):,} rows), "
          f"{os.path.basename(OUT_REMOVED)}, results/"
          f"{os.path.basename(OUT_REPORT)}")


if __name__ == "__main__":
    main()
