"""
Stage M: does the pre-training corpus hold a TWIN of any compound the reported
models train on or are evaluated on?   READ-ONLY.

WHY. `05_decontaminate.py` removed master and external compounds from the
corpus by EXACT canonical isomeric SMILES only. The code audit
(finding L98, the project notes) found 47 master compounds with a
stereoisomer or stereo-flat twin still in the corpus, and found none for the 74
or the 44 by those two keys. The third key, the InChIKey skeleton, which also
catches tautomers, was never checked for any set. Whether re-pretraining
the encoder on a corpus decontaminated by all three keys is worth it is an
open question; this script answers the factual half of it.

THE THREE KEYS, defined exactly as `novel-compound-scoring/
35_candidate_leak_check.py` defines them:
  isomeric   canonical isomeric SMILES after 03_curate.standardise
  flat       canonical SMILES with stereochemistry dropped
             (MolToSmiles(isomericSmiles=False))
  skeleton   the first block of the standard InChIKey: connectivity only, so
             stereoisomers AND mobile-hydrogen tautomers share it

Every key is computed from the standardized structure, so a salt form or a
second fragment cannot hide a match.

THE CORPUS CHECKED is the one the reported encoder was pre-trained on,
`merged4_ic50_from_alltypes_decontam3797.csv` (pf_config.RUN_CORPUS_CSV).

THE REFERENCE SETS
  locked 3,320    novel-compound-scoring/axl_master_isomeric_clean.csv
  expanded 3,797  axl_master_expanded.csv, what the reported models train on
  external 74     the external validation set (73 carry a measured pIC50)
  novel 44        the compounds the paper scores

NOTHING IS WRITTEN except under results/:
  results/corpus_twin_check.csv   one row per (reference compound, key) match,
                                  with the corpus kinases it was measured on
  results/corpus_twin_check.md    the summary

Run:  cd code/data-expansion
      python -u 13_corpus_twin_check.py
"""
import importlib.util
import os
import time

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

import expansion_config as cfg

RDLogger.DisableLog("rdApp.*")

HERE = cfg.HERE
CORPUS = os.path.join(HERE, "merged4_ic50_from_alltypes_decontam3797.csv")
EXPANDED = os.path.join(HERE, "axl_master_expanded.csv")
OUT_CSV = os.path.join(cfg.RESULTS_DIR, "corpus_twin_check.csv")
OUT_MD = os.path.join(cfg.RESULTS_DIR, "corpus_twin_check.md")
KEYS = ("isomeric", "flat", "skeleton")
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


def keys_of(clean_smiles):
    """(flat, skeleton) from an already standardized SMILES; None if RDKit
    cannot parse it."""
    mol = Chem.MolFromSmiles(str(clean_smiles))
    if mol is None:
        return None, None
    flat = Chem.MolToSmiles(mol, isomericSmiles=False)
    try:
        sk = inchi.MolToInchiKey(mol)
        sk = sk.split("-")[0] if sk else None
    except Exception:                                           # noqa: BLE001
        sk = None
    return flat, sk


def reference(name, path, col, C, standardise):
    """-> DataFrame(ref_set, ref_smiles, isomeric, flat, skeleton)."""
    raw = pd.read_csv(path)[col].astype(str)
    rows, n_bad = [], 0
    for s in raw:
        iso = C.standardise(s)[0] if standardise else s
        if not iso:
            n_bad += 1
            continue
        flat, sk = keys_of(iso)
        rows.append(dict(ref_set=name, ref_smiles=s, isomeric=iso,
                         flat=flat, skeleton=sk))
    d = pd.DataFrame(rows)
    say(f"  {name:<15} {len(raw):>6,} rows -> {len(d):>6,} keyed"
        f"{f', {n_bad} unparseable' if n_bad else ''}")
    return d


def main():
    cfg.banner("stage M :: corpus twin check (read-only)")
    t0 = time.time()
    C = _curate()
    say("# Corpus twin check")
    say("")
    say(f"Computed {time.strftime('%Y-%m-%d %H:%M')} by "
        "`code/data-expansion/13_corpus_twin_check.py`. Read-only.")
    say("")
    say("## Inputs")
    say("")
    refs = pd.concat([
        reference("locked_3320", cfg.MASTER_CSV, cfg.MASTER_SMILES_COL, C,
                  standardise=False),
        reference("expanded_3797", EXPANDED, "Clean_Isomeric_SMILES", C,
                  standardise=False),
        reference("external_74", cfg.EXTERNAL_74_CSV,
                  cfg.EXTERNAL_74_SMILES_COL, C, standardise=True),
        reference("novel_44", cfg.NOVEL_44_CSV, cfg.NOVEL_44_SMILES_COL, C,
                  standardise=True),
    ], ignore_index=True)

    corpus = pd.read_csv(CORPUS, usecols=["Clean_Isomeric_SMILES",
                                          "Target_Gene"])
    uniq = corpus["Clean_Isomeric_SMILES"].astype(str).unique()
    say(f"  corpus          {len(corpus):>6,} rows, {len(uniq):,} compounds, "
        f"{corpus['Target_Gene'].nunique()} kinases "
        f"[{os.path.basename(CORPUS)}]")
    say("")
    print(f"  keying {len(uniq):,} corpus compounds (minutes) ...", flush=True)
    ck = []
    n_bad = 0
    for i, s in enumerate(uniq):
        flat, sk = keys_of(s)
        if flat is None:
            n_bad += 1
        ck.append((s, flat, sk))
        if (i + 1) % 50000 == 0:
            print(f"    {i + 1:,} keyed, {(time.time() - t0) / 60:.1f} min",
                  flush=True)
    ckd = pd.DataFrame(ck, columns=["isomeric", "flat", "skeleton"])
    if n_bad:
        say(f"  corpus compounds RDKit could not re-parse: {n_bad} "
            "(they carry no flat or skeleton key and cannot match on either)")

    targets = (corpus.groupby("Clean_Isomeric_SMILES")["Target_Gene"]
               .agg(lambda t: " ".join(sorted(set(map(str, t))))))

    # ---- the matching ------------------------------------------------------
    index = {k: {} for k in KEYS}
    for row in ckd.itertuples(index=False):
        for k in KEYS:
            v = getattr(row, k)
            if v:
                index[k].setdefault(v, set()).add(row.isomeric)

    hits = []
    for r in refs.itertuples(index=False):
        for k in KEYS:
            v = getattr(r, k)
            for cs in sorted(index[k].get(v, ())) if v else ():
                hits.append(dict(ref_set=r.ref_set, ref_smiles=r.ref_smiles,
                                 ref_isomeric=r.isomeric, key=k,
                                 corpus_smiles=cs,
                                 identical_isomeric=(cs == r.isomeric),
                                 corpus_targets=targets.get(cs, "")))
    hd = pd.DataFrame(hits, columns=["ref_set", "ref_smiles", "ref_isomeric",
                                     "key", "corpus_smiles",
                                     "identical_isomeric", "corpus_targets"])

    # ---- the summary -------------------------------------------------------
    say("## Reference compounds with a twin in the corpus")
    say("")
    say("A compound is counted once per key. The keys nest: an isomeric match "
        "is also a flat and a skeleton match, and a flat match is also a "
        "skeleton match. 'Any key' is therefore the skeleton column.")
    say("")
    say("| reference set | compounds | isomeric | flat | skeleton (any key) |")
    say("|---|---|---|---|---|")
    for name in refs["ref_set"].unique():
        n = int((refs["ref_set"] == name).sum())
        cells = []
        for k in KEYS:
            sub = hd[(hd["ref_set"] == name) & (hd["key"] == k)]
            cells.append(str(sub["ref_isomeric"].nunique()))
        say(f"| {name} | {n:,} | " + " | ".join(cells) + " |")
    say("")

    # What a three-key ban over the union of every reference set would remove
    # from the corpus: the size of the re-decontamination we asked
    # about, measured rather than estimated.
    banned = set(hd["corpus_smiles"])
    gone = corpus[corpus["Clean_Isomeric_SMILES"].astype(str).isin(banned)]
    say("## What a three-key ban over all four sets would remove")
    say("")
    say(f"- corpus compounds: **{len(banned):,}** of {len(uniq):,} "
        f"({100 * len(banned) / max(len(uniq), 1):.3f}%)")
    say(f"- corpus rows: **{len(gone):,}** of {len(corpus):,} "
        f"({100 * len(gone) / max(len(corpus), 1):.3f}%)")
    left = corpus[~corpus["Clean_Isomeric_SMILES"].astype(str).isin(banned)]
    lost_t = sorted(set(corpus["Target_Gene"]) - set(left["Target_Gene"]))
    say(f"- kinases that would lose every row: {len(lost_t)}"
        + (f" ({', '.join(map(str, lost_t))})" if lost_t else ""))
    if len(gone):
        say("- kinases the removed rows were measured on, most frequent first: "
            + ", ".join(f"{t} {n}" for t, n in
                        gone["Target_Gene"].value_counts().head(10).items()))
    say("")

    for name in ("external_74", "novel_44"):
        sub = hd[hd["ref_set"] == name]
        say(f"**{name}:** "
            + ("no twin under any key." if sub.empty else
               f"{sub['ref_isomeric'].nunique()} compound(s) with a twin; "
               f"see {os.path.basename(OUT_CSV)}."))
    say("")
    say(f"Runtime {(time.time() - t0) / 60:.1f} min.")

    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    hd.to_csv(OUT_CSV, index=False)
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"\n  -> {os.path.relpath(OUT_CSV, HERE)}, "
          f"{os.path.relpath(OUT_MD, HERE)}")


if __name__ == "__main__":
    main()
