"""
06_tam_curate.py  --  phase 2, step 2: combine and clean the TAM data

Mirrors the curation the AXL master went through, so the two sets are
comparable. From `6-combine.py`:

  pool sources -> canonicalize isomeric SMILES -> drop unparseable ->
  median-aggregate duplicate measurements per structure

From `7-clean.py`:

  strip salts and counterions -> keep the largest fragment of any remaining
  mixture -> drop PAINS matches -> re-canonicalize -> median-aggregate again,
  because salt removal can merge previously distinct rows

AXL rows are dropped here. They were collected only as a control on the
collection code, and the AXL master is locked. This script produces
the MERTK + TYRO3 set, which is what gate 2 tests as an ADDITION to that master.

The overlap analysis at the end is the point of the whole phase in miniature:
TAM inhibitors are frequently cross-reactive, so much of the MERTK and TYRO3
chemistry may already be sitting in the AXL master. Structures that are already
there cannot extend the applicability domain.

Output: tam_master_mertk_tyro3_clean.csv  [Clean_Isomeric_SMILES,
        pchembl_value, Activity_Type, Source, Target]

  Run:  python 06_tam_curate.py   (after 05_tam_collect.py)
"""
import tam_config as cfg

import os
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import FilterCatalog, SaltRemover

RDLogger.DisableLog("rdApp.*")

# Five sources as of phase 2b,. BindingDB and PubChem were added
# once we supplied the downloads; phase 2 ran on the first three only.
SOURCES = [cfg.tracked("tam_chembl.csv"), cfg.tracked("tam_papyrus.csv"),
           cfg.tracked("tam_gtopdb.csv"), cfg.tracked("tam_bindingdb.csv"),
           cfg.tracked("tam_pubchem.csv")]
OUT = cfg.tracked("tam_master_mertk_tyro3_clean.csv")
DROP_TARGETS = ["AXL"]            # control only, never carried forward

_remover = SaltRemover.SaltRemover()
_p = FilterCatalog.FilterCatalogParams()
_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_catalog = FilterCatalog.FilterCatalog(_p)


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def canonical(smi):
    m = Chem.MolFromSmiles(str(smi))
    return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True) if m else None


def largest_fragment(mol):
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    return mol if len(frags) <= 1 else max(frags, key=lambda m: m.GetNumHeavyAtoms())


def join_unique(series):
    toks = set()
    for v in series:
        toks.update(t.strip() for t in str(v).split("+") if t.strip())
    return " + ".join(sorted(toks))


def main():
    header("Phase 2 step 2: combine")
    frames = []
    for f in SOURCES:
        if not os.path.exists(f):
            print(f"  [skip] {f} not found")
            continue
        d = pd.read_csv(f)
        print(f"  loaded {f}: {len(d)} rows")
        frames.append(d)
    if not frames:
        raise SystemExit("No source files. Run 05_tam_collect.py first.")

    df = pd.concat(frames, ignore_index=True)
    n = len(df)
    df = df[~df["Target"].isin(DROP_TARGETS)]
    cfg.log_count(f"drop control targets {DROP_TARGETS}", n, len(df))

    n = len(df)
    df = df.dropna(subset=["Isomeric_SMILES", "pchembl_value"])
    cfg.log_count("require SMILES + value", n, len(df))

    df["Canonical_Isomeric_SMILES"] = df["Isomeric_SMILES"].apply(canonical)
    n = len(df)
    df = df.dropna(subset=["Canonical_Isomeric_SMILES"])
    cfg.log_count("canonicalize, drop unparseable", n, len(df))

    print("\n  per-source contribution (unique structures):")
    by_struct = df.groupby("Canonical_Isomeric_SMILES")["Source"].agg(frozenset)
    for src in sorted(df["Source"].unique()):
        uniq = df.loc[df["Source"] == src, "Canonical_Isomeric_SMILES"].nunique()
        netnew = int((by_struct == frozenset({src})).sum())
        print(f"    {src:10s} unique: {uniq:6d} | only here: {netnew:6d}")
    print("\n  per-target contribution (unique structures):")
    for tgt in sorted(df["Target"].unique()):
        print(f"    {tgt:10s} {df.loc[df['Target'] == tgt, 'Canonical_Isomeric_SMILES'].nunique():6d}")

    n = len(df)
    master = df.groupby("Canonical_Isomeric_SMILES", as_index=False).agg(
        pchembl_value=("pchembl_value", "median"),
        Activity_Type=("Activity_Type", join_unique),
        Source=("Source", join_unique),
        Target=("Target", join_unique))
    cfg.log_count("median dedup per structure", n, len(master))

    header("Phase 2 step 2: clean")
    rows, n_invalid, n_pains, n_unsanitary = [], 0, 0, 0
    for _, r in master.iterrows():
        mol = Chem.MolFromSmiles(str(r["Canonical_Isomeric_SMILES"]))
        if mol is None:
            n_invalid += 1
            continue
        mol = largest_fragment(_remover.StripMol(mol, dontRemoveEverything=True))

        # DIVERGENCE from 7-clean.py, documented deliberately.
        # largest_fragment calls GetMolFrags(sanitizeFrags=False), matching the
        # original, so a fragment can come back without ring perception. PAINS
        # matching then raises "RingInfo not initialized" on RDKit 2025.09.5.
        # The original never hit this because the AXL master evidently has no
        # multi-fragment record that reaches the catalog. Re-sanitizing here is
        # the minimal fix; molecules that cannot be sanitized are dropped and
        # counted rather than silently skipped.
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            n_unsanitary += 1
            continue

        if _catalog.HasMatch(mol):
            n_pains += 1
            continue
        rows.append({
            "Clean_Isomeric_SMILES": Chem.MolToSmiles(mol, isomericSmiles=True,
                                                      canonical=True),
            "pchembl_value": r["pchembl_value"],
            "Activity_Type": r["Activity_Type"],
            "Source": r["Source"],
            "Target": r["Target"]})

    step = len(master)
    cfg.log_count("drop invalid after salt strip", step, step - n_invalid)
    step -= n_invalid
    cfg.log_count("drop unsanitisable fragments", step, step - n_unsanitary)
    step -= n_unsanitary
    cfg.log_count("drop PAINS matches", step, step - n_pains)

    cleaned = pd.DataFrame(rows)
    n = len(cleaned)
    final = cleaned.groupby("Clean_Isomeric_SMILES", as_index=False).agg(
        pchembl_value=("pchembl_value", "median"),
        Activity_Type=("Activity_Type", join_unique),
        Source=("Source", join_unique),
        Target=("Target", join_unique))
    cfg.log_count("re-dedup after salt strip", n, len(final))
    final.to_csv(OUT, index=False)
    print(f"\n  wrote {OUT}: {len(final)} unique structures")

    # ---- the question the whole phase turns on ---------------------------- #
    header("Overlap with the locked AXL master")
    axl = pd.read_csv(cfg.MASTER_CSV)
    axl_set = set(axl["Clean_Isomeric_SMILES"].astype(str))
    tam_set = set(final["Clean_Isomeric_SMILES"].astype(str))
    shared = tam_set & axl_set
    new = tam_set - axl_set
    print(f"  AXL master structures          : {len(axl_set)}")
    print(f"  TAM (MERTK+TYRO3) structures   : {len(tam_set)}")
    print(f"  already in the AXL master      : {len(shared)}  "
          f"({100*len(shared)/max(len(tam_set),1):.1f}% of TAM)")
    print(f"  genuinely NEW structures       : {len(new)}")
    print(f"  union size                     : {len(axl_set | tam_set)}  "
          f"(+{len(new)} over AXL alone, +{100*len(new)/len(axl_set):.1f}%)")
    print("\n  Only the NEW structures can possibly extend the applicability")
    print("  domain. Gate 2 in 07_gate2_coverage.py tests whether they do.")
    print("\n  next: python 07_gate2_coverage.py")


if __name__ == "__main__":
    main()
