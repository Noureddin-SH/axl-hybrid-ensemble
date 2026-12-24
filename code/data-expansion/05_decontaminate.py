"""
Stage E: remove from the corpus every compound present in the locked AXL master.

WHY. AXL activity records are already excluded, so no AXL label can leak. But
1,927 of the 3,320 master compounds (58.0%) also appear in the corpus under
OTHER kinases. Their structures would therefore be seen
during pre-training, and the AXL held-out test splits would stop being
"structures the model has never seen". That breaks the like-for-like comparison
against the current model, which is the headline table of the paper.

Costs about 1.1% of the corpus. The 74-compound external set is unaffected
(zero exact matches) and is removed here anyway, as belt and braces.

Writes *_decontam.csv beside each corpus file and leaves the originals intact.
"""
import os
import sys

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import SaltRemover

import expansion_config as cfg

RDLogger.DisableLog("rdApp.*")
_remover = SaltRemover.SaltRemover()


def largest_fragment(mol):
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) <= 1:
        return mol
    frag = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    try:
        Chem.SanitizeMol(frag)
    except Exception:
        return None
    return frag


def canon(s):
    try:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            return None
        m = largest_fragment(_remover.StripMol(m, dontRemoveEverything=True))
        if m is None or m.GetNumHeavyAtoms() == 0:
            return None
        return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
    except Exception:
        return None


def main():
    cfg.banner("stage E :: decontaminate against the master and the 74")

    # OPTIONAL EXPANDED MASTER.
    #
    # WHY THIS EXISTS. `09_axl_expansion.py` grew the AXL master from 3,320 to
    # 3,797. **384 of the 477 new compounds are already in the 300k kinase
    # corpus under OTHER kinases**. Pre-training on a
    # corpus banned only against the OLD 3,320 master and then fine-tuning on
    # the 3,797 would let the model see 384 of its own fine-tuning structures
    # during pre-training, and the held-out AXL test splits would stop being
    # "structures the model has never seen" - the exact property this stage
    # exists to protect.
    #
    #   python 05_decontaminate.py                        -> *_decontam.csv
    #   python 05_decontaminate.py axl_master_expanded.csv -> *_decontam3797.csv
    #
    # BOTH are kept. The 3,320 variant stays because every number measured
    # earlier used it, and dropping it would break like-for-like
    # comparison against the current model.
    if len(sys.argv) > 1:
        mp = sys.argv[1]
        if not os.path.isabs(mp):
            mp = os.path.join(cfg.HERE, mp)
        suffix = "_decontam3797"
        master_col = "Clean_Isomeric_SMILES"
        print(f"  EXPANDED master: {mp}")
        print(f"  outputs will be *{suffix}.csv, leaving *_decontam.csv intact\n")
    else:
        mp = cfg.MASTER_CSV
        suffix = "_decontam"
        master_col = cfg.MASTER_SMILES_COL

    master = pd.read_csv(mp)[master_col].astype(str)
    ext = pd.read_csv(cfg.EXTERNAL_74_CSV)[cfg.EXTERNAL_74_SMILES_COL].astype(str)
    ban = {c for c in (canon(s) for s in master) if c}
    ban_ext = {c for c in (canon(s) for s in ext) if c}
    print(f"  master compounds canonicalized : {len(ban):,}")
    print(f"  external 74 canonicalized      : {len(ban_ext):,}")
    ban |= ban_ext
    print(f"  ban list (union)               : {len(ban):,}\n")

    rows = []
    # The BindingDB and merged corpora were added (06_bindingdb.py)
    # and must be decontaminated on the same ban list as the ChEMBL ones, or
    # the held-out AXL splits stop being unseen structures.
    for fn in ("kinase_corpus_ic50.csv", "kinase_corpus_all_types.csv",
               "kinase_corpus_all_types_pains_flagged.csv", "rtk_corpus_ic50.csv",
               "bindingdb_kinase_ic50.csv", "bindingdb_kinase_all_types.csv",
               "bindingdb_kinase_all_types_pains_flagged.csv",
               "merged_kinase_ic50.csv", "merged_kinase_all_types.csv",
               # Papyrus and the three-way merge
               "papyrus_kinase_ic50.csv", "papyrus_kinase_all_types.csv",
               "papyrus_kinase_all_types_pains_flagged.csv",
               "merged3_kinase_ic50.csv", "merged3_kinase_all_types.csv",
               # PubChem and the four-way merge
               "pubchem_kinase_ic50.csv", "pubchem_kinase_all_types.csv",
               "merged4_kinase_ic50.csv", "merged4_kinase_all_types.csv"):
        p = os.path.join(cfg.HERE, fn)
        if "_decontam" in fn:
            continue
        if not os.path.exists(p):
            print(f"  [skip] {fn}")
            continue
        d = pd.read_csv(p)
        hit = d["Clean_Isomeric_SMILES"].isin(ban)
        out = d[~hit].copy()
        op = p.replace(".csv", f"{suffix}.csv")
        out.to_csv(op, index=False)
        rows.append({"file": fn,
                     "rows_in": len(d), "rows_out": len(out),
                     "rows_removed": int(hit.sum()),
                     "compounds_in": d["Clean_Isomeric_SMILES"].nunique(),
                     "compounds_out": out["Clean_Isomeric_SMILES"].nunique(),
                     "compounds_removed": d.loc[hit, "Clean_Isomeric_SMILES"].nunique()})
        print(f"  {fn}")
        print(f"    rows      {len(d):>9,} -> {len(out):>9,}  "
              f"(-{int(hit.sum()):,}, {100*hit.mean():.2f}%)")
        print(f"    compounds {d['Clean_Isomeric_SMILES'].nunique():>9,} -> "
              f"{out['Clean_Isomeric_SMILES'].nunique():>9,}  "
              f"(-{d.loc[hit,'Clean_Isomeric_SMILES'].nunique():,})")
        assert not out["Clean_Isomeric_SMILES"].isin(ban).any(), "ban list survived"

    pd.DataFrame(rows).to_csv(
        os.path.join(cfg.RESULTS_DIR,
                     f"decontamination_counts{suffix}.csv"), index=False)
    print(f"\n  wrote results/decontamination_counts{suffix}.csv")


if __name__ == "__main__":
    raise SystemExit(main())
