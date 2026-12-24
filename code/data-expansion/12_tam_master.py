"""
Stage L: build an AXL master expanded with MERTK and TYRO3 measurements.

queued LAST because the evidence predicts a
LOSS. Measured before building, on compounds carrying both an AXL and a TAM
IC50:

    AXL vs MERTK   n=2,522   Pearson +0.587   sd of disagreement 0.940
    AXL vs TYRO3   n=1,630   Pearson +0.514   sd of disagreement 1.102

A MERTK label predicts the AXL value with a spread as large as the model's
entire RMSE on the 73 (0.9489). These are NOT "more target data" the way the
477 new AXL measurements were; they are a related target read as if it were
the same one, which is the same defect corrected in pre-training on this date.

Built anyway because the question has only ever been tested for CHEMICAL
COVERAGE, never for predictive accuracy, and a measured negative is worth more
than an argument.

NOTHING IS OVERWRITTEN. axl_master_expanded.csv is untouched.

Output: axl_master_plus_tam.csv, results/tam_master_counts.csv
"""
import os
import sys

import pandas as pd

import expansion_config as cfg

SRC_CORPUS = os.path.join(cfg.HERE, "merged4_kinase_all_types.csv")
SRC_MASTER = os.path.join(cfg.HERE, "axl_master_expanded.csv")
OUT = os.path.join(cfg.HERE, "axl_master_plus_tam.csv")
COUNTS = os.path.join(cfg.RESULTS_DIR, "tam_master_counts.csv")
TAM = ["MERTK", "TYRO3"]


def main():
    cfg.banner("stage L :: AXL master + MERTK/TYRO3, new file only")
    for p in (SRC_CORPUS, SRC_MASTER):
        if not os.path.exists(p):
            sys.exit(f"missing {p}")

    m = pd.read_csv(SRC_MASTER)
    c = pd.read_csv(SRC_CORPUS, usecols=["Target_Gene", "Clean_Isomeric_SMILES",
                                         "Activity_Type", "p_value"])
    c = c[(c.Activity_Type == "IC50") & (c.Target_Gene.isin(TAM))]
    rows = [dict(stage="AXL master", n=len(m))]
    print(f"  AXL master              {len(m):,}")
    print(f"  TAM IC50 rows in corpus {len(c):,}")

    # EXCLUSIONS, in this order and each counted.
    novel = set(pd.read_csv(cfg.NOVEL_44_CSV)[cfg.NOVEL_44_SMILES_COL].astype(str))
    ext = set(pd.read_csv(cfg.EXTERNAL_74_CSV)[cfg.EXTERNAL_74_SMILES_COL].astype(str))
    before = len(c)
    c = c[~c.Clean_Isomeric_SMILES.isin(ext | novel)]
    print(f"  drop the 74 and the 44  {before - len(c):,} rows")
    rows.append(dict(stage="TAM rows after removing the 74 and 44", n=len(c)))

    before = len(c)
    c = c[~c.Clean_Isomeric_SMILES.isin(set(m.Clean_Isomeric_SMILES))]
    print(f"  drop already in master  {before - len(c):,} rows")
    rows.append(dict(stage="TAM rows not already in the master", n=len(c)))

    # one row per compound: median across MERTK/TYRO3, matching the master's
    # own median-dedup convention.
    g = (c.groupby("Clean_Isomeric_SMILES", as_index=False)
           .agg(pIC50=("p_value", "median")))
    g["IC50_nM"] = 10 ** (9 - g.pIC50)
    g["Source"] = "TAM (MERTK/TYRO3) via four-source corpus"
    print(f"  unique TAM compounds    {len(g):,}")
    rows.append(dict(stage="unique TAM compounds added", n=len(g)))

    out = pd.concat([m, g[m.columns]], ignore_index=True)
    assert out.Clean_Isomeric_SMILES.duplicated().sum() == 0, "duplicate SMILES"
    assert not (set(out.Clean_Isomeric_SMILES) & (ext | novel)), \
        "a held-out compound reached the training master"
    assert len(out) == len(m) + len(g)
    rows.append(dict(stage="FINAL master", n=len(out)))

    out.to_csv(OUT, index=False)
    pd.DataFrame(rows).to_csv(COUNTS, index=False)
    print(f"\n  wrote {os.path.basename(OUT)}: {len(out):,} rows "
          f"({len(m):,} AXL + {len(g):,} TAM)")
    print(f"  UNTOUCHED: axl_master_expanded.csv")


if __name__ == "__main__":
    sys.exit(main())
