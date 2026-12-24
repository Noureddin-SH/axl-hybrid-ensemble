"""
Stage K: curate a pure-pIC50 pre-training corpus, as NEW files.

"I want this run to be in pIC50, not p value."

WHAT THE PROBLEM IS. `merged4_kinase_all_types_*.csv` mixes four assay types in
one `p_value` column: pIC50 for IC50 rows, pKi for Ki, pKd for Kd, pEC50 for
EC50. The fine-tuning master is pIC50 throughout, so pre-training on the mixed
column trains the encoder against a label whose definition changes from row to
row. This stage removes that by keeping IC50 rows only.

WHY IT FILTERS THE ALL-TYPES FILE RATHER THAN USING THE IC50 TRACK ON DISK.
`merged4_kinase_ic50_decontam3797.csv` is WRONG and must not be used. ChEMBL's
IC50 source file names its columns `IC50_nM`/`pIC50` while the merge reindexes
to `value_nM`/`p_value`, so ChEMBL's values were silently NaN'd out of the
IC50 track. Measured against the all-types file:

    5,320 ChEMBL-only pairs missing from the IC50 track entirely
   35,153 shared pairs whose p_value disagrees
        0 of those divergent rows have a Source that excludes ChEMBL

Every divergent row has ChEMBL in its Source and no row without ChEMBL
diverges, which is the signature of that bug: ChEMBL's values were dropped
from the aggregation while `n_records` still counted its records, so in that
file the record count and the activity value describe different things.

The all-types file is the verified-clean one, so its IC50 subset is correct by
construction and strictly larger than the broken track.

NOTHING IS OVERWRITTEN. the p_value corpora stay exactly
as they are. This stage only writes new `*_ic50only_*` files beside them.

DECONTAMINATION AND CLIPPING SURVIVE THE FILTER. A subset of a set disjoint
from the master is disjoint from the master, and a subset of values inside
[2, 12] is inside [2, 12]. Both are asserted below rather than assumed.

Run:  cd code/data-expansion
      python -u 11_ic50_only.py

Outputs
  merged4_ic50_from_alltypes_decontam3797.csv    the pre-training corpus
  results/ic50only_curation_counts.csv           the funnel, auditable
"""
import os
import sys

import pandas as pd

import expansion_config as cfg

SRC = os.path.join(cfg.HERE, "merged4_kinase_all_types_decontam3797.csv")
OUT = os.path.join(cfg.HERE, "merged4_ic50_from_alltypes_decontam3797.csv")
COUNTS = os.path.join(cfg.RESULTS_DIR, "ic50only_curation_counts.csv")

# The columns 01_build_graphs.py reads. Named here so a schema change is
# caught in curation rather than three hours into a GPU run.
REQUIRED = ["Clean_Isomeric_SMILES", "Target_Gene", "Activity_Type", "p_value"]


def main():
    cfg.banner("stage K :: pure-pIC50 corpus, new files only")

    if not os.path.exists(SRC):
        sys.exit(f"missing source corpus: {SRC}")
    if os.path.exists(OUT):
        print(f"  NOTE: {os.path.basename(OUT)} exists and will be replaced "
              f"by this run's output. The p_value corpora are untouched.")

    df = pd.read_csv(SRC)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"source corpus lacks {missing}; got {list(df.columns)}")

    rows = []

    def note(stage, frame):
        rows.append(dict(stage=stage, rows=len(frame),
                         compounds=frame["Clean_Isomeric_SMILES"].nunique(),
                         targets=frame["Target_Gene"].nunique()))
        print(f"  {stage:<34} rows {len(frame):>9,}  "
              f"compounds {frame['Clean_Isomeric_SMILES'].nunique():>9,}  "
              f"targets {frame['Target_Gene'].nunique():>5,}")

    note("in, all activity types", df)
    print()
    print("  activity types present:")
    for t, n in df["Activity_Type"].value_counts().items():
        print(f"    {t:<8} {n:>9,}")
    print()

    sub = df[df["Activity_Type"].astype(str) == "IC50"].reset_index(drop=True)
    note("out, IC50 only", sub)

    # ---- the guarantees, asserted rather than assumed ----------------------
    assert sub["Activity_Type"].nunique() == 1, "a non-IC50 row survived"
    assert str(sub["Activity_Type"].iloc[0]) == "IC50"
    n_nan = int(sub["p_value"].isna().sum())
    assert n_nan == 0, f"{n_nan} NaN p_value survived the filter"
    lo, hi = cfg.P_VALUE_RANGE
    out_of_range = int(((sub["p_value"] < lo) | (sub["p_value"] > hi)).sum())
    assert out_of_range == 0, (
        f"{out_of_range} rows outside {cfg.P_VALUE_RANGE}; the source was "
        f"expected to be clipped already. Run 10_clip_implausible.py.")
    assert (sub["Target_Gene"].astype(str).str.upper() == "AXL").sum() == 0, \
        "an AXL row survived; the corpus must hold no AXL measurement"

    print()
    print(f"  p_value range      : [{sub['p_value'].min():.2f}, "
          f"{sub['p_value'].max():.2f}]   NaN {n_nan}")
    print(f"  IN THIS FILE p_value IS pIC50: every row is Activity_Type=IC50")

    # ---- decontamination is inherited, and re-checked ----------------------
    master = pd.read_csv(os.path.join(cfg.HERE, "axl_master_expanded.csv"))
    ms = set(master["Clean_Isomeric_SMILES"].astype(str))
    cs = set(sub["Clean_Isomeric_SMILES"].astype(str))
    ov = len(cs & ms)
    print(f"  overlap with the 3,797 master: {ov}")
    assert ov == 0, (
        f"{ov} master compounds are in the corpus. The source file was "
        f"decontaminated against the 3,797 master, so this cannot happen "
        f"unless the wrong source was read.")

    sub.to_csv(OUT, index=False)
    pd.DataFrame(rows).to_csv(COUNTS, index=False)

    print()
    print("-" * 78)
    print(f"  wrote {os.path.basename(OUT)}")
    print(f"        {len(sub):,} rows | "
          f"{sub['Clean_Isomeric_SMILES'].nunique():,} compounds | "
          f"{sub['Target_Gene'].nunique():,} kinases")
    print(f"  counts -> {os.path.basename(COUNTS)}")
    print(f"  UNTOUCHED: every *_all_types_* and *_ic50_* file on disk")
    print("-" * 78, flush=True)


if __name__ == "__main__":
    sys.exit(main())
