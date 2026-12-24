"""
Stage J: drop physically impossible activity values from the corpora on disk.

WHY. The four-source corpus was measured at p_value **-6.80 to 17.00**. A pIC50
of 17 is an IC50 of 1e-8 nM and -6.8 is 1e15.8 nM: neither is a measurement,
both are unit errors or mis-parsed records in the source databases. For scale,
the locked AXL master spans 2.73 to 10.00 and 99% of the corpus sits between
4.1 and 10.0.

`expansion_config.P_VALUE_RANGE` is [2, 12] and the reasoning is there. It
removes about 0.025% of rows. The point is not the volume: a pIC50 of 17 is a
large-magnitude regression target that contributes an outsized gradient during
pre-training.

WHY A SEPARATE STAGE RATHER THAN A RE-RUN. The filter is now native in
06_bindingdb.py, 07_papyrus.py and 08b_pubchem_curate.py, so any future
curation applies it at source. This stage exists only to fix the files already
built, which cost about an hour of curation and 1.7 GB of downloads to produce.
Re-running those three scripts would give the same answer for no benefit.

IT REWRITES IN PLACE, after reporting per-file counts. The originals are
reproducible from the scripts; the counts are written to
results/clip_counts.csv so the drop is auditable.

Run:  cd code/data-expansion
      python -u 10_clip_implausible.py
"""
import glob
import os
import sys

import pandas as pd

import expansion_config as cfg

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    cfg.banner("stage J :: clip physically impossible activity values")
    lo, hi = cfg.P_VALUE_RANGE
    print(f"  keeping p_value in [{lo}, {hi}]")
    print(f"  (the locked AXL master spans 2.73 to 10.00)\n")

    pats = ("bindingdb_kinase_*.csv", "papyrus_kinase_*.csv",
            "pubchem_kinase_*.csv", "merged_kinase_*.csv",
            "merged3_kinase_*.csv", "merged4_kinase_*.csv",
            "kinase_corpus_*.csv", "rtk_corpus_*.csv")
    files = sorted({p for pat in pats for p in glob.glob(os.path.join(HERE, pat))})
    if not files:
        sys.exit("  STOP: no corpus files found.")

    rows, tot_in, tot_out = [], 0, 0
    for p in files:
        fn = os.path.basename(p)
        d = pd.read_csv(p)
        if "p_value" not in d.columns:
            print(f"  [skip] {fn}: no p_value column")
            continue
        v = d["p_value"].astype(float)
        bad = (v < lo) | (v > hi) | ~v.notna()
        n = int(bad.sum())
        tot_in += len(d)
        if n:
            worst_lo, worst_hi = float(v.min()), float(v.max())
            out = d[~bad].copy()
            out.to_csv(p, index=False)
            print(f"  {fn}")
            print(f"    dropped {n:,} of {len(d):,} ({100.0*n/len(d):.3f}%) | "
                  f"was [{worst_lo:.2f}, {worst_hi:.2f}] -> "
                  f"[{out['p_value'].min():.2f}, {out['p_value'].max():.2f}]")
        else:
            out = d
            print(f"  {fn}: clean, nothing dropped")
        tot_out += len(out)
        rows.append(dict(file=fn, rows_in=len(d), rows_out=len(out),
                         rows_dropped=n,
                         p_min_after=float(out["p_value"].min()),
                         p_max_after=float(out["p_value"].max())))

    pd.DataFrame(rows).to_csv(
        os.path.join(cfg.RESULTS_DIR, "clip_counts.csv"), index=False)
    print(f"\n  {len(rows)} files | {tot_in:,} rows -> {tot_out:,} "
          f"(-{tot_in - tot_out:,})")
    print("  -> results/clip_counts.csv")


if __name__ == "__main__":
    sys.exit(main())
