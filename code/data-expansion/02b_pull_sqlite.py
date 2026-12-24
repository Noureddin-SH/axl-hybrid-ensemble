"""
Stage B, FALLBACK: pull the same records from the ChEMBL SQLite dump instead of
the REST API. Drop-in replacement for 02_pull.py; stages C and D are unchanged.

Use this when the API route is too slow or unavailable. It is also the more
reproducible option for the paper, because a dated release file can be cited
where "I queried the API on a Tuesday" cannot.

  1. https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/chembl_37_sqlite.tar.gz
     (5.76 GB compressed; `latest/` is release 37, which is
     the same release the locked 3,320-compound master was built from)
  2. verify against checksums.txt in the same directory
  3. extract -> chembl_37/chembl_37_sqlite/chembl_37.db
  4. python 02b_pull_sqlite.py <path to chembl_37.db>

Writes the identical schema to raw/<TARGET>.csv, so 03_curate.py cannot tell
which route produced the data.
"""
import os
import sys
import time

import pandas as pd

import expansion_config as cfg

TARGETS = os.path.join(cfg.RESULTS_DIR, "targets_resolved.csv")
PULL_LOG = os.path.join(cfg.RESULTS_DIR, "pull_log_sqlite.csv")

COLS = ["molecule_chembl_id", "canonical_smiles", "pchembl_value",
        "standard_type", "standard_relation", "standard_value",
        "standard_units", "data_validity_comment", "target_chembl_id",
        "assay_chembl_id"]

# Mirrors exactly what the REST call requests: pchembl_value not null, every
# column 03_curate.py needs, and the ChEMBL target id to split files by.
SQL = """
SELECT
    md.chembl_id              AS molecule_chembl_id,
    cs.canonical_smiles       AS canonical_smiles,
    act.pchembl_value         AS pchembl_value,
    act.standard_type         AS standard_type,
    act.standard_relation     AS standard_relation,
    act.standard_value        AS standard_value,
    act.standard_units        AS standard_units,
    act.data_validity_comment AS data_validity_comment,
    td.chembl_id              AS target_chembl_id,
    a.chembl_id               AS assay_chembl_id
FROM activities act
JOIN assays              a  ON act.assay_id = a.assay_id
JOIN target_dictionary   td ON a.tid        = td.tid
JOIN molecule_dictionary md ON act.molregno = md.molregno
JOIN compound_structures cs ON md.molregno  = cs.molregno
WHERE act.pchembl_value IS NOT NULL
  AND td.chembl_id IN ({placeholders})
"""


def main():
    cfg.banner("stage B (fallback) :: pull from the SQLite dump")
    if len(sys.argv) < 2:
        sys.exit("usage: python 02b_pull_sqlite.py <path to chembl_37.db>")
    db = sys.argv[1]
    if not os.path.exists(db):
        sys.exit(f"not found: {db}")
    import sqlite3

    tg = pd.read_csv(TARGETS)
    tids = sorted(set(tg["target_chembl_id"]))
    print(f"  database : {db}  ({os.path.getsize(db)/1e9:.1f} GB)")
    print(f"  targets  : {len(tids)}")
    print(f"  (AXL targets are pulled here and dropped in stage C)\n", flush=True)

    t0 = time.time()
    con = sqlite3.connect(db)
    q = SQL.format(placeholders=",".join("?" * len(tids)))
    df = pd.read_sql_query(q, con, params=tids)
    con.close()
    print(f"  query returned {len(df):,} rows in {(time.time()-t0)/60:.1f} min",
          flush=True)

    for c in COLS:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[COLS]

    log = []
    for tid, sub in df.groupby("target_chembl_id"):
        sub.to_csv(os.path.join(cfg.RAW_DIR, f"{tid}.csv"), index=False)
        log.append({"target_chembl_id": tid, "n_rows": len(sub), "cached": False})
    pd.DataFrame(log).to_csv(PULL_LOG, index=False)

    print("\n" + "-" * 78)
    print(f"  STAGE B (sqlite) DONE: {len(df):,} records across {len(log)} targets "
          f"in {(time.time()-t0)/60:.1f} min")
    print(f"  raw files in {cfg.RAW_DIR}")
    print(f"  wrote {PULL_LOG}")
    print("-" * 78, flush=True)


if __name__ == "__main__":
    sys.exit(main())
