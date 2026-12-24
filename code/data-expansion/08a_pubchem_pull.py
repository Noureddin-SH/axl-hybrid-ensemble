"""
Stage H1: pull PubChem BioAssay activity for every kinase target.

WHY A TARGETED PULL. PubChem's full BioAssay corpus is ~300M activity records
and its bulk dumps are tens of gigabytes. The PUG-REST "protein/accession"
endpoint returns exactly the kinase slice, one target at a time, in CSV. EGFR
alone returns 53,550 rows, so for 576 kinase accessions this is a multi-million
row pull done in a few hundred small requests rather than one enormous one.

WHAT COMES BACK, per row:
  AID, SID, CID, Activity Outcome, Target GeneID, Activity Name,
  Activity Qualifier, Activity Value [uM], Assay Name, Assay Type, PubMed ID

Two things to note for the curation stage, NOT handled here:
  * units are MICROMOLAR, not nM. nM = uM * 1000.
  * `Activity Qualifier` carries '=', '>' or '<'. Only '=' is kept later,
    matching the master's `standard_relation == '='` rule.
  * there is NO SMILES column: rows carry a CID. Stage H2 resolves CID ->
    isomeric SMILES in batches.

RESUMABLE. One CSV per accession under raw/pubchem/. An accession whose file
already exists is skipped, so an interrupted run costs nothing. A target with
no PubChem data writes an empty marker file so it is not retried forever.

POLITE. PubChem asks for no more than 5 requests/second and 400/minute. This
sleeps between requests and backs off on 503.

Run:  cd code/data-expansion
      python -u 08a_pubchem_pull.py
"""
import os
import sys
import time

import pandas as pd
import requests

import expansion_config as cfg

OUT = os.path.join(cfg.RAW_DIR, "pubchem")
URL = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/protein/accession/"
       "{acc}/concise/CSV")
SLEEP = 0.25          # 4 req/s, inside PubChem's stated limit
TIMEOUT = 300


def main():
    cfg.banner("stage H1 :: PubChem BioAssay, per kinase target")
    os.makedirs(OUT, exist_ok=True)
    tg = pd.read_csv(os.path.join(cfg.RESULTS_DIR, "targets_resolved.csv"))
    accs = sorted(set(tg["accession"].dropna()) - {cfg.AXL_ACCESSION})
    print(f"  {len(accs)} kinase accessions (AXL {cfg.AXL_ACCESSION} excluded "
          f"at the source, not just downstream)\n")

    t0, n_done, n_rows, n_empty, n_fail = time.time(), 0, 0, 0, 0
    for i, acc in enumerate(accs, 1):
        p = os.path.join(OUT, f"{acc}.csv")
        if os.path.exists(p):
            n_done += 1
            continue
        # PUGREST.ServerBusy (503) is transient and common under sustained
        # load: a single retry left 12 of 441 targets unfetched on the first
        # run. Back off geometrically instead, and only give up after five
        # attempts. A 404 means the target genuinely has no PubChem data and
        # is recorded as empty so it is never retried.
        try:
            txt = None
            for attempt in range(5):
                r = requests.get(URL.format(acc=acc), timeout=TIMEOUT)
                if r.status_code == 404:
                    open(p, "w").close()
                    n_empty += 1
                    break
                if r.status_code == 503:
                    time.sleep(3 * (attempt + 1))     # 3, 6, 9, 12, 15 s
                    continue
                r.raise_for_status()
                txt = r.text
                break
            if txt is not None:
                open(p, "w", encoding="utf-8", newline="").write(txt)
                n_rows += txt.count("\n")
            elif not os.path.exists(p):
                n_fail += 1
                print(f"    [fail] {acc}: still busy after 5 attempts",
                      flush=True)
        except Exception as e:                                  # noqa: BLE001
            n_fail += 1
            print(f"    [fail] {acc}: {type(e).__name__} {e}", flush=True)
        time.sleep(SLEEP)
        if i % 25 == 0:
            print(f"    {i}/{len(accs)}  rows~{n_rows:,}  empty {n_empty}  "
                  f"fail {n_fail}  [{(time.time()-t0)/60:.1f} min]", flush=True)

    files = [f for f in os.listdir(OUT) if f.endswith(".csv")]
    total = sum(os.path.getsize(os.path.join(OUT, f)) for f in files)
    print(f"\n  {len(files)} files, {total/1048576:.0f} MB on disk")
    print(f"  skipped (already present): {n_done} | empty: {n_empty} | "
          f"failed: {n_fail}")
    if n_fail:
        print("  RERUN this script: failures are skipped, not retried, and "
              "an existing file is never re-fetched.")
    print(f"  total {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
