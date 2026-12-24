"""
Stage B: pull the activity records, one CSV per ChEMBL target.

Uses the ChEMBL REST endpoint directly, paged at the documented maximum of 1000
records per request. The reason is measured, not stylistic:
`chembl_webresource_client` was found to page at MAX_LIMIT = 20, so one 7,686
record target cost 385 HTTP requests and over six minutes. At limit=1000 the
same target is eight requests. The client is still used in 01_targets.py, where
the calls are small and its convenience is worth having.

Resumable by design: raw/<TARGET>.csv is written once and skipped on re-run, so
a dropped connection costs one target, not the whole night.

AXL targets ARE pulled, deliberately. They are dropped in stage C with a printed
count and an assertion, so the exclusion is auditable rather than invisible.

Output: raw/<TARGET_CHEMBL_ID>.csv, one per target with data
        results/pull_log.csv
"""
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

import expansion_config as cfg

TARGETS = os.path.join(cfg.RESULTS_DIR, "targets_resolved.csv")
PULL_LOG = os.path.join(cfg.RESULTS_DIR, "pull_log.csv")

ROOT = "https://www.ebi.ac.uk"
BASE = ROOT + "/chembl/api/data/activity.json"
COLS = ["molecule_chembl_id", "canonical_smiles", "pchembl_value",
        "standard_type", "standard_relation", "standard_value",
        "standard_units", "data_validity_comment", "target_chembl_id",
        "assay_chembl_id"]
PAGE = 1000

# Targets are independent, so they pull concurrently. Measured:
# sequentially this is 939 pages at ~10s each, about 2.6 hours. WORKERS is kept
# deliberately modest; EBI's API is a public research service, not ours.
WORKERS = 5

_local = threading.local()
_print_lock = threading.Lock()


def session():
    """One Session per thread. Sharing one across threads is asking for trouble."""
    s = getattr(_local, "s", None)
    if s is None:
        s = _local.s = requests.Session()
    return s


def fetch(url, params=None, tries=5, wait=5.0):
    for i in range(tries):
        try:
            r = session().get(url, params=params, timeout=180)
            r.raise_for_status()
            return r.json()
        except Exception as e:                                  # noqa: BLE001
            if i == tries - 1:
                raise
            with _print_lock:
                print(f"      retry {i+1}/{tries-1} after {type(e).__name__}: {e}",
                      flush=True)
            time.sleep(wait * (i + 1))


def pull_target(tid):
    """Follows page_meta.next rather than computing offsets. ChEMBL caps offset
    on some deployments, and RET alone has 25,184 records."""
    params = {"target_chembl_id": tid, "pchembl_value__isnull": "false",
              "limit": PAGE, "only": ",".join(COLS)}
    j = fetch(BASE, params)
    total = j["page_meta"]["total_count"]
    rows = list(j.get("activities", []))
    nxt = j["page_meta"].get("next")
    while nxt:
        j = fetch(ROOT + nxt)
        acts = j.get("activities", [])
        if not acts:
            break
        rows.extend(acts)
        nxt = j["page_meta"].get("next")
    return rows, total


def main():
    cfg.banner("stage B :: pull activities")

    if not os.path.exists(TARGETS):
        sys.exit(f"missing {TARGETS}; run 01_targets.py first")
    tg = pd.read_csv(TARGETS)
    tg = tg[tg["n_pchembl_activities"] > 0].copy()
    tg = tg.sort_values("n_pchembl_activities", ascending=False)
    expected = int(tg["n_pchembl_activities"].sum())
    print(f"  targets with data : {len(tg)}")
    print(f"  records expected  : {expected:,}")
    print(f"  page size         : {PAGE} (client default is 20; see docstring)")
    print(f"  (AXL targets are pulled here and dropped in stage C)\n", flush=True)

    log, t0, short = [], time.time(), []
    state = {"got": 0, "done": 0, "pages_done": 0}

    # Pages, not rows, is what predicts the finish: 424 of 531 targets hold under
    # 1000 records and each still costs one full request.
    import math
    pages_total = int(sum(math.ceil(n / PAGE)
                          for n in tg["n_pchembl_activities"]))

    def work(r):
        tid = r.target_chembl_id
        out = os.path.join(cfg.RAW_DIR, f"{tid}.csv")
        if os.path.exists(out):
            n = len(pd.read_csv(out))
            return dict(target_chembl_id=tid, gene=r.gene, n_rows=n,
                        n_expected=r.n_pchembl_activities, seconds=0.0,
                        cached=True, total=None,
                        pages=math.ceil(r.n_pchembl_activities / PAGE))
        t1 = time.time()
        rows, total = pull_target(tid)
        df = pd.DataFrame(rows)
        for c in COLS:                      # keep the schema stable across files
            if c not in df.columns:
                df[c] = pd.NA
        df[COLS].to_csv(out, index=False)
        return dict(target_chembl_id=tid, gene=r.gene, n_rows=len(df),
                    n_expected=total, seconds=round(time.time() - t1, 1),
                    cached=False, total=total,
                    pages=max(math.ceil(len(df) / PAGE), 1))

    print(f"  workers           : {WORKERS}")
    print(f"  pages to fetch    : {pages_total:,}\n", flush=True)

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(work, r): r
                for r in tg.itertuples(index=False)}
        for fut in as_completed(futs):
            r = futs[fut]
            try:
                res = fut.result()
            except Exception as e:                              # noqa: BLE001
                with _print_lock:
                    print(f"    FAILED {r.target_chembl_id} {r.gene}: "
                          f"{type(e).__name__}: {e}", flush=True)
                short.append((r.target_chembl_id, 0, r.n_pchembl_activities))
                continue
            if res["total"] and res["n_rows"] < res["total"]:
                short.append((res["target_chembl_id"], res["n_rows"], res["total"]))
            log.append({k: res[k] for k in
                        ("target_chembl_id", "gene", "n_rows", "n_expected",
                         "seconds", "cached")})
            with _print_lock:
                state["got"] += res["n_rows"]
                state["done"] += 1
                state["pages_done"] += res["pages"]
                el = time.time() - t0
                pps = state["pages_done"] / max(el, 1)
                eta = (pages_total - state["pages_done"]) / max(pps, 1e-9) / 60
                tag = "cached" if res["cached"] else f"{res['seconds']:.1f}s"
                print(f"    [{state['done']}/{len(tg)}] {res['target_chembl_id']:<15} "
                      f"{str(res['gene']):<10} {res['n_rows']:>7,} rows {tag:>8} | "
                      f"{state['got']:,}/{expected:,} rows | "
                      f"pages {state['pages_done']}/{pages_total} | "
                      f"{el/60:.1f} min in, ~{eta:.0f} min left", flush=True)

    got = state["got"]
    pd.DataFrame(log).to_csv(PULL_LOG, index=False)
    print("\n" + "-" * 78)
    print(f"  STAGE B DONE: {got:,} records across {len(tg)} targets "
          f"in {(time.time()-t0)/60:.1f} min")
    if short:
        print(f"  WARNING: {len(short)} targets returned fewer rows than the "
              f"count query promised (paging cap or data change):")
        for tid, n, t in short[:10]:
            print(f"    {tid}: got {n:,} of {t:,}")
    print(f"  raw files in {cfg.RAW_DIR}")
    print(f"  wrote {PULL_LOG}")
    print("-" * 78, flush=True)


if __name__ == "__main__":
    sys.exit(main())
