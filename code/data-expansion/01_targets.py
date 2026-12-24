"""
Stage A: resolve the human protein kinome to ChEMBL targets, tag RTKs, count.

  UniProt (reviewed, human, protein-kinase domain)  ->  accessions
  ChEMBL  (target_components__accession)            ->  target ids + types
  ChEMBL  (activity count, pchembl_value not null)  ->  size of the pull

Nothing is downloaded in bulk here. This stage exists so the corpus size, the
RTK split and the single-protein-versus-complex question are all known BEFORE
the long pull in 02_pull.py commits to anything.

Output: results/targets_resolved.csv  (one row per ChEMBL target)
        results/targets_unmapped.csv  (accessions with no ChEMBL target)
"""
import os
import sys
import time
import io

import pandas as pd
import requests

import expansion_config as cfg

UNIPROT_STREAM = "https://rest.uniprot.org/uniprotkb/stream"
UNIPROT_FIELDS = "accession,id,gene_primary,protein_name,keyword"
OUT = os.path.join(cfg.RESULTS_DIR, "targets_resolved.csv")
UNMAPPED = os.path.join(cfg.RESULTS_DIR, "targets_unmapped.csv")
UNIPROT_CACHE = os.path.join(cfg.RESULTS_DIR, "uniprot_kinome.tsv")


def retry(fn, *a, tries=4, wait=3.0, **kw):
    """ChEMBL and UniProt both rate-limit. Fail loudly, not silently."""
    for i in range(tries):
        try:
            return fn(*a, **kw)
        except Exception as e:                                  # noqa: BLE001
            if i == tries - 1:
                raise
            print(f"    retry {i+1}/{tries-1} after {type(e).__name__}: {e}",
                  flush=True)
            time.sleep(wait * (i + 1))


def fetch_kinome():
    """Reviewed human proteins carrying the eukaryotic protein kinase domain."""
    if os.path.exists(UNIPROT_CACHE):
        print(f"  using cached {UNIPROT_CACHE}")
        return pd.read_csv(UNIPROT_CACHE, sep="\t")
    q = (f"(xref:interpro-{cfg.INTERPRO_PKINASE}) AND "
         f"(organism_id:{cfg.ORGANISM_ID}) AND (reviewed:true)")
    print(f"  UniProt query: {q}")
    r = retry(requests.get, UNIPROT_STREAM,
              params={"query": q, "format": "tsv", "fields": UNIPROT_FIELDS},
              timeout=300)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), sep="\t")
    df.to_csv(UNIPROT_CACHE, sep="\t", index=False)
    return df


def is_rtk(keywords):
    kw = str(keywords)
    return all(k in kw for k in cfg.RTK_KEYWORDS)


def main():
    cfg.banner("stage A :: resolve targets")
    from chembl_webresource_client.new_client import new_client

    kin = fetch_kinome()
    kin.columns = [c.strip() for c in kin.columns]
    acc_col = next(c for c in kin.columns if c.lower() in ("entry", "accession"))
    gene_col = next((c for c in kin.columns if "gene" in c.lower()), None)
    name_col = next((c for c in kin.columns if "protein name" in c.lower()), None)
    kw_col = next((c for c in kin.columns if "keyword" in c.lower()), None)

    kin["is_rtk"] = kin[kw_col].apply(is_rtk) if kw_col else False
    n_rtk = int(kin["is_rtk"].sum())
    print(f"\n  reviewed human proteins with {cfg.INTERPRO_PKINASE}: {len(kin)}")
    print(f"  of those, receptor tyrosine kinases: {n_rtk}")
    print(f"  (Manning's kinome is 518; the gap is the atypical kinases, which "
          f"lack {cfg.INTERPRO_PKINASE})")
    if cfg.AXL_ACCESSION in set(kin[acc_col]):
        print(f"  sanity: AXL {cfg.AXL_ACCESSION} present and "
              f"rtk={bool(kin.loc[kin[acc_col] == cfg.AXL_ACCESSION, 'is_rtk'].iloc[0])}")
    else:
        print(f"  WARNING: AXL {cfg.AXL_ACCESSION} NOT in the kinome list")

    rows, unmapped = [], []
    records = kin.to_dict("records")          # column names have spaces; no itertuples
    total = len(records)
    t0 = time.time()

    # Resume: a 40-minute network loop must not lose everything to one dropout.
    part = os.path.join(cfg.RESULTS_DIR, "targets_partial.csv")
    done = set()
    if os.path.exists(part):
        prev = pd.read_csv(part)
        rows = prev.to_dict("records")
        done = set(prev["accession"])
        print(f"  resuming: {len(done)} accessions already done in {part}")

    for i, rec in enumerate(records, 1):
        acc = rec[acc_col]
        if acc in done:
            continue
        gene = rec.get(gene_col, "") if gene_col else ""
        pname = rec.get(name_col, "") if name_col else ""
        rtk = bool(rec.get("is_rtk", False))

        tg = retry(lambda: list(
            new_client.target
            .filter(target_components__accession=acc, organism="Homo sapiens")
            .only(["target_chembl_id", "pref_name", "target_type"])))

        kept = [t for t in tg if t.get("target_type") in cfg.KEEP_TARGET_TYPES]
        if not kept:
            unmapped.append({"accession": acc, "gene": gene,
                             "protein_name": pname, "is_rtk": rtk,
                             "n_chembl_targets_any_type": len(tg)})
        for t in kept:
            tid = t["target_chembl_id"]
            n_act = retry(lambda: len(
                new_client.activity.filter(target_chembl_id=tid,
                                           pchembl_value__isnull=False)))
            rows.append({
                "accession": acc, "gene": gene, "protein_name": pname,
                "is_rtk": rtk,
                "target_chembl_id": tid,
                "target_pref_name": t.get("pref_name"),
                "target_type": t.get("target_type"),
                "n_pchembl_activities": n_act,
                # AXL resolves to 5 ChEMBL targets, not 1. Flag every target the
                # AXL accession reaches, plus anything whose name says AXL/UFO,
                # so no AXL label can survive into the corpus. Belt and braces.
                "is_axl": (acc == cfg.AXL_ACCESSION
                           or tid in cfg.EXCLUDE_TARGETS
                           or any(s in str(t.get("pref_name", "")).upper()
                                  for s in ("UFO", "AXL"))),
                "n_targets_for_accession": len(kept),
            })
        if i % 25 == 0 or i == total:
            el = time.time() - t0
            pd.DataFrame(rows).to_csv(part, index=False)
            print(f"    [{i}/{total}] {el/60:.1f} min elapsed, "
                  f"eta {el/max(i-len(done),1)*(total-i)/60:.1f} min, "
                  f"{len(rows)} targets so far", flush=True)

    df = pd.DataFrame(rows).sort_values("n_pchembl_activities", ascending=False)
    df.to_csv(OUT, index=False)
    pd.DataFrame(unmapped).to_csv(UNMAPPED, index=False)

    # ------------------------------------------------------------- report --
    def tot(sub):
        return int(sub["n_pchembl_activities"].sum())

    single = df[df["target_type"] == "SINGLE PROTEIN"]
    complexes = df[df["target_type"] != "SINGLE PROTEIN"]
    live = df[df["n_pchembl_activities"] > 0]
    axl = df[df["is_axl"]]

    print("\n" + "-" * 78)
    print("  STAGE A REPORT")
    print("-" * 78)
    print(f"  accessions queried                  : {total}")
    print(f"  accessions with no usable target    : {len(unmapped)}")
    print(f"  ChEMBL targets kept                 : {len(df)}")
    print(f"    of which have any pchembl data    : {len(live)}")
    print(f"  activity records available (pchembl): {tot(df):,}")
    print()
    print(f"  SINGLE PROTEIN targets              : {len(single):>5}  "
          f"{tot(single):>10,} records")
    print(f"  complex / complex-group targets     : {len(complexes):>5}  "
          f"{tot(complexes):>10,} records")
    share = 100.0 * tot(complexes) / max(tot(df), 1)
    print(f"  -> complexes are {share:.1f}% of all records "
          f"(this is the number that decides whether excluding them matters)")
    print()
    print(f"  RTK targets                         : {len(df[df['is_rtk']]):>5}  "
          f"{tot(df[df['is_rtk']]):>10,} records")
    print(f"  non-RTK kinase targets              : {len(df[~df['is_rtk']]):>5}  "
          f"{tot(df[~df['is_rtk']]):>10,} records")
    print()
    if len(axl):
        print(f"  AXL rows present and flagged is_axl : "
              f"{tot(axl):,} records, dropped in stage C")
    multi = df[df["n_targets_for_accession"] > 1]["accession"].nunique()
    print(f"  accessions resolving to >1 target   : {multi}")
    print()
    print("  top 15 targets by available records:")
    for r in df.head(15).itertuples(index=False):
        tag = "RTK" if r.is_rtk else "   "
        print(f"    {tag} {r.target_chembl_id:<15} {str(r.gene):<10} "
              f"{r.n_pchembl_activities:>8,}  {r.target_type}")
    print("-" * 78)
    print(f"  wrote {OUT}")
    print(f"  wrote {UNMAPPED}")
    print(f"  stage A took {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
