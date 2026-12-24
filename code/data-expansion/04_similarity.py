"""
Stage D: the domain gate. Does the corpus make the 44 and the 74 more familiar?

Max Tanimoto of every query compound against every reference corpus, Morgan
radius 2 / 2048 bits, matching novel-compound-scoring/axl_common.py. NOT the
selected ablation configuration (8192 bits + chirality): the recorded baselines
were measured at 2048 and the comparison is the whole point.

Every baseline is recomputed here rather than recalled, so the delta is measured
in one session against one fingerprint.

THE SELF-MATCH TRAP. AXL records are excluded from the corpus, but a compound
can still enter it under EGFR or MET. Such a compound self-matches at Tanimoto
1.0 and would inflate familiarity into nonsense. Exact structural matches are
counted and reported separately, and the headline figure excludes them.

Pre-registered before any number was computed (expansion_config.py):
  PASS    majority of the 44 above 0.40 AND median maxT of the 44 moves > 0.10
  PARTIAL some move above 0.40, most do not
  FAIL    the 44 barely move  (still a result, and a stronger claim)

Outputs: results/expansion_domain_report.md
         results/expansion_domain_per_compound.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import SaltRemover, rdFingerprintGenerator

import expansion_config as cfg

RDLogger.DisableLog("rdApp.*")

_gen = rdFingerprintGenerator.GetMorganGenerator(radius=cfg.MORGAN_RADIUS,
                                                 fpSize=cfg.MORGAN_BITS)
_remover = SaltRemover.SaltRemover()

REPORT = os.path.join(cfg.RESULTS_DIR, "expansion_domain_report.md")
PERCOMP = os.path.join(cfg.RESULTS_DIR, "expansion_domain_per_compound.csv")


def largest_fragment(mol):
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    return mol if len(frags) <= 1 else max(frags, key=lambda m: m.GetNumHeavyAtoms())


def prep(smiles_iter):
    """-> (canonical smiles list, fingerprint list). Same standardization as the
    corpus, so exact-match detection is meaningful."""
    smis, fps = [], []
    for s in smiles_iter:
        mol = Chem.MolFromSmiles(str(s))
        if mol is None:
            continue
        mol = largest_fragment(_remover.StripMol(mol, dontRemoveEverything=True))
        if mol is None or mol.GetNumHeavyAtoms() == 0:
            continue
        smis.append(Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True))
        fps.append(_gen.GetFingerprint(mol))
    return smis, fps


def max_tanimoto(q_fps, q_smis, ref_fps, ref_smis, label=""):
    """Returns (maxT including self-matches, maxT excluding exact structural
    matches, is_exact_match flag) per query."""
    ref_set = set(ref_smis)
    inc, exc, hit = [], [], []
    t0 = time.time()
    for i, (f, s) in enumerate(zip(q_fps, q_smis), 1):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(f, ref_fps))
        inc.append(float(sims.max()) if len(sims) else np.nan)
        is_hit = s in ref_set
        hit.append(is_hit)
        if is_hit:
            keep = sims[sims < 1.0]                # drop every identical structure
            exc.append(float(keep.max()) if len(keep) else np.nan)
        else:
            exc.append(inc[-1])
        if label and (i % 500 == 0):
            print(f"      {label}: {i}/{len(q_fps)}  {(time.time()-t0)/60:.1f} min",
                  flush=True)
    return np.array(inc), np.array(exc), np.array(hit)


def describe(a):
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    if not len(a):
        return dict(n=0)
    return dict(n=len(a), min=a.min(), p25=np.percentile(a, 25),
                median=np.median(a), p75=np.percentile(a, 75), max=a.max(),
                above=float((a > cfg.DOMAIN_THRESHOLD).mean()))


def main():
    cfg.banner("stage D :: domain gate")
    t0 = time.time()

    corpora = {}
    # The merged corpora were added (stages F, G and H). They are
    # the DECONTAMINATED files, so the comparison is against what a model would
    # actually be pre-trained on, not the raw pull. The original three stay in
    # the table so the baseline remains visible in the same report.
    for key, fn in (("all-kinase IC50", "kinase_corpus_ic50.csv"),
                    ("RTK-only IC50", "rtk_corpus_ic50.csv"),
                    ("all-kinase all-types", "kinase_corpus_all_types.csv"),
                    ("4-source IC50", "merged4_kinase_ic50_decontam.csv"),
                    ("4-source all-types",
                     "merged4_kinase_all_types_decontam.csv"),
                    # the corpus the pIC50 run actually
                    # pre-trains on. The "4-source IC50" row above is the
                    # BROKEN track (ChEMBL's values NaN'd out of the merge,
                    # 5,320 pairs lost and 35,153 shifted), so its 0.373 is
                    # not the number for an IC50-only corpus. This row is the
                    # IC50 subset of the verified-clean all-types file and is
                    # what the paper should quote for the pre-training set.
                    ("4-source pIC50 (run corpus)",
                     "merged4_ic50_from_alltypes_decontam3797.csv")):
        p = os.path.join(cfg.HERE, fn)
        if not os.path.exists(p):
            print(f"  [skip] {fn} not found")
            continue
        s = pd.read_csv(p)["Clean_Isomeric_SMILES"].astype(str).unique()
        print(f"  {key:<22} {len(s):>9,} unique compounds  ({fn})")
        corpora[key] = s

    if not corpora:
        sys.exit("no corpus files; run 03_curate.py first")

    master = pd.read_csv(cfg.MASTER_CSV)[cfg.MASTER_SMILES_COL].astype(str).unique()
    print(f"  {'3,320 master (baseline)':<22} {len(master):>9,} unique compounds")

    queries = {}
    q44 = pd.read_csv(cfg.NOVEL_44_CSV)[cfg.NOVEL_44_SMILES_COL].astype(str)
    q74 = pd.read_csv(cfg.EXTERNAL_74_CSV)[cfg.EXTERNAL_74_SMILES_COL].astype(str)
    queries["44 novel"] = q44
    queries["74 external"] = q74

    print("\n  fingerprinting ...", flush=True)
    ref = {}
    for k, s in corpora.items():
        ref[k] = prep(s)
        print(f"    {k:<22} {len(ref[k][1]):,} fingerprints", flush=True)
    ref["3,320 master"] = prep(master)
    print(f"    {'3,320 master':<22} {len(ref['3,320 master'][1]):,} fingerprints",
          flush=True)

    rows, summary = [], {}
    for qname, qser in queries.items():
        qs, qf = prep(qser)
        print(f"\n  {qname}: {len(qf)} parsed", flush=True)
        per = {"compound_smiles": qs}
        for rname, (rs, rf) in ref.items():
            inc, exc, hit = max_tanimoto(qf, qs, rf, rs, label=f"{qname} vs {rname}")
            per[f"maxT_{rname}"] = inc
            per[f"maxT_{rname}_no_self"] = exc
            per[f"exact_in_{rname}"] = hit
            summary[(qname, rname)] = dict(
                incl=describe(inc), excl=describe(exc),
                n_exact=int(hit.sum()))
            print(f"    vs {rname:<22} median {np.nanmedian(exc):.3f}  "
                  f"above {cfg.DOMAIN_THRESHOLD}: "
                  f"{100*np.nanmean(exc > cfg.DOMAIN_THRESHOLD):.0f}%  "
                  f"exact matches: {int(hit.sum())}", flush=True)
        d = pd.DataFrame(per)
        d.insert(0, "set", qname)
        rows.append(d)

    percomp = pd.concat(rows, ignore_index=True)
    percomp.to_csv(PERCOMP, index=False)

    # ------------------------------------------------- pre-registered gate --
    base = summary[("44 novel", "3,320 master")]["excl"]
    best_key = max((k for (q, k) in summary if q == "44 novel"
                    and k != "3,320 master"),
                   key=lambda k: summary[("44 novel", k)]["excl"]["median"])
    new = summary[("44 novel", best_key)]["excl"]
    share = new["above"]
    shift = new["median"] - base["median"]
    if share > cfg.PASS_SHARE_44 and shift > cfg.PASS_MEDIAN_SHIFT_44:
        verdict = "PASS"
    elif share > 0 or shift > 0.02:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    # -------------------------------------------------------------- report --
    L = []
    L.append("# Domain gate: does the kinase corpus make the 44 and the 74 "
             "more familiar?\n")
    L.append(f"Computed {time.strftime('%Y-%m-%d %H:%M')} by "
             f"`code/data-expansion/04_similarity.py`. Morgan radius "
             f"{cfg.MORGAN_RADIUS}, {cfg.MORGAN_BITS} bits. Every number here "
             f"was computed in this run; none is recalled.\n")
    L.append(f"**VERDICT: {verdict}** against the criterion pre-registered in "
             f"`expansion_config.py` before any number was computed: pass "
             f"needs more than {cfg.PASS_SHARE_44:.0%} of the 44 above "
             f"maxT {cfg.DOMAIN_THRESHOLD} and a median shift above "
             f"{cfg.PASS_MEDIAN_SHIFT_44}. Best corpus for the 44 was "
             f"**{best_key}**: {share:.0%} above threshold, median shift "
             f"{shift:+.3f}.\n")
    L.append("## Corpus sizes\n")
    L.append("| corpus | unique compounds |")
    L.append("|---|---|")
    for k, s in corpora.items():
        L.append(f"| {k} | {len(s):,} |")
    L.append(f"| 3,320 master (baseline) | {len(master):,} |")
    L.append("")
    L.append("## Max Tanimoto, exact structural self-matches excluded\n")
    L.append("| query set | reference corpus | n | median | p25 | p75 | max | "
             f"share > {cfg.DOMAIN_THRESHOLD} | exact matches in corpus |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for (q, r), v in summary.items():
        e = v["excl"]
        L.append(f"| {q} | {r} | {e['n']} | {e['median']:.3f} | {e['p25']:.3f} | "
                 f"{e['p75']:.3f} | {e['max']:.3f} | {e['above']:.0%} | "
                 f"{v['n_exact']} |")
    L.append("")
    L.append("## The self-match count, and why it matters\n")
    L.append("AXL records are excluded from the corpus, so no AXL label can "
             "leak. A compound can still appear under another kinase. The "
             "`exact matches in corpus` column counts query compounds whose "
             "standardized structure is present in the corpus; for those, the "
             "maximum is taken over non-identical structures only. The "
             "including-self figures are in the per-compound CSV.\n")
    L.append("## Per-compound data\n")
    L.append(f"`{os.path.basename(PERCOMP)}`, {len(percomp)} rows.\n")
    with open(REPORT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))

    print("\n" + "-" * 78)
    print(f"  VERDICT: {verdict}")
    print(f"  best corpus for the 44: {best_key}")
    print(f"    share above {cfg.DOMAIN_THRESHOLD}: {share:.0%} "
          f"(need > {cfg.PASS_SHARE_44:.0%})")
    print(f"    median shift vs master: {shift:+.3f} "
          f"(need > {cfg.PASS_MEDIAN_SHIFT_44})")
    print(f"  wrote {REPORT}")
    print(f"  wrote {PERCOMP}")
    print(f"  stage D took {(time.time()-t0)/60:.1f} min")
    print("-" * 78, flush=True)


if __name__ == "__main__":
    sys.exit(main())
