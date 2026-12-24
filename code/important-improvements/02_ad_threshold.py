"""
02_ad_threshold.py  --  commit the applicability domain to a published
                        criterion, and add leverage as a second line


WHY
---
This project reports max Tanimoto for the 44 novel compounds without committing
to a cut-off, which makes "out of domain" an argument rather than a criterion.
Four comparators do commit, and their criteria are recorded in
the project notes from full reads:

  Haque2026ALK      Tanimoto 0.5
  Ahmadi2019AXLQSAR leverage against a 3p/n critical value (Williams plot)
  Almukadi2023PIM   PCA overlap
  Trinh2025ALK      convex hull refined with MDS

This script adopts the first as the PRIMARY criterion, citing `Haque2026ALK`
so the threshold is not this project's own invention, and reports the second
alongside it as independent evidence. Nothing here is tuned to produce a
particular answer: both criteria are published, both are applied as published.

WHAT IS COMPUTED
----------------
1. Max Tanimoto of each novel compound against
     (a) the whole locked master, 3,320 compounds, and
     (b) the train+val pool of each regime and seed, which is what the models
         actually saw.
   Morgan r=2, 2048 bits, `GetMorganGenerator`, the project convention.

   CROSS-CHECK, and a trap in that file. The recomputed values are checked
   against `code/novel-compound-scoring/results/novel_ranking_pIC50_br.csv`,
   which carries TWO max-Tanimoto columns describing different reference sets
   (`19_novel_ranking.py:271-272`):

     `maxT`               max Tanimoto to the TAM-FAMILY augmented training
                          set (AXL plus MERTK/TYRO3), seed-averaged. This is
                          NOT the AXL domain and must not be compared against
                          an AXL-only recomputation; doing so disagrees by up
                          to 0.099 on 23 of the 44.
     `scaffold_maxT_axl`  max Tanimoto to the AXL-only scaffold train+val
                          pool, averaged over the three seeds. This is the
                          comparable quantity and is reproduced here exactly.

   The assertion below uses the second. A disagreement stops the run rather
   than being reported.

2. Leverage h_i = x_i' (X'X)^-1 x_i over the SIX RDKit descriptors that
   `featurize_tabular` computes, standardized on the training pool, with an
   intercept column. Critical value h* = 3p/n with p counting the intercept,
   as in the Williams-plot convention. Computed per regime and seed against
   that pool.

   Six descriptors, not 2,054 features. Leverage over the full Morgan block
   would put p above n and make h* exceed 1, which no point can reach: the
   criterion would pass everything by construction. The descriptor block is
   also the part the project notes already shows drives the
   ranking, so it is the informative subspace.

3. The same two quantities for each regime's own TEST split, so the novel
   compounds have an in-distribution reference to be read against.

NO TRAINING. NO GPU. Nothing in `code/novel-compound-scoring/` or
`code/training/` is written to.

  Run:  cd code/important-improvements && python -u 02_ad_threshold.py
        (CPU, about a minute)

Outputs (results/):
  ad_criteria_novel_pIC50.csv       one row per novel compound
  ad_criteria_novel_pIC50.md        the same, readable, with the verdict
  ad_criteria_splits_pIC50.csv      per regime and seed: h*, test-split rates
  ad_criteria_pIC50.tex             drop-in LaTeX definitions and caption text
"""
import os
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.preprocessing import StandardScaler

import tam_config as C
import axl_common
from axl_common import get_split, REGIMES, SEEDS

# Trap 1: MASTER_CSV must be set ON THE MODULE, not as a local name here.
axl_common.MASTER_CSV = C.MASTER_CSV

RDLogger.DisableLog("rdApp.*")

# The published criterion this project adopts. Changing either number changes a
# citable claim, so both are named constants with their source attached.
TANIMOTO_THRESHOLD = 0.5          # Haque2026ALK
LEVERAGE_RULE = 3.0               # Ahmadi2019AXLQSAR, h* = 3p/n

# Same generator the whole project uses. Morgan r=2 at 2048 bits.
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

DESC_FNS = [
    ("MolWt", Descriptors.MolWt),
    ("MolLogP", Descriptors.MolLogP),
    ("TPSA", Descriptors.TPSA),
    ("NumHDonors", Descriptors.NumHDonors),
    ("NumHAcceptors", Descriptors.NumHAcceptors),
    ("NumRotatableBonds", Descriptors.NumRotatableBonds),
]

RECORDED_RANKING = os.path.join("..", "novel-compound-scoring", "results",
                                "novel_ranking_pIC50_br.csv")

OUT_NOVEL = os.path.join(C.RESULTS_DIR, C.tracked("ad_criteria_novel.csv"))
OUT_MD = os.path.join(C.RESULTS_DIR, C.tracked("ad_criteria_novel.md"))
OUT_SPLITS = os.path.join(C.RESULTS_DIR, C.tracked("ad_criteria_splits.csv"))
OUT_TEX = os.path.join(C.RESULTS_DIR, C.tracked("ad_criteria.tex"))


def fps(smiles):
    """SMILES -> (fingerprints, descriptor matrix). Unparseable rows raise.

    No zero-filling here. `featurize_tabular` zero-fills because it must return
    a fixed-width matrix aligned to a dataframe; this script is free to stop,
    and a silently zero-filled descriptor row would land at an arbitrary
    leverage.
    """
    fl, dl = [], []
    for smi in smiles:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"unparseable SMILES: {smi!r}")
        fl.append(_GEN.GetFingerprint(mol))
        dl.append([fn(mol) for _, fn in DESC_FNS])
    return fl, np.asarray(dl, dtype=float)


def max_tanimoto(query_fps, ref_fps):
    """Max Tanimoto of each query against the reference set. Bulk, so fast."""
    return np.array([max(DataStructs.BulkTanimotoSimilarity(q, ref_fps))
                     for q in query_fps], dtype=float)


def leverage(X_ref, X_query):
    """Williams-plot leverage of each query row against the reference matrix.

    X_ref and X_query are already standardized. An intercept column is added to
    both, so p counts it and h* = 3p/n matches the convention the Williams plot
    is drawn with. `pinv` rather than `inv`: the descriptor block can be
    near-collinear (TPSA against H-bond acceptors), and a pseudo-inverse
    degrades gracefully where an inverse would raise or return nonsense.
    """
    A = np.column_stack([np.ones(len(X_ref)), X_ref])
    Q = np.column_stack([np.ones(len(X_query)), X_query])
    XtX_inv = np.linalg.pinv(A.T @ A)
    h_ref = np.einsum("ij,jk,ik->i", A, XtX_inv, A)
    h_q = np.einsum("ij,jk,ik->i", Q, XtX_inv, Q)
    p = A.shape[1]
    h_star = LEVERAGE_RULE * p / len(A)
    return h_ref, h_q, h_star, p


def main():
    print("=" * 78)
    print("  Applicability domain: published criteria  (plan item 1.3)")
    print("=" * 78)
    C.assert_same_master()
    print(f"  primary   Tanimoto >= {TANIMOTO_THRESHOLD}  (Haque2026ALK)")
    print(f"  secondary leverage h <= {LEVERAGE_RULE:.0f}p/n  (Ahmadi2019AXLQSAR)")

    # ---- the 44 novel compounds ------------------------------------------- #
    nv = pd.read_csv(C.novel_source(), encoding="utf-8-sig")
    n_before = len(nv)
    nv = nv.dropna(subset=[C.NOVEL_ISO_COL]).reset_index(drop=True)
    C.log_count("novel compounds with a SMILES", n_before, len(nv))
    assert len(nv) == 44, f"expected the scored set of 44, got {len(nv)}"
    labels = nv[C.NOVEL_LABEL_COL].astype(str).tolist()
    nv_fps, nv_desc = fps(nv[C.NOVEL_ISO_COL])

    # ---- the whole master --------------------------------------------------- #
    master = axl_common._load_master()
    print(f"  master: {len(master)} rows")
    m_fps, _ = fps(master["Isomeric_SMILES"])
    maxT_master = max_tanimoto(nv_fps, m_fps)

    recorded_axl = None
    if os.path.exists(RECORDED_RANKING):
        rec = pd.read_csv(RECORDED_RANKING).set_index("compound")
        missing = [l for l in labels if l not in rec.index]
        assert not missing, f"labels absent from the recorded ranking: {missing}"
        recorded_axl = rec.loc[labels, "scaffold_maxT_axl"].to_numpy()

    # ---- per regime and seed ------------------------------------------------ #
    split_rows = []
    lev_by_pool = {}      # (regime, seed) -> leverage of the 44
    maxt_by_pool = {}     # (regime, seed) -> maxT of the 44 vs that pool
    for regime in REGIMES:
        for seed in SEEDS:
            tr, va, te = get_split(regime, seed)
            pool = pd.concat([tr, va]).reset_index(drop=True)
            C.log_count(f"[{regime} s{seed}] train+val pool",
                        len(tr) + len(va), len(pool))

            p_fps, p_desc = fps(pool["Isomeric_SMILES"])
            t_fps, t_desc = fps(te["Isomeric_SMILES"])

            # Scaler fit on the training pool only, as everywhere else.
            sc = StandardScaler().fit(p_desc)
            h_pool, h_nov, h_star, p_dim = leverage(sc.transform(p_desc),
                                                    sc.transform(nv_desc))
            _, h_test, _, _ = leverage(sc.transform(p_desc),
                                       sc.transform(t_desc))
            lev_by_pool[(regime, seed)] = h_nov

            mt_nov = max_tanimoto(nv_fps, p_fps)
            mt_test = max_tanimoto(t_fps, p_fps)
            maxt_by_pool[(regime, seed)] = mt_nov

            split_rows.append(dict(
                track=C.TRACK, regime=regime, seed=seed,
                n_pool=len(pool), n_test=len(te), p_with_intercept=p_dim,
                h_star=h_star,
                pool_pct_above_h_star=float(np.mean(h_pool > h_star) * 100),
                test_pct_above_h_star=float(np.mean(h_test > h_star) * 100),
                test_pct_below_tanimoto=float(
                    np.mean(mt_test < TANIMOTO_THRESHOLD) * 100),
                test_maxT_median=float(np.median(mt_test)),
                novel_pct_above_h_star=float(np.mean(h_nov > h_star) * 100),
                novel_pct_below_tanimoto=float(
                    np.mean(mt_nov < TANIMOTO_THRESHOLD) * 100),
                novel_maxT_median=float(np.median(mt_nov)),
            ))
            print(f"  [{regime} s{seed}] h*={h_star:.5f}  "
                  f"test above h* {split_rows[-1]['test_pct_above_h_star']:5.1f}%  "
                  f"test below T {split_rows[-1]['test_pct_below_tanimoto']:5.1f}%  "
                  f"| novel above h* {split_rows[-1]['novel_pct_above_h_star']:5.1f}%  "
                  f"novel below T {split_rows[-1]['novel_pct_below_tanimoto']:5.1f}%")

    # ---- cross-check against the recorded AXL-only values ------------------- #
    # `scaffold_maxT_axl` is the seed-average over the scaffold train+val pools.
    # Reproducing it exactly validates the SMILES source, the fingerprint
    # settings and the splits in one comparison. See the header for why the
    # neighbouring `maxT` column is the wrong thing to compare against.
    if recorded_axl is not None:
        mine = np.mean([maxt_by_pool[("scaffold", s)] for s in SEEDS], axis=0)
        delta = float(np.max(np.abs(mine - recorded_axl)))
        assert delta < 1e-9, (
            f"recomputed AXL-only max Tanimoto disagrees with the "
            f"`scaffold_maxT_axl` column of {RECORDED_RANKING} by {delta:.2e}. "
            f"One of the two is wrong; do not report either until that is "
            f"resolved.")
        print("\n  cross-check vs recorded scaffold_maxT_axl: "
              f"max abs diff {delta:.2e}  OK")
    else:
        print("\n  cross-check SKIPPED: "
              f"{RECORDED_RANKING} not found")

    sp = pd.DataFrame(split_rows)
    sp.to_csv(OUT_SPLITS, index=False)
    print(f"\n  wrote {OUT_SPLITS}")

    # ---- one row per novel compound ---------------------------------------- #
    lev = np.vstack([lev_by_pool[k] for k in lev_by_pool])        # (6, 44)
    mtp = np.vstack([maxt_by_pool[k] for k in maxt_by_pool])      # (6, 44)
    h_stars = sp["h_star"].to_numpy()[:, None]
    out = pd.DataFrame(dict(
        compound=labels,
        series=[("R" if s.startswith("Br-") else
                 ("S" if s.startswith("Start") else
                  ("B" if s.startswith("B") else "f"))) for s in labels],
        maxT_vs_master=maxT_master,
        in_domain_tanimoto=maxT_master >= TANIMOTO_THRESHOLD,
        maxT_vs_pool_mean=mtp.mean(axis=0),
        maxT_vs_pool_std=mtp.std(axis=0),          # population std, ddof=0
        n_pools_in_domain_tanimoto=(mtp >= TANIMOTO_THRESHOLD).sum(axis=0),
        leverage_mean=lev.mean(axis=0),
        leverage_std=lev.std(axis=0),
        n_pools_above_h_star=(lev > h_stars).sum(axis=0),
        leverage_over_h_star_mean=(lev / h_stars).mean(axis=0),
    ))
    out["in_domain_both"] = (out["in_domain_tanimoto"]
                             & (out["n_pools_above_h_star"] == 0))
    out = out.sort_values("maxT_vs_master", ascending=False).reset_index(drop=True)
    out.to_csv(OUT_NOVEL, index=False)
    print(f"  wrote {OUT_NOVEL}  ({len(out)} compounds)")

    n_in_t = int(out["in_domain_tanimoto"].sum())
    n_out_lev = int((out["n_pools_above_h_star"] == len(sp)).sum())
    n_out_lev_any = int((out["n_pools_above_h_star"] > 0).sum())
    print("\n" + "-" * 78)
    print(f"  VERDICT under the published criteria")
    print(f"    Tanimoto >= {TANIMOTO_THRESHOLD} (Haque2026ALK): "
          f"{n_in_t} of 44 in domain, {44 - n_in_t} out")
    print(f"    max Tanimoto range: {out['maxT_vs_master'].min():.3f} to "
          f"{out['maxT_vs_master'].max():.3f}")
    print(f"    leverage > h* in all {len(sp)} pools: {n_out_lev} of 44")
    print(f"    leverage > h* in at least one pool: {n_out_lev_any} of 44")
    print("-" * 78)

    # ---- markdown ----------------------------------------------------------- #
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# Applicability domain under two published criteria\n\n")
        f.write(f"Primary: Tanimoto >= {TANIMOTO_THRESHOLD}, the criterion "
                "published by `Haque2026ALK`. Secondary: leverage against "
                f"h* = {LEVERAGE_RULE:.0f}p/n over the six RDKit descriptors, "
                "the Williams-plot rule used by `Ahmadi2019AXLQSAR`. Both are "
                "applied as published; neither was tuned here.\n\n")
        f.write(f"**{n_in_t} of 44 novel compounds are inside the Tanimoto "
                f"domain. {n_out_lev} of 44 exceed h* in all "
                f"{len(sp)} regime-seed pools.**\n\n")
        f.write("Max Tanimoto is against the whole 3,320-compound master. "
                "Leverage is against each regime-seed train+val pool, "
                "standardized on that pool; the columns are the mean and "
                "population std over the six pools.\n\n")
        f.write("| compound | series | maxT vs master | in domain (T) | "
                "leverage mean | h pools above h* | in domain (both) |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for _, r in out.iterrows():
            f.write(f"| {r['compound']} | {r['series']} | "
                    f"{r['maxT_vs_master']:.3f} | "
                    f"{'yes' if r['in_domain_tanimoto'] else 'no'} | "
                    f"{r['leverage_mean']:.4f} | "
                    f"{int(r['n_pools_above_h_star'])}/{len(sp)} | "
                    f"{'yes' if r['in_domain_both'] else 'no'} |\n")
        f.write("\n## Reference: the models' own test splits\n\n")
        f.write("An in-distribution comparison, so the numbers above are read "
                "against something. A held-out test compound is a compound the "
                "model was not trained on but which comes from the same "
                "chemistry.\n\n")
        f.write("| regime | seed | h* | test % above h* | test % below "
                f"T={TANIMOTO_THRESHOLD} | test median maxT |\n")
        f.write("|---|---|---|---|---|---|\n")
        for _, r in sp.iterrows():
            f.write(f"| {r['regime']} | {r['seed']} | {r['h_star']:.5f} | "
                    f"{r['test_pct_above_h_star']:.1f} | "
                    f"{r['test_pct_below_tanimoto']:.1f} | "
                    f"{r['test_maxT_median']:.3f} |\n")
    print(f"  wrote {OUT_MD}")

    # ---- LaTeX -------------------------------------------------------------- #
    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.write("% Auto-generated by 02_ad_threshold.py in "
                "code/important-improvements/.\n")
        f.write("\\newcommand{\\adTanimotoThreshold}{"
                f"{TANIMOTO_THRESHOLD}" + "}\n")
        f.write("\\newcommand{\\adNovelInDomain}{" + f"{n_in_t}" + "}\n")
        f.write("\\newcommand{\\adNovelOutDomain}{" + f"{44 - n_in_t}" + "}\n")
        f.write("\\newcommand{\\adMaxTLow}{"
                f"{out['maxT_vs_master'].min():.3f}" + "}\n")
        f.write("\\newcommand{\\adMaxTHigh}{"
                f"{out['maxT_vs_master'].max():.3f}" + "}\n")
        f.write("\\newcommand{\\adLeverageOut}{" + f"{n_out_lev}" + "}\n")
        f.write("\n% Caption sentence.\n")
        f.write("% Applicability domain is assessed against two published "
                "criteria: a Morgan-fingerprint Tanimoto cut-off of "
                f"{TANIMOTO_THRESHOLD}~\\cite{{Haque2026ALK}} and Williams-plot "
                f"leverage against $h^* = {LEVERAGE_RULE:.0f}p/n$"
                "~\\cite{Ahmadi2019AXLQSAR}. All "
                f"{44 - n_in_t} of the 44 novel compounds fall outside the "
                f"first ({out['maxT_vs_master'].min():.3f} to "
                f"{out['maxT_vs_master'].max():.3f}), and {n_out_lev} fall "
                "outside the second in every regime-seed pool.\n")
    print(f"  wrote {OUT_TEX}")
    print("\nDone. Nothing was trained and nothing outside this folder was "
          "written to.")


if __name__ == "__main__":
    main()
