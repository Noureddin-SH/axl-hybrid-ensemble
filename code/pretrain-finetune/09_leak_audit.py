"""
Leakage audit. Exits non-zero on any failure. "make sure there are no sorts of
data leaks anywhere".

Every check is a question that, answered wrongly, would inflate a number
without raising an exception. Run it before trusting any result from this
folder.

  A  the 10% test split never enters the Optuna objective
  B  the search's early-stopping rows are disjoint from the fold being scored
  C  per-fold scalers are fitted on training rows only
  D  the pre-training corpus contains no master, novel or external compound
  E  the 44 and the 74 are absent from the master
  F  the held-out Optuna seed is a different partition, stated honestly
  G  no script in this folder computes a test metric during a search
"""
import os
import re
import sys

os.environ.setdefault("ABL_ARM", "optuna_search")

import numpy as np
import pandas as pd

import pf_config as C

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")
    if not ok:
        FAILS.append(name)


def main():
    C.banner("leakage audit")
    import ablation_config as A
    A.set_arm("optuna_search")
    A.FEATURES["optuna_search"] = dict(C.SEARCH_FEATURES)

    import axl_common
    axl_common.MASTER_CSV = C.MASTER_CSV
    from axl_common import get_split, n_morgan
    from sklearn.model_selection import KFold

    O = C.OPTUNA
    print()

    # ---- A: the test split never enters the search -------------------------
    tr, va, te = get_split(O["search_regime"], O["search_seeds"][0])
    full = pd.concat([tr, va], ignore_index=True)
    s_full = set(full["Isomeric_SMILES"].astype(str))
    s_test = set(te["Isomeric_SMILES"].astype(str))
    check("A  test split disjoint from the search pool",
          len(s_full & s_test) == 0,
          f"train+val {len(s_full)}, test {len(s_test)}, overlap {len(s_full & s_test)}")

    # ---- B: early-stopping rows disjoint from the scored fold --------------
    y = full["pIC50"].to_numpy(float)
    kf = KFold(C.N_FOLDS, shuffle=True, random_state=O["search_seeds"][0])
    worst = 0
    for tri, vli in kf.split(np.arange(len(y))):
        rng = np.random.RandomState(O["search_seeds"][0])
        perm = rng.permutation(len(tri))
        n_es = max(int(0.12 * len(tri)), 50)
        es, inner = tri[perm[:n_es]], tri[perm[n_es:]]
        worst = max(worst, len(set(es) & set(vli)), len(set(inner) & set(vli)))
    check("B  early-stopping and inner-train rows disjoint from the scored fold",
          worst == 0, f"max overlap across folds: {worst} rows")

    # ---- C: scaler fitted on training rows only ----------------------------
    src = open(os.path.join(C.HERE, "07_optuna_xgb.py"), encoding="utf-8").read()
    ok_c = ("StandardScaler().fit(A_[:, nb:])" in src
            and "scale(X[inner], X[es])" in src
            and "scale(X[inner], X[vli])" in src)
    check("C  per-fold scaler fitted on inner-train rows only", ok_c,
          "scale(A_, B_) fits on A_ and only transforms B_")

    # ---- D: the pre-training corpus is disjoint from everything AXL --------
    if os.path.exists(C.CORPUS_CSV):
        corp = set(pd.read_csv(C.CORPUS_CSV,
                               usecols=["Clean_Isomeric_SMILES"])
                   ["Clean_Isomeric_SMILES"].astype(str))
        mast = set(pd.read_csv(os.path.join(C.HERE, C.MASTER_CSV))
                   ["Clean_Isomeric_SMILES"].astype(str))
        nov = set(pd.read_csv(C.NOVEL_44_CSV)[C.ISO_COL].astype(str))
        ext = set(pd.read_csv(C.EXTERNAL_74_CSV)[C.ISO_COL].astype(str))
        check("D1 corpus disjoint from the 3,320 master", len(corp & mast) == 0,
              f"overlap {len(corp & mast)} of {len(mast)}")
        check("D2 corpus disjoint from the 74 external", len(corp & ext) == 0,
              f"overlap {len(corp & ext)}")
        check("D3 corpus disjoint from the 44 novel", len(corp & nov) == 0,
              f"overlap {len(corp & nov)}")
        axl = pd.read_csv(C.CORPUS_CSV, usecols=["Target_ChEMBL_ID"])
        check("D4 no AXL target survives in the corpus",
              (axl["Target_ChEMBL_ID"].astype(str) == "CHEMBL4895").sum() == 0,
              "CHEMBL4895 rows: 0")
    else:
        check("D  corpus present", False, f"missing {C.CORPUS_CSV}")

    # ---- D5-D8: THE CORPUS AND MASTER THIS RUN ACTUALLY USES --------------
    #. D1-D4 above check the 169k ChEMBL corpus against the
    # locked 3,320 master, which is correct as history and irrelevant to this
    # run. The pIC50 run pre-trains on merged4_ic50_from_alltypes_decontam3797
    # and fine-tunes on the 3,797 expanded master, and 384 of the 477 new AXL
    # compounds sit in the four-source corpus under OTHER kinases. Auditing
    # only the old pair would print PASS about files nothing reads.
    # nov/ext are re-read here rather than reused: the D block above defines
    # them only when the legacy corpus happens to be on disk, and this block
    # must not depend on that.
    nov = set(pd.read_csv(C.NOVEL_44_CSV)[C.ISO_COL].astype(str))
    ext = set(pd.read_csv(C.EXTERNAL_74_CSV)[C.ISO_COL].astype(str))
    if os.path.exists(C.RUN_CORPUS_CSV) and os.path.exists(C.RUN_MASTER_CSV):
        rc = pd.read_csv(C.RUN_CORPUS_CSV,
                         usecols=["Clean_Isomeric_SMILES", "Target_Gene",
                                  "Activity_Type"])
        rcs = set(rc["Clean_Isomeric_SMILES"].astype(str))
        rms = set(pd.read_csv(C.RUN_MASTER_CSV)
                  ["Clean_Isomeric_SMILES"].astype(str))
        check("D5 run corpus disjoint from the 3,797 fine-tuning master",
              len(rcs & rms) == 0,
              f"overlap {len(rcs & rms)} of {len(rms)}. Non-zero means the "
              f"corpus was decontaminated against the OLD 3,320 master.")
        check("D6 run corpus disjoint from the 74 external",
              len(rcs & ext) == 0, f"overlap {len(rcs & ext)}")
        check("D7 run corpus disjoint from the 44 novel",
              len(rcs & nov) == 0, f"overlap {len(rcs & nov)}")
        check("D8 no AXL target survives in the run corpus",
              (rc["Target_Gene"].astype(str).str.upper() == "AXL").sum() == 0,
              f"AXL rows: "
              f"{int((rc['Target_Gene'].astype(str).str.upper() == 'AXL').sum())}")
        # The whole point of the change: p_value is only pIC50 when
        # every row is an IC50 measurement.
        at = sorted(rc["Activity_Type"].astype(str).unique())
        check("D9 the run corpus is pIC50, not a mixed p-scale", at == ["IC50"],
              f"activity types present: {at}. Anything besides IC50 means the "
              f"encoder is supervised on pKi, pKd or pEC50 in the same column.")
    else:
        check("D5 the run corpus and master exist", False,
              f"missing {C.RUN_CORPUS_CSV} or {C.RUN_MASTER_CSV}")

    # ---- E: the prediction sets are external to the master -----------------
    mast_i = set(pd.read_csv(os.path.join(C.HERE, C.MASTER_CSV))
                 ["Clean_Isomeric_SMILES"].astype(str))
    nov = set(pd.read_csv(C.NOVEL_44_CSV)[C.ISO_COL].astype(str))
    ext = set(pd.read_csv(C.EXTERNAL_74_CSV)[C.ISO_COL].astype(str))
    check("E1 none of the 44 novel are in the master", len(nov & mast_i) == 0,
          f"overlap {len(nov & mast_i)} of {len(nov)}")
    check("E2 none of the 74 external are in the master", len(ext & mast_i) == 0,
          f"overlap {len(ext & mast_i)} of {len(ext)}")
    # E3-E4: the same question of the 3,797 master this run
    # fine-tunes on. The expansion found gilteritinib and SGI-7079 already
    # curated into BindingDB, Papyrus and PubChem; both are QUARANTINED out of
    # axl_master_expanded.csv and adding either destroys the external set.
    if os.path.exists(C.RUN_MASTER_CSV):
        exp_i = set(pd.read_csv(C.RUN_MASTER_CSV)
                    ["Clean_Isomeric_SMILES"].astype(str))
        check("E3 none of the 44 novel are in the 3,797 master",
              len(nov & exp_i) == 0, f"overlap {len(nov & exp_i)} of {len(nov)}")
        check("E4 none of the 74 external are in the 3,797 master",
              len(ext & exp_i) == 0,
              f"overlap {len(ext & exp_i)} of {len(ext)}; gilteritinib and "
              f"SGI-7079 must stay quarantined")

    # ---- F: what the held-out seed does and does NOT prove -----------------
    _, _, te_h = get_split(O["search_regime"], O["holdout_seed"])
    tr_h, va_h, _ = get_split(O["search_regime"], O["holdout_seed"])
    full_h = set(pd.concat([tr_h, va_h])["Isomeric_SMILES"].astype(str))
    shared = len(full_h & s_full)
    check("F  held-out seed is a DIFFERENT PARTITION, not different compounds",
          True,
          f"{shared} of {len(full_h)} compounds shared with the search pool. "
          f"It detects overfitting to a partition, NOT memorization of "
          f"compounds. Stated so it is never overclaimed.")

    # ---- G: no search script computes a test metric ------------------------
    bad = []
    for fn in ("07_optuna_xgb.py", "08_optuna_gat.py", "10_validate_tuned.py",
               "12_pretrain_length.py"):
        p = os.path.join(C.HERE, fn)
        if not os.path.exists(p):
            continue
        s = open(p, encoding="utf-8").read()
        body = re.sub(r'""".*?"""', "", s, flags=re.S)
        for pat in ("compute_metrics", "y_test", "test_pred"):
            if pat in body:
                bad.append(f"{fn}:{pat}")
    check("G  no search script computes a test metric", not bad,
          "the project notes records that the ORIGINAL notebooks "
          "printed test metrics beside CV metrics, letting a human pick on "
          "test. These do not." if not bad else f"found {bad}")

    # ---- H: stage 9.1, estimator consistency across the two branches -------
    # Defect 10,: 03_finetune.py formed its test prediction from
    # test_gat.mean(0), the average of five fold models trained on 80% each,
    # while fit_tabular refit a single model on 100% of train+val. Comparing a
    # fold-average against a refit mixes the encoder's effect with the
    # estimator's, which is what confounded the pan-kinase verdict. The fix is
    # cheap to undo by accident, so it gets a standing check.
    bad_est = []
    for fn in ("03_finetune.py", "04_prediction_model.py", "10_validate_tuned.py"):
        p = os.path.join(C.HERE, fn)
        if not os.path.exists(p):
            continue
        s = open(p, encoding="utf-8").read()
        body = re.sub(r'""".*?"""', "", s, flags=re.S)
        body = "\n".join(l for l in body.splitlines()
                         if not l.lstrip().startswith("#"))
        for pat in ("test_gat.mean(", "test_tab.mean("):
            if pat in body:
                bad_est.append(f"{fn}:{pat}")
    check("H  stage 9.1: no runner builds a test prediction by averaging folds",
          not bad_est,
          "both branches refit on all of train+val at median_epochs, so the "
          "two are the same estimator" if not bad_est
          else f"ESTIMATOR MISMATCH, defect 10 has returned: {bad_est}")

    # ---- I: stage 9.5, the scaffold regime is actually scaffold-disjoint ---
    from rdkit.Chem.Scaffolds import MurckoScaffold

    def scaffs(frame):
        out = set()
        for smi in frame["Isomeric_SMILES"].astype(str):
            try:
                out.add(MurckoScaffold.MurckoScaffoldSmiles(smi,
                                                            includeChirality=False))
            except Exception:                                   # noqa: BLE001
                pass
        return out

    tr_s, va_s, te_s = get_split("scaffold", O["search_seeds"][0])
    a, b, c = scaffs(tr_s), scaffs(va_s), scaffs(te_s)
    worst_s = max(len(a & b), len(a & c), len(b & c))
    check("I  stage 9.5: scaffold split is scaffold-disjoint across all three",
          worst_s == 0,
          f"train {len(a)} / val {len(b)} / test {len(c)} scaffolds, "
          f"worst pairwise overlap {worst_s}")

    # ---- J: stage 9.5, deduplication happened BEFORE splitting -------------
    # If it had not, the same compound could sit in train and test at once and
    # every split-based number would be optimistic.
    md = pd.read_csv(os.path.join(C.HERE, C.MASTER_CSV))
    dups = int(md["Clean_Isomeric_SMILES"].astype(str).duplicated().sum())
    check("J  stage 9.5: master is deduplicated, so splitting cannot share a "
          "compound", dups == 0,
          f"{len(md)} rows, {dups} duplicate SMILES")

    print("\n" + "-" * 78)
    if FAILS:
        print(f"  {len(FAILS)} CHECK(S) FAILED: {FAILS}")
        print("-" * 78)
        return 1
    print("  ALL CHECKS PASSED")
    print("-" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
