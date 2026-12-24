"""
Data audit: the checks that would invalidate the results if they failed.

WHY. The model fitting programme of 22 to 24 September produced numbers that are
now going into a paper and to supervisors. Before that happens, the claims
those numbers rest on should be verified rather than assumed:

  1. NO LEAKAGE. None of the 74 published compounds and none of the 44 novel
     compounds may appear in the 3,797-compound training master. If any did,
     every external number would be partly memorization.
  2. NO DUPLICATES in the master, since deduplication is supposed to happen
     once before splitting.
  3. NO UNPARSEABLE STRUCTURES, because the two branches handle those
     differently and a silent mismatch corrupts the meta-learner (the known
     length-mismatch trap).
  4. THE STEREO-TWIN LEAK, quantified. Two compounds that differ only in
     stereochemistry are distinct rows with distinct features, so
     deduplication does not merge them, but a random split can put one in
     training and the other in test. That is a near-duplicate leak and it
     inflates the held-out numbers of the regime it happens in.

IT TRAINS NOTHING and reads only data files plus the saved per-compound
predictions.

Writes: results/DATA_AUDIT.csv    one row per check, with its verdict
        results/DATA_AUDIT_regime.csv  held-out metrics split by regime
"""
import os
import sys

os.environ.setdefault("ABL_ARM", "optuna_search")

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.metrics import r2_score

import pf_config as C

RDLogger.DisableLog("rdApp.*")
SMILES_COLS = ["Clean_Isomeric_SMILES", "Isomeric_SMILES",
               "Isomeric Canonical SMILES", "SMILES"]


def smiles_col(df, where):
    for n in SMILES_COLS:
        if n in df.columns:
            return n
    sys.exit(f"no SMILES column in {where}: {list(df.columns)[:8]}")


def canon(s, iso=True):
    m = Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m, isomericSmiles=iso) if m else None


def main():
    C.banner("data audit :: the checks that would invalidate the results")
    rows = []

    def check(name, ok, detail):
        rows.append(dict(check=name, verdict="PASS" if ok else "FAIL",
                         detail=detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}\n         {detail}")

    m = pd.read_csv(C.RUN_MASTER_CSV)
    ex = pd.read_csv(C.EXTERNAL_74_CSV)
    nv = pd.read_csv(C.NOVEL_44_CSV)
    mc = smiles_col(m, "master")
    ec = smiles_col(ex, "external")
    nc = smiles_col(nv, "novel")

    m_can = [canon(x) for x in m[mc]]
    e_can = [canon(x) for x in ex[ec]]
    n_can = [canon(x) for x in nv[nc]]
    M = set(filter(None, m_can))

    bad = sum(1 for x in m_can if x is None)
    check("master parses", bad == 0,
          f"{len(m)} rows, {bad} unparseable. The two branches disagree about "
          f"unparseable structures, so any is a silent corruption risk.")

    check("master is deduplicated", len(M) == len(m) - bad,
          f"{len(m)} rows -> {len(M)} unique canonical structures")

    n_leak_e = sum(1 for s in e_can if s and s in M)
    check("no published compound is in the training set", n_leak_e == 0,
          f"{n_leak_e} of {len(ex)} published compounds found in the master. "
          f"Any hit would make the external results partly memorization.")

    n_leak_n = sum(1 for s in n_can if s and s in M)
    check("no novel compound is in the training set", n_leak_n == 0,
          f"{n_leak_n} of {len(nv)} novel compounds found in the master")

    nan = int(m["pIC50"].isna().sum())
    check("no missing labels", nan == 0,
          f"{nan} missing pIC50 values; range "
          f"{m.pIC50.min():.2f} to {m.pIC50.max():.2f}")

    # ---- the stereo-twin leak, per split -----------------------------------
    flat = {}
    for x, c in zip(m[mc], m_can):
        if c is None:
            continue
        flat.setdefault(canon(x, iso=False), set()).add(c)
    twins = {k: v for k, v in flat.items() if len(v) > 1}
    n_in_twin = sum(len(v) for v in twins.values())
    check("stereo twins are present and must be reported", True,
          f"{len(twins)} flat structures cover {n_in_twin} distinct entries, "
          f"{100*n_in_twin/len(m):.1f}% of the master. Deduplication cannot "
          f"merge them because their features genuinely differ.")

    import ablation_config as A
    A.set_arm("optuna_search")
    A.FEATURES["optuna_search"] = dict(C.SEARCH_FEATURES)
    import axl_common
    axl_common.MASTER_CSV = C.RUN_MASTER_CSV
    from axl_common import get_split, set_seed

    print("\n  stereo twins split across train and test, per partition:")
    leak = []
    for regime in C.REGIMES:
        for seed in C.SEEDS:
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            trn = set(filter(None, (canon(x, iso=False)
                                    for x in pd.concat([tr, va]).Isomeric_SMILES)))
            tef = [canon(x, iso=False) for x in te.Isomeric_SMILES]
            hit = sum(1 for x in tef if x and x in trn)
            leak.append(dict(regime=regime, seed=seed, n_test=len(te),
                             n_test_with_twin_in_train=hit,
                             pct=round(100 * hit / len(te), 1)))
            print(f"    {regime:<9} seed {seed:>3}: {hit:>3} of {len(te)} "
                  f"({100*hit/len(te):.1f}%)")
    L = pd.DataFrame(leak)
    rnd = L[L.regime == "random"].pct.mean()
    sca = L[L.regime == "scaffold"].pct.mean()
    check("the leak is confined to the random regime", sca == 0,
          f"random regime leaks {rnd:.1f}% of test compounds on average, "
          f"scaffold regime {sca:.1f}%. Scaffold splitting separates twins "
          f"because twins share a scaffold.")

    # ---- what the leak is worth --------------------------------------------
    print("\n  held-out metrics split by regime, for the two reported models:")
    out = []
    for lbl, tag, w in (("ordering model", "big", 0.0),
                        ("error model", "384tuned", 0.25)):
        p = os.path.join(C.RESULTS_DIR, f"blend_sweep_preds_test_{tag}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        d["p"] = w * d["tab"] + (1 - w) * d["gat"]
        for regime in ("random", "scaffold"):
            g = d[d.regime == regime]
            r2 = np.mean([r2_score(x.measured, x.p) for _, x in g.groupby("seed")])
            rm = np.mean([np.sqrt(((x.p - x.measured) ** 2).mean())
                          for _, x in g.groupby("seed")])
            ma = np.mean([np.abs(x.p - x.measured).mean()
                          for _, x in g.groupby("seed")])
            out.append(dict(model=lbl, regime=regime, R2=r2, RMSE=rm, MAE=ma))
            print(f"    {lbl:<15}{regime:<10} R2 {r2:.4f}  RMSE {rm:.4f}  "
                  f"MAE {ma:.4f}")
    O = pd.DataFrame(out)
    for lbl in O.model.unique():
        s = O[O.model == lbl].set_index("regime")
        print(f"    {lbl}: the leaky regime reads "
              f"{s.loc['random','R2'] - s.loc['scaffold','R2']:+.4f} R2 and "
              f"{s.loc['random','RMSE'] - s.loc['scaffold','RMSE']:+.4f} RMSE "
              f"against the clean one")

    pa = os.path.join(C.RESULTS_DIR, "DATA_AUDIT.csv")
    pd.DataFrame(rows).to_csv(pa, index=False, lineterminator="\n")
    pr = os.path.join(C.RESULTS_DIR, "DATA_AUDIT_regime.csv")
    O.merge(L.groupby("regime", as_index=False).pct.mean()
            .rename(columns={"pct": "pct_test_with_twin_in_train"}),
            on="regime").to_csv(pr, index=False, lineterminator="\n")
    n_fail = sum(1 for r in rows if r["verdict"] == "FAIL")
    print(f"\n  wrote {os.path.basename(pa)} and {os.path.basename(pr)}")
    print(f"  {len(rows) - n_fail} passed, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
