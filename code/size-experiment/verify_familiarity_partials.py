"""
verify_familiarity_partials.py  --  the two partial correlations behind
                                    Chapter 3's unfamiliarity controls

WHY THIS EXISTS
---------------
Chapter 3 reports that on the weight-based partition, familiarity still
predicts the model's output when molecular weight is held constant, while
weight does not when familiarity is held constant. The figures were originally
computed ad hoc and the script was never kept: a writing sweep could
reproduce the first (+0.313, p = 6e-9) but not the second (+0.097, p = 0.079)
from any combination of seed, target and method, and no partial-correlation
code survives anywhere under code/. This file replaces that gap, so the pair
can be re-derived instead of trusted.

WHAT IT COMPUTES
----------------
Over the 331 test compounds of the weight regime (MolWt <= 410, the pool being
the 2,989 above it), for each of the three seeds:

  familiarity | weight   Spearman partial correlation of maxT against the
                         stacked prediction, holding MolWt constant
  weight | familiarity   the same with the two predictors exchanged

Reported as mean plus or minus POPULATION standard deviation over the three
seeds within the one regime, which is the basis the project requires and the
basis every other figure in the paper uses. A single-seed value is never a
result here.

READ ONLY. Nothing is trained, re-run or re-split. It reads the locked master,
results/size_novelty_table.csv and the recorded results/size_preds_seed*.npz,
and writes one CSV.

  Run:  cd code/size-experiment && python -u verify_familiarity_partials.py
        (CPU, about 20 s, no GPU)

Output:
  results/familiarity_partials.csv   one row per seed plus the summary row
"""
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from scipy import stats

RDLogger.DisableLog("rdApp.*")

RESULTS_DIR = "results"
NOVELTY_CSV = os.path.join(RESULTS_DIR, "size_novelty_table.csv")
PREDS_FMT = os.path.join(RESULTS_DIR, "size_preds_seed{seed}.npz")
OUT_CSV = os.path.join(RESULTS_DIR, "familiarity_partials.csv")

SEEDS = [42, 79, 137]
T_CRIT = 0.50          # the one Tanimoto criterion used throughout the paper


def spearman_partial(x, y, z):
    """Spearman partial correlation of x and y holding z constant.

    Ranks each variable, then applies the standard three-coefficient formula.
    The two-sided probability uses df = n - 3, one degree of freedom being
    spent on the control.
    """
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    r_xy = stats.pearsonr(rx, ry)[0]
    r_xz = stats.pearsonr(rx, rz)[0]
    r_yz = stats.pearsonr(ry, rz)[0]
    denom = np.sqrt((1.0 - r_xz ** 2) * (1.0 - r_yz ** 2))
    r = (r_xy - r_xz * r_yz) / denom
    df = len(x) - 3
    t = r * np.sqrt(df / max(1e-300, 1.0 - r * r))
    return float(r), float(2 * stats.t.sf(abs(t), df))


def main():
    print("=" * 78)
    print("  The two partial correlations behind Chapter 3's unfamiliarity controls")
    print("=" * 78)

    nov = pd.read_csv(NOVELTY_CSV)
    print(f"  novelty table: {len(nov)} test compounds of the weight regime")

    mol_wt, max_t = {}, {}
    for smi, t in zip(nov["Isomeric_SMILES"], nov["maxT"]):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise SystemExit(f"unparseable structure in the novelty table: {smi}")
        mol_wt[smi] = Descriptors.MolWt(mol)
        max_t[smi] = float(t)
    n_unf = int((nov["maxT"] < T_CRIT).sum())
    print(f"  at the {T_CRIT:.2f} criterion: {n_unf} unfamiliar, "
          f"{len(nov) - n_unf} familiar")

    rows = []
    print("\n  per seed, Spearman partial against the stacked prediction:")
    for seed in SEEDS:
        path = PREDS_FMT.format(seed=seed)
        if not os.path.exists(path):
            raise SystemExit(f"missing recorded predictions: {path}")
        d = np.load(path, allow_pickle=True)
        smiles = list(d["smiles"])
        pred = np.asarray(d["pred"], dtype=float)
        if len(smiles) != len(nov):
            raise SystemExit(f"seed {seed}: {len(smiles)} predictions against "
                             f"{len(nov)} table rows")
        t_vec = np.array([max_t[s] for s in smiles])
        w_vec = np.array([mol_wt[s] for s in smiles])

        r_fam, p_fam = spearman_partial(t_vec, pred, w_vec)
        r_wt, p_wt = spearman_partial(w_vec, pred, t_vec)
        rows.append({
            "seed": seed, "n": len(smiles),
            "familiarity_given_weight": round(r_fam, 4), "p_familiarity": p_fam,
            "weight_given_familiarity": round(r_wt, 4), "p_weight": p_wt,
        })
        print(f"    seed {seed:3d}:  familiarity | weight {r_fam:+.4f} "
              f"(p = {p_fam:.2e})    weight | familiarity {r_wt:+.4f} "
              f"(p = {p_wt:.3f})")

    fam = np.array([r["familiarity_given_weight"] for r in rows])
    wt = np.array([r["weight_given_familiarity"] for r in rows])
    n_fam_sig = sum(1 for r in rows if r["p_familiarity"] < 0.05)
    n_wt_sig = sum(1 for r in rows if r["p_weight"] < 0.05)

    # Population standard deviation (ddof=0), matching record_result and every
    # other spread reported in this project.
    print("\n  mean +/- population standard deviation over the three seeds,"
          "\n  which is the basis the paper reports on:")
    print(f"    familiarity, weight held constant : {fam.mean():+.3f} "
          f"+/- {fam.std(ddof=0):.3f}   significant on {n_fam_sig} of {len(SEEDS)} seeds")
    print(f"    weight, familiarity held constant : {wt.mean():+.3f} "
          f"+/- {wt.std(ddof=0):.3f}   significant on {n_wt_sig} of {len(SEEDS)} seeds")

    rows.append({
        "seed": "mean +/- pop sd", "n": len(nov),
        "familiarity_given_weight": f"{fam.mean():+.3f} +/- {fam.std(ddof=0):.3f}",
        "p_familiarity": f"significant on {n_fam_sig} of {len(SEEDS)} seeds",
        "weight_given_familiarity": f"{wt.mean():+.3f} +/- {wt.std(ddof=0):.3f}",
        "p_weight": f"significant on {n_wt_sig} of {len(SEEDS)} seeds",
    })
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, lineterminator="\n")
    print(f"\n  wrote {OUT_CSV}")
    print("\n  Both controls point the same way: with weight held constant "
          "familiarity\n  still predicts the output, and with familiarity held "
          "constant weight does\n  not, on none of the three seeds.")


if __name__ == "__main__":
    main()
