"""
================================================================================
verify_split_composition.py  --  follow-ups to verify_tanimoto_medians.py
================================================================================
Two claims from an unverified preliminary single-seed table are tested here
against the real three-seed pipeline. IC50 master only.

  A. "7.2% of scaffold test compounds fall below max-Tanimoto 0.40". Reported
  alongside three-seed neighbours, but
     believed to come from a seed-42-only preliminary run. Recomputed per seed
     for BOTH regimes against BOTH reference pools, so the seed-42 scaffold cell
     can be checked under every pool choice, plus the three-seed mean and sample
     std in the form the paper uses.

  B. "The scaffold test set is 56.3% active against 46.4% overall."
     If true, part of the metric drop under the scaffold split is
     class-distribution shift rather than chemical novelty, because Murcko
     grouping does not respect class balance. Checked against the actual splits
     before it is recorded anywhere.

Same fingerprint as the model: Morgan r=2, 2048 bits, the generator
featurize_tabular uses. Percentages are computed exactly here rather than
re-derived from the rounded values already in tanimoto_medians.csv.

Writes two sibling files next to tanimoto_medians.csv and touches nothing else:
    results/tanimoto_below_040.csv
    results/split_class_balance.csv

  Run:  python verify_split_composition.py      (CPU only, under a minute)
================================================================================
"""
import os

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from axl_common import (ACT_THR, MORGAN_RADIUS, MORGAN_BITS, REGIMES, SEEDS,
                        RESULTS_DIR, set_seed, get_split, _load_master,
                        print_header)

NOVEL_T   = 0.40
OUT_TANI  = os.path.join(RESULTS_DIR, "tanimoto_below_040.csv")
OUT_BAL   = os.path.join(RESULTS_DIR, "split_class_balance.csv")

_gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS,
                                                 fpSize=MORGAN_BITS)
FP_DESC = f"Morgan r={MORGAN_RADIUS}, {MORGAN_BITS} bits (GetMorganGenerator)"


def fingerprints(smiles_iterable):
    out, bad = [], 0
    for smi in smiles_iterable:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            out.append(None)
            bad += 1
        else:
            out.append(_gen.GetFingerprint(mol))
    return out, bad


def max_tanimoto(query_fps, ref_fps):
    ref = [f for f in ref_fps if f is not None]
    keep = [f for f in query_fps if f is not None]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(q, ref)) for q in keep],
                    dtype=float)


print_header("Split composition checks (IC50 master)")
print(f"Fingerprint : {FP_DESC}")
print(f"Threshold   : max-Tanimoto < {NOVEL_T}")
print(f"Seeds       : {list(SEEDS)}   Regimes: {list(REGIMES)}")

os.makedirs(RESULTS_DIR, exist_ok=True)

master = _load_master()
n_master = len(master)
n_act_master = int((master["Activity"] == "Active").sum())
pct_act_master = 100.0 * n_act_master / n_master
print(f"\nMaster: {n_master} rows, {n_act_master} active "
      f"({pct_act_master:.2f}%) at pIC50 >= {ACT_THR}")

smi2idx = {s: i for i, s in enumerate(master["Isomeric_SMILES"])}
if len(smi2idx) != n_master:
    raise ValueError("duplicate SMILES in master; positional mapping is unsafe")

print("\nPrecomputing fingerprints for the full master ...")
fps, bad = fingerprints(master["Isomeric_SMILES"])
print(f"  {len(fps)} fingerprints, {bad} unparseable")

tani_rows, bal_rows = [], []

for regime in REGIMES:
    for seed in SEEDS:
        set_seed(seed)
        tr_df, va_df, te_df = get_split(regime, seed)
        idx = lambda sub: np.array([smi2idx[s] for s in sub["Isomeric_SMILES"]],
                                   dtype=int)
        tri, vai, tei = idx(tr_df), idx(va_df), idx(te_df)
        trv = np.concatenate([tri, vai])

        print(f"\n[{regime} | seed {seed}] n_train={len(tri)} n_val={len(vai)} "
              f"n_test={len(tei)}")

        # ---- A. below-threshold fraction, both reference pools ---------------
        test_fps = [fps[i] for i in tei]
        row = dict(master="IC50", regime=regime, seed=seed, n_test=len(tei))
        for ref_name, ref_idx in (("train", tri), ("trainval", trv)):
            vals = max_tanimoto(test_fps, [fps[i] for i in ref_idx])
            n_below = int((vals < NOVEL_T).sum())
            pct = 100.0 * n_below / len(vals)
            row[f"n_below_{ref_name}"] = n_below
            row[f"pct_below_{ref_name}"] = pct
            print(f"    vs {ref_name:<8}: {n_below}/{len(vals)} below {NOVEL_T} "
                  f"= {pct:.3f}%")
        tani_rows.append(row)

        # ---- B. class balance of each partition ------------------------------
        bal = dict(master="IC50", regime=regime, seed=seed)
        for part_name, part in (("train", tr_df), ("val", va_df), ("test", te_df)):
            n = len(part)
            n_act = int((part["Activity"] == "Active").sum())
            bal[f"n_{part_name}"] = n
            bal[f"pct_active_{part_name}"] = 100.0 * n_act / n
        bal["pct_active_master"] = pct_act_master
        bal["test_minus_master_pp"] = bal["pct_active_test"] - pct_act_master
        bal_rows.append(bal)
        print(f"    active%: train={bal['pct_active_train']:.2f} "
              f"val={bal['pct_active_val']:.2f} test={bal['pct_active_test']:.2f} "
              f"(master {pct_act_master:.2f}, test drift "
              f"{bal['test_minus_master_pp']:+.2f} pp)")

tani = pd.DataFrame(tani_rows)
bal = pd.DataFrame(bal_rows)
tani["fp_type"], tani["fp_radius"], tani["fp_bits"] = "Morgan", MORGAN_RADIUS, MORGAN_BITS
tani.to_csv(OUT_TANI, index=False)
bal.to_csv(OUT_BAL, index=False)


def mean_sd(frame, col, regime):
    v = frame[frame.regime == regime][col]
    return v.mean(), v.std(ddof=1)


print_header("A.  Fraction of test compounds below max-Tanimoto 0.40")
print(f"{'regime':<10}{'pool':<10}{'seed42':>9}{'seed79':>9}{'seed137':>9}"
      f"{'mean':>9}{'std':>8}")
for regime in REGIMES:
    for pool in ("train", "trainval"):
        sub = tani[tani.regime == regime].set_index("seed")[f"pct_below_{pool}"]
        m, s = mean_sd(tani, f"pct_below_{pool}", regime)
        print(f"{regime:<10}{pool:<10}{sub[42]:>8.2f}%{sub[79]:>8.2f}%"
              f"{sub[137]:>8.2f}%{m:>8.2f}%{s:>7.2f}")

print("\nTARGET 7.2% -- does it reproduce at seed 42 scaffold under any pool?")
s42 = tani[(tani.regime == "scaffold") & (tani.seed == 42)].iloc[0]
print(f"  seed 42 scaffold vs train    : {s42['pct_below_train']:.2f}%")
print(f"  seed 42 scaffold vs train+val: {s42['pct_below_trainval']:.2f}%")
print(f"  nearest value anywhere in this table: "
      f"{max(tani['pct_below_train'].max(), tani['pct_below_trainval'].max()):.2f}%")

print_header("B.  Class balance by partition")
print(bal[["regime", "seed", "n_test", "pct_active_test", "pct_active_master",
           "test_minus_master_pp"]].round(2).to_string(index=False))
print("\nTARGET 56.3% active in the scaffold test set, vs 46.4% overall")
for regime in REGIMES:
    m, s = mean_sd(bal, "pct_active_test", regime)
    print(f"  {regime:<9} test active%: mean {m:.2f}  std {s:.2f}  "
          f"(per seed: "
          f"{', '.join(f'{v:.2f}' for v in bal[bal.regime == regime]['pct_active_test'])})")
print(f"  master active%: {pct_act_master:.2f}")

print(f"\nWritten -> {OUT_TANI}")
print(f"Written -> {OUT_BAL}")
print("Done.")
