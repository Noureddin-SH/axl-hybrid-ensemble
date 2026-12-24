"""
================================================================================
verify_tanimoto_medians.py  --  recompute the two unsourced Tanimoto figures
================================================================================
the project notes quote two numbers that a repository
search could not trace to any script, result file or log:

    0.857   "training-set internal median max-Tanimoto"
    0.527   "median maxT of scaffold-novel compounds"

This script recomputes them from scratch rather than trying to trace them, for
BOTH masters and every regime/seed, and PERSISTS the answer to
results/tanimoto_medians.csv so it never has to be traced again.

WHAT IS COMPUTED, per (master, regime, seed)
  1. Internal median max-Tanimoto of the training pool: for each training
     compound, its highest similarity to any OTHER training compound, then the
     median. The self-match is excluded. Computed twice, over the 80% train
     split and over the 90% train+val pool the ensemble actually fits on,
     because "training set" is ambiguous and guessing wrong wastes the run.
  2. Median maxT of scaffold-novel test compounds, where scaffold-novel means
     the Murcko scaffold is absent from the reference pool.
  3. CONTROL: median maxT of the 22 Novel_compounds.csv compounds against the
     FULL master. Expected 0.299 (IC50) and 0.307 (pchembl). These came from
     deployment models trained on all labeled compounds, so the reference is
     the full master, not a training split.
  4. Median maxT of ALL test compounds to the reference pool, and the fraction
     below 0.40. the project notes records 0.85 random / 0.77 scaffold
     and 7.2% below 0.40, so this tests whether 0.857 is that number
     mislabelled as an internal median.

Statistics 2 and 4 are computed against both reference pools (train, and
train+val), since run_size_novelty_slice.py used the full train+val pool.

REGIMES
  random and scaffold from axl_common, plus "size" (MW_CUT = 410.0) for the
  IC50 master only. The size regime is where 0.527 came from, so omitting it
  would make that figure untestable by construction. The pchembl master has no
  size split, because MW_CUT was derived from the IC50 master's first weight
  decile, so it is recorded as not applicable rather than invented.

FINGERPRINT
  Morgan, radius 2, 2048 bits, via rdFingerprintGenerator.GetMorganGenerator,
  the identical call featurize_tabular uses in axl_common.py. Scaffolds use
  axl_common._murcko, the same function the scaffold split uses. The parameters
  are written into every row of the output so the file is self-describing.

TWO DELIBERATE MECHANISMS, BOTH LOUD
  * size-experiment/axl_common.py is byte-identical to training/ and cannot
    read the pchembl schema (it needs pIC50 and IC50_nM; the pchembl master has
    pchembl_value). Rather than sync the pchembl fork's loader into this folder,
    this script carries its own schema-tolerant loader and assigns the result to
    axl_common._MASTER_CACHE, so get_split() runs unmodified on both masters.
  * That means module state is mutated. The cache is reset between masters and
    the script says so on stdout.

  Run:  python verify_tanimoto_medians.py     (CPU only, no GPU, ~4-8 min)

Reads no cache and writes no cache. Writes exactly one new file,
results/tanimoto_medians.csv, and touches no existing result.
================================================================================
"""
import os

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

import axl_common
from axl_common import (ACT_THR, MORGAN_RADIUS, MORGAN_BITS, REGIMES, SEEDS,
                        RESULTS_DIR, set_seed, get_split, _murcko, print_header)
import axl_size_split

# --------------------------------------------------------------------------- #
#  CONFIG
# --------------------------------------------------------------------------- #
IC50_MASTER    = "axl_master_isomeric_clean.csv"
# the pchembl master lives in its own folder; this is the ONE path this script
# reaches outside size-experiment/, and it is read-only
PCHEMBL_MASTER = os.path.join("..", "pchembl-data-and-test",
                              "axl_master_pchembl_clean.csv")
NOVEL_CSV      = "Novel_compounds.csv"
NOVEL_ISO_COL  = "Isomeric Canonical SMILES"      # file carries a UTF-8 BOM
OUT_CSV        = os.path.join(RESULTS_DIR, "tanimoto_medians.csv")
NOVEL_T        = 0.40

# same generator featurize_tabular uses (axl_common.py lines 87-88)
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS,
                                                 fpSize=MORGAN_BITS)
FP_DESC = f"Morgan r={MORGAN_RADIUS}, {MORGAN_BITS} bits (GetMorganGenerator)"


# --------------------------------------------------------------------------- #
#  HELPERS
# --------------------------------------------------------------------------- #
def load_master_tolerant(path, label):
    """Read either master schema -> frame with the columns get_split needs.

    Counts are printed before and after every filter, per the project rule.
    """
    print(f"\n  loading {label}: {path}")
    df = pd.read_csv(path)
    n_raw = len(df)
    print(f"    raw rows: {n_raw}  columns: {list(df.columns)}")

    df = df.rename(columns={"Clean_Isomeric_SMILES": "Isomeric_SMILES"})
    if "Isomeric_SMILES" not in df.columns:
        raise KeyError(f"no SMILES column in '{path}'")

    if "pIC50" not in df.columns:
        if "pchembl_value" not in df.columns:
            raise KeyError(f"'{path}' has neither pIC50 nor pchembl_value")
        df["pIC50"] = pd.to_numeric(df["pchembl_value"], errors="coerce")
        print("    aliased pchembl_value -> pIC50")

    # _SPLIT_COLS indexes these; the pchembl master has neither
    for col, fill in (("IC50_nM", np.nan), ("Source", "")):
        if col not in df.columns:
            df[col] = fill
            print(f"    synthesized missing column '{col}' (unused here)")

    n_before = len(df)
    df = df.dropna(subset=["Isomeric_SMILES", "pIC50"]).reset_index(drop=True)
    print(f"    dropna(Isomeric_SMILES, pIC50): {n_before} -> {len(df)} "
          f"(dropped {n_before - len(df)})")

    df["Activity"] = np.where(df["pIC50"] >= ACT_THR, "Active", "Inactive")
    n_act = int((df["Activity"] == "Active").sum())
    print(f"    final: {len(df)} rows, {n_act} active / {len(df) - n_act} inactive "
          f"at pIC50 >= {ACT_THR}")
    return df


def fingerprints(smiles_iterable, label):
    """SMILES -> list[fp or None]. Unparseable entries are counted and reported."""
    out, bad = [], 0
    for smi in smiles_iterable:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            out.append(None)
            bad += 1
        else:
            out.append(_gen.GetFingerprint(mol))
    if bad:
        print(f"    [{label}] {bad} unparseable SMILES excluded from similarity")
    return out


def internal_median_maxt(fps):
    """Median over compounds of the max Tanimoto to any OTHER compound here."""
    fps = [f for f in fps if f is not None]
    n = len(fps)
    if n < 2:
        return np.nan, 0
    maxes = np.empty(n, dtype=float)
    for i, f in enumerate(fps):
        sims = DataStructs.BulkTanimotoSimilarity(f, fps)
        sims[i] = -1.0                      # exclude the self-match
        maxes[i] = max(sims)
    return float(np.median(maxes)), n


def cross_maxt(query_fps, ref_fps):
    """For each query, max Tanimoto to the reference pool. None entries dropped."""
    ref = [f for f in ref_fps if f is not None]
    keep = [i for i, f in enumerate(query_fps) if f is not None]
    if not ref or not keep:
        return np.array([]), keep
    vals = np.array([max(DataStructs.BulkTanimotoSimilarity(query_fps[i], ref))
                     for i in keep], dtype=float)
    return vals, keep


def med(a):
    return float(np.median(a)) if len(a) else np.nan


# --------------------------------------------------------------------------- #
#  MAIN
# --------------------------------------------------------------------------- #
print_header("Tanimoto median verification")
print(f"Fingerprint : {FP_DESC}")
print(f"Scaffolds   : axl_common._murcko (same function the scaffold split uses)")
print(f"Seeds       : {list(SEEDS)}")
print(f"Regimes     : {list(REGIMES)} (+ 'size' for the IC50 master only)")
print(f"Novel set   : {NOVEL_CSV}")
print("NOTE: this script assigns axl_common._MASTER_CACHE directly so that "
      "get_split()\n      runs unmodified on both schemas. Module state is "
      "mutated and reset per master.")

os.makedirs(RESULTS_DIR, exist_ok=True)

# the 22 novel compounds, read once
novel_df = pd.read_csv(NOVEL_CSV, encoding="utf-8-sig")
print(f"\nNovel compounds loaded: {len(novel_df)} from {NOVEL_CSV}")
novel_fps = fingerprints(novel_df[NOVEL_ISO_COL], "novel22")

MASTERS = [("IC50", IC50_MASTER), ("pchembl", PCHEMBL_MASTER)]
rows = []

for master_label, master_path in MASTERS:
    print_header(f"MASTER: {master_label}")

    if not os.path.exists(master_path):
        print(f"  SKIPPED: '{master_path}' not found")
        continue

    df = load_master_tolerant(master_path, master_label)

    # hand the frame to axl_common so get_split / size_indices use it unmodified
    axl_common._MASTER_CACHE = df.copy()
    axl_size_split._MW_CACHE = None          # MolWt cache is per-master too
    print(f"    injected into axl_common._MASTER_CACHE ({len(df)} rows)")

    smi2idx = {s: i for i, s in enumerate(df["Isomeric_SMILES"])}
    if len(smi2idx) != len(df):
        raise ValueError(f"{master_label}: {len(df) - len(smi2idx)} duplicate "
                         f"SMILES in the master; positional mapping is unsafe")

    print("\n  precomputing fingerprints and Murcko scaffolds for the full master ...")
    fps = fingerprints(df["Isomeric_SMILES"], f"{master_label} master")
    scaf = [_murcko(str(s)) for s in df["Isomeric_SMILES"]]
    print(f"    {len(fps)} fingerprints, {len(set(scaf))} distinct scaffolds")

    # CONTROL: the 22 against the FULL master (what the deployment models used)
    ctrl_vals, ctrl_keep = cross_maxt(novel_fps, fps)
    ctrl_median = med(ctrl_vals)
    print(f"\n  CONTROL  22 novel vs FULL master: median maxT = {ctrl_median:.4f} "
          f"(min {ctrl_vals.min():.4f}, max {ctrl_vals.max():.4f}, n={len(ctrl_keep)})")

    regimes = list(REGIMES) + ([axl_size_split.SIZE_REGIME]
                               if master_label == "IC50" else [])

    for regime in regimes:
        for seed in SEEDS:
            set_seed(seed)
            print(f"\n  [{master_label} | {regime} | seed {seed}]")

            if regime == axl_size_split.SIZE_REGIME:
                tri, vai, tei = axl_size_split.size_indices(seed)
                tri, vai, tei = np.array(tri), np.array(vai), np.array(tei)
            else:
                tr_df, va_df, te_df = get_split(regime, seed)
                idx = lambda sub: np.array([smi2idx[s] for s in sub["Isomeric_SMILES"]],
                                           dtype=int)
                tri, vai, tei = idx(tr_df), idx(va_df), idx(te_df)

            trv = np.concatenate([tri, vai])
            print(f"    n_train={len(tri)}  n_val={len(vai)}  n_test={len(tei)}  "
                  f"n_trainval={len(trv)}")

            train_fps = [fps[i] for i in tri]
            trv_fps   = [fps[i] for i in trv]
            test_fps  = [fps[i] for i in tei]

            # 1. internal, both reference pools
            int_tr, n_tr_used = internal_median_maxt(train_fps)
            int_tv, n_tv_used = internal_median_maxt(trv_fps)
            print(f"    internal median maxT: train={int_tr:.4f} (n={n_tr_used})  "
                  f"train+val={int_tv:.4f} (n={n_tv_used})")

            row = dict(master=master_label, regime=regime, seed=seed,
                       n_train=len(tri), n_val=len(vai), n_test=len(tei),
                       train_internal_median_maxT=round(int_tr, 4),
                       trainval_internal_median_maxT=round(int_tv, 4))

            # 2 + 4. test-side stats against both pools
            for ref_name, ref_idx, ref_fps in (("train", tri, train_fps),
                                               ("trainval", trv, trv_fps)):
                vals, keep = cross_maxt(test_fps, ref_fps)
                ref_scaf = set(scaf[i] for i in ref_idx)
                is_novel = np.array([scaf[tei[i]] not in ref_scaf for i in keep])

                all_med = med(vals)
                sn_med = med(vals[is_novel]) if is_novel.any() else np.nan
                pct_lo = 100.0 * float((vals < NOVEL_T).mean()) if len(vals) else np.nan

                row[f"test_all_median_maxT_vs_{ref_name}"] = round(all_med, 4)
                row[f"n_test_scaffold_novel_vs_{ref_name}"] = int(is_novel.sum())
                row[f"scaffold_novel_median_maxT_vs_{ref_name}"] = round(sn_med, 4)
                row[f"pct_test_below_{NOVEL_T:.2f}_vs_{ref_name}"] = round(pct_lo, 2)

                print(f"    vs {ref_name:<8}: test all={all_med:.4f}  "
                      f"scaffold-novel n={int(is_novel.sum())} med={sn_med:.4f}  "
                      f"below {NOVEL_T}={pct_lo:.1f}%")

            # 3. control, constant per master
            row["novel22_median_maxT_vs_full_master"] = round(ctrl_median, 4)
            row["n_novel22"] = len(ctrl_keep)
            row["fp_type"] = "Morgan"
            row["fp_radius"] = MORGAN_RADIUS
            row["fp_bits"] = MORGAN_BITS
            rows.append(row)

    axl_common._MASTER_CACHE = None          # reset before the next master
    axl_size_split._MW_CACHE = None
    print(f"\n  reset axl_common._MASTER_CACHE after {master_label}")


# --------------------------------------------------------------------------- #
#  OUTPUT
# --------------------------------------------------------------------------- #
out = pd.DataFrame(rows)
out.to_csv(OUT_CSV, index=False)

print_header("SUMMARY")
print(f"Fingerprint: {FP_DESC}\n")
cols = ["master", "regime", "seed", "n_train", "n_test",
        "train_internal_median_maxT", "trainval_internal_median_maxT",
        "scaffold_novel_median_maxT_vs_trainval",
        "test_all_median_maxT_vs_trainval",
        "novel22_median_maxT_vs_full_master"]
print(out[cols].to_string(index=False))

print("\nTargets being tested:")
print("  0.857  -> compare against train_internal_median_maxT, "
      "trainval_internal_median_maxT,")
print("            and test_all_median_maxT_* (data-provenance records 0.85 "
      "random / 0.77 scaffold)")
print("  0.527  -> compare against scaffold_novel_median_maxT_* for "
      "(IC50, size)")
print("  0.299 / 0.307 -> control, novel22_median_maxT_vs_full_master")
print(f"\nWritten -> {OUT_CSV}  ({len(out)} rows)")
print("Done.")
