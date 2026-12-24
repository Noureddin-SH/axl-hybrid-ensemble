"""Tautomer deduplication sensitivity under random partitioning.

Counts the test compounds whose full InChIKey also appears in train and
validation, then recomputes each configuration's held-out metrics with those
compounds dropped. Trains nothing and opens no cache: the deltas come from
committed per-compound predictions, each reproduced against its committed
summary row first.
"""

import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

RDLogger.DisableLog("rdApp.*")


def load_split_helper():
    """Import axl_common read-only, pointed at the 3,797-compound master.

    MASTER_CSV is a module attribute and the module caches the master the
    first time it loads, so the assignment has to happen before any call.
    Nothing here touches the featurizers.
    """
    folder = C.FROZEN["pretrain-finetune"]
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import axl_common
    assert axl_common._MASTER_CACHE is None, (
        "axl_common already cached a master; MASTER_CSV must be set first")
    axl_common.MASTER_CSV = os.path.join(C.FROZEN["data-expansion"],
                                         C.EXPANDED_NAME)
    return axl_common


def inchikeys(smiles):
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(Chem.MolToInchiKey(m) if m is not None else None)
    return out


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    ss_res = ((y - p) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return (float(1.0 - ss_res / ss_tot),
            float(np.sqrt(((y - p) ** 2).mean())),
            float(spearmanr(y, p).statistic))


def main():
    C.banner("Comment 11b. Tautomer deduplication sensitivity, RANDOM regime",
             [C.FROZEN["data-expansion"] + "/" + C.EXPANDED_NAME,
              C.FROZEN["pretrain-finetune"] + "/results/blend_sweep_*.csv",
              C.FROZEN["pretrain-finetune"] + "/axl_common.py  (READ)"])
    C.assert_masters()
    print()

    ac = load_split_helper()
    master = ac._load_master()
    assert len(master) == 3797, f"expected 3,797 rows, got {len(master)}"
    print(f"  master: {len(master)} rows  (the 3,797 the predictions describe)")

    # ----------------------------------------------------------- step 1 --
    print("\n" + "-" * 78)
    print("  STEP 1.  which RANDOM-regime test compounds have a tautomer twin")
    print("-" * 78)
    crossings, split_tests = {}, {}
    for seed in C.SEEDS:
        tr, va, te = ac.get_split(C.REGIME, seed)
        trva = set(inchikeys(pd.concat([tr, va])["Isomeric_SMILES"]))
        trva.discard(None)
        te_keys = inchikeys(te["Isomeric_SMILES"])
        hit = [i for i, k in enumerate(te_keys)
               if k is not None and k in trva]
        crossings[seed] = hit
        split_tests[seed] = te.assign(inchikey=te_keys)
        print(f"  seed {seed:3d}: train {len(tr)}, val {len(va)}, "
              f"test {len(te)}  ->  {len(hit)} of {len(te)} "
              f"({100 * len(hit) / len(te):.2f} per cent)")

    pct = [100 * len(crossings[s]) / len(split_tests[s]) for s in C.SEEDS]
    print(f"\n  RANDOM  : {', '.join(str(len(crossings[s])) for s in C.SEEDS)} "
          f"of {len(split_tests[C.SEEDS[0]])}  "
          f"({min(pct):.1f} to {max(pct):.1f} per cent)")
    spct = [100 * C.SCAFFOLD_CROSSINGS[s] / C.SCAFFOLD_N_TEST for s in C.SEEDS]
    print(f"  SCAFFOLD: {', '.join(str(C.SCAFFOLD_CROSSINGS[s]) for s in C.SEEDS)}"
          f" of {C.SCAFFOLD_N_TEST}  ({min(spct):.1f} to {max(spct):.1f} per "
          f"cent)   <- 14-, and the paper's 2.9 to 5.8")

    # ----------------------------------------------------------- step 2 --
    print("\n" + "-" * 78)
    print("  STEP 2.  the sensitivity, proved by label first (trap 8)")
    print("-" * 78)
    rows = []
    for tag, name in C.CONFIGS:
        preds = pd.read_csv(C.preds_test(tag))
        sweep = pd.read_csv(C.blend_sweep(tag))
        for seed in C.SEEDS:
            pr = preds[(preds.regime == C.REGIME)
                       & (preds.seed == seed)].reset_index(drop=True)
            te = split_tests[seed]
            assert len(pr) == len(te), (
                f"{tag} seed {seed}: {len(pr)} prediction rows against "
                f"{len(te)} split rows. Lengths first, or np.allclose raises "
                f"a broadcast ValueError instead of the intended message.")
            assert np.allclose(pr["measured"].to_numpy(float),
                               te["pIC50"].to_numpy(float), atol=1e-9), (
                f"{tag} seed {seed}: `measured` does not match the replayed "
                f"split's pIC50. The row-order mapping is NOT valid. Trap 8.")
            drop = np.zeros(len(pr), bool)
            drop[crossings[seed]] = True
            for sw in sweep[(sweep.regime == C.REGIME)
                            & (sweep.seed == seed)].itertuples(index=False):
                blend = sw.w_tab * pr["tab"] + sw.w_gat * pr["gat"]
                r2_all, rmse_all, rho_all = metrics(pr["measured"], blend)
                r2_cut, rmse_cut, rho_cut = metrics(pr["measured"][~drop],
                                                   blend[~drop])
                rows.append(dict(
                    config=name, tag=tag, regime=C.REGIME, seed=seed,
                    blend=sw.blend, n_test=len(pr), n_dropped=int(drop.sum()),
                    committed_R2=sw.test_R2, recomputed_R2=round(r2_all, 6),
                    reproduces_R2=bool(abs(r2_all - sw.test_R2) < 5e-6),
                    committed_RMSE=sw.test_RMSE,
                    recomputed_RMSE=round(rmse_all, 6),
                    reproduces_RMSE=bool(abs(rmse_all - sw.test_RMSE) < 5e-6),
                    R2_without=round(r2_cut, 6),
                    RMSE_without=round(rmse_cut, 6),
                    spearman_all=round(rho_all, 6),
                    spearman_without=round(rho_cut, 6),
                    delta_R2=round(r2_cut - r2_all, 6),
                    delta_RMSE=round(rmse_cut - rmse_all, 6),
                    delta_spearman=round(rho_cut - rho_all, 6)))
    tab = pd.DataFrame(rows)
    nr, nm = int(tab.reproduces_R2.sum()), int(tab.reproduces_RMSE.sum())
    print(f"  label assertion passed for all {len(C.CONFIGS)} configurations "
          f"x {len(C.SEEDS)} seeds")
    print(f"  committed rows reproduced: R2 {nr} of {len(tab)}, "
          f"RMSE {nm} of {len(tab)}")
    assert nr == len(tab) and nm == len(tab), (
        "a committed blend row did not reproduce; the deltas below would not "
        "be comparable with it")

    # ----------------------------------------------------------- step 3 --
    print("\n" + "-" * 78)
    print("  STEP 3.  per configuration, stacked `ridge` blend, "
          "mean +/- population std over three seeds")
    print("-" * 78)
    summ = []
    for tag, name in C.CONFIGS:
        s = tab[(tab.tag == tag) & (tab.blend == "ridge")]
        row = dict(
            config=name, tag=tag, regime=C.REGIME,
            n_dropped_per_seed="/".join(
                str(int(x)) for x in s.sort_values(by="seed").n_dropped),
            R2_as_reported=round(s.recomputed_R2.mean(), 4),
            R2_sd=round(s.recomputed_R2.std(ddof=0), 4),
            R2_without=round(s.R2_without.mean(), 4),
            delta_R2=round(s.delta_R2.mean(), 6),
            delta_RMSE=round(s.delta_RMSE.mean(), 6),
            delta_spearman=round(s.delta_spearman.mean(), 6),
            max_abs_delta_R2_any_seed=round(s.delta_R2.abs().max(), 6),
            scaffold_delta_R2=C.SCAFFOLD_DELTA_R2[name])
        summ.append(row)
        print(f"  {name:<9} dropped {row['n_dropped_per_seed']:<9} "
              f"R2 {row['R2_as_reported']:.4f} -> {row['R2_without']:.4f}   "
              f"dR2 {row['delta_R2']:+.6f}   dRMSE {row['delta_RMSE']:+.6f}   "
              f"drho {row['delta_spearman']:+.6f}")
        print(f"  {'':<9} scaffold dR2 was {row['scaffold_delta_R2']:+.6f} "
              f"(14-), worst single seed here "
              f"{row['max_abs_delta_R2_any_seed']:.6f}")

    sm = pd.DataFrame(summ)
    tab.to_csv(C.results("tautomer_random_per_blend.csv"), index=False)
    sm.to_csv(C.results("tautomer_random_summary.csv"), index=False)

    print("\n" + "-" * 78)
    print("  THE GUARD THAT TRAVELS WITH EVERY FIGURE ABOVE")
    print("-" * 78)
    print("  This is the TAUTOMER channel only. The random regime's other")
    print("  near-duplicate channel is the STEREO TWIN, limit B, at about a")
    print("  fifth of held-out compounds and about +0.03 in R2. The two are")
    print("  different defects and MUST NOT BE ADDED. Quote either one with")
    print("  the regime and the channel named.")
    print(f"\nwrote {C.results('tautomer_random_summary.csv')}")


if __name__ == "__main__":
    main()
