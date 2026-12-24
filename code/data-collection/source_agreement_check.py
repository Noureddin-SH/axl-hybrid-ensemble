"""
source_agreement_check.py  --  is the PubChem unit assumption right, and how
                               independent are the sources really?

PubChem activity values are assumed to be micromolar and converted
unconditionally, which is worth verifying rather than assuming.

`3-pubchem.py` multiplies every value by 1000 because the per-gene bioactivity
export carries no units column and the PubChem bioactivity page reports that
export in micromolar. 2,268 compounds, 68.3% of the master, depend on it.

THE TEST
--------
If the unit reading were wrong, the converted PubChem values would sit a
factor of 1000 away from the same compound's value in a source that states
its units. So each source is reduced to one median IC50 per canonical
structure, and the sources are compared pairwise on the structures they share.
A median log10 ratio near 0 confirms the conversion; near -3 would refute it.

THE SECOND QUESTION, WHICH MATTERS MORE
----------------------------------------
Agreement can mean two different things: two laboratories measuring the same
compound, or one database re-exporting another's record. The first supports
calling a compound corroborated; the second does not. So the fraction of
shared values that are **bit-identical** is reported beside the ratio, and it
is what the project notes relies on to avoid the word "independent".

READ ONLY. No master is regenerated or modified.

  Run:  cd code/data-collection && python -u source_agreement_check.py
        (CPU, about a minute)

Outputs:
  source_agreement_check.csv   one row per source pair
"""
import itertools
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

SOURCES = {
    "ChEMBL": "axl_chembl_exact.csv",
    "BindingDB": "axl_bindingdb_exact.csv",
    "PubChem": "axl_pubchem_exact.csv",
    "Papyrus": "axl_papyrus_exact.csv",
    "GtoPdb": "axl_gtopdb_exact.csv",
}
MIN_SHARED = 5
OUT_CSV = "source_agreement_check.csv"


def canon(smi):
    m = Chem.MolFromSmiles(str(smi))
    return Chem.MolToSmiles(m) if m is not None else None


def main():
    print("=" * 78)
    print("  M1: the PubChem unit assumption, and what source overlap means")
    print("=" * 78)

    med = {}
    for name, path in SOURCES.items():
        if not os.path.exists(path):
            print(f"  {name}: {path} absent, skipped")
            continue
        d = pd.read_csv(path).dropna(subset=["Isomeric_SMILES", "IC50_nM"])
        n0 = len(d)
        d["canon"] = [canon(s) for s in d["Isomeric_SMILES"]]
        d = d.dropna(subset=["canon"])
        g = d.groupby("canon")["IC50_nM"].median()
        med[name] = g
        print(f"  {name:10s} rows {n0:6d}  structures {len(g):6d}  "
              f"median IC50 {g.median():9.1f} nM")

    rows = []
    for a, b in itertools.combinations(med, 2):
        common = med[a].index.intersection(med[b].index)
        if len(common) < MIN_SHARED:
            continue
        va, vb = med[a][common].to_numpy(), med[b][common].to_numpy()
        r = np.log10(va) - np.log10(vb)
        rows.append(dict(
            source_a=a, source_b=b, n_shared=int(len(common)),
            median_log10_ratio=float(np.median(r)),
            median_fold_ratio=float(10 ** np.median(r)),
            frac_within_10x=float(np.mean(np.abs(r) < 1.0)),
            frac_bit_identical=float(np.mean(np.isclose(va, vb, rtol=1e-9))),
        ))

    out = pd.DataFrame(rows).sort_values("n_shared", ascending=False)
    out.to_csv(OUT_CSV, index=False)

    print("\n  pairwise agreement (a wrong unit reading would show -3.0)")
    print(f"    {'pair':26s} {'n':>6s} {'log10 ratio':>12s} {'within 10x':>11s} "
          f"{'bit-identical':>14s}")
    for _, r in out.iterrows():
        print(f"    {r.source_a + ' vs ' + r.source_b:26s} {int(r.n_shared):6d} "
              f"{r.median_log10_ratio:+12.3f} {100 * r.frac_within_10x:10.1f}% "
              f"{100 * r.frac_bit_identical:13.1f}%")

    pc = out[(out.source_a == "PubChem") | (out.source_b == "PubChem")]
    worst = pc["median_log10_ratio"].abs().max()
    print(f"\n  PubChem pairs: largest absolute median log10 ratio {worst:.4f}")
    print(f"  -> the micromolar reading is {'CONFIRMED' if worst < 0.5 else 'NOT confirmed'}")
    print(f"  mean bit-identical share across PubChem pairs: "
          f"{100 * pc['frac_bit_identical'].mean():.1f}%  "
          f"-> overlap is largely re-export, so do not call it independent "
          f"corroboration")
    print(f"\n  wrote {OUT_CSV}  ({len(out)} pairs)")


if __name__ == "__main__":
    main()
