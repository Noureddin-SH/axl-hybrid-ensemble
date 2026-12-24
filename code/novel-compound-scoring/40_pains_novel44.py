"""PAINS filter over the 44 novel compounds.

Read-only. Replicates the filter the paper applies to its training data in
code/data-collection/7-clean.py:28-31,57-58 exactly:
    FilterCatalogParams() -> AddCatalog(PAINS) -> FilterCatalog -> HasMatch
7-clean.py salt-strips and takes the largest fragment before the check, so the
same sequence is applied here; both forms are reported because
the project notes records that step as a no-op on the 44.

Trains nothing, writes nothing outside the scratchpad, touches no locked file.
"""
import sys

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import FilterCatalog
from rdkit.Chem.SaltRemover import SaltRemover

RDLogger.DisableLog("rdApp.*")

src = sys.argv[1]
out = sys.argv[2]

_remover = SaltRemover()
_p = FilterCatalog.FilterCatalogParams()
_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_catalog = FilterCatalog.FilterCatalog(_p)


def largest_fragment(mol):
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    return mol if len(frags) <= 1 else max(frags, key=lambda m: m.GetNumHeavyAtoms())


df = pd.read_csv(src)
smi_col = next(c for c in df.columns if "smiles" in c.lower())
print(f"source: {src}")
print(f"rows: {len(df)} | smiles column: {smi_col}")

rows = []
for _, r in df.iterrows():
    label = str(r["label"])
    smi = str(r[smi_col])
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        rows.append(dict(label=label, parsed=False, n_frags=0, raw_match=None,
                         stripped_match=None, filters=""))
        continue
    n_frags = len(Chem.GetMolFrags(mol))
    raw_match = _catalog.HasMatch(mol)
    stripped = largest_fragment(_remover.StripMol(mol, dontRemoveEverything=True))
    stripped_match = _catalog.HasMatch(stripped)
    names = sorted({e.GetDescription() for e in _catalog.GetMatches(stripped)})
    rows.append(dict(label=label, parsed=True, n_frags=n_frags,
                     raw_match=raw_match, stripped_match=stripped_match,
                     filters="; ".join(names)))

res = pd.DataFrame(rows)
res.to_csv(out, index=False)

print()
print(f"parsed            : {int(res.parsed.sum())} of {len(res)}")
print(f"multi-fragment    : {int((res.n_frags > 1).sum())}")
print(f"PAINS, as supplied: {int(res.raw_match.fillna(False).sum())} of {len(res)}")
print(f"PAINS, salt-strip : {int(res.stripped_match.fillna(False).sum())} of {len(res)}")
print()


def series_of(label):
    if label.startswith("Br-"):
        return "Br (bromoisatin hydrazones)"
    if label.startswith("B"):
        return "B (triazole-thiones)"
    return "f (quinolinones)"


res["series"] = res.label.map(series_of)
print("by series (salt-stripped form):")
for s, g in res.groupby("series"):
    print(f"  {s:32s} {int(g.stripped_match.fillna(False).sum())} of {len(g)}")

flagged = res[res.stripped_match.fillna(False)]
print()
if len(flagged):
    print("flagged compounds and the filter each matched:")
    for _, r in flagged.iterrows():
        print(f"  {r.label:8s} {r.filters}")
    print()
    print("distinct filters triggered:")
    allf = sorted({f.strip() for s in flagged.filters for f in s.split(";") if f.strip()})
    for f in allf:
        n = int(flagged.filters.str.contains(f, regex=False).sum())
        print(f"  {f}  ({n} compounds)")
else:
    print("no compound of the 44 matches any PAINS filter.")

print()
print(f"written: {out}")
