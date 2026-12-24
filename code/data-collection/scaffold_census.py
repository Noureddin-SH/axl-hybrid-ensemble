"""Scaffold census of the locked 3,320-compound master.

Lists every scaffold with the number of compounds under it, which is what
settles whether the dataset is varied or dominated by a few skeletons.

Two decomposition levels are written, one CSV each:

  scaffold_census_murcko.csv   Bemis-Murcko scaffold, computed with exactly the
                               call the scaffold split uses in axl_common._murcko
                               (MurckoScaffoldSmiles, includeChirality=False).
                               Must reproduce the recorded 1,396 unique scaffolds.
  scaffold_census_generic.csv  Generic Murcko framework: every atom carbon, every
                               bond single. Coarser, so it groups chemotypes that
                               differ only by heteroatom placement.

A third, "pharmacophoric" level was asked for and is deliberately NOT written
until Dr Nafie confirms which decomposition he means.

Each CSV row: scaffold SMILES, its ring systems in words, the ring topology,
count, share of the master, number of actives (pIC50 >= 7.0), mean pIC50, and
one example compound. Sorted by count, then by scaffold SMILES so the order is
stable across runs.

The ring_systems column names the ring systems a scaffold contains (quinoline,
pyrazole, piperazine,...) by matching a fixed dictionary of named ring
systems as substructures, largest system first, each ring atom claimed once.
Anything the dictionary does not name is reported generically by ring count,
size, aromaticity and heteroatom content, so nothing is silently dropped.
The dictionary is RING_SYSTEMS below; extend it there. The generic framework
CSV carries the description of its most common Murcko member.

scaffold_census_summary.txt carries the numbers that answer the question:
unique scaffolds per level, singleton fraction, and the share held by the top
10 and top 50 scaffolds.

Reads axl_master_isomeric_clean.csv from this folder. Nothing is trained and no
cache is touched. Runs in well under a minute.
"""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

MASTER = "axl_master_isomeric_clean.csv"
ACT_THR = 7.0
SMI_COL = "Clean_Isomeric_SMILES"

LEVELS = {
    "murcko":  "scaffold_census_murcko.csv",
    "generic": "scaffold_census_generic.csv",
}
SUMMARY = "scaffold_census_summary.txt"


def murcko(smi):
    """Same call as axl_common._murcko, so the counts match the split."""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smi, includeChirality=False)
    except Exception:
        return ""


def generic(smi):
    """Generic Murcko framework: all atoms C, all bonds single."""
    try:
        mol = Chem.MolFromSmiles(smi)
        core = MurckoScaffold.GetScaffoldForMol(mol)
        gen = MurckoScaffold.MakeScaffoldGeneric(core)
        return Chem.MolToSmiles(gen, isomericSmiles=False, canonical=True)
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
#  Named ring systems, as SMARTS. Aromatic lowercase atoms match aromatic atoms
#  whatever their substituents, so "c1ccc2ncccc2c1" finds every quinoline.
#  Larger systems are matched first so a quinoline is never reported as
#  "benzene + pyridine". Exocyclic =O / =S are part of the pattern where they
#  define the name (oxindole, quinolinone, uracil, triazole-thione).
# --------------------------------------------------------------------------- #
RING_SYSTEMS = [
    # tricyclic
    ("carbazole", "c1ccc2c(c1)c1ccccc1n2"),
    ("acridine", "c1ccc2nc3ccccc3cc2c1"),
    ("beta-carboline", "c1ccc2c(c1)c1ccncc1n2"),
    # fused bicyclic, with exocyclic groups that define the name
    ("isatin", "O=C1Nc2ccccc2C1=O"),
    ("oxindole (indolin-2-one)", "O=C1Cc2ccccc2N1"),
    ("quinolin-2(1H)-one", "O=c1ccc2ccccc2n1"),
    ("quinolin-4(1H)-one", "O=c1ccnc2ccccc12"),
    ("3,4-dihydroquinolin-2(1H)-one", "O=C1CCc2ccccc2N1"),
    ("quinazolin-4(3H)-one", "O=c1ncnc2ccccc12"),
    ("1,6-naphthyridin-4(1H)-one", "O=c1ccnc2ccncc12"),
    ("1,8-naphthyridin-4(1H)-one", "O=c1ccnc2ncccc12"),
    ("1,5-naphthyridin-4(1H)-one", "O=c1ccnc2cccnc12"),
    ("isoquinolin-1(2H)-one", "O=c1nccc2ccccc12"),
    ("quinoxalin-2(1H)-one", "O=c1cnc2ccccc2n1"),
    ("coumarin (chromen-2-one)", "O=c1ccc2ccccc2o1"),
    ("chromone (chromen-4-one)", "O=c1ccoc2ccccc12"),
    ("phthalimide (isoindole-1,3-dione)", "O=C1NC(=O)c2ccccc12"),
    ("benzimidazol-2-one", "O=c1nc2ccccc2n1"),
    # fused bicyclic heteroaromatics
    ("purine", "c1ncc2ncnc2n1"),
    ("pyrrolo[2,3-d]pyrimidine (7-deazapurine)", "c1ncc2ccnc2n1"),
    ("pyrazolo[3,4-d]pyrimidine", "c1ncc2cnnc2n1"),
    ("pyrazolo[1,5-a]pyrimidine", "c1cnc2ccnn2c1"),
    ("imidazo[1,2-a]pyridine", "c1ccn2ccnc2c1"),
    ("imidazo[1,2-b]pyridazine", "c1cc2nccn2nc1"),
    ("imidazo[1,2-a]pyrazine", "c1cn2ccnc2cn1"),
    ("imidazo[4,5-b]pyridine", "c1cnc2ncnc2c1"),
    ("pyrazolo[3,4-b]pyridine", "c1cnc2nncc2c1"),
    ("pyrazolo[3,4-c]pyridine", "c1ncc2nncc2c1"),
    ("pyrazolo[4,3-c]pyridine", "c1ncc2cnnc2c1"),
    ("pyrazolo[4,3-b]pyridine", "c1cc2nncc2nc1"),
    ("pyrazolo[1,5-a]pyridine", "c1ccn2nccc2c1"),
    ("imidazo[4,5-c]pyridine", "c1ncc2ncnc2c1"),
    ("pyrrolo[3,2-b]pyridine (4-azaindole)", "c1cnc2ccnc2c1"),
    ("pyrrolo[2,3-c]pyridine (6-azaindole)", "c1ncc2nccc2c1"),
    ("pyrrolo[2,3-b]pyridine (7-azaindole)", "c1cnc2nccc2c1"),
    ("pyrrolo[3,2-c]pyridine (5-azaindole)", "c1cc2ccnc2cn1"),
    ("thieno[2,3-d]pyrimidine", "c1ncc2ccsc2n1"),
    ("thieno[3,2-d]pyrimidine", "c1nc2ccsc2cn1"),
    ("furo[2,3-d]pyrimidine", "c1ncc2ccoc2n1"),
    ("pyrido[2,3-d]pyrimidine", "c1cnc2ncncc2c1"),
    ("pyrido[3,4-d]pyrimidine", "c1cc2ncncc2cn1"),
    ("pteridine", "c1cnc2ncncc2n1"),
    ("1,8-naphthyridine", "c1cnc2ncccc2c1"),
    ("1,6-naphthyridine", "c1cc2cnccc2cn1"),
    ("1,5-naphthyridine", "c1cnc2cccnc2c1"),
    ("quinazoline", "c1ccc2ncncc2c1"),
    ("quinoxaline", "c1ccc2nccnc2c1"),
    ("quinoline", "c1ccc2ncccc2c1"),
    ("isoquinoline", "c1ccc2cnccc2c1"),
    ("cinnoline", "c1ccc2nnccc2c1"),
    ("phthalazine", "c1ccc2cnncc2c1"),
    ("indazole", "c1ccc2nncc2c1"),
    ("benzimidazole", "c1ccc2ncnc2c1"),
    ("benzotriazole", "c1ccc2nnnc2c1"),
    ("benzoxazole", "c1ccc2ncoc2c1"),
    ("benzothiazole", "c1ccc2ncsc2c1"),
    ("benzisoxazole", "c1ccc2cnoc2c1"),
    ("indole", "c1ccc2nccc2c1"),
    ("benzofuran", "c1ccc2occc2c1"),
    ("benzothiophene", "c1ccc2sccc2c1"),
    ("naphthalene", "c1ccc2ccccc2c1"),
    ("thiazolo[5,4-b]pyridine", "c1cnc2scnc2c1"),
    ("imidazo[2,1-b]thiazole", "c1cn2ccsc2n1"),
    ("[1,2,4]triazolo[4,3-a]pyridine", "c1ccn2cnnc2c1"),
    ("[1,2,4]triazolo[1,5-a]pyridine", "c1ccn2ncnc2c1"),
    ("[1,2,4]triazolo[4,3-b]pyridazine", "c1cc2nncn2nc1"),
    ("pyrrolo[2,1-f][1,2,4]triazine", "c1cc2cncnn2c1"),
    ("pyrido[3,2-d]pyrimidine", "c1ncnc2cccnc12"),
    ("pyrido[4,3-d]pyrimidine", "c1ncnc2cnccc12"),
    # fused bicyclic, partly saturated
    ("1,2,3,4-tetrahydroisoquinoline", "c1ccc2c(c1)CCNC2"),
    ("1,2,3,4-tetrahydroquinoline", "c1ccc2c(c1)CCCN2"),
    ("indoline", "c1ccc2c(c1)CCN2"),
    ("isoindoline", "c1ccc2c(c1)CNC2"),
    ("2,3-dihydrobenzofuran", "c1ccc2c(c1)CCO2"),
    ("chromane", "c1ccc2c(c1)CCCO2"),
    ("1,3-benzodioxole", "c1ccc2c(c1)OCO2"),
    ("2,3-dihydro-1,4-benzodioxine", "c1ccc2c(c1)OCCO2"),
    ("5,6,7,8-tetrahydroquinazoline", "c1ncc2CCCCc2n1"),
    ("5,6,7,8-tetrahydropyrido[3,4-d]pyrimidine", "c1ncc2CNCCc2n1"),
    ("6,7-dihydro-5H-cyclopenta[d]pyrimidine", "c1ncc2CCCc2n1"),
    ("indane", "c1ccc2c(c1)CCC2"),
    ("tetralin", "c1ccc2c(c1)CCCC2"),
    ("6,7,8,9-tetrahydro-5H-benzo[7]annulene", "c1ccc2c(c1)CCCCC2"),
    ("4,5,6,7-tetrahydropyrazolo[1,5-a]pyridine", "c1cc2CCCCn2n1"),
    ("4,5,6,7-tetrahydropyrazolo[1,5-a]pyrazine", "c1cc2CNCCn2n1"),
    ("5,6,7,8-tetrahydroimidazo[1,2-a]pyridine", "c1cn2CCCCc2n1"),
    ("4,5,6,7-tetrahydrothieno[3,2-c]pyridine", "c1csc2CNCCc12"),
    ("2,3-dihydro-1H-pyrrolo[3,4-c]pyridine", "c1ncc2CNCc2c1"),
    ("4,5,6,7-tetrahydrobenzothiophene", "c1csc2CCCCc12"),
    # monocyclic with exocyclic groups that define the name
    ("pyrimidine-2,4-dione (uracil)", "O=c1ccnc(=O)n1"),
    ("tetrahydropyrimidine-2,4-dione", "O=C1CCNC(=O)N1"),
    ("dihydropyrimidine-2,4-dione", "O=C1C=CNC(=O)N1"),
    ("pyridazin-3(2H)-one", "O=c1cccnn1"),
    ("pyridin-2(1H)-one", "O=c1ccccn1"),
    ("pyridin-4(1H)-one", "O=c1ccncc1"),
    ("pyrimidin-4(3H)-one", "O=c1ccncn1"),
    ("pyrimidin-2(1H)-one", "O=c1ncccn1"),
    ("pyrazin-2(1H)-one", "O=c1cnccn1"),
    ("1,2,4-triazole-3-thione", "S=c1nncn1"),
    ("1,2,4-triazol-3-one", "O=c1nncn1"),
    ("imidazolidin-2-one", "O=C1NCCN1"),
    ("oxazolidin-2-one", "O=C1NCCO1"),
    ("pyrrolidin-2-one", "O=C1CCCN1"),
    ("piperidin-2-one", "O=C1CCCCN1"),
    ("piperazin-2-one", "O=C1CNCCN1"),
    ("morpholin-3-one", "O=C1COCCN1"),
    ("hydantoin (imidazolidine-2,4-dione)", "O=C1CNC(=O)N1"),
    ("thiazolidine-2,4-dione", "O=C1CSC(=O)N1"),
    ("rhodanine", "S=C1NC(=O)CS1"),
    ("succinimide", "O=C1CCC(=O)N1"),
    ("glutarimide", "O=C1CCCC(=O)N1"),
    ("cyclohexanone", "O=C1CCCCC1"),
    ("cyclopentanone", "O=C1CCCC1"),
    # monocyclic aromatics
    ("1,3,5-triazine", "c1ncncn1"),
    ("1,2,4-triazine", "c1cnncn1"),
    ("pyrimidine", "c1cncnc1"),
    ("pyrazine", "c1cnccn1"),
    ("pyridazine", "c1ccnnc1"),
    ("pyridine", "c1ccncc1"),
    ("benzene", "c1ccccc1"),
    ("tetrazole", "c1nnnn1"),
    ("1,2,4-triazole", "c1ncnn1"),
    ("1,2,3-triazole", "c1cnnn1"),
    ("1,2,4-oxadiazole", "c1ncon1"),
    ("1,3,4-oxadiazole", "c1nnco1"),
    ("1,2,4-thiadiazole", "c1ncsn1"),
    ("1,3,4-thiadiazole", "c1nncs1"),
    ("imidazole", "c1cncn1"),
    ("pyrazole", "c1cnnc1"),
    ("oxazole", "c1cnco1"),
    ("isoxazole", "c1cnoc1"),
    ("thiazole", "c1cncs1"),
    ("isothiazole", "c1cnsc1"),
    ("pyrrole", "c1ccnc1"),
    ("furan", "c1ccoc1"),
    ("thiophene", "c1ccsc1"),
    # saturated / partly saturated monocyclics
    ("1,4-diazepane", "C1CNCCNC1"),
    ("azepane", "C1CCCNCC1"),
    ("piperazine", "C1CNCCN1"),
    ("morpholine", "C1COCCN1"),
    ("thiomorpholine", "C1CSCCN1"),
    ("piperidine", "C1CCNCC1"),
    ("tetrahydropyran", "C1CCOCC1"),
    ("1,4-dioxane", "C1COCCO1"),
    ("cyclohexene", "C1CCC=CC1"),
    ("cyclohexane", "C1CCCCC1"),
    ("pyrrolidine", "C1CCNC1"),
    ("tetrahydrofuran", "C1CCOC1"),
    ("imidazoline", "C1CN=CN1"),
    ("pyrroline", "C1CC=CN1"),
    ("cyclopentene", "C1CC=CC1"),
    ("cyclopentane", "C1CCCC1"),
    ("azetidine", "C1CNC1"),
    ("oxetane", "C1COC1"),
    ("cyclobutane", "C1CCC1"),
    ("aziridine", "C1CN1"),
    ("cyclopropane", "C1CC1"),
]


def _compile_ring_systems():
    out = []
    for name, sma in RING_SYSTEMS:
        q = Chem.MolFromSmarts(sma)
        if q is None:
            raise ValueError(f"bad SMARTS for {name}: {sma}")
        out.append((name, q, q.GetNumAtoms()))
    # largest pattern first; ties keep dictionary order
    out.sort(key=lambda t: -t[2])
    return out


_RING_QUERIES = _compile_ring_systems()


MACRO = 9   # rings of this size or more are macrocycles, not ring systems


def _small_rings(mol):
    return [set(r) for r in mol.GetRingInfo().AtomRings() if len(r) < MACRO]


def _ring_components(mol):
    """Connected sets of ring atoms (fused, spiro and bridged rings merge).
    Macrocycles are left out so they do not glue separate systems together."""
    comps = []
    for r in _small_rings(mol):
        merged = [c for c in comps if c & r]
        for c in merged:
            comps.remove(c)
            r |= c
        comps.append(r)
    return comps


def ring_topology(mol):
    """'6-6 | 5 | 6': ring sizes per fused system, largest system first."""
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    parts = []
    for c in _ring_components(mol):
        sizes = sorted((len(r) for r in rings if r <= c), reverse=True)
        parts.append("-".join(map(str, sizes)))
    parts.sort(key=lambda p: (-len(p.split("-")), p))
    return " | ".join(parts) if parts else "acyclic"


def _generic_name(mol, atoms):
    """Fallback for ring atoms the dictionary did not name: every small ring
    that touches them is described whole, by size, aromaticity and heteroatoms."""
    rings = [r for r in _small_rings(mol) if r & atoms]
    atoms = set().union(*rings) if rings else set(atoms)
    sizes = "-".join(map(str, sorted((len(r) for r in rings), reverse=True)))
    arom = all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in atoms)
    het = {}
    for i in atoms:
        sym = mol.GetAtomWithIdx(i).GetSymbol()
        if sym != "C":
            het[sym] = het.get(sym, 0) + 1
    hets = ", ".join(f"{v} {k}" for k, v in sorted(het.items())) or "no heteroatoms"
    kind = "aromatic" if arom else "non-aromatic"
    return f"unnamed {len(rings)}-ring system ({sizes}, {kind}, {hets})"


def describe_scaffold(smi):
    """Plain-English list of the ring systems in a scaffold, e.g.
    'quinoline + pyrazole + 2x benzene'. Substituents are not named and
    linkers between ring systems are not named."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return "unparseable"
    small = _small_rings(mol)
    ring_atoms = set().union(*small) if small else set()
    macros = [len(r) for r in mol.GetRingInfo().AtomRings() if len(r) >= MACRO]
    if not ring_atoms and not macros:
        return "acyclic"
    comps = _ring_components(mol)
    comp_of = {a: k for k, c in enumerate(comps) for a in c}
    claimed, found = set(), []
    for name, q, _ in _RING_QUERIES:
        for match in mol.GetSubstructMatches(q, uniquify=True, useChirality=False):
            mset = set(match)
            m_ring = mset & ring_atoms
            if not m_ring or m_ring & claimed:
                continue
            touched = {comp_of[a] for a in m_ring}
            if len(touched) != 1:
                continue
            comp = comps[touched.pop()]
            n_rings = sum(1 for r in small if r <= mset)
            # a single-ring pattern may only take a whole ring system;
            # otherwise "benzene" would claim half of an unnamed bicycle
            if n_rings < 2 and not comp <= (mset | claimed):
                continue
            claimed |= mset
            found.append(name)
    for comp in comps:
        left = comp - claimed
        if left:
            # a partly claimed system (a third ring fused to a named bicycle,
            # say) is reported by its unclaimed rings, whole
            found.append(_generic_name(mol, left))
            claimed |= left
    for n in sorted(macros, reverse=True):
        found.append(f"{n}-membered macrocycle")
    counts = {}
    for n in found:
        counts[n] = counts.get(n, 0) + 1
    return " + ".join(f"{v}x {k}" if v > 1 else k for k, v in counts.items())


_RING_WORDS = {1: "monocyclic", 2: "bicyclic", 3: "tricyclic", 4: "tetracyclic",
               5: "pentacyclic", 6: "hexacyclic"}


def _topology_words(topo):
    """'6-6 | 5 | 6' -> 'tetracyclic: fused 6-6 + 5 + 6 (3 ring systems)'."""
    if topo == "acyclic":
        return "acyclic"
    systems = topo.split(" | ")
    n_rings = sum(len(x.split("-")) for x in systems)
    parts = [("fused " + x) if "-" in x else x for x in systems]
    word = _RING_WORDS.get(n_rings, f"{n_rings}-ring")
    plural = "s" if len(systems) > 1 else ""
    return f"{word}: " + " + ".join(parts) + f" ({len(systems)} ring system{plural})"


def census(df, col):
    n = len(df)
    g = df.groupby(col, sort=False)
    out = g.agg(count=("pIC50", "size"),
                n_active=("Activity", "sum"),
                mean_pIC50=("pIC50", "mean"),
                example_smiles=(SMI_COL, "first")).reset_index()
    out["share_pct"] = 100.0 * out["count"] / n
    out["mean_pIC50"] = out["mean_pIC50"].round(3)
    out["share_pct"] = out["share_pct"].round(3)
    out = out.sort_values(["count", col], ascending=[False, True]).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out["ring_topology"] = out[col].map(lambda x: ring_topology(Chem.MolFromSmiles(x)))
    if col == "murcko":
        out["ring_systems"] = out[col].map(describe_scaffold)
    else:
        # a generic framework is all carbon, so name it by its topology and
        # carry the description of its most common Murcko member
        out["ring_systems"] = out["ring_topology"].map(_topology_words)
        top = (df.groupby([col, "murcko"]).size().reset_index(name="n")
                 .sort_values([col, "n", "murcko"], ascending=[True, False, True])
                 .drop_duplicates(col).set_index(col))
        out["top_murcko_member"] = out[col].map(top["murcko"])
        out["top_murcko_member_n"] = out[col].map(top["n"]).astype(int)
        out["top_murcko_ring_systems"] = out["top_murcko_member"].map(describe_scaffold)
    cols = ["rank", col, "ring_systems", "ring_topology", "count", "share_pct",
            "n_active", "mean_pIC50", "example_smiles"]
    if col != "murcko":
        cols += ["top_murcko_member", "top_murcko_member_n", "top_murcko_ring_systems"]
    return out[cols]


def describe(out, col, n, lines):
    counts = out["count"].values
    uniq = len(out)
    single = int((counts == 1).sum())
    acyclic = out.loc[out[col] == "", "count"].sum()
    lines.append(f"[{col}]")
    lines.append(f"  unique scaffolds           : {uniq}")
    lines.append(f"  compounds per scaffold     : mean {n / uniq:.2f}, median {np.median(counts):.0f}, max {counts.max()}")
    lines.append(f"  singleton scaffolds        : {single} ({100 * single / uniq:.1f}% of scaffolds, "
                 f"{100 * single / n:.1f}% of compounds)")
    for k in (10, 50):
        top = counts[:k].sum()
        lines.append(f"  share held by top {k:<3d}      : {top} compounds ({100 * top / n:.1f}%)")
    lines.append(f"  acyclic (empty scaffold)   : {int(acyclic)} compounds")
    lines.append("")


def main():
    df = pd.read_csv(MASTER)
    n_in = len(df)
    df["Activity"] = (df["pIC50"] >= ACT_THR).astype(int)
    print(f"master rows: {n_in}")

    df["murcko"] = df[SMI_COL].map(murcko)
    df["generic"] = df[SMI_COL].map(generic)
    for col in LEVELS:
        n_fail = int((df[col] == "").sum())
        print(f"  {col}: {df[col].nunique()} unique | empty scaffold rows: {n_fail}")

    lines = [f"Scaffold census of {MASTER}, {n_in} compounds, active = pIC50 >= {ACT_THR}",
             "Murcko: MurckoScaffoldSmiles(includeChirality=False), the scaffold-split definition.",
             "Generic: Murcko core with every atom C and every bond single.",
             "Descriptions name ring systems from a fixed dictionary, largest first;",
             "unnamed systems are described by ring count, size and heteroatoms.",
             ""]
    for col, path in LEVELS.items():
        out = census(df, col)
        out.to_csv(path, index=False)
        assert out["count"].sum() == n_in, f"{col}: counts sum to {out['count'].sum()} != {n_in}"
        print(f"  wrote {path}: {len(out)} rows, counts sum {out['count'].sum()}")
        describe(out, col, n_in, lines)

    with open(SUMMARY, "w", newline="\n") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {SUMMARY}")


if __name__ == "__main__":
    main()
