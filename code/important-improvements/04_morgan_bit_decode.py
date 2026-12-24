"""
04_morgan_bit_decode.py  --  map every Morgan bit back to the substructure
                             that sets it

Plan item 1.4 in the project notes. Prerequisite for the explainability arms:
an attribution over bit 1,143 is not an explanation, an attribution over the
substructure that sets bit 1,143 is.

WHY
---
The tabular branch is 2,048 hashed Morgan bits plus 6 descriptors. A SHAP
ranking over those bits is unreadable to a chemist, and the paper's
explainability commitment is only half met without this table.
`Huang2022KinaseShapley` builds 518 NAMED moieties so its Shapley values are
readable, and accepts slightly worse accuracy than ECFP4 to get it. This
project cannot rebuild its features that way this late; it can decode the bits
it already has, which is the same readability at no cost to the model.

WHAT IS COMPUTED
----------------
For each of the 3,320 master compounds, RDKit's bit-info map gives every set
bit the (central atom, radius) pairs that set it. Each pair is turned back into
a SMILES for that atom environment. Aggregated over the master, each bit gets:

  n_molecules          how many of the 3,320 set this bit
  n_distinct_envs      how many chemically different environments map to it,
                       counted WITHOUT stereochemistry because the fingerprint
                       is built without it (see `env_smiles`)
  top_env_smiles       the commonest environment, and its share
  top_env_radius       the radius of that environment
  collision            True if more than one distinct environment maps here

HASH COLLISIONS ARE THE POINT OF THE `collision` COLUMN. A 2,048-bit fold of
the Morgan hash is lossy: distinct environments share bits. An attribution on a
colliding bit cannot be read as a statement about one substructure, and the
explainability chapter has to say which of its top bits collide rather than
quietly naming the commonest environment. `top_env_share` is how strongly one
environment dominates the bit.

Bits never set by any master compound are reported too: they carry no
information in this dataset and any attribution mass on them is an artefact.

NO TRAINING, NO MODEL IS LOADED. This is a property of the featurization, not
of a fitted model, so it is valid for every model in the roster that uses the
canonical tabular features.

  Run:  cd code/important-improvements && python -u 04_morgan_bit_decode.py
        (CPU, a few minutes)

Outputs (results/):
  morgan_bit_decode_pIC50.csv       2,048 rows, one per bit
  morgan_bit_environments_pIC50.csv every distinct environment per bit
  morgan_bit_decode_pIC50.md        the summary, and the 40 commonest bits
"""
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

import tam_config as C
import axl_common
from axl_common import MORGAN_BITS

# Trap 1: MASTER_CSV must be set ON THE MODULE, not as a local name here.
axl_common.MASTER_CSV = C.MASTER_CSV

RDLogger.DisableLog("rdApp.*")

# Must match featurize_tabular exactly or the table describes different bits.
MORGAN_RADIUS = 2
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS,
                                                 fpSize=MORGAN_BITS)

OUT_CSV = os.path.join(C.RESULTS_DIR, C.tracked("morgan_bit_decode.csv"))
OUT_ENVS = os.path.join(C.RESULTS_DIR, C.tracked("morgan_bit_environments.csv"))
OUT_MD = os.path.join(C.RESULTS_DIR, C.tracked("morgan_bit_decode.md"))


def _normalise_fragment(sub):
    """Clear the bracket-atom baggage `PathToSubmol` carries over.

    A fragment cut out of a parent keeps that parent's explicit hydrogen counts
    and chiral tags on the cut atoms, so the SAME environment extracted from
    two molecules can print as `CCC` from one and `CC[CH]` from the other. Both
    describe one hashed environment. Clearing the explicit-H count, the
    no-implicit flag and the chiral tag makes the two agree.

    The trade: a cut atom then reads with the implicit-H count of the fragment
    rather than of the parent, so the string is a LABEL for the environment and
    not a valid substructure query against the parent. That is the right thing
    for a figure legend and the wrong thing for a SMARTS match; do not reuse
    these strings as queries.
    """
    rw = Chem.RWMol(sub)
    for at in rw.GetAtoms():
        at.SetNoImplicit(False)
        at.SetNumExplicitHs(0)
        at.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return rw.GetMol()


def env_smiles(mol, atom_idx, radius):
    """SMILES of the atom environment of `radius` centred on `atom_idx`.

    Radius 0 is the atom alone, which `FindAtomEnvironmentOfRadiusN` returns as
    an empty bond path; `PathToSubmol` on that gives an empty molecule, so the
    two cases are handled separately. Rooted at the central atom so the string
    reads outward from the centre the hash was built around.

    STEREOCHEMISTRY IS STRIPPED (`isomericSmiles=False`), and that is not a
    cosmetic choice. `GetMorganGenerator` is built here without
    `includeChirality`, so the hash cannot distinguish `C(CC)C(C)n` from
    `C(C[C@H])[C@@H](C)n`: they are ONE environment as far as the bit is
    concerned. Keeping the parent's stereo tags in the extracted fragment
    splits that one environment into up to five strings and reports a hash
    collision that does not exist. The environment identity has to be computed
    with the same invariants the hash uses.

    Measured on this master, stripping removes 624 spurious bit-environment
    pairs (8,058 -> 7,434) and drops the worst single-bit collision from 17
    environments to 13, but moves the colliding-bit count only from 90.0% to
    89.6% of used bits. So stereo notation was NOT what drove that number: the
    collisions are overwhelmingly genuine hash pressure, 7,434 distinct
    environments folded into 1,968 used bits. Strip it anyway, because the few
    hundred pairs it removes are false and would be read as chemistry.

    If the fingerprint is ever rebuilt with `includeChirality=True`, this must
    change with it.
    """
    if radius == 0:
        return Chem.MolFragmentToSmiles(mol, atomsToUse=[atom_idx],
                                        canonical=True, isomericSmiles=False)
    env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom_idx)
    if not env:                       # radius larger than the local neighbourhood
        return Chem.MolFragmentToSmiles(mol, atomsToUse=[atom_idx],
                                        canonical=True, isomericSmiles=False)
    amap = {}
    sub = Chem.PathToSubmol(mol, env, atomMap=amap)
    sub = _normalise_fragment(sub)
    try:
        return Chem.MolToSmiles(sub, rootedAtAtom=amap[atom_idx],
                                canonical=True, isomericSmiles=False)
    except (KeyError, RuntimeError):
        return Chem.MolToSmiles(sub, canonical=True, isomericSmiles=False)


def main():
    print("=" * 78)
    print("  Morgan bit -> substructure  (plan item 1.4)")
    print("=" * 78)
    C.assert_same_master()
    print(f"  Morgan r={MORGAN_RADIUS}, {MORGAN_BITS} bits, "
          f"the featurize_tabular settings")

    master = axl_common._load_master()
    n_before = len(master)
    smiles = master["Isomeric_SMILES"].tolist()
    print(f"  master: {n_before} rows")

    # bit -> {env_smiles: count},  bit -> set of molecule indices
    env_counts = defaultdict(Counter)
    env_radius = defaultdict(dict)          # bit -> {env_smiles: radius}
    bit_mols = defaultdict(set)
    n_bad = 0

    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            n_bad += 1
            continue
        ao = rdFingerprintGenerator.AdditionalOutput()
        ao.AllocateBitInfoMap()
        _GEN.GetFingerprint(mol, additionalOutput=ao)
        for bit, envs in ao.GetBitInfoMap().items():
            bit_mols[bit].add(i)
            for atom_idx, radius in envs:
                s = env_smiles(mol, atom_idx, radius)
                env_counts[bit][s] += 1
                env_radius[bit].setdefault(s, radius)
        if (i + 1) % 500 == 0:
            print(f"    {i + 1}/{len(smiles)} molecules, "
                  f"{len(env_counts)} bits seen")

    C.log_count("molecules parsed for bit-info", n_before, n_before - n_bad)
    assert n_bad == 0, (f"{n_bad} master SMILES failed to parse; the master is "
                        f"supposed to be clean. Stop and check it.")

    # ---- one row per bit ---------------------------------------------------- #
    rows = []
    for bit in range(MORGAN_BITS):
        counts = env_counts.get(bit)
        if not counts:
            rows.append(dict(
                bit=bit, n_molecules=0, pct_molecules=0.0, n_occurrences=0,
                n_distinct_envs=0, collision=False, top_env_smiles="",
                top_env_count=0, top_env_share=np.nan, top_env_radius=-1,
                radii_seen=""))
            continue
        top_env, top_n = counts.most_common(1)[0]
        total = sum(counts.values())
        radii = sorted({env_radius[bit][s] for s in counts})
        rows.append(dict(
            bit=bit,
            n_molecules=len(bit_mols[bit]),
            pct_molecules=100.0 * len(bit_mols[bit]) / (n_before - n_bad),
            n_occurrences=total,
            n_distinct_envs=len(counts),
            collision=len(counts) > 1,
            top_env_smiles=top_env,
            top_env_count=top_n,
            top_env_share=top_n / total,
            top_env_radius=env_radius[bit][top_env],
            radii_seen="|".join(str(r) for r in radii),
        ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n  wrote {OUT_CSV}  ({len(df)} bits)")

    # ---- every distinct environment, for the colliding bits ----------------- #
    erows = []
    for bit in sorted(env_counts):
        total = sum(env_counts[bit].values())
        for s, n in env_counts[bit].most_common():
            erows.append(dict(bit=bit, env_smiles=s,
                              radius=env_radius[bit][s],
                              n_occurrences=n, share=n / total))
    ed = pd.DataFrame(erows)
    ed.to_csv(OUT_ENVS, index=False)
    print(f"  wrote {OUT_ENVS}  ({len(ed)} bit-environment pairs)")

    # ---- summary ------------------------------------------------------------ #
    used = df[df["n_molecules"] > 0]
    dead = df[df["n_molecules"] == 0]
    coll = used[used["collision"]]
    clean = used[~used["collision"]]
    print("\n" + "-" * 78)
    print(f"  bits ever set                 {len(used):5d} of {MORGAN_BITS}"
          f"   ({100 * len(used) / MORGAN_BITS:.1f}%)")
    print(f"  bits never set in this master {len(dead):5d}"
          f"   attribution mass here is an artefact")
    print(f"  bits with ONE environment     {len(clean):5d}"
          f"   ({100 * len(clean) / max(len(used), 1):.1f}% of used bits)")
    print(f"  bits with a hash COLLISION    {len(coll):5d}"
          f"   ({100 * len(coll) / max(len(used), 1):.1f}% of used bits)")
    if len(coll):
        print(f"  worst collision               {int(coll['n_distinct_envs'].max())} "
              f"distinct environments on one bit")
        print(f"  median dominance on a colliding bit "
              f"{coll['top_env_share'].median():.2f}")
    print(f"  median environments per used bit "
          f"{used['n_distinct_envs'].median():.0f}")
    # The binary collision flag over-penalizes a bit that is 99.5% one
    # environment. Dominance is the number an attribution figure needs.
    print("  dominance of the commonest environment, over used bits:")
    for thr, label in ((0.90, "nameable with high confidence"),
                       (0.75, "nameable with a stated share"),
                       (0.50, "dominated but ambiguous")):
        n = int((used["top_env_share"] >= thr).sum())
        print(f"    share >= {thr:.2f}   {n:5d}  ({100 * n / len(used):5.1f}%)"
              f"   {label}")
    print("-" * 78)

    # ---- markdown ----------------------------------------------------------- #
    top = used.sort_values("n_molecules", ascending=False).head(40)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# Morgan bits decoded to substructures\n\n")
        f.write(f"Morgan r={MORGAN_RADIUS}, {MORGAN_BITS} bits, over the "
                f"{n_before}-compound locked master. Produced by "
                "`04_morgan_bit_decode.py`; no model is loaded, so this "
                "describes the featurization and holds for every model in the "
                "roster that uses it.\n\n")
        f.write("## Summary\n\n")
        f.write("| | count | of |\n|---|---|---|\n")
        f.write(f"| bits ever set | {len(used)} | {MORGAN_BITS} |\n")
        f.write(f"| bits never set in this master | {len(dead)} | "
                f"{MORGAN_BITS} |\n")
        f.write(f"| bits mapping to exactly one environment | {len(clean)} | "
                f"{len(used)} used |\n")
        f.write(f"| bits with a hash collision | {len(coll)} | "
                f"{len(used)} used |\n\n")
        f.write("The binary collision flag over-penalizes a bit that is "
                "99.5% one environment, so the number an attribution figure "
                "actually needs is the dominance of the commonest "
                "environment:\n\n")
        f.write("| dominance of commonest environment | bits | of used bits |"
                "\n|---|---|---|\n")
        for thr in (0.90, 0.75, 0.50):
            n = int((used["top_env_share"] >= thr).sum())
            f.write(f"| >= {thr:.2f} | {n} | {100 * n / len(used):.1f}% |\n")
        f.write("\n")
        f.write("**How to use this in an attribution figure.** A bit in the "
                "`collision = False` set can be named by its substructure "
                "unambiguously. A bit in the collision set cannot: "
                "quote `top_env_smiles` with `top_env_share` beside it, or "
                "list the competing environments from "
                f"`{os.path.basename(OUT_ENVS)}`. A bit with `n_molecules = 0` "
                "carries no information in this dataset and any attribution "
                "mass on it is an artefact of the model, not chemistry.\n\n")
        f.write("## The 40 bits set by the most compounds\n\n")
        f.write("| bit | % of master | commonest environment | radius | "
                "share | distinct envs |\n|---|---|---|---|---|---|\n")
        for _, r in top.iterrows():
            f.write(f"| {int(r['bit'])} | {r['pct_molecules']:.1f} | "
                    f"`{r['top_env_smiles']}` | {int(r['top_env_radius'])} | "
                    f"{r['top_env_share']:.2f} | "
                    f"{int(r['n_distinct_envs'])} |\n")
        f.write("\n## Next\n\n")
        f.write("Explainability arm E1 joins this table to the SHAP ranking so "
                "the ranking reads as substructures rather than bit indices "
                "(the project notes; plan item 3.1 in "
                "the project notes). The `n_molecules` column is "
                "also the frequency term plan item 3.2 needs for the "
                "frequency-confound check.\n")
    print(f"  wrote {OUT_MD}")
    print("\nDone. No model was loaded and nothing was trained.")


if __name__ == "__main__":
    main()
