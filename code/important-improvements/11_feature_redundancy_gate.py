"""
11_feature_redundancy_gate.py  --  the cheap gate in front of M5 to M8

Dr Nafie's points M5 (hybridization), M6 (atom-level ring
membership), M7 (atom chiral tag) and M8 (bond E/Z stereochemistry) all propose
adding a feature to the GAT's input vectors. Every one of them changes the node
or edge matrix, so every one costs a full GAT retrain: 36 trainings at 9 to 12
minutes is 5.4 to 7.2 GPU-hours, and they belong in ablation arm 7's sitting,
not in a one-off run.

**This script costs minutes and asks whether that retrain can possibly pay.**
It is the same pattern as R3's gate in the project notes: a
cheap measurement in front of an expensive build, where either answer is
reportable.

THE QUESTION, PUT EXACTLY
-------------------------
A proposed feature can only help if it carries information the model does not
already receive. So for each proposed feature, this asks:

    is the proposed feature a FUNCTION of what the model already sees?

If every atom sharing an existing 31-dimensional feature vector also shares
the same hybridization, then hybridization is determined by the existing
vector, adding it supplies **zero** new information, and no amount of
retraining can extract a signal that is not there. If instead atoms with
identical existing vectors differ in hybridization, the feature is genuinely
new and the retrain has something to find.

Reported as `determinacy`: the best accuracy any function of the existing
features could reach in predicting the proposed one. 1.000 means fully
determined, hence redundant.

TWO CONDITIONING SETS, BECAUSE A GAT IS NOT A PER-ATOM CLASSIFIER
------------------------------------------------------------------
  node        the atom's own 31 features. What a single atom carries.
  node+bonds  those plus the multiset of its incident bond feature vectors.
              A GATv2 layer aggregates over incident edges with `edge_attr`,
              so this is what one message-passing step can see, and it is the
              fair conditioning set for a claim about the architecture.

Ring membership is the case where the two differ and it matters: no atom
carries `IsInRing`, but **every bond does**, so the information may already be
reaching the atom through its edges.

WHAT THIS CANNOT CONCLUDE, AND THE NOTE SAYS SO
------------------------------------------------
Determinacy of 1.000 bounds the *information* gain at zero. It does not prove
the network already uses it: an explicit feature can still make an existing
signal easier to optimize, and a redundant input is not always a useless one.
So a fully determined feature is a **weak** case for the retrain, not a proof
that it would fail. A determinacy well below 1.000 is a genuinely new signal
and a strong case. Both verdicts are written out.

NO TRAINING. Read-only over the locked master.

  Run:  cd code/important-improvements && python -u 11_feature_redundancy_gate.py
        (CPU, a few minutes)

Outputs (results/):
  feature_redundancy_gate_pIC50.csv   determinacy per proposed feature
  feature_redundancy_gate_pIC50.md    the verdict per point, M5 to M8
"""
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from rdkit import Chem, RDLogger

import tam_config as C

import axl_common
from axl_common import REGIMES, SEEDS
from axl_gat import get_node_features, get_edge_features

axl_common.MASTER_CSV = C.MASTER_CSV
RDLogger.DisableLog("rdApp.*")

OUT_CSV = os.path.join(C.RESULTS_DIR, C.tracked("feature_redundancy_gate.csv"))
OUT_STEREO = os.path.join(C.RESULTS_DIR, C.tracked("stereo_blindness_proof.csv"))
OUT_MD = os.path.join(C.RESULTS_DIR, C.tracked("feature_redundancy_gate.md"))

# Verdict thresholds, stated rather than tuned.
FULLY_DETERMINED = 0.9995
MOSTLY_DETERMINED = 0.99


def determinacy(keys, targets):
    """Best accuracy any function of `keys` could reach predicting `targets`.

    The Bayes-optimal deterministic predictor assigns each key its most common
    target, so the ceiling is sum over keys of (max class count) / N. Also
    returns the share of items whose key is perfectly pure, and how many
    distinct keys there are, because a ceiling of 1.000 reached with one key
    per atom would be memorization rather than determination.
    """
    buckets = defaultdict(lambda: defaultdict(int))
    for k, t in zip(keys, targets):
        buckets[k][t] += 1
    n = len(keys)
    correct = 0
    pure_items = 0
    for k, dist in buckets.items():
        tot = sum(dist.values())
        mx = max(dist.values())
        correct += mx
        if len(dist) == 1:
            pure_items += tot
    return (correct / n, pure_items / n, len(buckets), n)


def collect(master):
    """Per-atom and per-bond keys and proposed-feature targets over the master."""
    node_keys, nb_keys = [], []
    hyb, ring, chiral = [], [], []
    bond_keys, bond_stereo = [], []
    mol_has_chiral, mol_has_ez = [], []
    n_mol = 0

    for smi in master["Isomeric_SMILES"]:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        n_mol += 1
        # Existing node vectors, exactly as axl_gat builds them.
        nvec = [tuple(get_node_features(a)) for a in mol.GetAtoms()]
        # Incident bond feature vectors per atom, as a sorted multiset so the
        # key does not depend on bond ordering.
        inc = defaultdict(list)
        for b in mol.GetBonds():
            ef = tuple(get_edge_features(b))
            inc[b.GetBeginAtomIdx()].append(ef)
            inc[b.GetEndAtomIdx()].append(ef)

        mol_has_chiral.append(any(str(a.GetChiralTag()) != "CHI_UNSPECIFIED"
                                  for a in mol.GetAtoms()))
        mol_has_ez.append(any(str(b.GetStereo()) != "STEREONONE"
                              for b in mol.GetBonds()))
        for a in mol.GetAtoms():
            i = a.GetIdx()
            node_keys.append(nvec[i])
            nb_keys.append((nvec[i], tuple(sorted(inc[i]))))
            hyb.append(str(a.GetHybridization()))
            ring.append(bool(a.IsInRing()))
            chiral.append(str(a.GetChiralTag()))

        for b in mol.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            # A bond's existing representation is its 6 features plus the two
            # endpoint node vectors, order-independent.
            ends = tuple(sorted([nvec[i], nvec[j]]))
            bond_keys.append((tuple(get_edge_features(b)), ends))
            bond_stereo.append(str(b.GetStereo()))

    print(f"  molecules parsed {n_mol} of {len(master)}; "
          f"{len(node_keys)} atoms, {len(bond_keys)} bonds")
    return dict(node_keys=node_keys, nb_keys=nb_keys, hyb=hyb, ring=ring,
                chiral=chiral, bond_keys=bond_keys, bond_stereo=bond_stereo,
                mol_has_chiral=mol_has_chiral, mol_has_ez=mol_has_ez,
                n_mol=n_mol)


def main():
    print("=" * 78)
    print("  The cheap gate in front of M5 to M8: is the proposed feature")
    print("  already determined by what the GAT receives?")
    print("=" * 78)
    C.assert_same_master()
    master = axl_common._load_master()
    print(f"  master rows {len(master)}")
    d = collect(master)

    rows = []

    def add(point, feature, level, keys, targets, note):
        acc, pure, nkeys, n = determinacy(keys, targets)
        vals = len(set(targets))
        rows.append(dict(point=point, feature=feature, conditioning=level,
                         determinacy=acc, share_in_pure_groups=pure,
                         distinct_keys=nkeys, n_items=n,
                         distinct_target_values=vals, note=note))
        print(f"    {point:4s} {feature:22s} {level:12s} "
              f"determinacy {acc:.4f}  pure {pure:.4f}  "
              f"keys {nkeys:6d}  values {vals}")
        return acc

    print("\n--- M5, hybridization " + "-" * 50)
    add("M5", "hybridisation", "node", d["node_keys"], d["hyb"],
        "predicting the atom's hybridization from its own 31 features")
    add("M5", "hybridisation", "node+bonds", d["nb_keys"], d["hyb"],
        "same, plus the atom's incident bond feature vectors")

    print("\n--- M6, atom-level ring membership " + "-" * 36)
    add("M6", "IsInRing", "node", d["node_keys"], d["ring"],
        "no atom carries a ring flag; can its own features imply one")
    add("M6", "IsInRing", "node+bonds", d["nb_keys"], d["ring"],
        "every bond already carries IsInRing, so one hop should suffice")

    print("\n--- M7, atom chiral tag " + "-" * 48)
    add("M7", "chiral_tag", "node", d["node_keys"], d["chiral"],
        "the tag the GAT never receives")
    add("M7", "chiral_tag", "node+bonds", d["nb_keys"], d["chiral"],
        "same, one hop out")

    stereo = enantiomer_test(master)

    print("\n--- M8, bond E/Z stereochemistry " + "-" * 39)
    add("M8", "bond_stereo", "bond+ends", d["bond_keys"], d["bond_stereo"],
        "bond features plus both endpoint node vectors")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n  wrote {OUT_CSV}  ({len(df)} rows)")

    # Prevalence: a feature that is genuinely new but almost never varies
    # cannot move an aggregate metric either.
    prev = prevalence(d)
    write_note(df, prev, d)


def enantiomer_test(master):
    """The sharpest statement available about M7: are enantiomers even
    representable?

    Determinacy says the chiral tag is not derivable from the current inputs.
    This says something stronger and more concrete: invert every assigned
    stereocentre in a molecule and check whether ANY input the GAT receives
    changes. If nothing changes, the two enantiomers are literally the same
    graph to this model, and no amount of training could separate them.

    Both node and edge features are compared elementwise, in order, so a
    change anywhere in the input would be caught.
    """
    print("\n--- M7, the enantiomer test " + "-" * 44)
    n_mol = n_changed = 0
    for smi in master["Isomeric_SMILES"]:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        centres = Chem.FindMolChiralCenters(mol, includeUnassigned=False,
                                            useLegacyImplementation=False)
        if not centres:
            continue
        n_mol += 1
        inv = Chem.MolFromSmiles(str(smi))
        for idx, _ in centres:
            a = inv.GetAtomWithIdx(idx)
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW
                           if a.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CW
                           else Chem.ChiralType.CHI_TETRAHEDRAL_CW)
        same_nodes = ([get_node_features(a) for a in mol.GetAtoms()]
                      == [get_node_features(a) for a in inv.GetAtoms()])
        same_bonds = ([get_edge_features(b) for b in mol.GetBonds()]
                      == [get_edge_features(b) for b in inv.GetBonds()])
        if not (same_nodes and same_bonds):
            n_changed += 1
    frac = n_mol / len(master)
    print(f"    molecules with an assigned stereocentre: {n_mol} of "
          f"{len(master)} ({100 * frac:.1f}%)")
    print(f"    of those, inverting EVERY centre changes some GAT input in: "
          f"{n_changed}")
    print(f"    -> {'the two enantiomers are the same input' if n_changed == 0 else 'some input differs'}")
    row = pd.DataFrame([dict(
        n_master=len(master), n_with_stereocentre=n_mol,
        frac_with_stereocentre=frac, n_input_changed_on_inversion=n_changed,
        enantiomers_indistinguishable=bool(n_changed == 0))])
    row.to_csv(OUT_STEREO, index=False)
    print(f"    wrote {OUT_STEREO}")
    return row


def prevalence(d):
    """How often each proposed feature is non-trivial at all."""
    rows = []
    hyb = pd.Series(d["hyb"]).value_counts()
    rows.append(dict(point="M5", feature="hybridisation",
                     detail="; ".join(f"{k} {100 * v / len(d['hyb']):.1f}%"
                                      for k, v in hyb.head(5).items())))
    r = np.mean(d["ring"])
    rows.append(dict(point="M6", feature="IsInRing",
                     detail=f"{100 * r:.1f}% of atoms are in a ring"))
    ch = pd.Series(d["chiral"]).value_counts(normalize=True)
    unspec = float(ch.get("CHI_UNSPECIFIED", 0.0))
    rows.append(dict(point="M7", feature="chiral_tag",
                     detail=f"{100 * (1 - unspec):.2f}% of atoms carry a real "
                            f"tag, but {100 * np.mean(d['mol_has_chiral']):.1f}% "
                            f"of MOLECULES carry at least one"))
    bs = pd.Series(d["bond_stereo"]).value_counts(normalize=True)
    none = float(bs.get("STEREONONE", 0.0))
    rows.append(dict(point="M8", feature="bond_stereo",
                     detail=f"{100 * (1 - none):.2f}% of bonds carry E/Z, and "
                            f"{100 * np.mean(d['mol_has_ez']):.1f}% of "
                            f"MOLECULES carry at least one"))
    p = pd.DataFrame(rows)
    print("\n  prevalence of each proposed feature")
    for _, r_ in p.iterrows():
        print(f"    {r_['point']:4s} {r_['feature']:16s} {r_['detail']}")
    return p


def verdict(acc):
    if acc >= FULLY_DETERMINED:
        return ("redundant",
                "fully determined by what the model already receives, so it "
                "supplies no new information")
    if acc >= MOSTLY_DETERMINED:
        return ("largely redundant",
                "almost fully determined; what is left is a small residue")
    return ("genuinely new",
            "not determined by the existing inputs, so it carries information "
            "the model cannot currently derive")


def write_note(df, prev, d):
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# The cheap gate in front of M5 to M8\n\n")
        f.write("Dr Nafie's four feature-addition points each cost a full "
                "GAT retrain, 5.4 to 7.2 GPU-hours in ablation arm 7's "
                "sitting. This asks, for minutes of CPU, whether the proposed "
                "feature carries information the model does not already "
                "receive. Read-only over the locked master; nothing "
                "retrained.\n\n")
        f.write("**`determinacy` is the best accuracy any function of the "
                "existing inputs could reach in predicting the proposed "
                "feature.** 1.000 means the feature is already determined and "
                "adding it supplies zero new information. The `node+bonds` "
                "row is the fair one for a GAT, because a GATv2 layer "
                "aggregates over incident edges with `edge_attr` and so sees "
                "an atom's bond features in one hop.\n\n")

        f.write("## Determinacy\n\n")
        f.write("| point | proposed feature | conditioning | determinacy | "
                "distinct keys | target values |\n")
        f.write("|---|---|---|---|---|---|\n")
        for _, r in df.iterrows():
            f.write(f"| {r['point']} | `{r['feature']}` | {r['conditioning']} | "
                    f"**{r['determinacy']:.4f}** | {int(r['distinct_keys']):,} | "
                    f"{int(r['distinct_target_values'])} |\n")

        f.write("\n## Prevalence\n\n")
        f.write("A feature that is genuinely new but almost never varies "
                "cannot move an aggregate metric either. **Read the "
                "molecule-level figure, not the atom-level one, for M7 "
                "and M8**: the prediction is per molecule, so a tag on "
                "one atom in seventy still reaches every molecule that "
                "has one.\n\n")
        f.write("| point | feature | prevalence in the master |\n|---|---|---|\n")
        for _, r in prev.iterrows():
            f.write(f"| {r['point']} | `{r['feature']}` | {r['detail']} |\n")

        f.write("\n## M7: are the two enantiomers even different inputs?\n\n")
        st = pd.read_csv(OUT_STEREO).iloc[0]
        f.write(f"Determinacy says the chiral tag is not derivable. This says "
                f"it more sharply. Every assigned stereocentre was inverted in "
                f"each of the **{int(st['n_with_stereocentre'])} master "
                f"molecules that have one** "
                f"({100 * st['frac_with_stereocentre']:.1f}% of the master), "
                f"and every node feature and every bond feature was compared "
                f"before and after.\n\n")
        f.write(f"**Inputs that changed: "
                f"{int(st['n_input_changed_on_inversion'])}.** "
                + ("The two enantiomers are literally the same graph to this "
                   "model, so no amount of training can separate them. That is "
                   "stereo-blindness stated as a property of the "
                   "representation rather than as a measured error.\n\n"
                   if bool(st['enantiomers_indistinguishable']) else
                   "Some input differs, so the representation is not fully "
                   "stereo-blind.\n\n"))

        f.write("\n## Verdict per point\n\n")
        for point in ["M5", "M6", "M7", "M8"]:
            sub = df[df.point == point]
            best = sub.loc[sub["determinacy"].idxmax()]
            v, why = verdict(float(best["determinacy"]))
            f.write(f"### {point}, `{best['feature']}`: {v}\n\n")
            f.write(f"Best determinacy **{best['determinacy']:.4f}** under "
                    f"`{best['conditioning']}` conditioning, so it is {why}.\n\n")
            if len(sub) > 1:
                worst = sub.loc[sub["determinacy"].idxmin()]
                f.write(f"Conditioning on the atom's own vector alone gives "
                        f"{worst['determinacy']:.4f}; the gap between the two "
                        f"rows is what message passing would have to "
                        f"recover.\n\n")

        f.write("## What this gate does and does not license\n\n")
        f.write("- **It bounds the information gain, not the optimization "
                "gain.** A fully determined feature supplies nothing new, but "
                "an explicit input can still make an existing signal easier to "
                "learn. A high determinacy is a weak case for the retrain, "
                "never a proof it would fail.\n")
        f.write("- **A low determinacy is the strong result.** It means the "
                "model provably cannot derive the feature from its current "
                "inputs, and the retrain has something real to find.\n")
        f.write("- **It says nothing about accuracy.** No metric here is a "
                "model score; the gate is about representation content.\n")
        f.write("- The decision it informs stays where it was: ablation arm 7 "
                "and stage 5.1 of the project notes, in one "
                "sitting, after the ablation baseline exists.\n")
    print(f"  wrote {OUT_MD}")
    print("\nDone. Nothing retrained, nothing written outside this folder.")


if __name__ == "__main__":
    main()
