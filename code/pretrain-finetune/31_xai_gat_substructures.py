"""
31_xai_gat_substructures.py  --  the GATv2 branch's analogue of the SHAP
beeswarm: substructures ranked by how much they move the predicted pIC50.

  Run:  cd code/pretrain-finetune
        conda activate drug_discovery
        python -u 31_xai_gat_substructures.py

WHAT THIS IS. Our second priority deliverable. A SHAP beeswarm shows
one row per feature and one point per compound; this shows one row per
SUBSTRUCTURE and one point per compound that contains it, with the x axis the
signed change in predicted pIC50 when that substructure is occluded. Read the
same way: right of zero means the model scores the compound higher WITH the
substructure present.

METHOD: FRAGMENT OCCLUSION, not gradients. E4 in the project notes,
and our settled choice of chemist-facing method (). It is
preferred here over integrated gradients for one measured reason: per-atom
attributions on THIS model family are the least stable thing the project has
measured (the attention-pooling gate agreed at Spearman 0.045 and 0.066 across
splits). Occlusion works at fragment level, which is coarser and therefore more
stable, and it is what a chemist can act on.

HOW A SUBSTRUCTURE IS OCCLUDED. The atoms matching it are deleted from the
molecular graph and the open valences are left implicit, then the same model
re-predicts. The delta is `pred(whole) - pred(occluded)`. A fragment is scored
only on compounds where removing it leaves a connected, parseable molecule of
at least MIN_REMAIN heavy atoms, so the comparison is never against rubble; the
skip counts are printed.

WHICH MODEL. The three scaffold models from
`15_blend_sweep.py --tag _384tuned_xai --only-regime scaffold --save-weights`.
**They are replicates of the `_384tuned` configuration, not the original fit**,
because the sweep is not deterministic and discarded its weights. Caption them
that way.

THE VOCABULARY. Ring systems and functional groups present in at least
MIN_SUPPORT compounds of the scored set, taken from the compounds themselves
(Murcko ring systems plus a standard functional-group SMARTS list) rather than
from a fixed external list, so nothing is reported that the data does not
contain.

OUTPUTS, and nothing is overwritten.
  figures/xai_gat_substructures_test.png    the beeswarm analogue, 3 seeds pooled
  figures/xai_gat_substructures_ext73.png   the same on the 73 published
  figures/xai_gat_substructures_novel44.png the same on the 44 novel
  results/xai_gat_occlusion.csv             every delta, per seed per compound
  results/xai_gat_substructure_summary.csv  per substructure: mean, sd, n, per-seed
  results/xai_gat_substructure_agreement.csv cross-seed rank agreement
"""
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

import pf_config as C

TAG = "_384tuned_xai"
REGIME = "scaffold"
SEEDS = [42, 79, 137]

MIN_SUPPORT = 15        # a substructure must APPEAR in this many compounds
MIN_REMAIN = 6          # heavy atoms that must survive an occlusion
# MIN_SCORED after the first pass drew rows backed by ONE
# compound. MIN_SUPPORT filters the vocabulary, but most occlusions are then
# skipped because removing the fragment disconnects the molecule, so the number
# actually SCORED can collapse to 1 or 2 while the vocabulary filter is happy.
# Nothing reaches a figure below this.
MIN_SCORED = 15
TOP_N = 18              # rows in the figure
DPI = 300
# Font sizes, raised on the the first
# pass was legible on screen and small on a printed page.
FS_TICK, FS_LABEL, FS_TITLE, FS_LEG = 12, 13, 12.5, 11

FIG_DIR = os.path.join(C.HERE, "figures")
RES_DIR = C.RESULTS_DIR

# Functional groups, standard SMARTS. Ring systems are found per molecule and
# added to this on the fly, so the vocabulary adapts to the data.
GROUPS = {
    "carboxylic acid": "[CX3](=O)[OX2H1]",
    "primary amide": "[CX3](=O)[NX3H2]",
    "secondary amide": "[CX3](=O)[NX3H1][#6]",
    "tertiary amide": "[CX3](=O)[NX3]([#6])[#6]",
    "ester": "[CX3](=O)[OX2H0][#6]",
    "ketone": "[#6][CX3](=O)[#6]",
    "sulfonamide": "[SX4](=O)(=O)[NX3]",
    "nitro": "[NX3+](=O)[O-]",
    "nitrile": "[NX1]#[CX2]",
    "primary amine": "[NX3;H2;!$(N[!#6]);!$(N=*)]",
    "aromatic N": "[n]",
    "hydroxyl": "[OX2H][#6]",
    "ether": "[OD2]([#6])[#6]",
    "thioamide/thione": "[CX3](=S)",
    "halogen F": "[F]",
    "halogen Cl": "[Cl]",
    "halogen Br": "[Br]",
    "halogen I": "[I]",
    "trifluoromethyl": "[CX4]([F])([F])[F]",
    "hydrazone C=N-N": "[CX3]=[NX2][NX3]",
    "triazole": "c1nnc[nH0]1",
    "urea": "[NX3][CX3](=O)[NX3]",
}


def targets():
    return [os.path.join(FIG_DIR, f"xai_gat_substructures_{w}.png")
            for w in ("test", "ext73", "novel44")] + \
           [os.path.join(RES_DIR, "xai_gat_occlusion.csv"),
            os.path.join(RES_DIR, "xai_gat_substructure_summary.csv"),
            os.path.join(RES_DIR, "xai_gat_substructure_agreement.csv")]


def ring_systems(mol):
    """Murcko-style ring systems present in one molecule, as canonical SMILES."""
    from rdkit import Chem
    ri = mol.GetRingInfo()
    seen, out = set(), {}
    for ring in ri.AtomRings():
        # merge fused rings into one system
        sysatoms = set(ring)
        changed = True
        while changed:
            changed = False
            for other in ri.AtomRings():
                if sysatoms & set(other) and not set(other) <= sysatoms:
                    sysatoms |= set(other)
                    changed = True
        key = tuple(sorted(sysatoms))
        if key in seen:
            continue
        seen.add(key)
        sub = Chem.MolFragmentToSmiles(mol, atomsToUse=list(sysatoms),
                                       canonical=True)
        if sub:
            out.setdefault(sub, []).append(list(sysatoms))
    return out


def build_vocabulary(smiles_list):
    """substructure name -> {compound index: [matching atom index lists]}."""
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    patts = {k: Chem.MolFromSmarts(v) for k, v in GROUPS.items()}
    bad = [k for k, v in patts.items() if v is None]
    if bad:
        sys.exit(f"STOP: these SMARTS did not parse: {bad}")

    vocab = defaultdict(dict)
    n_unparsed = 0
    for i, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            n_unparsed += 1
            continue
        for name, p in patts.items():
            hits = [list(h) for h in m.GetSubstructMatches(p)]
            if hits:
                vocab[name][i] = hits
        for frag, atomsets in ring_systems(m).items():
            vocab[f"ring: {frag}"][i] = atomsets
    print(f"  vocabulary: {len(vocab)} candidate substructures "
          f"({n_unparsed} SMILES unparsed and skipped)")
    keep = {k: v for k, v in vocab.items() if len(v) >= MIN_SUPPORT}
    print(f"    {len(keep)} appear in >= {MIN_SUPPORT} compounds and are kept")
    return keep


def occluded_smiles(smi, atom_idx):
    """Delete atoms and return canonical SMILES, or None if unusable."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    em = Chem.RWMol(m)
    for a in sorted(set(atom_idx), reverse=True):
        em.RemoveAtom(int(a))
    try:
        out = em.GetMol()
        Chem.SanitizeMol(out)
    except Exception:                                        # noqa: BLE001
        return None
    frags = Chem.GetMolFrags(out, asMols=True, sanitizeFrags=True)
    if len(frags) != 1:
        return None                     # occlusion split the molecule
    if frags[0].GetNumHeavyAtoms() < MIN_REMAIN:
        return None
    return Chem.MolToSmiles(frags[0])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    # REDRAW,. Occlusion is the expensive half and its output is a
    # complete record, so a figure change should not re-run three GAT models.
    # This reads results/xai_gat_occlusion.csv and redraws only, which also
    # guarantees the figures and the CSV can never disagree.
    ap.add_argument("--redraw", action="store_true",
                    help="redraw the figures from the existing occlusion CSV; "
                         "runs no model")
    args = ap.parse_args()

    if args.redraw:
        occ_path = os.path.join(RES_DIR, "xai_gat_occlusion.csv")
        if not os.path.exists(occ_path):
            sys.exit(f"STOP: --redraw needs {occ_path}, which does not exist.")
        figs = [p for p in targets() if p.endswith(".png")]
        clash = [p for p in figs if os.path.exists(p)]
        if clash:
            sys.exit("STOP: these figures already exist and this script never "
                     "overwrites. Move them aside first: "
                     + ", ".join(os.path.basename(p) for p in clash))
        import matplotlib
        matplotlib.use("Agg")
        occ = pd.read_csv(occ_path)
        print(f"  redraw from {os.path.basename(occ_path)}: {len(occ)} rows, "
              f"no model run")
        draw(occ)
        return 0

    clash = [p for p in targets() if os.path.exists(p)]
    if clash:
        sys.exit("STOP: these outputs already exist and this script never "
                 "overwrites. Move them aside or change TAG.\n  "
                 + "\n  ".join(os.path.basename(p) for p in clash))
    os.makedirs(FIG_DIR, exist_ok=True)

    C.banner("explainability :: GATv2 substructure contributions, by occlusion")
    import ablation_config as A
    A.set_arm("optuna_search")
    A.FEATURES["optuna_search"] = dict(C.SEARCH_FEATURES)
    A.features_banner()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from torch_geometric.loader import DataLoader as GeoLoader

    import axl_common
    axl_common.MASTER_CSV = C.RUN_MASTER_CSV
    from axl_common import get_split
    from axl_gat import build_graphs, scale_graphs, HybridGAT, graph_predict, edge_dim

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {dev}")

    ext = pd.read_csv(C.EXTERNAL_74_CSV)
    novel = pd.read_csv(C.NOVEL_44_CSV)

    rows = []
    for seed in SEEDS:
        wp = os.path.join(C.CKPT_DIR, f"xai_gat{TAG}_{REGIME}_{seed}.pt")
        if not os.path.exists(wp):
            sys.exit(f"STOP: {wp} is missing. Run 15_blend_sweep.py with "
                     f"--save-weights --only-regime {REGIME} --tag {TAG} first.")
        ck = torch.load(wp, map_location="cpu", weights_only=False)
        cfg, ed_saved = ck["cfg"], ck["edge_dim"]
        print(f"\n  seed {seed}: {os.path.basename(wp)} "
              f"(best epoch {ck['best_epoch']}, {cfg['hidden_dim']}/"
              f"{cfg['heads']}/{cfg['num_layers']})")

        axl_common.set_seed(seed)
        tr, va, te = get_split(REGIME, seed)
        full = pd.concat([tr, va], ignore_index=True)

        model = HybridGAT(ck["node_dim"], edge_dim(), cfg["hidden_dim"],
                          cfg["heads"], cfg["dropout"], cfg["num_layers"]).to(dev)
        model.load_state_dict(ck["model"], strict=True)
        model.eval()
        if edge_dim() != ed_saved:
            sys.exit(f"STOP: edge_dim {edge_dim()} now but {ed_saved} when the "
                     f"weights were saved; featurization has changed.")

        for which, df, col in (("test", te, "Isomeric_SMILES"),
                               ("ext73", ext, C.ISO_COL),
                               ("novel44", novel, C.ISO_COL)):
            smi = [str(s) for s in df[col]]
            vocab = build_vocabulary(smi)

            # Graphs are scaled against the training rows, exactly as the sweep
            # does, so the model sees the same input distribution it was fitted
            # under. The whole-molecule and occluded graphs are scaled together
            # in one call so they share one scaler.
            base_df = pd.DataFrame({"Isomeric_SMILES": smi, "pIC50": 0.0})
            jobs, keys = [], []
            for name, hits in vocab.items():
                for ci, atomsets in hits.items():
                    flat = sorted({a for s in atomsets for a in s})
                    occ = occluded_smiles(smi[ci], flat)
                    if occ is None:
                        continue
                    jobs.append(occ)
                    keys.append((name, ci))
            if not jobs:
                print(f"    {which}: no usable occlusions, skipped")
                continue
            occ_df = pd.DataFrame({"Isomeric_SMILES": jobs, "pIC50": 0.0})

            g_tr = build_graphs(full)
            g_base = build_graphs(base_df)
            g_occ = build_graphs(occ_df)
            if len(g_base) != len(base_df) or len(g_occ) != len(occ_df):
                sys.exit(f"STOP: {which}: build_graphs dropped rows "
                         f"({len(g_base)}/{len(base_df)} base, "
                         f"{len(g_occ)}/{len(occ_df)} occluded); indices would "
                         f"misalign.")
            _, gb, go = scale_graphs(g_tr, g_base, g_occ)

            p_base = graph_predict(model, GeoLoader(gb, batch_size=256))
            p_occ = graph_predict(model, GeoLoader(go, batch_size=256))
            n_skip = sum(len(h) for h in vocab.values()) - len(jobs)
            print(f"    {which}: {len(smi)} compounds, {len(vocab)} "
                  f"substructures, {len(jobs)} occlusions scored, "
                  f"{n_skip} skipped (disconnected or too small)")

            for (name, ci), po in zip(keys, p_occ):
                rows.append(dict(seed=seed, set=which, substructure=name,
                                 compound_index=ci, smiles=smi[ci],
                                 pred_whole=float(p_base[ci]),
                                 pred_occluded=float(po),
                                 delta=float(p_base[ci]) - float(po)))

    occ = pd.DataFrame(rows)
    fp = os.path.join(RES_DIR, "xai_gat_occlusion.csv")
    occ.to_csv(fp, index=False)
    print(f"\n    -> {os.path.basename(fp)}  ({len(occ)} rows)")

    # ---- per-substructure summary, per set --------------------------------
    summ = (occ.groupby(["set", "substructure"])
               .agg(n_compounds=("delta", "size"),
                    delta_mean=("delta", "mean"),
                    delta_sd=("delta", "std"),
                    delta_median=("delta", "median"))
               .reset_index())
    per_seed = (occ.groupby(["set", "substructure", "seed"])["delta"]
                   .mean().unstack("seed"))
    per_seed.columns = [f"delta_mean_seed{c}" for c in per_seed.columns]
    summ = summ.merge(per_seed.reset_index(), on=["set", "substructure"])
    summ = summ.sort_values(["set", "delta_mean"], ascending=[True, False])
    fp = os.path.join(RES_DIR, "xai_gat_substructure_summary.csv")
    summ.to_csv(fp, index=False)
    print(f"    -> {os.path.basename(fp)}")

    # ---- the stability check that licenses the figure ---------------------
    from itertools import combinations
    from scipy.stats import spearmanr
    arows = []
    for which in occ["set"].unique():
        sub = occ[occ["set"] == which]
        m = sub.groupby(["substructure", "seed"])["delta"].mean().unstack("seed")
        m = m.dropna()
        for a, b in combinations(SEEDS, 2):
            if a in m.columns and b in m.columns and len(m) > 2:
                arows.append(dict(set=which, pair=f"{a} vs {b}",
                                  n_substructures=len(m),
                                  spearman=round(float(
                                      spearmanr(m[a], m[b]).statistic), 4)))
    agree = pd.DataFrame(arows)
    fp = os.path.join(RES_DIR, "xai_gat_substructure_agreement.csv")
    agree.to_csv(fp, index=False)
    print(f"    -> {os.path.basename(fp)}")
    print("\n  CROSS-SEED AGREEMENT, which is what licenses the figure:")
    for _, r in agree.iterrows():
        print(f"    {r['set']:8s} {r['pair']}: Spearman {r['spearman']:+.4f} "
              f"over {r['n_substructures']} substructures")
    print("  Comparators on this project: E2 attention 0.44 to 0.68, E7 0.140,")
    print("  attention-pooling gate 0.045 to 0.066 (the least stable measured).")

    # ---- the figure: one row per substructure, one point per compound -----
    draw(occ)

    print("\n  READ THE AGREEMENT NUMBERS BEFORE QUOTING ANY ROW. A "
          "substructure whose\n  per-seed means disagree in SIGN is not a "
          "finding, it is noise.")
    return 0




def draw(occ):
    """Everything from the occlusion table to the figures. Split out of
    main()  so --redraw can reuse it without running a model,
    which also makes it impossible for the figures and the CSV to disagree.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from itertools import combinations
    from scipy.stats import spearmanr

    # Sign agreement per substructure: all three seeds must put the mean on the
    # same side of zero. A substructure that changes sign between seeds is not a
    # contribution, it is noise, and the figure says so rather than hiding it.
    sgn = (occ.groupby(["set", "substructure", "seed"])["delta"].mean()
              .unstack("seed"))
    stable = {}
    for (w, name), row in sgn.iterrows():
        v = row.dropna()
        stable[(w, name)] = bool(len(v) == len(SEEDS)
                                 and np.all(np.sign(v) == np.sign(v.iloc[0])))

    for which in ("test", "ext73", "novel44"):
        sub = occ[occ["set"] == which]
        if sub.empty:
            continue
        n_by = sub.groupby("substructure")["delta"].size()
        keep = n_by[n_by >= MIN_SCORED].index
        dropped = sorted(set(n_by.index) - set(keep))
        if dropped:
            print(f"    {which}: {len(dropped)} substructures below "
                  f"MIN_SCORED={MIN_SCORED} and NOT drawn: "
                  f"{', '.join(d[:22] for d in dropped[:6])}"
                  f"{' ...' if len(dropped) > 6 else ''}")
        sub = sub[sub["substructure"].isin(keep)]
        if sub.empty:
            print(f"    {which}: NO substructure reaches MIN_SCORED; no figure "
                  f"written. This is a result, not a failure: the set is too "
                  f"small or too chemically uniform for occlusion at this "
                  f"support level.")
            continue

        means = sub.groupby("substructure")["delta"].mean()
        order = list(means.reindex(
            means.abs().sort_values(ascending=False).head(TOP_N).index)
            .sort_values().index)
        n_unstable = sum(1 for n in order if not stable.get((which, n), False))

        fig, ax = plt.subplots(figsize=(12.5, 0.58 * len(order) + 3.4))
        rng = np.random.RandomState(0)
        for yi, name in enumerate(order):
            d = sub[sub["substructure"] == name]["delta"].to_numpy()
            ok = stable.get((which, name), False)
            ax.scatter(d, yi + rng.uniform(-0.16, 0.16, len(d)), s=9,
                       alpha=0.55 if ok else 0.30, linewidths=0,
                       c="#3b6ea5" if ok else "#999999")
            ax.plot([d.mean()], [yi], marker="|", ms=18,
                    c="#b3412c" if ok else "#999999", mew=2)
        ax.axvline(0, c="#888", lw=0.8, zorder=0)

        # LEGEND after we pointed out that the blue
        # and grey points were explained only in the title. A reader should not
        # have to parse a subtitle to learn what a colour means.
        from matplotlib.lines import Line2D
        ax.legend(handles=[
            Line2D([], [], marker="o", ls="none", ms=5, c="#3b6ea5",
                   label="compound; all 3 seeds agree on the sign"),
            Line2D([], [], marker="o", ls="none", ms=5, c="#999999",
                   label="compound; sign varies between seeds, no claim"),
            Line2D([], [], marker="|", ls="none", ms=12, mew=2, c="#b3412c",
                   label="mean over the compounds in that row"),
        ], loc="lower right", fontsize=FS_LEG, framealpha=0.94,
            borderpad=0.8, handletextpad=0.9, labelspacing=0.7)

        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(
            [f"{n[:42]}  (n={int(n_by[n])})"
             + ("" if stable.get((which, n), False) else "  [sign varies]")
             for n in order], fontsize=FS_TICK)
        ax.tick_params(axis="x", labelsize=FS_TICK)
        ax.set_xlabel("change in predicted pIC50 when the substructure is "
                      "occluded\n(right of zero = the model scores higher WITH "
                      "it present)", fontsize=FS_LABEL)
        ax.set_title(f"GATv2 branch, substructure contributions, {which}\n"
                     f"3 scaffold seeds pooled, n >= {MIN_SCORED} occlusions "
                     f"scored; replicate of the _384tuned configuration\n"
                     f"grey rows change sign between seeds and carry no claim "
                     f"({n_unstable} of {len(order)})", fontsize=FS_TITLE)
        ax.grid(axis="x", ls=":", lw=0.5, alpha=0.6)
        fig.tight_layout()
        fp = os.path.join(FIG_DIR, f"xai_gat_substructures_{which}.png")
        fig.savefig(fp, dpi=DPI)
        plt.close(fig)
        print(f"    -> {os.path.basename(fp)}  "
              f"({len(order)} rows, {n_unstable} sign-unstable)")



if __name__ == "__main__":
    sys.exit(main())
