"""
32_xai_gat_integrated_gradients.py  --  E3 on the model the paper reports.

  Run:  cd code/pretrain-finetune
        conda activate drug_discovery
        python -u 32_xai_gat_integrated_gradients.py

WHY THIS EXISTS. the project notes settled  that
**integrated gradients is the paper's PRIMARY explainability method**, with
fragment occlusion as the chemist-facing one. E3 was run on the paper-era
models; it had never been run on the reported configuration, so the paper's
stated primary method had no result on the model it reports. This closes that.

WHAT IT ANSWERS FIRST, BEFORE ANY ATTRIBUTION IS QUOTED. Per-atom attribution
on this model family is the least stable thing this project has measured: the
attention-pooling gate agreed at Spearman 0.045 and 0.066 across split models,
against E2 attention's 0.44 to 0.68 and E7's 0.140. **So the headline output of
this script is not the attributions, it is their cross-seed agreement.** If IG
lands near the gate's level, per-atom claims are unavailable on this model and
the chapter leads with occlusion (script 31) instead; that is a chapter-
structure decision, not a footnote.

METHOD. Integrated gradients over NODE features, straight-line path from a
zero-feature baseline to the molecule, 50 steps, Riemann trapezoid. Per-atom
attribution is the sum over that atom's feature dimensions. Edge features and
the descriptor block are held at their real values throughout, so this
attributes the graph's ATOMS and nothing else, which is what a per-atom claim
means.

THE COMPLETENESS CHECK IS NOT OPTIONAL. IG's axiom is that attributions sum to
f(input) - f(baseline). The relative gap is computed per molecule and reported;
a large gap means the path integral has not converged and the attributions are
not IG in any useful sense.

BASELINE RESERVATION, STATED BECAUSE IT IS A REAL LIMITATION. A zero node-feature
vector is not a molecule: the node features are one-hot atom types plus flags,
so the baseline is off-manifold. This is the standard IG choice and it is what
makes the completeness axiom hold, but "contribution relative to an impossible
molecule" is the honest reading, and it is one reason occlusion is easier to
defend to a chemist.

WHICH MODELS. The three scaffold replicates from
`15_blend_sweep.py --tag _384tuned_xai --only-regime scaffold --save-weights`.
They are replicates of the `_384tuned` configuration, not the original fit.

OUTPUTS, and nothing is overwritten.
  results/xai_ig_atoms.csv              per atom per molecule per seed
  results/xai_ig_stability.csv          per-molecule cross-seed agreement
  results/xai_ig_substructure_summary.csv
  figures/xai_ig_substructures_<set>.png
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

N_STEPS = 50            # Riemann steps along the baseline -> input path
MIN_SCORED = 15         # same support rule as script 31
TOP_N = 18
DPI = 300
FS_TICK, FS_LABEL, FS_TITLE, FS_LEG = 12, 13, 12.5, 11

FIG_DIR = os.path.join(C.HERE, "figures")
RES_DIR = C.RESULTS_DIR

# Same vocabulary as 31, so the two methods are comparable row for row.
GROUPS = {
    "carboxylic acid": "[CX3](=O)[OX2H1]", "primary amide": "[CX3](=O)[NX3H2]",
    "secondary amide": "[CX3](=O)[NX3H1][#6]",
    "tertiary amide": "[CX3](=O)[NX3]([#6])[#6]",
    "ester": "[CX3](=O)[OX2H0][#6]", "ketone": "[#6][CX3](=O)[#6]",
    "sulfonamide": "[SX4](=O)(=O)[NX3]", "nitro": "[NX3+](=O)[O-]",
    "nitrile": "[NX1]#[CX2]", "primary amine": "[NX3;H2;!$(N[!#6]);!$(N=*)]",
    "aromatic N": "[n]", "hydroxyl": "[OX2H][#6]", "ether": "[OD2]([#6])[#6]",
    "thioamide/thione": "[CX3](=S)", "halogen F": "[F]", "halogen Cl": "[Cl]",
    "halogen Br": "[Br]", "halogen I": "[I]",
    "trifluoromethyl": "[CX4]([F])([F])[F]",
    "hydrazone C=N-N": "[CX3]=[NX2][NX3]", "triazole": "c1nnc[nH0]1",
    "urea": "[NX3][CX3](=O)[NX3]",
}


def targets():
    return [os.path.join(RES_DIR, f) for f in
            ("xai_ig_atoms.csv", "xai_ig_stability.csv",
             "xai_ig_substructure_summary.csv")] + \
           [os.path.join(FIG_DIR, f"xai_ig_substructures_{w}.png")
            for w in ("test", "ext73", "novel44")]


def integrated_gradients(model, graph, dev, torch, steps=N_STEPS):
    """Per-atom IG for one molecule. Returns (atom_attr, completeness_gap).

    The 50 path points are evaluated as ONE batch, which is both faster and
    exactly equivalent: the model is in eval mode, so BatchNorm uses running
    statistics and molecules in a batch do not interact.
    """
    from torch_geometric.data import Batch

    x0 = graph.x.clone().float()
    n_atoms = x0.shape[0]
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=dev)

    copies = []
    for a in alphas:
        g = graph.clone()
        g.x = (x0.to(dev) * a).detach()
        copies.append(g)
    batch = Batch.from_data_list(copies).to(dev)
    batch.x.requires_grad_(True)

    out = model(batch)
    out.sum().backward()
    grads = batch.x.grad.detach().view(steps, n_atoms, -1)      # steps x N x F

    # average gradient along the path, times (input - baseline); baseline is 0
    avg_grad = grads.mean(dim=0)                                # N x F
    attr = (avg_grad * x0.to(dev)).sum(dim=1)                   # per atom

    # completeness: sum(attr) should equal f(x) - f(0)
    with torch.no_grad():
        g_in = graph.clone(); g_in.x = x0.to(dev)
        g_zero = graph.clone(); g_zero.x = torch.zeros_like(x0).to(dev)
        f_in = float(model(Batch.from_data_list([g_in]).to(dev)).item())
        f_zero = float(model(Batch.from_data_list([g_zero]).to(dev)).item())
    total = float(attr.sum().item())
    denom = abs(f_in - f_zero)
    gap = abs(total - (f_in - f_zero)) / denom if denom > 1e-8 else float("nan")
    return attr.detach().cpu().numpy(), gap, f_in


def substructure_atoms(smiles_list):
    """name -> {compound index: set of atom indices}. Same rule as script 31."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    patts = {k: Chem.MolFromSmarts(v) for k, v in GROUPS.items()}
    vocab = defaultdict(dict)
    for i, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        for name, p in patts.items():
            hits = {a for h in m.GetSubstructMatches(p) for a in h}
            if hits:
                vocab[name][i] = hits
        ri = m.GetRingInfo()
        seen = set()
        for ring in ri.AtomRings():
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
            frag = Chem.MolFragmentToSmiles(m, atomsToUse=list(sysatoms),
                                            canonical=True)
            if frag:
                vocab[f"ring: {frag}"].setdefault(i, set()).update(sysatoms)
    return vocab


def main():
    clash = [p for p in targets() if os.path.exists(p)]
    if clash:
        sys.exit("STOP: these outputs already exist and this script never "
                 "overwrites. Move them aside first: "
                 + ", ".join(os.path.basename(p) for p in clash))
    os.makedirs(FIG_DIR, exist_ok=True)

    C.banner("explainability :: E3 integrated gradients on the reported model")
    import ablation_config as A
    A.set_arm("optuna_search")
    A.FEATURES["optuna_search"] = dict(C.SEARCH_FEATURES)
    A.features_banner()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    import axl_common
    axl_common.MASTER_CSV = C.RUN_MASTER_CSV
    from axl_common import get_split
    from axl_gat import build_graphs, scale_graphs, HybridGAT, edge_dim

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {dev} | {N_STEPS} IG steps, zero node-feature baseline")

    ext = pd.read_csv(C.EXTERNAL_74_CSV)
    novel = pd.read_csv(C.NOVEL_44_CSV)

    rows, gaps = [], []
    for seed in SEEDS:
        wp = os.path.join(C.CKPT_DIR, f"xai_gat{TAG}_{REGIME}_{seed}.pt")
        if not os.path.exists(wp):
            sys.exit(f"STOP: {wp} is missing.")
        ck = torch.load(wp, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        print(f"\n  seed {seed}: {os.path.basename(wp)}")

        axl_common.set_seed(seed)
        tr, va, te = get_split(REGIME, seed)
        full = pd.concat([tr, va], ignore_index=True)

        model = HybridGAT(ck["node_dim"], edge_dim(), cfg["hidden_dim"],
                          cfg["heads"], cfg["dropout"], cfg["num_layers"]).to(dev)
        model.load_state_dict(ck["model"], strict=True)
        model.eval()

        for which, df, col in (("test", te, "Isomeric_SMILES"),
                               ("ext73", ext, C.ISO_COL),
                               ("novel44", novel, C.ISO_COL)):
            smi = [str(s) for s in df[col]]
            base = pd.DataFrame({"Isomeric_SMILES": smi, "pIC50": 0.0})
            g_tr = build_graphs(full)
            g_set = build_graphs(base)
            if len(g_set) != len(base):
                sys.exit(f"STOP: {which}: build_graphs dropped rows.")
            _, gs = scale_graphs(g_tr, g_set)

            for ci, g in enumerate(gs):
                attr, gap, pred = integrated_gradients(model, g, dev, torch)
                gaps.append(dict(seed=seed, set=which, compound_index=ci,
                                 completeness_gap=gap, pred=pred))
                for ai, v in enumerate(attr):
                    rows.append(dict(seed=seed, set=which, compound_index=ci,
                                     atom_index=ai, attribution=float(v)))
            print(f"    {which}: {len(gs)} molecules attributed")

    atoms = pd.DataFrame(rows)
    atoms.to_csv(os.path.join(RES_DIR, "xai_ig_atoms.csv"), index=False)
    gapdf = pd.DataFrame(gaps)
    print(f"\n    -> xai_ig_atoms.csv ({len(atoms)} atom rows)")

    print("\n  COMPLETENESS, |sum(attr) - (f(x)-f(0))| / |f(x)-f(0)|:")
    for which in ("test", "ext73", "novel44"):
        g = gapdf[gapdf["set"] == which]["completeness_gap"].dropna()
        print(f"    {which:8s} median {g.median():.4f}  90th pct "
              f"{g.quantile(0.90):.4f}  max {g.max():.4f}")
    print("  A median far above ~0.05 means the path integral has not "
          "converged and\n  these are not usable integrated gradients.")

    # ---- THE DECIDING NUMBER: cross-seed per-atom agreement ---------------
    from itertools import combinations
    from scipy.stats import spearmanr
    srows = []
    piv = atoms.pivot_table(index=["set", "compound_index", "atom_index"],
                            columns="seed", values="attribution")
    for which in ("test", "ext73", "novel44"):
        sub = piv.loc[which]
        for a, b in combinations(SEEDS, 2):
            per_mol = []
            for ci, grp in sub.groupby(level="compound_index"):
                if len(grp) < 3:
                    continue
                r = spearmanr(grp[a], grp[b]).statistic
                if not np.isnan(r):
                    per_mol.append(r)
            if per_mol:
                srows.append(dict(set=which, pair=f"{a} vs {b}",
                                  n_molecules=len(per_mol),
                                  mean_spearman=round(float(np.mean(per_mol)), 4),
                                  median_spearman=round(float(np.median(per_mol)), 4),
                                  frac_above_0p5=round(
                                      float(np.mean(np.array(per_mol) > 0.5)), 3)))
    stab = pd.DataFrame(srows)
    stab.to_csv(os.path.join(RES_DIR, "xai_ig_stability.csv"), index=False)
    print("\n  PER-ATOM CROSS-SEED AGREEMENT, per molecule, then averaged:")
    for _, r in stab.iterrows():
        print(f"    {r['set']:8s} {r['pair']}: mean Spearman "
              f"{r['mean_spearman']:+.4f}, median {r['median_spearman']:+.4f}, "
              f"{r['frac_above_0p5']:.0%} of molecules above 0.5")
    print("  Comparators: E2 attention 0.44 to 0.68, E7 0.140, "
          "attention-pooling gate 0.045 to 0.066.")

    # ---- aggregate to substructures, for a figure comparable to script 31 --
    agg = []
    for seed in SEEDS:
        axl_common.set_seed(seed)
        tr, va, te = get_split(REGIME, seed)
        for which, df, col in (("test", te, "Isomeric_SMILES"),
                               ("ext73", ext, C.ISO_COL),
                               ("novel44", novel, C.ISO_COL)):
            smi = [str(s) for s in df[col]]
            vocab = substructure_atoms(smi)
            sub = atoms[(atoms["set"] == which) & (atoms["seed"] == seed)]
            lut = {(int(r.compound_index), int(r.atom_index)): r.attribution
                   for r in sub.itertuples()}
            for name, hits in vocab.items():
                for ci, aset in hits.items():
                    vals = [lut.get((ci, a)) for a in aset]
                    vals = [v for v in vals if v is not None]
                    if vals:
                        agg.append(dict(seed=seed, set=which, substructure=name,
                                        compound_index=ci,
                                        attribution=float(np.sum(vals))))
    agg = pd.DataFrame(agg)
    summ = (agg.groupby(["set", "substructure"])
               .agg(n_compounds=("attribution", "size"),
                    attr_mean=("attribution", "mean"),
                    attr_sd=("attribution", "std")).reset_index())
    per_seed = (agg.groupby(["set", "substructure", "seed"])["attribution"]
                   .mean().unstack("seed"))
    per_seed.columns = [f"attr_mean_seed{c}" for c in per_seed.columns]
    summ = summ.merge(per_seed.reset_index(), on=["set", "substructure"])
    summ.to_csv(os.path.join(RES_DIR, "xai_ig_substructure_summary.csv"),
                index=False)
    print("\n    -> xai_ig_substructure_summary.csv")

    sgn = (agg.groupby(["set", "substructure", "seed"])["attribution"].mean()
              .unstack("seed"))
    stable = {}
    for (w, name), row in sgn.iterrows():
        v = row.dropna()
        stable[(w, name)] = bool(len(v) == len(SEEDS)
                                 and np.all(np.sign(v) == np.sign(v.iloc[0])))

    from matplotlib.lines import Line2D
    for which in ("test", "ext73", "novel44"):
        sub = agg[agg["set"] == which]
        if sub.empty:
            continue
        n_by = sub.groupby("substructure")["attribution"].size() / len(SEEDS)
        keep = n_by[n_by >= MIN_SCORED].index
        sub = sub[sub["substructure"].isin(keep)]
        if sub.empty:
            print(f"    {which}: nothing reaches MIN_SCORED; no figure")
            continue
        means = sub.groupby("substructure")["attribution"].mean()
        order = list(means.reindex(
            means.abs().sort_values(ascending=False).head(TOP_N).index)
            .sort_values().index)
        n_unstable = sum(1 for n in order if not stable.get((which, n), False))

        fig, ax = plt.subplots(figsize=(12.5, 0.58 * len(order) + 3.4))
        rng = np.random.RandomState(0)
        for yi, name in enumerate(order):
            d = sub[sub["substructure"] == name]["attribution"].to_numpy()
            ok = stable.get((which, name), False)
            ax.scatter(d, yi + rng.uniform(-0.16, 0.16, len(d)), s=9,
                       alpha=0.55 if ok else 0.30, linewidths=0,
                       c="#3b6ea5" if ok else "#999999")
            ax.plot([d.mean()], [yi], marker="|", ms=18,
                    c="#b3412c" if ok else "#999999", mew=2)
        ax.axvline(0, c="#888", lw=0.8, zorder=0)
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
        ax.set_xlabel("summed integrated-gradient attribution over the "
                      "substructure's atoms\n(right of zero = raises the "
                      "predicted pIC50)", fontsize=FS_LABEL)
        ax.set_title(f"GATv2 branch, integrated gradients by substructure, "
                     f"{which}\n3 scaffold seeds pooled; replicate of the "
                     f"_384tuned configuration\ngrey rows change sign between "
                     f"seeds and carry no claim ({n_unstable} of {len(order)})",
                     fontsize=FS_TITLE)
        ax.grid(axis="x", ls=":", lw=0.5, alpha=0.6)
        fig.tight_layout()
        fp = os.path.join(FIG_DIR, f"xai_ig_substructures_{which}.png")
        fig.savefig(fp, dpi=DPI)
        plt.close(fig)
        print(f"    -> {os.path.basename(fp)}  ({len(order)} rows, "
              f"{n_unstable} sign-unstable)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
