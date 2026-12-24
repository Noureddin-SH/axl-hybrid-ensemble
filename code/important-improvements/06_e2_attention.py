"""
06_e2_attention.py  --  explainability arm E2: per-head, per-layer attention
                        from the cached GATv2, on the four case studies


WHY E2 EARNS ITS PLACE
----------------------
The conference paper asserts that the GAT's attention mechanism "weights
neighboring atoms during message passing to focus on pharmacologically relevant
substructures" and never shows it. This is that evidence.

WHAT IS COMPUTED
----------------
The six cached final GATs are re-run with `return_attention_weights=True` on
every layer. Nothing is trained: `phase5_gat_final_{regime}_seed{seed}.pt` in
`code/tam-chemberta/cache/` IS the model, read-only.

Per-edge alphas are aggregated onto atoms two ways, because "attention on an
atom" is ambiguous and one of the two readings is vacuous:

  attn_paid_to[a]  sum of alpha over every edge whose SOURCE is atom a, i.e.
                   how much mass the rest of the molecule directs at a.
                   Normalized by atom count so it sums to 1 and molecules of
                   different size compare. THIS is "where the model looks".
  self_attn[a]     alpha on a's own self-loop: how much a attends to itself.

  The other reading, attention RECEIVED by a target, is not computed: alpha is
  a softmax over each target's incoming edges, so it is 1.0 for every atom by
  construction and says nothing.

`GATv2Conv` ADDS SELF-LOOPS. The returned edge index is longer than the
molecule's bond list and every atom carries one self-edge; that is why
`self_attn` is separable at all, and why atom counts are taken from the
molecule rather than from the alpha tensor.

REPORTED PER HEAD AND PER LAYER, NEVER AS ONE AVERAGED HEATMAP. Eight heads
over three layers is 24 maps per molecule per model, and averaging them hides
whatever head specialization exists, which is itself the result.

HEAD INDICES ARE NOT COMPARABLE ACROSS SEEDS. Three independently trained
models have no reason to put the same behaviour in head 3; heads are
permutation-symmetric. So per-head numbers are reported WITHIN one model, and
anything aggregated over the three seeds is aggregated at LAYER level, over
head-averaged attention, which is permutation invariant. Getting this wrong
would produce a "seeds disagree" finding that is an artefact of head labelling.

WHAT THIS ARM DOES NOT ESTABLISH, AND THE CHAPTER MUST SAY SO
-------------------------------------------------------------
Attention is a within-layer weighting, not an attribution to the output. With
three layers and residual connections, layer 3's alphas are computed over
representations that have already mixed the whole neighbourhood, so no single
layer's alphas are "the explanation". There is also a known critique in the NLP
literature arguing attention weights are not faithful explanations; those papers
have NOT been read, so this script does not cite them. The honest framing is
that attention shows where the model looks and E3 shows what changes the
prediction.

  Run:  cd code/important-improvements && python -u 06_e2_attention.py
        (GPU if present, minutes; no training)

Outputs (results/ and figures/):
  e2_attention_atoms_pIC50.csv      per molecule, model, layer, head, atom
  e2_attention_layer_seed_pIC50.csv layer-level attention, mean/std over seeds
  e2_head_specialisation_pIC50.csv  per layer, how different the 8 heads are
  e2_attention_pIC50.md             the case studies and what the maps show
  figures/e2_heads_<mol>_<regime>.png    3 layers x 8 heads, one model
  figures/e2_layers_<mol>_<regime>.png   layer level, mean over the 3 seeds
"""
import os
import io

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D
from matplotlib.colors import LinearSegmentedColormap

# White below the midpoint: see _draw. Zero attention must render as a blank
# page, not as the middle of a colour ramp.
_ATTN_CMAP = LinearSegmentedColormap.from_list("attn_half", [
    (0.00, "#ffffff"), (0.50, "#ffffff"), (0.65, "#ffeda0"),
    (0.80, "#feb24c"), (0.90, "#f03b20"), (1.00, "#bd0026")])

import tam_config as C

# tam_config first: it sets CUBLAS_WORKSPACE_CONFIG before torch initializes.
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader as GeoLoader

import axl_common
from axl_common import get_split, REGIMES, SEEDS
from axl_gat import (HybridGAT, build_graphs, scale_graphs, smiles_to_graph,
                     GAT_OPTUNA, EDGE_DIM, device)

# Trap 1: MASTER_CSV must be set ON THE MODULE, not as a local name here.
axl_common.MASTER_CSV = C.MASTER_CSV

RDLogger.DisableLog("rdApp.*")

FIG_SEED = 42                 # which single model the per-head grids come from
OXINDOLE_SMARTS = "O=C1Nc2ccccc2C1"     # verbatim from
# code/data-collection/chemotype_name_collisions.py:67. The master holds 9,
# 77.8% active, median pIC50 7.700.
OXINDOLE_EXPECTED = 9

RECORDED_RANKING = os.path.join("..", "novel-compound-scoring", "results",
                                "novel_ranking_pIC50_br.csv")

OUT_ATOMS = os.path.join(C.RESULTS_DIR, C.tracked("e2_attention_atoms.csv"))
OUT_LAYER = os.path.join(C.RESULTS_DIR, C.tracked("e2_attention_layer_seed.csv"))
OUT_HEADS = os.path.join(C.RESULTS_DIR, C.tracked("e2_head_specialisation.csv"))
OUT_MD = os.path.join(C.RESULTS_DIR, C.tracked("e2_attention.md"))


# --------------------------------------------------------------------------- #
#  Case studies
# --------------------------------------------------------------------------- #
def pick_case_studies():
    """Resolve the four case studies of the project notes to molecules.

    Three come from the novel set and one from the master. The B-series pairing
    is resolved against the recorded ranking rather than chosen by eye, so the
    comparison is precursor against the BEST-ranked designed product, which is
    the hardest version of the question.
    """
    print("\n--- case studies " + "-" * 60)
    nv = pd.read_csv(C.novel_source(), encoding="utf-8-sig")
    lab2smi = dict(zip(nv[C.NOVEL_LABEL_COL].astype(str),
                       nv[C.NOVEL_ISO_COL].astype(str)))

    best_b = None
    if os.path.exists(RECORDED_RANKING):
        rk = pd.read_csv(RECORDED_RANKING)
        bs = rk[rk["series"] == "B"].sort_values("rank")
        if len(bs):
            best_b = str(bs.iloc[0]["compound"])
            print(f"  best-ranked designed B compound: {best_b} "
                  f"(consensus rank {int(bs.iloc[0]['rank'])} of 44)")
    if best_b is None:
        best_b = "B1"
        print("  recorded ranking absent; falling back to B1")

    cases = []
    for label, why in [
        ("Br-8", "one atom from Br-9 (Cl against F); docking separates them"),
        ("Br-9", "one atom from Br-8 (F against Cl); docking separates them"),
        ("Br-1", "smallest compound, ranked 29 of 44, top tier by docking"),
        ("Start 0 (B-series)", "the acyl-hydrazide precursor the B series is made from"),
        (best_b, "the best-ranked designed B compound, against its precursor"),
    ]:
        assert label in lab2smi, f"{label!r} not in {C.NOVEL_CSV}"
        cases.append(dict(name=label, smiles=lab2smi[label], source="novel",
                          why=why))

    # The positive control: the most potent oxindole in the master.
    master = axl_common._load_master()
    patt = Chem.MolFromSmarts(OXINDOLE_SMARTS)
    hit = []
    for i, smi in enumerate(master["Isomeric_SMILES"]):
        m = Chem.MolFromSmiles(str(smi))
        if m is not None and m.HasSubstructMatch(patt):
            hit.append(i)
    C.log_count("master rows matching the oxindole core", len(master), len(hit))
    assert len(hit) == OXINDOLE_EXPECTED, (
        f"the oxindole core matches {len(hit)} master rows, not the "
        f"{OXINDOLE_EXPECTED} recorded the project notes. The "
        f"substructure definition or the master has changed; resolve before "
        f"using this compound as a positive control.")
    sub = master.iloc[hit]
    top = sub.loc[sub["pIC50"].idxmax()]
    print(f"  oxindole positive control: pIC50 {top['pIC50']:.3f} "
          f"(subset median {sub['pIC50'].median():.3f}, "
          f"{100 * (sub['pIC50'] >= 7.0).mean():.1f}% active)")
    cases.append(dict(name="oxindole-control", smiles=str(top["Isomeric_SMILES"]),
                      source="master",
                      why=f"most potent of the 9 master oxindoles, "
                          f"pIC50 {top['pIC50']:.3f}; the in-domain control"))

    for c in cases:
        m = Chem.MolFromSmiles(c["smiles"])
        assert m is not None, f"unparseable case-study SMILES for {c['name']}"
        c["n_atoms"] = m.GetNumAtoms()
        print(f"    {c['name']:22s} {c['n_atoms']:3d} atoms   {c['why']}")
    return cases


# --------------------------------------------------------------------------- #
#  Instrumented forward
# --------------------------------------------------------------------------- #
def forward_with_attention(model, data):
    """`HybridGAT._body` re-implemented to return each layer's alphas.

    Copied line for line from `axl_gat.HybridGAT._body` rather than imported,
    because the helpers in this folder are byte-identical copies of
    `code/training/` and are not edited. If that method ever changes, this
    must change with it; the assertion on layer count is the tripwire.

    `model.eval()` is mandatory and is asserted: the head carries BatchNorm and
    dropout, and attention computed in train mode is attention of a different
    function.
    """
    assert not model.training, "model must be in eval() mode"
    assert len(model.gat_layers) == GAT_OPTUNA["num_layers"], (
        f"{len(model.gat_layers)} GAT layers against the configured "
        f"{GAT_OPTUNA['num_layers']}; _body may have changed")

    x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
    batch = data.batch
    glob = data.global_features.squeeze(1)
    alphas = []

    out, (ei0, a0) = model.gat_layers[0](x, edge_index, edge_attr=edge_attr,
                                         return_attention_weights=True)
    alphas.append((ei0, a0))
    x = F.elu(out)
    x = F.dropout(x, p=model.dropout_rate, training=model.training)
    for i in range(1, model.num_layers):
        res = x
        out, (eii, ai) = model.gat_layers[i](x, edge_index, edge_attr=edge_attr,
                                             return_attention_weights=True)
        alphas.append((eii, ai))
        x = F.elu(out)
        if i < model.num_layers - 1:
            x = F.dropout(x, p=model.dropout_rate, training=model.training)
        x = x + res
    from torch_geometric.nn import global_mean_pool, global_max_pool
    h = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch), glob],
                  dim=1)
    h = F.relu(model.bn1(model.fc1(h)))
    h = F.dropout(h, p=model.dropout_rate, training=model.training)
    h = F.relu(model.bn2(model.fc2(h)))
    pred = model.fc3(h).view(-1)
    return pred, alphas


def aggregate(edge_index, alpha, n_atoms):
    """Per-edge alphas -> (attn_paid_to [n_atoms, heads], self_attn [n_atoms, heads]).

    `attn_paid_to[a]` sums alpha over every edge whose SOURCE is a, which is the
    mass the rest of the graph directs at a, then normalizes by the atom count
    so the vector sums to 1 and molecules of different size compare. The
    softmax is over each TARGET's incoming edges, so the target-side sum is 1.0
    for every atom and carries no information; it is not computed.
    """
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()
    a = alpha.detach().cpu().numpy()
    heads = a.shape[1]
    paid = np.zeros((n_atoms, heads))
    selfa = np.zeros((n_atoms, heads))
    for e in range(len(src)):
        s, d = int(src[e]), int(dst[e])
        if s < n_atoms:
            paid[s] += a[e]
            if s == d:
                selfa[s] = a[e]
    paid = paid / n_atoms                      # sums to 1 across atoms per head
    return paid, selfa


# --------------------------------------------------------------------------- #
#  Figures
# --------------------------------------------------------------------------- #
def _draw(mol, weights, size=(320, 280), title=""):
    """Molecule with a contour map of `weights` over the atoms, as an RGB array.

    `SimilarityMaps` rather than atom highlights: highlight circles cover the
    structure, and two of the three supervisors read the structure. The
    colormap has a WHITE lower half, and that is not decoration:
    `SimilarityMaps` maps -max..+max onto the colormap, so zero lands at the
    midpoint. Attention is non-negative, so the lower half can never be
    reached; a standard sequential map puts its mid colour at zero and floods
    the page. `scale=-1` lets RDKit normalize by the largest weight, so each
    panel is scaled to its own maximum and panels are comparable in SHAPE, not
    in absolute level. The absolute levels are in the CSV and the bar panel.
    """
    from rdkit.Chem.Draw import SimilarityMaps
    w = [float(x) for x in np.asarray(weights, dtype=float)]
    d = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    o = d.drawOptions()
    o.addAtomIndices = False
    o.legendFontSize = 14
    SimilarityMaps.GetSimilarityMapFromWeights(mol, w, draw2d=d,
                                               colorMap=_ATTN_CMAP,
                                               contourLines=5)
    d.FinishDrawing()
    return plt.imread(io.BytesIO(d.GetDrawingText()), format="png")


def head_grid(mol, paid_by_layer, name, regime, seed, pred):
    """3 layers x 8 heads for ONE model. Head indices are model-specific."""
    n_layers = len(paid_by_layer)
    n_heads = paid_by_layer[0].shape[1]
    fig, axes = plt.subplots(n_layers, n_heads,
                             figsize=(2.0 * n_heads, 2.1 * n_layers))
    for li in range(n_layers):
        for h in range(n_heads):
            ax = axes[li, h]
            ax.imshow(_draw(mol, paid_by_layer[li][:, h], size=(260, 220)))
            ax.set_xticks([]); ax.set_yticks([])
            if li == 0:
                ax.set_title(f"head {h}", fontsize=9)
            if h == 0:
                ax.set_ylabel(f"layer {li + 1}", fontsize=10)
    fig.suptitle(f"{name}  |  attention paid to each atom  |  {regime} split, "
                 f"seed {seed}  |  predicted pIC50 {pred:.2f}\n"
                 f"Head indices are specific to this model: heads are "
                 f"permutation-symmetric and do not correspond across seeds.",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = os.path.join(C.FIG_DIR, f"e2_heads_{_slug(name)}_{regime}.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def layer_figure(mol, mean_by_layer, std_by_layer, name, regime, n_seeds):
    """Layer-level, head-averaged, mean over seeds. Permutation invariant."""
    n_layers = len(mean_by_layer)
    fig, axes = plt.subplots(1, n_layers + 1, figsize=(3.1 * (n_layers + 1), 3.4))
    for li in range(n_layers):
        ax = axes[li]
        ax.imshow(_draw(mol, mean_by_layer[li], size=(320, 280)))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"layer {li + 1}", fontsize=11)
    ax = axes[-1]
    idx = np.arange(mol.GetNumAtoms())
    syms = [mol.GetAtomWithIdx(int(i)).GetSymbol() for i in idx]
    top = np.argsort(mean_by_layer[-1])[::-1][:12]
    ax.barh([f"{syms[i]}{i}" for i in top[::-1]],
            [mean_by_layer[-1][i] for i in top[::-1]],
            xerr=[std_by_layer[-1][i] for i in top[::-1]],
            color="#1f77b4", ecolor="#888")
    ax.set_xlabel("attention paid to atom, layer 3")
    ax.set_title(f"top 12, mean +/- std over {n_seeds} seeds", fontsize=10)
    fig.suptitle(f"{name}  |  head-averaged attention  |  {regime} split, "
                 f"mean over {n_seeds} seeds", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    p = os.path.join(C.FIG_DIR, f"e2_layers_{_slug(name)}_{regime}.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def compare_pairs(cases, ld, ad):
    """The pair comparisons the case studies exist for.

    Br-8 against Br-9 is the arm's headline: one atom apart, and the question
    is whether the GAT's attention can tell them apart at all. The precursor
    against its designed product is the other: the model ranks a synthetic
    starting material above the compound made from it, and this asks what the
    graph branch is keying on when it does.

    Atom-map correlation is only computed for a pair whose atom indices
    correspond. Both members are written in the same SMILES atom order, so
    RDKit numbers them alike, but that is CHECKED rather than assumed: the
    symbol sequences must agree at every position but the substitution. A pair
    of different sizes gets predictions only, and says so.
    """
    print("\n--- pair comparisons " + "-" * 56)
    from rdkit import Chem
    smi = {c["name"]: c["smiles"] for c in cases}
    names = set(smi)
    pairs = [(a, b) for a, b in [
        ("Br-8", "Br-9"),
        ("Start 0 (B-series)", next((c["name"] for c in cases
                                     if c["name"].startswith("B")
                                     and not c["name"].startswith("Br")
                                     and not c["name"].startswith("Start")),
                                    None)),
    ] if a in names and b in names]

    rows = []
    for a, b in pairs:
        ma, mb = Chem.MolFromSmiles(smi[a]), Chem.MolFromSmiles(smi[b])
        sa = [at.GetSymbol() for at in ma.GetAtoms()]
        sb = [at.GetSymbol() for at in mb.GetAtoms()]
        aligned = len(sa) == len(sb)
        n_diff = (sum(1 for x, y in zip(sa, sb) if x != y) if aligned else None)
        pa = float(ad[ad["molecule"] == a]["prediction"].mean())
        pb = float(ad[ad["molecule"] == b]["prediction"].mean())
        print(f"  {a} against {b}: {len(sa)} and {len(sb)} atoms, "
              f"{'aligned' if aligned else 'DIFFERENT SIZES, no atom map'}"
              + (f", {n_diff} position(s) differ" if aligned else ""))
        print(f"    mean prediction over the 6 models: "
              f"{pa:.3f} against {pb:.3f}   (delta {pa - pb:+.3f} pIC50)")
        for regime in sorted(ld["regime"].unique()):
            for layer in sorted(ld["layer"].unique()):
                r = dict(compound_a=a, compound_b=b, regime=regime, layer=layer,
                         n_atoms_a=len(sa), n_atoms_b=len(sb),
                         atom_indices_aligned=aligned,
                         n_symbol_positions_differing=n_diff,
                         pred_a=pa, pred_b=pb, pred_delta=pa - pb,
                         attn_corr=np.nan)
                if aligned:
                    xa = ld[(ld.molecule == a) & (ld.regime == regime)
                            & (ld.layer == layer)].sort_values("atom_idx")
                    xb = ld[(ld.molecule == b) & (ld.regime == regime)
                            & (ld.layer == layer)].sort_values("atom_idx")
                    if len(xa) == len(xb) == len(sa):
                        r["attn_corr"] = float(np.corrcoef(
                            xa["attn_mean"].to_numpy(),
                            xb["attn_mean"].to_numpy())[0, 1])
                rows.append(r)
                if aligned and layer == max(ld["layer"]):
                    print(f"    {regime:9s} layer {layer} attention "
                          f"correlation {r['attn_corr']:.3f}")
    out = pd.DataFrame(rows)
    p = os.path.join(C.RESULTS_DIR, C.tracked("e2_pair_comparison.csv"))
    out.to_csv(p, index=False)
    print(f"  wrote {p}")
    return out



def _slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main():
    print("=" * 78)
    print("  E2: per-head, per-layer attention from the cached GATv2")
    print("=" * 78)
    C.assert_same_master()
    print(f"  device = {device}")
    cases = pick_case_studies()

    case_mols = {c["name"]: Chem.MolFromSmiles(c["smiles"]) for c in cases}
    atom_rows, head_rows = [], []
    # (regime, name) -> list over seeds of [n_layers][n_atoms] head-averaged
    layer_store = {}
    figs = []

    for regime in REGIMES:
        for seed in SEEDS:
            print(f"\n--- {regime} seed {seed} " + "-" * 50)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)
            C.log_count("train+val pool", len(tr) + len(va), len(full))

            # The final GAT was fitted on `full` alone and scale_graphs fits its
            # scaler on the first argument only, so rebuilding `full` here
            # reproduces exactly the scaler the checkpoint was trained under.
            full_g = build_graphs(full)
            assert len(full_g) == len(full), (
                f"build_graphs returned {len(full_g)} graphs for {len(full)} "
                f"rows; trap 8")

            case_g = []
            for c in cases:
                g = smiles_to_graph(c["smiles"], 0.0)
                assert g is not None, f"graph build failed for {c['name']}"
                case_g.append(g)
            _, case_s = scale_graphs(full_g, case_g)

            ck_path = C.model_cache(f"phase5_gat_final_{regime}_seed{seed}.pt")
            ck = torch.load(ck_path, map_location=device, weights_only=False)
            ndim = full_g[0].num_node_features
            assert ck["ndim"] == ndim, f"{ck['ndim']} against {ndim}"
            assert ck["config"] == GAT_OPTUNA, "checkpoint config differs"
            assert ck["regime"] == regime and ck["seed"] == seed
            model = HybridGAT(ndim, EDGE_DIM, GAT_OPTUNA["hidden_dim"],
                              GAT_OPTUNA["heads"], GAT_OPTUNA["dropout_rate"],
                              GAT_OPTUNA["num_layers"]).to(device)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            print(f"  loaded {os.path.basename(ck_path)} "
                  f"(trained {ck['median_epochs']} epochs), nothing retrained")

            loader = GeoLoader(case_s, batch_size=1, shuffle=False)
            with torch.no_grad():
                for c, data in zip(cases, loader):
                    data = data.to(device)
                    pred, alphas = forward_with_attention(model, data)
                    pred = float(pred.item())
                    mol = case_mols[c["name"]]
                    n_atoms = mol.GetNumAtoms()
                    assert int(data.x.shape[0]) == n_atoms, (
                        f"{c['name']}: graph has {int(data.x.shape[0])} nodes "
                        f"against {n_atoms} RDKit atoms; the atom mapping the "
                        f"figures rely on would be wrong")

                    paid_by_layer = []
                    for li, (ei, a) in enumerate(alphas, start=1):
                        paid, selfa = aggregate(ei, a, n_atoms)
                        paid_by_layer.append(paid)
                        for ai in range(n_atoms):
                            at = mol.GetAtomWithIdx(ai)
                            for h in range(paid.shape[1]):
                                atom_rows.append(dict(
                                    molecule=c["name"], source=c["source"],
                                    regime=regime, seed=seed, layer=li, head=h,
                                    atom_idx=ai, symbol=at.GetSymbol(),
                                    aromatic=bool(at.GetIsAromatic()),
                                    in_ring=bool(at.IsInRing()),
                                    attn_paid_to=float(paid[ai, h]),
                                    self_attn=float(selfa[ai, h]),
                                    prediction=pred))
                        # How different are the heads from one another?
                        hh = paid.shape[1]
                        cors = []
                        for i in range(hh):
                            for j in range(i + 1, hh):
                                if np.std(paid[:, i]) > 0 and np.std(paid[:, j]) > 0:
                                    cors.append(np.corrcoef(paid[:, i],
                                                            paid[:, j])[0, 1])
                        head_rows.append(dict(
                            molecule=c["name"], regime=regime, seed=seed,
                            layer=li, n_heads=hh,
                            mean_pairwise_head_corr=float(np.mean(cors)) if cors else np.nan,
                            min_pairwise_head_corr=float(np.min(cors)) if cors else np.nan,
                            mean_self_attn=float(selfa.mean()),
                            max_atom_attn=float(paid.mean(axis=1).max()),
                            attn_concentration_top3=float(
                                np.sort(paid.mean(axis=1))[::-1][:3].sum())))

                    layer_store.setdefault((regime, c["name"]), []).append(
                        [p.mean(axis=1) for p in paid_by_layer])

                    if regime == "random" and seed == FIG_SEED:
                        figs.append(head_grid(mol, paid_by_layer, c["name"],
                                              regime, seed, pred))

    ad = pd.DataFrame(atom_rows)
    ad.to_csv(OUT_ATOMS, index=False)
    print(f"\n  wrote {OUT_ATOMS}  ({len(ad)} rows)")
    hd = pd.DataFrame(head_rows)
    hd.to_csv(OUT_HEADS, index=False)
    print(f"  wrote {OUT_HEADS}  ({len(hd)} rows)")

    # ---- layer level, aggregated over seeds (permutation invariant) --------- #
    lrows = []
    for (regime, name), per_seed in layer_store.items():
        mol = case_mols[name]
        n_layers = len(per_seed[0])
        means, stds = [], []
        for li in range(n_layers):
            stack = np.vstack([ps[li] for ps in per_seed])      # [n_seeds, atoms]
            mu, sd = stack.mean(axis=0), stack.std(axis=0)       # population std
            means.append(mu); stds.append(sd)
            # Do the seeds agree about WHERE the model looks?
            cors = []
            for i in range(len(per_seed)):
                for j in range(i + 1, len(per_seed)):
                    if np.std(stack[i]) > 0 and np.std(stack[j]) > 0:
                        cors.append(np.corrcoef(stack[i], stack[j])[0, 1])
            for ai in range(mol.GetNumAtoms()):
                lrows.append(dict(
                    molecule=name, regime=regime, layer=li + 1, atom_idx=ai,
                    symbol=mol.GetAtomWithIdx(ai).GetSymbol(),
                    attn_mean=float(mu[ai]), attn_std=float(sd[ai]),
                    n_seeds=len(per_seed),
                    layer_seed_agreement=float(np.mean(cors)) if cors else np.nan))
        figs.append(layer_figure(mol, means, stds, name, regime, len(per_seed)))
    ld = pd.DataFrame(lrows)
    ld.to_csv(OUT_LAYER, index=False)
    print(f"  wrote {OUT_LAYER}  ({len(ld)} rows)")
    print(f"  wrote {len(figs)} figures to {C.FIG_DIR}/")

    # ---- what the maps say -------------------------------------------------- #
    print("\n" + "-" * 78)
    print("  head specialization, mean pairwise correlation between the 8 heads")
    print("  (1.0 = the heads are redundant; low = they attend differently)")
    hs = hd.groupby(["regime", "layer"])["mean_pairwise_head_corr"].agg(
        ["mean", "std", "min"])
    for (regime, layer), r in hs.iterrows():
        print(f"    {regime:9s} layer {layer}   {r['mean']:.3f} +/- "
              f"{r['std']:.3f}   (lowest single map {r['min']:.3f})")

    print("\n  seed agreement on head-averaged attention, per layer")
    print("  (correlation between two independently trained models' maps)")
    # [REMEDIATION band 0.13, G-07 -- SPECIFICATION, NOT APPLIED.
    # important-improvements/ is FROZEN.]
    #
    # `layer_seed_agreement` is a MOLECULE-level quantity written onto every
    # atom row at :556-562, inside `for ai in range(mol.GetNumAtoms())`. This
    # mean therefore weights each molecule by its atom count: a 39-atom
    # molecule counts 2.6 times a 15-atom one.
    #
    # The corrected line:
    #   sa = (ld.drop_duplicates(["molecule", "regime", "layer"])
    #.groupby(["regime", "layer"])["layer_seed_agreement"].mean())
    #
    # MEASURED
    # over the committed e2_attention_layer_seed_pIC50.csv, 1,098 atom rows on
    # 6 molecules:
    #   random   layer 1  0.7176 -> 0.7088   layer 2  0.8340 -> 0.8355
    #            layer 3  0.7121 -> 0.6954
    #   scaffold layer 1  0.4371 -> 0.4241   layer 2  0.6773 -> 0.6729
    #            layer 3  0.4934 -> 0.5046
    #
    # Largest move 0.0167, and **2 of the 6 cells RISE**, so this is a
    # correctness point and not a results point: it does not systematically
    # flatter or depress the headline, and nothing in the paper moves. It is
    # patched because weighting a molecule-level statistic by atom count is
    # wrong whichever way it happens to land, and the next molecule set may
    # have a wider atom-count spread.
    sa = ld.groupby(["regime", "layer"])["layer_seed_agreement"].mean()
    for (regime, layer), v in sa.items():
        print(f"    {regime:9s} layer {layer}   {v:.3f}")

    print("\n  self-attention, share of a head's mass an atom keeps for itself")
    sf = hd.groupby("layer")["mean_self_attn"].agg(["mean", "std"])
    for layer, r in sf.iterrows():
        print(f"    layer {layer}   {r['mean']:.3f} +/- {r['std']:.3f}")
    print("-" * 78)

    pairs = compare_pairs(cases, ld, ad)
    print("-" * 78)

    write_note(cases, hd, ld, hs, sa, sf, figs, pairs)


def write_note(cases, hd, ld, hs, sa, sf, figs, pairs):
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# E2: per-head, per-layer attention\n\n")
        f.write("The evidence the conference paper asserts and does not show. "
                "The six cached final GATs re-run with "
                "`return_attention_weights=True`; nothing retrained.\n\n")
        f.write("## What is plotted\n\n")
        f.write("`attn_paid_to[a]` is the sum of alpha over every edge whose "
                "**source** is atom `a`, normalized by atom count. It is the "
                "mass the rest of the molecule directs at `a`. The other "
                "reading, attention received by a target, is a softmax over "
                "that target's incoming edges and is 1.0 for every atom by "
                "construction, so it is not reported. `GATv2Conv` adds "
                "self-loops, so each atom also holds a `self_attn` term, "
                "reported separately.\n\n")
        f.write("**Head indices are not comparable across seeds.** Heads are "
                "permutation-symmetric, so three independently trained models "
                "have no reason to put the same behaviour in head 3. Per-head "
                "numbers below are within one model; anything aggregated over "
                "seeds is aggregated at layer level over head-averaged "
                "attention, which is permutation invariant.\n\n")

        f.write("## The case studies\n\n")
        f.write("| compound | atoms | source | why it is here |\n|---|---|---|---|\n")
        for c in cases:
            f.write(f"| {c['name']} | {c['n_atoms']} | {c['source']} | "
                    f"{c['why']} |\n")

        f.write("\n## Head specialization\n\n")
        f.write("Mean pairwise correlation between the eight heads' atom maps. "
                "1.0 means the heads are redundant and the 24 maps could have "
                "been one; low values mean they attend differently and "
                "averaging them would have hidden it.\n\n")
        f.write("| regime | layer | mean pairwise head corr | lowest single map |\n")
        f.write("|---|---|---|---|\n")
        for (regime, layer), r in hs.iterrows():
            f.write(f"| {regime} | {layer} | {r['mean']:.3f} +/- "
                    f"{r['std']:.3f} | {r['min']:.3f} |\n")

        f.write("\n## Do independently trained models look at the same atoms?\n\n")
        f.write("Correlation between head-averaged atom maps from models that "
                "share a regime and differ only in seed. This is the arm's "
                "reproducibility check: an attention figure from one seed is "
                "only worth printing if a second seed agrees with it.\n\n")
        f.write("| regime | layer | mean seed agreement |\n|---|---|---|\n")
        for (regime, layer), v in sa.items():
            f.write(f"| {regime} | {layer} | {v:.3f} |\n")

        f.write("\n## Self-attention\n\n")
        f.write("| layer | mean self-attention | std |\n|---|---|---|\n")
        for layer, r in sf.iterrows():
            f.write(f"| {layer} | {r['mean']:.3f} | {r['std']:.3f} |\n")

        f.write("\n## The pair comparisons\n\n")
        f.write("The two questions the case studies exist for. Attention "
                "correlation is over head-averaged, seed-averaged atom maps, "
                "and is computed only where the two molecules' atom indices "
                "correspond, which is checked rather than assumed.\n\n")
        f.write("| pair | atoms | layer 3 attention corr | predictions | "
                "delta |\n|---|---|---|---|---|\n")
        last = pairs["layer"].max()
        for _, r in pairs[pairs["layer"] == last].iterrows():
            corr = ("not comparable, different sizes"
                    if not r["atom_indices_aligned"]
                    else f"{r['attn_corr']:.3f} ({r['regime']})")
            f.write(f"| {r['compound_a']} against {r['compound_b']} | "
                    f"{int(r['n_atoms_a'])} / {int(r['n_atoms_b'])} | {corr} | "
                    f"{r['pred_a']:.3f} / {r['pred_b']:.3f} | "
                    f"{r['pred_delta']:+.3f} |\n")

        f.write("\n## What this does not establish\n\n")
        f.write("Attention is a within-layer weighting, not an attribution to "
                "the output. With three layers and residual connections, layer "
                "3's alphas are computed over representations that have already "
                "mixed the whole neighbourhood, so no single layer's alphas are "
                "\"the explanation\". A known critique in the NLP literature "
                "argues attention weights are not faithful explanations; those "
                "papers have not been read, so nothing here cites them. "
                "Attention shows where the model looks; E3 shows what changes "
                "the prediction.\n\n")
        f.write("## Figures\n\n")
        for p in sorted(figs):
            f.write(f"- `{p}`\n")
    print(f"\n  wrote {OUT_MD}")
    print("\nDone. No GAT was trained; the checkpoints were read from "
          "code/tam-chemberta/cache/ read-only.")


if __name__ == "__main__":
    main()
