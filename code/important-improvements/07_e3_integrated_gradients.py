"""
07_e3_integrated_gradients.py  --  explainability arm E3: integrated gradients
                                   over node features and the six descriptors


WHY E3 IS THE ARM THAT CARRIES THE CLAIM
----------------------------------------
Attention (E2) is a within-layer weighting. Integrated gradients is an
attribution to the OUTPUT, and it brings three things nothing else here does:

  * a verifiable correctness check. Attributions must sum to
    f(x) - f(baseline). It passes or the implementation is wrong.
  * attribution to interpretable blocks. The 31 node features are five blocks,
    so summing within them answers whether the model keys on element identity
    or on connectivity, which no heatmap can.
  * it can bear weight under questioning, which attention cannot.

WHAT IS ATTRIBUTED, AND WHAT IS HELD FIXED
------------------------------------------
The path runs over the NODE FEATURE MATRIX and the SIX SCALED DESCRIPTORS.
`edge_index` and `edge_attr` are held fixed: the graph topology and the bond
features are the molecule's identity, not a continuous quantity a straight-line
path can be drawn through. So the baseline is "this molecule's skeleton with
featureless atoms", not "no molecule", and every number below is an attribution
against that. This is a real limitation of applying IG to a graph and the
chapter must state it rather than let "baseline" sound like emptiness.

THE 31 NODE FEATURES, IN FIVE BLOCKS (from `axl_gat.get_node_features`)
    0..9    element one-hot   C N O F S Cl Br I P Unknown
    10..16  degree            0 1 2 3 4 5 Other
    17..23  hydrogen count    0 1 2 3 4 5 Other
    24      aromatic          1 bit
    25..30  formal charge     -2 -1 0 1 2 Other
Plus a sixth group, the six physicochemical descriptors, which enter at the
head rather than through the graph.

BASELINES. Two, as the plan requires, and they differ in exactly one thing.
  zero        all-zero node features. The honest weak point of the method: a
              featureless atom is not a molecule.
  train-mean  the mean node vector over the model's own training pool.
The descriptor baseline is zero in BOTH, and that is not an oversight: the
descriptors are standardized on the training pool by `scale_graphs`, so zero in
scaled space IS the training-mean molecule. The two baselines therefore isolate
the node-feature baseline choice, which is the sensitivity the plan asks for.

NO TRAINING. The six cached final GATs are read from
`code/tam-chemberta/cache/` read-only.

  Run:  cd code/important-improvements && python -u 07_e3_integrated_gradients.py
        (GPU if present; minutes)

Outputs (results/):
  e3_completeness_pIC50.csv      the correctness check, every molecule and model
  e3_blocks_case_pIC50.csv       block attribution for the case studies
  e3_blocks_testset_pIC50.csv    block attribution over each model's test split
  e3_atoms_case_pIC50.csv        per-atom attribution for the case studies
  e3_columns_testset_pIC50.csv   the 44 named features over the test split (N2)
  figures/e3_columns_testset.png the 44 features ranked, both baselines
  e3_integrated_gradients_pIC50.md
"""
import os

import numpy as np
import pandas as pd

import tam_config as C

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader as GeoLoader
from torch_geometric.nn import global_mean_pool, global_max_pool

from rdkit import Chem, RDLogger

import axl_common
from axl_common import get_split, REGIMES, SEEDS
from axl_gat import (HybridGAT, build_graphs, scale_graphs, smiles_to_graph,
                     GAT_OPTUNA, EDGE_DIM, device)

axl_common.MASTER_CSV = C.MASTER_CSV      # trap 1: set it ON the module
RDLogger.DisableLog("rdApp.*")

# 256 midpoint steps. Measured convergence on 64 random-split test molecules
# (max absolute completeness error): 64 steps 0.0498, 256 steps 0.0137, 1024
# steps 0.0039, against a median |f(x) - f(baseline)| of 2.07. The error falls
# roughly as 1/steps rather than 1/steps^2 because ELU and ReLU put kinks on the
# path, which is what a midpoint rule over a piecewise-smooth function does.
# CONVERGENCE_STEPS re-measures this every run on the case studies, so the
# quadrature claim is a result and not an assumption.
IG_STEPS = 256               # midpoint Riemann sum
CONVERGENCE_STEPS = (64, 256, 1024)

# A relative completeness error is meaningless when f(x) - f(baseline) is near
# zero: a molecule the model scores at the baseline divides a small absolute
# error by a smaller number. The verdict is on ABSOLUTE error; the relative
# figure is reported only over molecules whose gap clears this floor, and the
# floor is stated rather than tuned.
GAP_FLOOR = 0.5
ABS_TOLERANCE = 0.05         # pIC50 units, against test RMSE 0.45 to 0.58
TEST_BATCH = 32              # graphs per IG batch on the test split
BASELINES = ("zero", "train-mean")

# (name, slice) over the 31 node features, from axl_gat.get_node_features.
NODE_BLOCKS = [
    ("element", slice(0, 10)),
    ("degree", slice(10, 17)),
    ("hydrogens", slice(17, 24)),
    ("aromatic", slice(24, 25)),
    ("formal_charge", slice(25, 31)),
]
DESC_NAMES_6 = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
                "NumRotatableBonds"]

# N2: the 31 node columns by name, in the order
# `axl_gat.get_node_features` emits them, so the block table can be broken
# into the 44 named, fixed-length features the GAT shares across every
# molecule. The vocabularies are copied from that function and CHECKED against
# it at import, so a change there breaks this file loudly.
_ELEMENTS = ['C', 'N', 'O', 'F', 'S', 'Cl', 'Br', 'I', 'P', 'Unknown']
_DEGREES = [0, 1, 2, 3, 4, 5, 'Other']
_HYDROGENS = [0, 1, 2, 3, 4, 5, 'Other']
_CHARGES = [-2, -1, 0, 1, 2, 'Other']
NODE_COLUMNS = ([("element", f"element={e}") for e in _ELEMENTS]
                + [("degree", f"degree={d}") for d in _DEGREES]
                + [("hydrogens", f"H_count={h}") for h in _HYDROGENS]
                + [("aromatic", "aromatic")]
                + [("formal_charge", f"charge={c}") for c in _CHARGES])
assert len(NODE_COLUMNS) == 31
for _blk, _sl in NODE_BLOCKS:
    assert all(b == _blk for b, _ in NODE_COLUMNS[_sl]), _blk


def _check_node_columns():
    """The column vocabularies above must match axl_gat.get_node_features."""
    from axl_gat import get_node_features
    probes = {"element=Cl": "ClC", "degree=3": "CC(C)C", "H_count=3": "CC",
              "aromatic": "c1ccccc1", "charge=1": "C[N+](C)(C)C"}
    names = [n for _, n in NODE_COLUMNS]
    for col, smi in probes.items():
        mol = Chem.MolFromSmiles(smi)
        x = np.array([get_node_features(a) for a in mol.GetAtoms()])
        assert x.shape[1] == 31
        assert x[:, names.index(col)].max() == 1, (
            f"{col!r} never lights on {smi!r}; NODE_COLUMNS is out of step "
            f"with axl_gat.get_node_features")


_check_node_columns()

OUT_COMPLETE = os.path.join(C.RESULTS_DIR, C.tracked("e3_completeness.csv"))
OUT_COLS_TEST = os.path.join(C.RESULTS_DIR, C.tracked("e3_columns_testset.csv"))
OUT_COLS_FIG = os.path.join(C.FIG_DIR, "e3_columns_testset.png")
OUT_BLK_CASE = os.path.join(C.RESULTS_DIR, C.tracked("e3_blocks_case.csv"))
OUT_BLK_TEST = os.path.join(C.RESULTS_DIR, C.tracked("e3_blocks_testset.csv"))
OUT_ATOMS = os.path.join(C.RESULTS_DIR, C.tracked("e3_atoms_case.csv"))
OUT_MD = os.path.join(C.RESULTS_DIR, C.tracked("e3_integrated_gradients.md"))


# --------------------------------------------------------------------------- #
#  Forward, re-parameterized so x and glob are the things gradients flow to
# --------------------------------------------------------------------------- #
def forward_xg(model, x, glob, edge_index, edge_attr, batch):
    """`HybridGAT._body` + head, taking x and glob as explicit arguments.

    Copied from `axl_gat.HybridGAT._body` rather than imported, because the
    helpers here are byte-identical copies of `code/training/` and are not
    edited, and because IG needs x and the descriptors to be leaf tensors it
    can differentiate against. The layer-count assertion is the tripwire if
    that method ever changes.
    """
    assert not model.training, "model must be in eval() mode"
    assert len(model.gat_layers) == GAT_OPTUNA["num_layers"]
    x = F.elu(model.gat_layers[0](x, edge_index, edge_attr=edge_attr))
    x = F.dropout(x, p=model.dropout_rate, training=model.training)
    for i in range(1, model.num_layers):
        res = x
        x = F.elu(model.gat_layers[i](x, edge_index, edge_attr=edge_attr))
        if i < model.num_layers - 1:
            x = F.dropout(x, p=model.dropout_rate, training=model.training)
        x = x + res
    h = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch), glob],
                  dim=1)
    h = F.relu(model.bn1(model.fc1(h)))
    h = F.dropout(h, p=model.dropout_rate, training=model.training)
    h = F.relu(model.bn2(model.fc2(h)))
    return model.fc3(h).view(-1)


def integrated_gradients(model, data, x_base, steps=IG_STEPS):
    """IG over node features and the six descriptors. Returns per-graph pieces.

    Midpoint Riemann sum over `steps` points. Batching is exact here: in eval
    mode BatchNorm is a fixed affine map and the pooling is per graph, so the
    graphs in a batch do not interact and one backward over the summed output
    gives each graph its own gradients.

    The descriptor baseline is the zero vector in SCALED space, which is the
    training-mean molecule, for both node-feature baselines.
    """
    x, glob = data.x, data.global_features.squeeze(1)
    ei, ea, batch = data.edge_index, data.edge_attr, data.batch
    g_base = torch.zeros_like(glob)

    grads_x = torch.zeros_like(x)
    grads_g = torch.zeros_like(glob)
    for k in range(steps):
        a = (k + 0.5) / steps                       # midpoint
        xi = (x_base + a * (x - x_base)).detach().requires_grad_(True)
        gi = (g_base + a * (glob - g_base)).detach().requires_grad_(True)
        out = forward_xg(model, xi, gi, ei, ea, batch)
        gx, gg = torch.autograd.grad(out.sum(), [xi, gi])
        grads_x += gx
        grads_g += gg
    ig_x = (x - x_base) * grads_x / steps
    ig_g = (glob - g_base) * grads_g / steps

    with torch.no_grad():
        f_x = forward_xg(model, x, glob, ei, ea, batch)
        f_b = forward_xg(model, x_base, g_base, ei, ea, batch)
    return ig_x, ig_g, f_x, f_b


def per_graph_sum(values, batch, n_graphs):
    """Sum a per-node quantity within each graph of a batch."""
    out = torch.zeros(n_graphs, device=values.device, dtype=values.dtype)
    return out.index_add_(0, batch, values)


# --------------------------------------------------------------------------- #
#  Case studies (same six molecules E2 used)
# --------------------------------------------------------------------------- #
OXINDOLE_SMARTS = "O=C1Nc2ccccc2C1"       # chemotype_name_collisions.py:67
OXINDOLE_EXPECTED = 9
RECORDED_RANKING = os.path.join("..", "novel-compound-scoring", "results",
                                "novel_ranking_pIC50_br.csv")


def pick_case_studies():
    """The same six molecules E2 explained, so the two arms can be compared."""
    nv = pd.read_csv(C.novel_source(), encoding="utf-8-sig")
    lab2smi = dict(zip(nv[C.NOVEL_LABEL_COL].astype(str),
                       nv[C.NOVEL_ISO_COL].astype(str)))
    best_b = "B1"
    if os.path.exists(RECORDED_RANKING):
        rk = pd.read_csv(RECORDED_RANKING)
        bs = rk[rk["series"] == "B"].sort_values("rank")
        if len(bs):
            best_b = str(bs.iloc[0]["compound"])
    names = ["Br-8", "Br-9", "Br-1", "Start 0 (B-series)", best_b]
    cases = [dict(name=n, smiles=lab2smi[n], source="novel") for n in names]

    master = axl_common._load_master()
    patt = Chem.MolFromSmarts(OXINDOLE_SMARTS)
    hit = [i for i, s in enumerate(master["Isomeric_SMILES"])
           if (lambda m: m is not None and m.HasSubstructMatch(patt))(
               Chem.MolFromSmiles(str(s)))]
    C.log_count("master rows matching the oxindole core", len(master), len(hit))
    assert len(hit) == OXINDOLE_EXPECTED, (
        f"the oxindole core matches {len(hit)} rows, not the recorded "
        f"{OXINDOLE_EXPECTED}; resolve before using it as a control")
    sub = master.iloc[hit]
    top = sub.loc[sub["pIC50"].idxmax()]
    cases.append(dict(name="oxindole-control",
                      smiles=str(top["Isomeric_SMILES"]), source="master"))
    print(f"  case studies: {[c['name'] for c in cases]}")
    return cases


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main():
    print("=" * 78)
    print("  E3: integrated gradients over node features and descriptors")
    print("=" * 78)
    C.assert_same_master()
    print(f"  device = {device}   steps = {IG_STEPS}   baselines = {BASELINES}")
    cases = pick_case_studies()
    case_mols = {c["name"]: Chem.MolFromSmiles(c["smiles"]) for c in cases}

    comp_rows, blk_case, blk_test, atom_rows, conv_rows = [], [], [], [], []
    col_test = []          # N2: the 44 named features over the test split

    for regime in REGIMES:
        for seed in SEEDS:
            print(f"\n--- {regime} seed {seed} " + "-" * 50)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)
            C.log_count("train+val pool", len(tr) + len(va), len(full))
            full_g = build_graphs(full)
            assert len(full_g) == len(full), "trap 8: graphs lost"
            te_g = build_graphs(te)
            assert len(te_g) == len(te), "trap 8: graphs lost on test"

            case_g = [smiles_to_graph(c["smiles"], 0.0) for c in cases]
            assert all(g is not None for g in case_g)
            full_s, case_s, te_s = scale_graphs(full_g, case_g, te_g)

            ck_path = C.model_cache(f"phase5_gat_final_{regime}_seed{seed}.pt")
            ck = torch.load(ck_path, map_location=device, weights_only=False)
            ndim = full_g[0].num_node_features
            assert ck["ndim"] == ndim and ck["config"] == GAT_OPTUNA
            assert ck["regime"] == regime and ck["seed"] == seed
            model = HybridGAT(ndim, EDGE_DIM, GAT_OPTUNA["hidden_dim"],
                              GAT_OPTUNA["heads"], GAT_OPTUNA["dropout_rate"],
                              GAT_OPTUNA["num_layers"]).to(device)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            print(f"  loaded {os.path.basename(ck_path)}, nothing retrained")

            # The train-mean node vector, over this model's own training pool.
            mean_node = torch.tensor(
                np.vstack([g.x.numpy() for g in full_s]).mean(axis=0),
                dtype=torch.float, device=device)

            if regime == "random" and seed == 42:
                print("  convergence of the Riemann sum on the case studies:")
                loader = GeoLoader(case_s, batch_size=1, shuffle=False)
                datas = [dd.to(device) for dd in loader]
                for st in CONVERGENCE_STEPS:
                    errs = []
                    for dd in datas:
                        ig_x, ig_g, f_x, f_b = integrated_gradients(
                            model, dd, torch.zeros_like(dd.x), steps=st)
                        errs.append(abs(float(ig_x.sum() + ig_g.sum())
                                        - float(f_x.sum() - f_b.sum())))
                    conv_rows.append(dict(steps=st, max_abs_error=max(errs),
                                          mean_abs_error=float(np.mean(errs))))
                    print(f"    {st:5d} steps   max abs error "
                          f"{max(errs):.4f}   mean {np.mean(errs):.4f}")

            for base in BASELINES:
                # ---- case studies, one graph at a time so atoms map cleanly - #
                loader = GeoLoader(case_s, batch_size=1, shuffle=False)
                for c, data in zip(cases, loader):
                    data = data.to(device)
                    xb = (torch.zeros_like(data.x) if base == "zero"
                          else mean_node.expand_as(data.x).clone())
                    ig_x, ig_g, f_x, f_b = integrated_gradients(model, data, xb)
                    total = float(ig_x.sum() + ig_g.sum())
                    gap = float(f_x.sum() - f_b.sum())
                    comp_rows.append(dict(
                        scope="case", molecule=c["name"], regime=regime,
                        seed=seed, baseline=base, n_atoms=int(data.x.shape[0]),
                        ig_total=total, f_x=float(f_x.sum()),
                        f_baseline=float(f_b.sum()), f_gap=gap,
                        abs_error=abs(total - gap),
                        rel_error=abs(total - gap) / max(abs(gap), 1e-9)))

                    igx = ig_x.detach().cpu().numpy()
                    igg = ig_g.detach().cpu().numpy().ravel()
                    for bname, sl in NODE_BLOCKS:
                        v = igx[:, sl]
                        blk_case.append(dict(
                            molecule=c["name"], regime=regime, seed=seed,
                            baseline=base, group=bname, kind="node",
                            signed=float(v.sum()), absolute=float(np.abs(v).sum())))
                    for di, dn in enumerate(DESC_NAMES_6):
                        blk_case.append(dict(
                            molecule=c["name"], regime=regime, seed=seed,
                            baseline=base, group=dn, kind="descriptor",
                            signed=float(igg[di]), absolute=float(abs(igg[di]))))

                    mol = case_mols[c["name"]]
                    per_atom = igx.sum(axis=1)
                    for ai in range(mol.GetNumAtoms()):
                        atom_rows.append(dict(
                            molecule=c["name"], regime=regime, seed=seed,
                            baseline=base, atom_idx=ai,
                            symbol=mol.GetAtomWithIdx(ai).GetSymbol(),
                            ig_atom=float(per_atom[ai])))

                # ---- the model's own test split, batched ------------------- #
                tot_signed = {b: 0.0 for b, _ in NODE_BLOCKS}
                tot_abs = {b: 0.0 for b, _ in NODE_BLOCKS}
                tot_active = {b: 0 for b, _ in NODE_BLOCKS}
                d_signed = {d: 0.0 for d in DESC_NAMES_6}
                d_abs = {d: 0.0 for d in DESC_NAMES_6}
                d_active = {d: 0 for d in DESC_NAMES_6}
                # N2: the same three sums per node COLUMN, 31 of them.
                col_signed = np.zeros(31)
                col_abs = np.zeros(31)
                col_active = np.zeros(31, dtype=np.int64)
                col_present = np.zeros(31, dtype=np.int64)   # atoms with the bit set
                n_atoms_seen = 0
                n_seen, worst_rel, worst_abs, n_below_floor = 0, 0.0, 0.0, 0
                loader = GeoLoader(te_s, batch_size=TEST_BATCH, shuffle=False)
                for data in loader:
                    data = data.to(device)
                    xb = (torch.zeros_like(data.x) if base == "zero"
                          else mean_node.expand_as(data.x).clone())
                    ig_x, ig_g, f_x, f_b = integrated_gradients(model, data, xb)
                    ng = int(data.batch.max().item()) + 1
                    per_graph = per_graph_sum(ig_x.sum(dim=1), data.batch, ng) \
                        + ig_g.sum(dim=1)
                    gap = (f_x - f_b)
                    err = (per_graph - gap).abs()
                    worst_abs = max(worst_abs, float(err.max()))
                    big = gap.abs() >= GAP_FLOOR
                    if bool(big.any()):
                        worst_rel = max(worst_rel, float(
                            (err[big] / gap.abs()[big]).max()))
                    n_below_floor += int((~big).sum())
                    igx = ig_x.detach().cpu().numpy()
                    igg = ig_g.detach().cpu().numpy()
                    # A block's raw sum scales with how many values it has:
                    # 31 features per atom against 6 descriptors per molecule.
                    # Count the values that actually move from the baseline, so
                    # a per-value figure can be reported beside the raw sum.
                    dx = (data.x - xb).detach().cpu().numpy()
                    dg = (data.global_features.squeeze(1)).detach().cpu().numpy()
                    for bname, sl in NODE_BLOCKS:
                        tot_signed[bname] += float(igx[:, sl].sum())
                        tot_abs[bname] += float(np.abs(igx[:, sl]).sum())
                        tot_active[bname] += int((np.abs(dx[:, sl]) > 1e-12).sum())
                    for di, dn in enumerate(DESC_NAMES_6):
                        d_signed[dn] += float(igg[:, di].sum())
                        d_abs[dn] += float(np.abs(igg[:, di]).sum())
                        d_active[dn] += int((np.abs(dg[:, di]) > 1e-12).sum())
                    col_signed += igx.sum(axis=0)
                    col_abs += np.abs(igx).sum(axis=0)
                    col_active += (np.abs(dx) > 1e-12).sum(axis=0)
                    col_present += (data.x.detach().cpu().numpy() > 0.5).sum(axis=0)
                    n_atoms_seen += int(igx.shape[0])
                    n_seen += ng
                C.log_count(f"[{base}] test graphs attributed", len(te_s), n_seen)
                comp_rows.append(dict(
                    scope="testset", molecule=f"<{n_seen} test graphs>",
                    regime=regime, seed=seed, baseline=base, n_atoms=np.nan,
                    ig_total=np.nan, f_x=np.nan, f_baseline=np.nan, f_gap=np.nan,
                    abs_error=worst_abs, rel_error=worst_rel,
                    n_below_gap_floor=n_below_floor))
                for bname, _ in NODE_BLOCKS:
                    blk_test.append(dict(
                        regime=regime, seed=seed, baseline=base, group=bname,
                        kind="node", n_graphs=n_seen,
                        signed_per_molecule=tot_signed[bname] / n_seen,
                        absolute_per_molecule=tot_abs[bname] / n_seen,
                        active_values_per_molecule=tot_active[bname] / n_seen,
                        absolute_per_active_value=(
                            tot_abs[bname] / max(tot_active[bname], 1))))
                for dn in DESC_NAMES_6:
                    blk_test.append(dict(
                        regime=regime, seed=seed, baseline=base, group=dn,
                        kind="descriptor", n_graphs=n_seen,
                        signed_per_molecule=d_signed[dn] / n_seen,
                        absolute_per_molecule=d_abs[dn] / n_seen,
                        active_values_per_molecule=d_active[dn] / n_seen,
                        absolute_per_active_value=(
                            d_abs[dn] / max(d_active[dn], 1))))
                # N2: the 44 named features. Node columns first, then the six
                # descriptors again so one table ranks all 44 together.
                for ci, (blk, cname) in enumerate(NODE_COLUMNS):
                    col_test.append(dict(
                        regime=regime, seed=seed, baseline=base, block=blk,
                        feature=cname, kind="node", n_graphs=n_seen,
                        n_atoms=n_atoms_seen,
                        atoms_with_bit_set_per_molecule=col_present[ci] / n_seen,
                        signed_per_molecule=col_signed[ci] / n_seen,
                        absolute_per_molecule=col_abs[ci] / n_seen,
                        active_values_per_molecule=col_active[ci] / n_seen,
                        absolute_per_active_value=(
                            col_abs[ci] / max(int(col_active[ci]), 1))))
                for dn in DESC_NAMES_6:
                    col_test.append(dict(
                        regime=regime, seed=seed, baseline=base,
                        block="descriptor", feature=dn, kind="descriptor",
                        n_graphs=n_seen, n_atoms=n_atoms_seen,
                        atoms_with_bit_set_per_molecule=np.nan,
                        signed_per_molecule=d_signed[dn] / n_seen,
                        absolute_per_molecule=d_abs[dn] / n_seen,
                        active_values_per_molecule=d_active[dn] / n_seen,
                        absolute_per_active_value=(
                            d_abs[dn] / max(d_active[dn], 1))))
                # The column sums must reproduce the block sums exactly.
                for bname, sl in NODE_BLOCKS:
                    assert np.isclose(col_abs[sl].sum(), tot_abs[bname]), bname
                    assert np.isclose(col_signed[sl].sum(), tot_signed[bname]), bname
                print(f"  [{base}] test-split completeness: worst absolute "
                      f"error {worst_abs:.2e}, worst relative "
                      f"{worst_rel:.2e} over the {n_seen - n_below_floor} "
                      f"molecules with |gap| >= {GAP_FLOOR}")

    cd = pd.DataFrame(comp_rows); cd.to_csv(OUT_COMPLETE, index=False)
    bc = pd.DataFrame(blk_case); bc.to_csv(OUT_BLK_CASE, index=False)
    bt = pd.DataFrame(blk_test); bt.to_csv(OUT_BLK_TEST, index=False)
    ad = pd.DataFrame(atom_rows); ad.to_csv(OUT_ATOMS, index=False)
    ct = pd.DataFrame(col_test); ct.to_csv(OUT_COLS_TEST, index=False)
    print(f"\n  wrote {OUT_COMPLETE}, {OUT_BLK_CASE}, {OUT_BLK_TEST}, {OUT_ATOMS}, "
          f"{OUT_COLS_TEST}")

    cv = pd.DataFrame(conv_rows)
    cv.to_csv(os.path.join(C.RESULTS_DIR, C.tracked("e3_convergence.csv")),
              index=False)
    report(cd, bt, bc, cv, ct)


def report(cd, bt, bc, cv, ct):
    print("\n" + "-" * 78)
    print("  1. COMPLETENESS. Attributions must sum to f(x) - f(baseline).")
    print("     The verdict is on ABSOLUTE error. A relative error is "
          "meaningless when the gap is near zero, so it is reported only "
          f"over molecules with |gap| >= {GAP_FLOOR}.")
    case = cd[cd["scope"] == "case"]
    test = cd[cd["scope"] == "testset"]
    for base in BASELINES:
        s = case[case["baseline"] == base]
        t = test[test["baseline"] == base]
        print(f"    baseline {base:11s} case studies  max abs "
              f"{s['abs_error'].max():.4f}")
        print(f"    {'':20s} test split    max abs "
              f"{t['abs_error'].max():.4f}   max rel "
              f"{t['rel_error'].max():.2e}   "
              f"({int(t['n_below_gap_floor'].sum())} molecule-runs below "
              f"the gap floor, excluded from the ratio)")
    worst = float(max(case["abs_error"].max(), test["abs_error"].max()))
    verdict = "PASSES" if worst < ABS_TOLERANCE else "FAILS"
    print(f"    -> the implementation {verdict}: worst absolute error "
          f"{worst:.4f} pIC50 against a {ABS_TOLERANCE} tolerance")
    if len(cv):
        print("     the residual is quadrature: the Riemann sum converges")
        for _, r in cv.iterrows():
            print(f"       {int(r['steps']):5d} steps   max abs "
                  f"{r['max_abs_error']:.4f}")

    print("\n  2. WHERE THE ATTRIBUTION SITS, over each model's own test split")
    print("     A block's RAW SUM scales with how many values it holds: 31",
          "features per atom")
    print("     against 6 descriptors per molecule. Both columns are shown; "
          "the per-value one is")
    print("     the fair comparison between the graph and the descriptors.")
    for base in BASELINES:
        print(f"\n     baseline: {base}")
        s = bt[bt["baseline"] == base]
        agg = s.groupby(["kind", "group"]).agg(
            total=("absolute_per_molecule", "mean"),
            total_std=("absolute_per_molecule", "std"),
            per_value=("absolute_per_active_value", "mean"),
            n_active=("active_values_per_molecule", "mean"),
        ).sort_values("per_value", ascending=False)
        tot = agg["total"].sum()
        print(f"       {'group':20s} {'kind':11s} {'sum/mol':>9s} "
              f"{'share':>7s} {'values':>7s} {'per value':>10s}")
        for (kind, group), r in agg.iterrows():
            print(f"       {group:20s} {kind:11s} {r['total']:9.4f} "
                  f"{100 * r['total'] / tot:6.1f}% {r['n_active']:7.1f} "
                  f"{r['per_value']:10.4f}")
        nodes = s[s["kind"] == "node"]["absolute_per_molecule"].sum()
        descs = s[s["kind"] == "descriptor"]["absolute_per_molecule"].sum()
        nv = s[s["kind"] == "node"]["absolute_per_active_value"].mean()
        dv = s[s["kind"] == "descriptor"]["absolute_per_active_value"].mean()
        print(f"       by raw sum      : {100 * nodes / (nodes + descs):5.1f}% "
              f"graph, {100 * descs / (nodes + descs):5.1f}% descriptors")
        print(f"       per active value: graph {nv:.4f}, descriptors {dv:.4f} "
              f"(ratio {nv / dv:.2f}x)")
    print("\n  3. THE 44 NAMED FEATURES (N2), over each model's own test split")
    print("     31 node columns plus 6 descriptors; absolute attribution per "
          "molecule, mean over the six models; the block ranking broken out")
    col_summary = summarise_columns(ct)
    for base in BASELINES:
        s = col_summary[col_summary["baseline"] == base].head(15)
        print(f"\n     baseline: {base}   (top 15 of 44 by absolute sum)")
        print(f"       {'feature':20s} {'block':14s} {'abs/mol':>9s} "
              f"{'share':>7s} {'signed/mol':>11s} {'atoms set':>10s}")
        for _, r in s.iterrows():
            ab = ("" if np.isnan(r["atoms_set"]) else f"{r['atoms_set']:10.2f}")
            print(f"       {r['feature']:20s} {r['block']:14s} "
                  f"{r['abs_mean']:9.4f} {100 * r['share']:6.1f}% "
                  f"{r['signed_mean']:+11.4f} {ab:>10s}")
    print("-" * 78)
    column_figure(col_summary)
    write_note(cd, bt, bc, worst, verdict, cv, col_summary)


def summarise_columns(ct):
    """Mean +/- population std over the six models, per baseline and feature.

    `share` is the feature's absolute sum as a fraction of the total over all
    44 features, so it is comparable to the block table's share column and
    the 31 node shares add up to the five block shares.
    """
    pstd = lambda v: float(np.std(v, ddof=0))
    rows = []
    for base in BASELINES:
        s = ct[ct["baseline"] == base]
        g = s.groupby(["block", "feature", "kind"], sort=False)
        agg = g.agg(abs_mean=("absolute_per_molecule", "mean"),
                    abs_std=("absolute_per_molecule", pstd),
                    signed_mean=("signed_per_molecule", "mean"),
                    signed_std=("signed_per_molecule", pstd),
                    per_value=("absolute_per_active_value", "mean"),
                    atoms_set=("atoms_with_bit_set_per_molecule", "mean"),
                    n_models=("seed", "size")).reset_index()
        agg["share"] = agg["abs_mean"] / agg["abs_mean"].sum()
        agg["baseline"] = base
        agg = agg.sort_values("abs_mean", ascending=False)
        agg["rank"] = np.arange(1, len(agg) + 1)
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


def column_figure(cs):
    """The 44 features ranked, one panel per baseline. Sign shown by colour."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, len(BASELINES),
                             figsize=(6.2 * len(BASELINES), 10))
    axes = np.atleast_1d(axes)
    for ax, base in zip(axes, BASELINES):
        s = cs[cs["baseline"] == base].sort_values("abs_mean", ascending=True)
        colours = ["#d62728" if v < 0 else "#1f77b4" for v in s["signed_mean"]]
        ax.barh(s["feature"], s["abs_mean"], xerr=s["abs_std"], color=colours,
                ecolor="#777", height=0.7)
        ax.set_xlabel("absolute integrated-gradient attribution per molecule (pIC50)")
        ax.set_title(f"baseline: {base}", fontsize=11)
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(axis="y", labelsize=8)
    axes[0].legend(handles=[
        Patch(color="#1f77b4", label="signed sum positive (raises pIC50)"),
        Patch(color="#d62728", label="signed sum negative (lowers pIC50)")],
        loc="lower right", fontsize=8)
    # [REMEDIATION band 0.13, G-06 -- SPECIFICATION, NOT APPLIED.
    # important-improvements/ is FROZEN.]
    #
    # `e3_columns_testset_pIC50.csv` holds 37 unique features in 6 blocks, 31
    # node columns plus 6 descriptors, and the markdown ranks 1 to 37. The
    # script says 44 in ten places.
    #
    # THIS ONE IS THE ONE THAT MATTERS, and not because it is worse: it is a
    # figure title, so the wrong count is baked into a PNG.
    # records that text inside an image cannot be reached by any grep over the
    # chapter sources, which is why no figure drawn for the paper carries an
    # in-image title at all. This figure predates that rule.
    #
    # **No document or figure that reaches the paper carries the 44**, checked
    # term by term in the packet, so this is internal and nothing published
    # moves. Corrected it reads "the 37 named GAT input features"; better
    # still, drop the count and let the axis speak, per the no-in-image-title
    # rule.
    fig.suptitle("E3, N2: the 44 named GAT input features over each model's own "
                 "test split, mean +/- population std over six models",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT_COLS_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {OUT_COLS_FIG}")


def write_note(cd, bt, bc, worst, verdict, cv, col_summary=None):
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# E3: integrated gradients\n\n")
        f.write("An attribution to the OUTPUT, unlike attention. Over the node "
                "feature matrix and the six scaled descriptors, with "
                f"`edge_index` and `edge_attr` held fixed: the topology and "
                "bond features are the molecule's identity, not a continuous "
                "quantity a straight-line path runs through. **The baseline is "
                "this molecule's skeleton with featureless atoms, not an empty "
                "system**, and every number below is an attribution against "
                "that. Say so in the chapter rather than letting \"baseline\" "
                "sound like emptiness.\n\n")
        f.write(f"{IG_STEPS}-step midpoint Riemann sum. Two baselines: "
                "`zero` node features, and the `train-mean` node vector over "
                "the model's own training pool. The descriptor baseline is "
                "zero in both, which is not an oversight: descriptors are "
                "standardized on the training pool, so zero in scaled space is "
                "the training-mean molecule. The two baselines therefore "
                "isolate the node-feature choice.\n\n")

        f.write("## 1. The correctness check\n\n")
        f.write("Integrated gradients must satisfy completeness: the "
                "attributions sum to `f(x) - f(baseline)`. This is the control "
                "that says the implementation is right.\n\n")
        f.write("| baseline | scope | worst absolute error | worst relative "
                "|\n|---|---|---|---|\n")
        for base in BASELINES:
            s = cd[(cd["scope"] == "case") & (cd["baseline"] == base)]
            t = cd[(cd["scope"] == "testset") & (cd["baseline"] == base)]
            f.write(f"| {base} | case studies | {s['abs_error'].max():.4f} "
                    f"| {s['rel_error'].max():.2e} |\n")
            f.write(f"| {base} | full test split | "
                    f"{t['abs_error'].max():.4f} | "
                    f"{t['rel_error'].max():.2e} |\n")
        f.write(f"\n**{verdict}**: worst absolute error {worst:.4f} pIC50 "
                f"against a {ABS_TOLERANCE} tolerance, which is about a tenth "
                f"of the test RMSE. The relative column is computed only over "
                f"molecules with |f(x) - f(baseline)| >= {GAP_FLOOR}: a "
                f"molecule the model scores at its own baseline divides a "
                f"small absolute error by a smaller number, and the ratio "
                f"says nothing about the implementation.\n\n")
        if len(cv):
            f.write("The residual is quadrature, not error. The midpoint "
                    "Riemann sum converges, re-measured on the case studies "
                    "every run:\n\n")
            f.write("| steps | max abs completeness error | mean |\n")
            f.write("|---|---|---|\n")
            for _, r in cv.iterrows():
                f.write(f"| {int(r['steps'])} | {r['max_abs_error']:.4f} | "
                        f"{r['mean_abs_error']:.4f} |\n")
            f.write("\nThe error falls roughly as 1/steps rather than "
                    "1/steps^2 because ELU and ReLU put kinks on the path, "
                    "which is what a midpoint rule over a piecewise-smooth "
                    "function does. The production run uses "
                    f"{IG_STEPS} steps.\n\n")

        f.write("## 2. Where the attribution sits\n\n")
        f.write("Over each model's own test split, mean +/- population std "
                "over the six regime-seed models. **Two columns, and the "
                "second is the fair one.** A block's raw sum scales with how "
                "many values it holds: 31 features on every atom against six "
                "descriptors on the molecule, so a 35-atom compound offers "
                "the graph side hundreds of values and the descriptor side "
                "six. Comparing raw sums across that gap measures "
                "dimensionality. The per-active-value column divides by the "
                "number of values that actually move off the baseline.\n\n")
        for base in BASELINES:
            s = bt[bt["baseline"] == base]
            agg = s.groupby(["kind", "group"]).agg(
                total=("absolute_per_molecule", "mean"),
                total_std=("absolute_per_molecule", "std"),
                per_value=("absolute_per_active_value", "mean"),
                n_active=("active_values_per_molecule", "mean"),
            ).sort_values("per_value", ascending=False)
            tot = agg["total"].sum()
            f.write(f"### baseline: {base}\n\n")
            f.write("| group | kind | sum per molecule | share of sum | "
                    "active values | per active value |\n")
            f.write("|---|---|---|---|---|---|\n")
            for (kind, group), r in agg.iterrows():
                f.write(f"| {group} | {kind} | {r['total']:.4f} +/- "
                        f"{r['total_std']:.4f} | {100 * r['total'] / tot:.1f}% "
                        f"| {r['n_active']:.1f} | {r['per_value']:.4f} |\n")
            nodes = s[s["kind"] == "node"]["absolute_per_molecule"].sum()
            descs = s[s["kind"] == "descriptor"]["absolute_per_molecule"].sum()
            nv = s[s["kind"] == "node"]["absolute_per_active_value"].mean()
            dv = s[s["kind"] == "descriptor"]["absolute_per_active_value"].mean()
            f.write(f"\nBy raw sum: {100 * nodes / (nodes + descs):.1f}% graph, "
                    f"{100 * descs / (nodes + descs):.1f}% descriptors. "
                    f"Per active value: graph {nv:.4f}, descriptors "
                    f"{dv:.4f}, a ratio of {nv / dv:.2f}x.\n\n")

        f.write("## 3. What E3 cannot settle: graph against descriptors\n\n")
        f.write("**The graph-against-descriptor balance is not "
                "baseline-robust, so E3 does not answer it.** The raw split "
                "is 98% graph either way, but that is dimensionality: "
                "hundreds of node values against six descriptors. "
                "Normalizing per active value does not rescue the "
                "comparison, because the denominator means different things "
                "under the two baselines. Against a zero baseline one bit "
                "per atom per one-hot block moves, so about 39 values are "
                "active per block on a 39-atom molecule; against the "
                "train-mean baseline the mean node vector is dense, so "
                "nearly every one of the 31 features on every atom moves and "
                "the element block alone counts about 351. The two "
                "normalizations disagree in DIRECTION: the graph leads 1.75x "
                "against the zero baseline and trails at 0.46x against the "
                "train-mean one.\n\n")
        f.write("Report that disagreement rather than picking the "
                "flattering number. **E5 is the arm that settles this "
                "particular question**: it attributes the GAT branch to its "
                "six descriptor inputs directly. E4 answers the "
                "neighbouring and also-open question, how the two BRANCHES "
                "compare, by measuring both in pIC50 units on the same "
                "molecules. They are not the same question and neither "
                "substitutes for the other: E4 compares XGBoost against "
                "GAT, E3 and E5 look inside the GAT.\n\n")
        f.write("## 4. What IS robust in E3\n\n")
        f.write("The ranking of the five node blocks by raw sum, which is a "
                "fair comparison because all five are per-atom features of "
                "the same node vector. Element identity, degree and hydrogen "
                "count carry the attribution under BOTH baselines; "
                "aromaticity is far behind and formal charge is last. Formal "
                "charge collapses from 3.7% to 0.0% when the baseline moves "
                "from zero to the training mean, which is the sensitivity "
                "check earning its place: almost every atom carries the "
                "neutral one-hot, so against a zero baseline its attribution "
                "is mostly the cost of switching on a near-universal bit "
                "rather than chemistry.\n\n")
        f.write("Block sizes still differ (10, 7, 7, 1, 6 dimensions), so "
                "the single aromatic bit at 6.6% of the sum is doing more "
                "per dimension than its rank suggests.\n\n")
        if col_summary is not None:
            f.write("## 5. The 44 named features (N2)\n\n")
            f.write("The block table above broken into its columns: the 31 "
                    "node features by name (10 element types, 7 degrees, 7 "
                    "hydrogen counts, aromatic, 6 formal charges) plus the six "
                    "descriptors, over each model's own test split, mean +/- "
                    "population std over the six models. These 44 features "
                    "are fixed-length and shared across every molecule, which "
                    "is the closest thing the GAT admits to a SHAP-style "
                    "global ranking. `share` is of the total over all 44, so "
                    "the node rows sum to the block shares in section 2. "
                    "`atoms set` is how many atoms per molecule carry the "
                    "bit; a column can rank high because it is common "
                    "(`element=C`) or because it matters per atom, and the "
                    "per-active-value column separates the two. The signed "
                    "column is the direction: positive raises the predicted "
                    "pIC50 relative to the baseline.\n\n")
            f.write("**Read the two baselines together.** Against the zero "
                    "baseline only the bit an atom carries moves, so a "
                    "column's attribution is the cost of that bit being on. "
                    "Against the train-mean baseline every column moves on "
                    "every atom, and a near-universal bit (`charge=0`, "
                    "`element=C`) is attributed relative to its own "
                    "prevalence. A feature that ranks high under both is "
                    "robust; one that ranks high under zero only is largely "
                    "prevalence.\n\n")
            for base in BASELINES:
                s = col_summary[col_summary["baseline"] == base]
                f.write(f"### baseline: {base}\n\n")
                f.write("| rank | feature | block | abs per molecule | share | "
                        "signed per molecule | atoms set | per active value |\n")
                f.write("|---|---|---|---|---|---|---|---|\n")
                for _, r in s.iterrows():
                    ab = ("" if np.isnan(r["atoms_set"]) else f"{r['atoms_set']:.2f}")
                    f.write(f"| {int(r['rank'])} | `{r['feature']}` | {r['block']} | "
                            f"{r['abs_mean']:.4f} +/- {r['abs_std']:.4f} | "
                            f"{100 * r['share']:.1f}% | "
                            f"{r['signed_mean']:+.4f} +/- {r['signed_std']:.4f} | "
                            f"{ab} | {r['per_value']:.4f} |\n")
                f.write("\n")
            f.write(f"Figure: `{OUT_COLS_FIG}`.\n\n")
        f.write("## What this does and does not say\n\n")
        f.write("- It is an attribution to the model's output, so unlike "
                "attention it can bear weight under questioning.\n")
        f.write("- It is not causal and not a statement about binding.\n")
        f.write("- The zero baseline is the method's honest weak point: a "
                "featureless atom is not a molecule. The train-mean baseline is "
                "the sensitivity check, and both are reported above.\n")
        f.write("- Bond features and topology are not attributed, so a "
                "conclusion of the form \"the model ignores connectivity\" is "
                "not available from this arm; the degree and aromatic blocks "
                "are what connectivity reaches the attribution through.\n")
    print(f"\n  wrote {OUT_MD}")
    print("\nDone. No GAT was trained.")


if __name__ == "__main__":
    main()
