"""
08_e4_occlusion.py  --  explainability arm E4: fragment occlusion, the only
                        method that puts both branches on one scale


WHY E4 IS NOW LOAD-BEARING RATHER THAN NEXT IN A LIST
-----------------------------------------------------
E1 attributes the XGBoost branch in SHAP units. E3 attributes the GAT branch in
integrated-gradient units. Those do not compare, and E3 measured that even
inside the GAT branch the graph-against-descriptor balance flips direction with
the attribution baseline (1.75x one way, 0.46x the other). So neither arm can
say which branch is more sensitive to what.

Occlusion can. Delete a fragment, re-predict, and the answer is in pIC50 for
both branches and for the blend. "Remove this ring and the graph branch moves
by X while the tabular branch moves by Y" is one scale, one unit, one sentence.

WHAT IS OCCLUDED
----------------
  atom         every single atom, case studies only. Directly comparable to
               E2's per-atom attention and E3's per-atom integrated gradients.
  ring system  fused rings merged into one system, so a naphthalene is removed
               whole rather than as two overlapping halves.
  BRICS        retrosynthetically meaningful fragments from
               `BRICS.FindBRICSBonds`, which is what a chemist would call a
               piece of the molecule.

Deletion keeps the largest remaining connected fragment and re-sanitizes.
Removals that cannot be sanitized are COUNTED AND REPORTED, not silently
dropped: breaking one atom out of an aromatic ring usually fails, and the skip
rate is a property of the method the chapter should state.

THE RESERVATION, WHICH IS NOT OPTIONAL
---------------------------------
Deleting a fragment produces a molecule that may be chemically implausible and
in most cases was never synthesized. **This measures the model's sensitivity,
not a structure-activity relationship.** Do not present an occlusion delta as
SAR. It says what the model does when a piece disappears, which is a statement
about the model.

PROVENANCE
----------
The GAT branch is the cached `phase5_gat_final_*.pt`, read-only. The XGBoost
branch is not cached anywhere as a fitted model, so it is refitted here with the
hero recipe verbatim, and then CHECKED against `test_tab` recorded in
`arm3a_oof_{regime}_seed{seed}.npz` from the same run family. If the refit does
not reproduce the recorded test predictions, the run stops: an occlusion delta
from a different model is not a delta on the published system. The Ridge blend
weights are read from the same bundle rather than refitted.

  Run:  cd code/important-improvements && python -u 08_e4_occlusion.py
        (GPU if present; the six XGBoost refits dominate, ~20-30 min)

Outputs (results/):
  e4_occlusion_fragments_pIC50.csv   one row per fragment, model and branch
  e4_occlusion_atoms_pIC50.csv       per-atom deltas, case studies
  e4_branch_scale_pIC50.csv          the common-scale comparison
  e4_occlusion_pIC50.md
"""
import os

import numpy as np
import pandas as pd

import tam_config as C

import torch
from torch_geometric.loader import DataLoader as GeoLoader

from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

import axl_common
from axl_common import get_split, featurize_tabular, set_seed, REGIMES, SEEDS, MORGAN_BITS
from axl_gat import (HybridGAT, build_graphs, scale_graphs, smiles_to_graph,
                     GAT_OPTUNA, EDGE_DIM, device)

axl_common.MASTER_CSV = C.MASTER_CSV       # trap 1: set it ON the module
RDLogger.DisableLog("rdApp.*")

N_SPLITS = 5
N_TEST_SAMPLE = 60          # molecules sampled from each model's test split
TAB_TOLERANCE = 1e-3        # pIC50, for the refit-against-recorded check

# COPIED VERBATIM from axl_ensemble.XGB_ENS_PARAMS via
# code/training/run_shap_ensemble.py, so this reproduction is pinned to what
# the recorded run used rather than to whatever this folder says today.
XGB_ENS_PARAMS = dict(
    n_estimators=2000, learning_rate=0.016, max_depth=10,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
    reg_alpha=8.65e-07, reg_lambda=5.7894430850925405, gamma=0.025,
    tree_method="hist", eval_metric="mae", early_stopping_rounds=20,
    n_jobs=-1, verbosity=0,
)

OXINDOLE_SMARTS = "O=C1Nc2ccccc2C1"        # chemotype_name_collisions.py:67
OXINDOLE_EXPECTED = 9
RECORDED_RANKING = os.path.join("..", "novel-compound-scoring", "results",
                                "novel_ranking_pIC50_br.csv")

OUT_FRAG = os.path.join(C.RESULTS_DIR, C.tracked("e4_occlusion_fragments.csv"))
OUT_ATOM = os.path.join(C.RESULTS_DIR, C.tracked("e4_occlusion_atoms.csv"))
OUT_SCALE = os.path.join(C.RESULTS_DIR, C.tracked("e4_branch_scale.csv"))
OUT_MD = os.path.join(C.RESULTS_DIR, C.tracked("e4_occlusion.md"))


# --------------------------------------------------------------------------- #
#  Fragmentation
# --------------------------------------------------------------------------- #
def ring_systems(mol):
    """Fused rings merged into single systems, as lists of atom indices.

    Merged rather than per-ring so a naphthalene is removed whole. Two rings
    sharing any atom belong to one system.
    """
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    merged = []
    for r in rings:
        hit = [m for m in merged if m & r]
        for m in hit:
            merged.remove(m)
            r = r | m
        merged.append(r)
    return [sorted(m) for m in merged]


def brics_fragments(mol):
    """Atom sets of the pieces BRICS bond cleavage produces.

    `FindBRICSBonds` gives retrosynthetically meaningful bonds. Breaking all of
    them at once and taking the resulting connected components gives the pieces
    a chemist would name, without needing the dummy-labelled SMILES.
    """
    bonds = [b[0] for b in BRICS.FindBRICSBonds(mol)]
    if not bonds:
        return []
    ids = []
    for a, b in bonds:
        bd = mol.GetBondBetweenAtoms(int(a), int(b))
        if bd is not None:
            ids.append(bd.GetIdx())
    if not ids:
        return []
    frag = Chem.FragmentOnBonds(mol, ids, addDummies=False)
    pieces = Chem.GetMolFrags(frag)
    # A piece that is the whole molecule is not an occlusion.
    return [sorted(p) for p in pieces if 0 < len(p) < mol.GetNumAtoms()]


def delete_atoms(mol, idxs):
    """Remove atoms, keep the largest remaining fragment, re-sanitize.

    Returns None when the result cannot be sanitized, which happens routinely
    when a single atom is pulled out of an aromatic ring. Those are counted by
    the caller rather than hidden.
    """
    rw = Chem.RWMol(mol)
    for i in sorted(idxs, reverse=True):
        rw.RemoveAtom(int(i))
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    parts = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
    if not parts:
        return None
    keep = max(parts, key=lambda f: f.GetNumAtoms())
    if keep.GetNumAtoms() == 0:
        return None
    try:
        Chem.SanitizeMol(keep)
    except Exception:
        return None
    return keep


def occlusions(mol, include_atoms):
    """Every occlusion to try: (kind, atom indices, label)."""
    out = []
    if include_atoms:
        for a in range(mol.GetNumAtoms()):
            out.append(("atom", [a],
                        f"{mol.GetAtomWithIdx(a).GetSymbol()}{a}"))
    for rs in ring_systems(mol):
        out.append(("ring_system", rs, f"ring[{len(rs)}]"))
    for fr in brics_fragments(mol):
        out.append(("brics", fr, f"brics[{len(fr)}]"))
    return out


# --------------------------------------------------------------------------- #
#  Prediction
# --------------------------------------------------------------------------- #
def _fit_global_scaler(train_graphs):
    """The StandardScaler `scale_graphs` fits on the training graphs' globals.

    `scale_graphs` fits and applies in one call and does not return the scaler,
    so scoring N occlusion batches through it would refit over all 2,988
    training graphs N times. This fits once. It is a replication of the helper,
    not an edit to it, and `_check_scaler_replication` verifies the two agree
    before any delta is computed.
    """
    return StandardScaler().fit(
        np.array([g.raw_global.numpy() for g in train_graphs]))


def _apply_global_scaler(sc, graphs):
    """`scale_graphs`'s inner apply(), verbatim, with the scaler passed in."""
    from torch_geometric.data import Data
    sv = sc.transform(np.array([g.raw_global.numpy() for g in graphs]))
    return [Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr, y=g.y,
                 global_features=torch.tensor(sv[k], dtype=torch.float).unsqueeze(0))
            for k, g in enumerate(graphs)]


def _check_scaler_replication(sc, train_graphs, probe):
    """Assert the replication above matches the helper it copies."""
    _, ref = scale_graphs(train_graphs, probe)
    mine = _apply_global_scaler(sc, probe)
    d = max(float(torch.max(torch.abs(a.global_features - b.global_features)))
            for a, b in zip(ref, mine))
    assert d < 1e-6, (
        f"the local global-feature scaler does not match axl_gat.scale_graphs "
        f"(max abs diff {d:.2e}); every GAT prediction below would be on "
        f"differently scaled descriptors")
    return d


class Branches:
    """Both branches of one (regime, seed) model, ready to score any SMILES."""

    def __init__(self, model, scaler_desc, xgb_model, scaler_glob, w_tab, w_gat):
        self.model = model
        self.scaler_desc = scaler_desc
        self.xgb = xgb_model
        self.scaler_glob = scaler_glob
        self.w_tab, self.w_gat = w_tab, w_gat

    def predict(self, smiles_list):
        """(tab, gat, ensemble) predictions. Unparseable entries give NaN."""
        n = len(smiles_list)
        tab = np.full(n, np.nan)
        gat = np.full(n, np.nan)

        X, _ = featurize_tabular(smiles_list)
        Xs = np.hstack([X[:, :MORGAN_BITS],
                        self.scaler_desc.transform(X[:, MORGAN_BITS:])])
        tab = self.xgb.predict(Xs)

        graphs, keep = [], []
        for i, s in enumerate(smiles_list):
            g = smiles_to_graph(s, 0.0)
            if g is not None:
                graphs.append(g)
                keep.append(i)
        if graphs:
            scaled = _apply_global_scaler(self.scaler_glob, graphs)
            preds = []
            with torch.no_grad():
                for data in GeoLoader(scaled, batch_size=64, shuffle=False):
                    data = data.to(device)
                    preds.append(self.model(data).cpu().numpy())
            gat[keep] = np.concatenate(preds)
        return tab, gat, self.w_tab * tab + self.w_gat * gat


def build_branches(regime, seed):
    """Load the cached GAT, refit the XGBoost branch, check it, read the blend."""
    set_seed(seed)
    tr, va, te = get_split(regime, seed)
    full = pd.concat([tr, va]).reset_index(drop=True)
    C.log_count("train+val pool", len(tr) + len(va), len(full))
    y_full = full["pIC50"].to_numpy(dtype=float)

    full_g = build_graphs(full)
    assert len(full_g) == len(full), "trap 8: graphs lost"
    sc_glob = _fit_global_scaler(full_g)
    dd = _check_scaler_replication(sc_glob, full_g, full_g[:16])
    print(f"  global-feature scaler matches scale_graphs to {dd:.1e}")

    ck = torch.load(C.model_cache(f"phase5_gat_final_{regime}_seed{seed}.pt"),
                    map_location=device, weights_only=False)
    ndim = full_g[0].num_node_features
    assert ck["ndim"] == ndim and ck["config"] == GAT_OPTUNA
    assert ck["regime"] == regime and ck["seed"] == seed
    model = HybridGAT(ndim, EDGE_DIM, GAT_OPTUNA["hidden_dim"],
                      GAT_OPTUNA["heads"], GAT_OPTUNA["dropout_rate"],
                      GAT_OPTUNA["num_layers"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    # ---- the XGBoost branch, refitted with the hero recipe verbatim -------- #
    Xf_raw, _ = featurize_tabular(full["Isomeric_SMILES"])
    fps_f, desc_f = Xf_raw[:, :MORGAN_BITS], Xf_raw[:, MORGAN_BITS:]
    best_iters = []
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for tri, vli in kf.split(np.arange(len(y_full))):
        sc = StandardScaler().fit(desc_f[tri])
        m = xgb.XGBRegressor(random_state=seed, **XGB_ENS_PARAMS)
        m.fit(np.hstack([fps_f[tri], sc.transform(desc_f[tri])]), y_full[tri],
              eval_set=[(np.hstack([fps_f[vli], sc.transform(desc_f[vli])]),
                         y_full[vli])], verbose=False)
        best_iters.append(m.best_iteration)
    med = int(np.median(best_iters))
    sc_full = StandardScaler().fit(desc_f)
    pf = {k: v for k, v in XGB_ENS_PARAMS.items() if k != "early_stopping_rounds"}
    pf["n_estimators"] = med
    xgb_final = xgb.XGBRegressor(random_state=seed, **pf).fit(
        np.hstack([fps_f, sc_full.transform(desc_f)]), y_full)

    # ---- provenance: does the refit reproduce the recorded test row? ------- #
    bundle = np.load(C.model_cache(f"arm3a_oof_{regime}_seed{seed}.npz"),
                     allow_pickle=True)
    Xt_raw, _ = featurize_tabular(te["Isomeric_SMILES"])
    tab_test = xgb_final.predict(
        np.hstack([Xt_raw[:, :MORGAN_BITS],
                   sc_full.transform(Xt_raw[:, MORGAN_BITS:])]))
    rec = np.asarray(bundle["test_tab"], dtype=float)
    assert len(rec) == len(tab_test), f"{len(rec)} against {len(tab_test)}"
    d = float(np.max(np.abs(rec - tab_test)))
    print(f"  XGBoost refit against recorded test_tab: max abs diff {d:.2e}")
    assert d < TAB_TOLERANCE, (
        f"the refitted XGBoost branch does not reproduce the recorded "
        f"test predictions in arm3a_oof_{regime}_seed{seed}.npz "
        f"(max abs diff {d:.2e} against a {TAB_TOLERANCE} tolerance). An "
        f"occlusion delta from a different model is not a delta on the "
        f"published system; stop and resolve it.")

    w = np.asarray(bundle["weights"], dtype=float).ravel()
    assert w.size == 2, f"expected 2 Ridge weights, got {w.size}"
    print(f"  recorded Ridge weights: tab={w[0]:.3f} gat={w[1]:.3f}")
    return Branches(model, sc_full, xgb_final, sc_glob, float(w[0]),
                    float(w[1])), te


# --------------------------------------------------------------------------- #
#  Case studies (the same six E2 and E3 used)
# --------------------------------------------------------------------------- #
def pick_case_studies():
    nv = pd.read_csv(C.novel_source(), encoding="utf-8-sig")
    lab2smi = dict(zip(nv[C.NOVEL_LABEL_COL].astype(str),
                       nv[C.NOVEL_ISO_COL].astype(str)))
    best_b = "B1"
    if os.path.exists(RECORDED_RANKING):
        rk = pd.read_csv(RECORDED_RANKING)
        bs = rk[rk["series"] == "B"].sort_values("rank")
        if len(bs):
            best_b = str(bs.iloc[0]["compound"])
    cases = [dict(name=n, smiles=lab2smi[n])
             for n in ["Br-8", "Br-9", "Br-1", "Start 0 (B-series)", best_b]]
    master = axl_common._load_master()
    patt = Chem.MolFromSmarts(OXINDOLE_SMARTS)
    hit = [i for i, s in enumerate(master["Isomeric_SMILES"])
           if (lambda m: m is not None and m.HasSubstructMatch(patt))(
               Chem.MolFromSmiles(str(s)))]
    C.log_count("master rows matching the oxindole core", len(master), len(hit))
    assert len(hit) == OXINDOLE_EXPECTED
    sub = master.iloc[hit]
    cases.append(dict(name="oxindole-control",
                      smiles=str(sub.loc[sub["pIC50"].idxmax(),
                                         "Isomeric_SMILES"])))
    print(f"  case studies: {[c['name'] for c in cases]}")
    return cases


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main():
    print("=" * 78)
    print("  E4: fragment occlusion, both branches on one scale")
    print("=" * 78)
    C.assert_same_master()
    print(f"  device = {device}")
    cases = pick_case_studies()

    frag_rows, atom_rows = [], []
    n_skipped = n_tried = 0

    for regime in REGIMES:
        for seed in SEEDS:
            print(f"\n--- {regime} seed {seed} " + "-" * 50)
            br, te = build_branches(regime, seed)

            # A deterministic sample of this model's own test split.
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(te), size=min(N_TEST_SAMPLE, len(te)),
                             replace=False)
            targets = [dict(name=c["name"], smiles=c["smiles"], scope="case")
                       for c in cases]
            targets += [dict(name=f"test{int(i)}",
                             smiles=str(te.iloc[int(i)]["Isomeric_SMILES"]),
                             scope="test") for i in idx]

            for t in targets:
                mol = Chem.MolFromSmiles(t["smiles"])
                if mol is None:
                    continue
                base_tab, base_gat, base_ens = br.predict([t["smiles"]])
                occ = occlusions(mol, include_atoms=(t["scope"] == "case"))
                variants, meta = [], []
                for kind, idxs, label in occ:
                    n_tried += 1
                    sub = delete_atoms(mol, idxs)
                    if sub is None:
                        n_skipped += 1
                        continue
                    variants.append(Chem.MolToSmiles(sub))
                    meta.append((kind, idxs, label, sub.GetNumAtoms()))
                if not variants:
                    continue
                tab, gat, ens = br.predict(variants)
                for k, (kind, idxs, label, n_left) in enumerate(meta):
                    row = dict(
                        molecule=t["name"], scope=t["scope"], regime=regime,
                        seed=seed, kind=kind, label=label,
                        n_removed=len(idxs), n_remaining=n_left,
                        fragment_smiles=Chem.MolFragmentToSmiles(
                            mol, atomsToUse=[int(i) for i in idxs],
                            canonical=True, isomericSmiles=False),
                        base_tab=float(base_tab[0]), base_gat=float(base_gat[0]),
                        base_ens=float(base_ens[0]),
                        delta_tab=float(tab[k] - base_tab[0]),
                        delta_gat=float(gat[k] - base_gat[0]),
                        delta_ens=float(ens[k] - base_ens[0]))
                    if kind == "atom" and t["scope"] == "case":
                        atom_rows.append(dict(
                            **{q: row[q] for q in
                               ("molecule", "regime", "seed", "label",
                                "delta_tab", "delta_gat", "delta_ens")},
                            atom_idx=int(idxs[0]),
                            symbol=mol.GetAtomWithIdx(int(idxs[0])).GetSymbol()))
                    else:
                        frag_rows.append(row)

    fd = pd.DataFrame(frag_rows)
    ad = pd.DataFrame(atom_rows)
    fd.to_csv(OUT_FRAG, index=False)
    ad.to_csv(OUT_ATOM, index=False)
    print(f"\n  wrote {OUT_FRAG}  ({len(fd)} fragment rows)")
    print(f"  wrote {OUT_ATOM}  ({len(ad)} atom rows)")
    C.log_count("occlusions attempted -> usable", n_tried, n_tried - n_skipped)

    report(fd, ad, n_tried, n_skipped)


def report(fd, ad, n_tried, n_skipped):
    print("\n" + "-" * 78)
    print("  THE COMMON SCALE: how far each branch moves when a piece is removed")
    print("  mean |delta pIC50|, over the sampled test molecules")
    rows = []
    t = fd[fd["scope"] == "test"]
    for kind in sorted(t["kind"].unique()):
        s = t[t["kind"] == kind]
        per_model = s.groupby(["regime", "seed"]).agg(
            tab=("delta_tab", lambda v: np.mean(np.abs(v))),
            gat=("delta_gat", lambda v: np.mean(np.abs(v))),
            ens=("delta_ens", lambda v: np.mean(np.abs(v))))
        corr = s.groupby(["regime", "seed"]).apply(
            lambda g: g["delta_tab"].corr(g["delta_gat"]), include_groups=False)
        rows.append(dict(
            kind=kind, n_rows=len(s),
            tab_mean=per_model["tab"].mean(), tab_std=per_model["tab"].std(ddof=0),
            gat_mean=per_model["gat"].mean(), gat_std=per_model["gat"].std(ddof=0),
            ens_mean=per_model["ens"].mean(), ens_std=per_model["ens"].std(ddof=0),
            branch_corr_mean=float(corr.mean()), branch_corr_std=float(corr.std(ddof=0))))
        r = rows[-1]
        print(f"    {kind:12s} n={len(s):5d}   XGBoost {r['tab_mean']:.4f} +/- "
              f"{r['tab_std']:.4f}   GAT {r['gat_mean']:.4f} +/- "
              f"{r['gat_std']:.4f}   blend {r['ens_mean']:.4f}")
        print(f"    {'':12s}         branch agreement (corr of the two deltas) "
              f"{r['branch_corr_mean']:+.3f} +/- {r['branch_corr_std']:.3f}")
    sc = pd.DataFrame(rows)
    sc.to_csv(OUT_SCALE, index=False)
    print(f"    wrote {OUT_SCALE}")

    print(f"\n  occlusions that could not be sanitized: {n_skipped} of "
          f"{n_tried} ({100 * n_skipped / max(n_tried, 1):.1f}%)")
    if len(ad):
        pa = ad.groupby(["molecule", "atom_idx", "symbol"]).agg(
            gat=("delta_gat", "mean"), tab=("delta_tab", "mean")).reset_index()
        print("\n  per-atom occlusion, the three atoms each branch misses most")
        for mol in sorted(pa["molecule"].unique()):
            s = pa[pa["molecule"] == mol]
            g = s.nsmallest(3, "gat")
            b = s.nsmallest(3, "tab")
            print(f"    {mol:22s} GAT {', '.join(f'{r.symbol}{r.atom_idx}' for r in g.itertuples())}"
                  f"   XGB {', '.join(f'{r.symbol}{r.atom_idx}' for r in b.itertuples())}")
    print("-" * 78)
    write_note(fd, ad, sc, n_tried, n_skipped)


def write_note(fd, ad, sc, n_tried, n_skipped):
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# E4: fragment occlusion\n\n")
        f.write("**The reservation first, because it is not optional.** Deleting a "
                "fragment produces a molecule that may be chemically "
                "implausible and in most cases was never synthesized. This "
                "measures the MODEL'S SENSITIVITY, not a structure-activity "
                "relationship. An occlusion delta is a statement about the "
                "model.\n\n")
        f.write("Delete an atom, a fused ring system or a BRICS fragment, keep "
                "the largest remaining piece, re-sanitize, and re-predict with "
                "the XGBoost branch, the GAT branch and the Ridge blend. The "
                "GAT is the cached `phase5_gat_final_*.pt`; the XGBoost branch "
                "is refitted with the hero recipe and checked against the "
                "`test_tab` recorded in `arm3a_oof_*.npz` before any delta is "
                "computed. Blend weights are read from the same bundle, not "
                "refitted.\n\n")
        f.write(f"{n_skipped} of {n_tried} occlusions "
                f"({100 * n_skipped / max(n_tried, 1):.1f}%) could not be "
                "sanitized and are reported rather than hidden; pulling one "
                "atom out of an aromatic ring usually fails.\n\n")

        f.write("## The common scale\n\n")
        f.write("Mean absolute change in predicted pIC50 when a piece is "
                "removed, over the sampled test molecules, mean +/- population "
                "std across the six regime-seed models. **This is the "
                "comparison E1 and E3 could not make**: same unit, same "
                "molecules, both branches.\n\n")
        f.write("| occlusion | rows | XGBoost branch | GAT branch | blend | "
                "branch agreement |\n|---|---|---|---|---|---|\n")
        for _, r in sc.iterrows():
            f.write(f"| {r['kind']} | {int(r['n_rows'])} | "
                    f"{r['tab_mean']:.4f} +/- {r['tab_std']:.4f} | "
                    f"{r['gat_mean']:.4f} +/- {r['gat_std']:.4f} | "
                    f"{r['ens_mean']:.4f} +/- {r['ens_std']:.4f} | "
                    f"{r['branch_corr_mean']:+.3f} +/- "
                    f"{r['branch_corr_std']:.3f} |\n")
        f.write("\n`branch agreement` is the correlation between the two "
                "branches' deltas over the same occlusions. It is the seed of "
                "arm E6: a low value means the branches respond to different "
                "chemistry, which is the argument for stacking them at all.\n\n")

        f.write("## Per-atom occlusion, case studies\n\n")
        f.write("Directly comparable to E2's attention and E3's integrated "
                "gradients, since all three are now per atom on the same six "
                "molecules. Mean delta over the six models; negative means "
                "removing the atom LOWERS the prediction.\n\n")
        if len(ad):
            pa = ad.groupby(["molecule", "atom_idx", "symbol"]).agg(
                gat=("delta_gat", "mean"), tab=("delta_tab", "mean"),
                ens=("delta_ens", "mean")).reset_index()
            f.write("| molecule | atoms the GAT misses most | atoms XGBoost "
                    "misses most |\n|---|---|---|\n")
            for mol in sorted(pa["molecule"].unique()):
                s = pa[pa["molecule"] == mol]
                g = ", ".join(f"{r.symbol}{r.atom_idx} ({r.gat:+.2f})"
                              for r in s.nsmallest(3, "gat").itertuples())
                b = ", ".join(f"{r.symbol}{r.atom_idx} ({r.tab:+.2f})"
                              for r in s.nsmallest(3, "tab").itertuples())
                f.write(f"| {mol} | {g} | {b} |\n")
        f.write("\n## What this settles and what it does not\n\n")
        f.write("- It puts both branches in pIC50 units on the same "
                "molecules, which is what E3 could not do.\n")
        f.write("- It is not SAR and not causal.\n")
        f.write("- An occluded molecule is off the training distribution, so "
                "part of any delta is the model meeting chemistry it has not "
                "seen. That is the same applicability-domain effect the paper "
                "reports elsewhere, arriving from the inside.\n")
    print(f"\n  wrote {OUT_MD}")
    print("\nDone. The GAT was read from cache; the XGBoost branch was "
          "refitted and verified against the recorded predictions.")


if __name__ == "__main__":
    main()
