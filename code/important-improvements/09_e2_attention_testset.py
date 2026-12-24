"""
09_e2_attention_testset.py  --  explainability arm E2, extended to the held-out
                                test split (item N1 in the project notes)

WHY THIS FILE EXISTS
--------------------
`06_e2_attention.py` measured head specialization and seed agreement over its
six case studies, five of which are novel compounds that are out of domain
(max Tanimoto 0.175 to 0.382). The seed-agreement figure from that run was
written into the project notes point 6b as a general property of
the model, and it may not be one: two models asked about chemistry neither has
seen have every reason to disagree more than they would on familiar compounds,
and the case-study run cannot separate extrapolation from seed sensitivity.

This script re-measures both statistics over each model's own held-out test
split, the way E3 and E4 already aggregate, and demotes the case studies to
illustrations. Nothing is trained: the six `phase5_gat_final_*.pt` checkpoints
in `code/tam-chemberta/cache/` are read exactly as E2 reads them, and the
attention forward is imported from `06_e2_attention.py` rather than copied.

THE ONE DESIGN PROBLEM, AND HOW IT IS HANDLED
---------------------------------------------
The seed IS the partition seed, so the three models of a regime hold out
different molecules. Seed agreement needs the same molecule under two models,
and the only molecules neither model has trained on are the pairwise
intersections of the test splits:

    random    42&79: 34   42&137: 27   79&137: 37   all three: 2   union: 900
    scaffold  42&79: 26   42&137: 32   79&137: 13   all three: 0   union: 925

So agreement is reported two ways, and the strict one is the headline:

  strict    over the pairwise intersections: held out by BOTH models. Small n
            per pair (13 to 37) but the only clean measure. Pooled per regime
            it is 71 to 98 molecule-pair maps per layer.
  stratified over the union of the three test splits, every molecule scored by
            all three models. Each (molecule, pair) is labelled `both_held_out`
            or `one_held_out` (the other model trained on it). This is the
            check that the strict figure is not small-n noise, and it asks a
            second question for free: does training on a molecule change where
            the model looks at it?

FAMILIARITY IS MEASURED, NOT ARGUED
-----------------------------------
Every scored molecule gets its max Tanimoto (Morgan r=2, 2048 bits, the
project convention from `02_ad_threshold.py`) to the scoring model's train+val
pool. For a molecule pair the familiarity is the MIN over the two models, i.e.
the less familiar of the two views. Seed agreement is then reported against
familiarity, which is the question N1 was raised to answer.

HEAD INDICES ARE NOT COMPARABLE ACROSS SEEDS. Same rule as E2: per-head numbers
stay within one model; everything cross-seed is layer level over head-averaged
maps, which is permutation invariant.

  Run:  cd code/important-improvements && python -u 09_e2_attention_testset.py
        (GPU if present; minutes; no training)

Outputs (results/ and figures/):
  e2t_head_specialisation_testset_pIC50.csv  per held-out molecule, model, layer
  e2t_seed_agreement_testset_pIC50.csv       per molecule, seed pair, layer
  e2t_summary_pIC50.csv                      the aggregates, beside E2's
                                             case-study values read from its CSVs
  e2t_attention_testset_pIC50.md             the note
  figures/e2t_seed_agreement_vs_familiarity.png
"""
import os
import importlib
import itertools

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator

import tam_config as C

# tam_config first: it sets CUBLAS_WORKSPACE_CONFIG before torch initializes.
import torch
from torch_geometric.loader import DataLoader as GeoLoader

import axl_common
from axl_common import get_split, REGIMES, SEEDS
from axl_gat import HybridGAT, build_graphs, scale_graphs, GAT_OPTUNA, EDGE_DIM, device

# The attention forward and the reference aggregator come from E2 itself, so
# this file cannot drift from it. A module whose name starts with a digit has
# to be imported by string.
_E2 = importlib.import_module("06_e2_attention")
forward_with_attention = _E2.forward_with_attention

# Trap 1: MASTER_CSV must be set ON THE MODULE, not as a local name here.
axl_common.MASTER_CSV = C.MASTER_CSV
RDLogger.DisableLog("rdApp.*")

# Morgan r=2, 2048 bits: the project convention (02_ad_threshold.py:99).
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# Familiarity bins for the tables. 0.5 is the Haque2026ALK cut-off the AD
# analysis uses as its primary criterion; the rest are just even steps.
FAMILIARITY_BINS = [0.0, 0.5, 0.7, 0.85, 1.0001]
FAMILIARITY_LABELS = ["<0.50", "0.50-0.70", "0.70-0.85", ">=0.85"]

E2_HEADS_CSV = os.path.join(C.RESULTS_DIR, C.tracked("e2_head_specialisation.csv"))
E2_LAYER_CSV = os.path.join(C.RESULTS_DIR, C.tracked("e2_attention_layer_seed.csv"))

OUT_HEADS = os.path.join(C.RESULTS_DIR, C.tracked("e2t_head_specialisation_testset.csv"))
OUT_AGREE = os.path.join(C.RESULTS_DIR, C.tracked("e2t_seed_agreement_testset.csv"))
OUT_SUMMARY = os.path.join(C.RESULTS_DIR, C.tracked("e2t_summary.csv"))
OUT_MD = os.path.join(C.RESULTS_DIR, C.tracked("e2t_attention_testset.md"))
OUT_FIG = os.path.join(C.FIG_DIR, "e2t_seed_agreement_vs_familiarity.png")


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def aggregate_fast(edge_index, alpha, n_atoms):
    """Vectorized twin of `06_e2_attention.aggregate`; checked against it once."""
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()
    a = alpha.detach().cpu().numpy()
    heads = a.shape[1]
    paid = np.zeros((n_atoms, heads))
    selfa = np.zeros((n_atoms, heads))
    keep = src < n_atoms
    np.add.at(paid, src[keep], a[keep])
    loop = keep & (src == dst)
    selfa[src[loop]] = a[loop]
    return paid / n_atoms, selfa


def pairwise_head_corr(paid):
    """Mean and min pairwise correlation between the heads' atom maps."""
    hh = paid.shape[1]
    cors = []
    for i in range(hh):
        for j in range(i + 1, hh):
            if np.std(paid[:, i]) > 0 and np.std(paid[:, j]) > 0:
                cors.append(np.corrcoef(paid[:, i], paid[:, j])[0, 1])
    if not cors:
        return np.nan, np.nan
    return float(np.mean(cors)), float(np.min(cors))


def fps_of(smiles_list):
    out = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(str(s))
        assert m is not None, f"unparseable master SMILES {s!r}"
        out.append(_GEN.GetFingerprint(m))
    return out


def max_tanimoto(query_fps, ref_fps):
    return np.array([max(DataStructs.BulkTanimotoSimilarity(q, ref_fps))
                     for q in query_fps])


def corr_or_nan(u, v):
    if np.std(u) > 0 and np.std(v) > 0:
        return float(np.corrcoef(u, v)[0, 1])
    return np.nan


def pop_std(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.std(x, ddof=0)) if len(x) else np.nan


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main():
    print("=" * 78)
    print("  E2 on the held-out test split: head specialization and seed agreement")
    print("=" * 78)
    C.assert_same_master()
    print(f"  device = {device}")
    torch.manual_seed(0)      # nothing stochastic runs in eval; logged anyway

    head_rows, agree_rows, sanity = [], [], []
    checked_aggregator = False

    for regime in REGIMES:
        print(f"\n=== {regime} " + "=" * 64)
        splits = {seed: get_split(regime, seed) for seed in SEEDS}
        held = {seed: set(splits[seed][2]["Isomeric_SMILES"].astype(str))
                for seed in SEEDS}
        for a, b in itertools.combinations(SEEDS, 2):
            print(f"  held out by both {a} and {b}: {len(held[a] & held[b])}")

        # The union of the three test splits, in master order, scored by all
        # three models. Labels come with it so build_graphs can be reused.
        master = axl_common._load_master()
        union_mask = master["Isomeric_SMILES"].astype(str).isin(
            set().union(*held.values()))
        union_df = master[union_mask].reset_index(drop=True)
        C.log_count("master rows held out by at least one seed",
                    len(master), len(union_df))
        union_smi = union_df["Isomeric_SMILES"].astype(str).tolist()
        union_fps = fps_of(union_smi)
        union_mols = [Chem.MolFromSmiles(s) for s in union_smi]
        union_g = build_graphs(union_df)
        assert len(union_g) == len(union_df), "trap 8: graphs lost on the union"

        # maps[seed][i] = list over layers of head-averaged atom vectors
        maps = {}
        famil = {}          # famil[seed][i] = max Tanimoto of union molecule i

        for seed in SEEDS:
            print(f"\n--- {regime} seed {seed} " + "-" * 50)
            tr, va, te = splits[seed]
            full = pd.concat([tr, va]).reset_index(drop=True)
            C.log_count("train+val pool", len(tr) + len(va), len(full))
            full_g = build_graphs(full)
            assert len(full_g) == len(full), "trap 8: graphs lost"
            _, union_s = scale_graphs(full_g, union_g)

            pool_fps = fps_of(full["Isomeric_SMILES"].astype(str))
            famil[seed] = max_tanimoto(union_fps, pool_fps)
            own = np.array([s in held[seed] for s in union_smi])
            C.log_count("union molecules held out by this seed",
                        len(union_smi), int(own.sum()))
            assert int(own.sum()) == len(te), "held-out count against the split"
            # A molecule this model trained on must be near-identical to
            # something in its pool: itself. Tripwire on the pool/fps pairing.
            assert famil[seed][~own].min() > 0.999, "trained-on molecule not in pool"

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

            maps[seed] = []
            preds = np.full(len(union_smi), np.nan)
            loader = GeoLoader(union_s, batch_size=1, shuffle=False)
            with torch.no_grad():
                for i, data in enumerate(loader):
                    data = data.to(device)
                    pred, alphas = forward_with_attention(model, data)
                    preds[i] = float(pred.item())
                    n_atoms = union_mols[i].GetNumAtoms()
                    assert int(data.x.shape[0]) == n_atoms, "atom count mismatch"
                    per_layer = []
                    for li, (ei, al) in enumerate(alphas, start=1):
                        paid, selfa = aggregate_fast(ei, al, n_atoms)
                        if not checked_aggregator:
                            p0, s0 = _E2.aggregate(ei, al, n_atoms)
                            assert np.allclose(paid, p0) and np.allclose(selfa, s0)
                            checked_aggregator = True
                            print("  aggregator checked against 06_e2_attention.aggregate")
                        per_layer.append(paid.mean(axis=1))
                        if own[i]:
                            mc, mn = pairwise_head_corr(paid)
                            hm = paid.mean(axis=1)
                            head_rows.append(dict(
                                regime=regime, seed=seed, layer=li,
                                smiles=union_smi[i], n_atoms=n_atoms,
                                max_tanimoto_to_pool=float(famil[seed][i]),
                                pIC50=float(union_df.loc[i, "pIC50"]),
                                prediction=preds[i],
                                mean_pairwise_head_corr=mc,
                                min_pairwise_head_corr=mn,
                                mean_self_attn=float(selfa.mean()),
                                max_atom_attn=float(hm.max()),
                                attn_concentration_top3=float(
                                    np.sort(hm)[::-1][:3].sum())))
                    maps[seed].append(per_layer)

            y = union_df["pIC50"].to_numpy()
            rmse = float(np.sqrt(np.mean((preds[own] - y[own]) ** 2)))
            rmse_in = float(np.sqrt(np.mean((preds[~own] - y[~own]) ** 2)))
            sanity.append(dict(regime=regime, seed=seed, n_test=int(own.sum()),
                               gat_test_rmse=rmse, n_trained_on=int((~own).sum()),
                               gat_rmse_on_trained=rmse_in))
            print(f"  sanity: GAT-branch RMSE on its own test split {rmse:.3f} "
                  f"(n={int(own.sum())}); on molecules it trained on "
                  f"{rmse_in:.3f}. Not a result; a check that the checkpoint "
                  f"and scaler pair correctly.")

        # ---- seed agreement over the union, both strata ------------------- #
        n_layers = len(maps[SEEDS[0]][0])
        for a, b in itertools.combinations(SEEDS, 2):
            for i, s in enumerate(union_smi):
                in_a, in_b = s in held[a], s in held[b]
                # [REMEDIATION band 0.11 -- SPECIFICATION, NOT APPLIED.
                # important-improvements/ is FROZEN: the paper cites E1 to
                # E7.]
                #
                # TWO DEFECTS ON TWO LINES, and both are visible in row 1 of
                # the committed file, which reads
                # `one_held_out, False, False, 1.0`.
                #
                # (1) `stratum` is a two-valued flag over a three-valued fact.
                # `union_smi` spans the held-out sets of ALL THREE seeds, so
                # for this pair (a, b) a molecule held out only by the THIRD
                # seed was trained on by BOTH a and b, and the else-branch
                # still calls it `one_held_out`. The docstring says that label
                # means "the other model trained on it" and the figure legend
                # at :446 reads "held out by one model, trained on by the
                # other". Neither is true of those rows. Measured at layer 3:
                # 806 of the 2,602 random rows carrying that label and 854 of
                # the 2,704 scaffold rows are neither-held-out, about 31 per
                # cent of the LABEL and 29.9 and 30.8 per cent of the layer.
                #
                # (2) `fam` is the minimum over two pools that BOTH contain
                # the molecule whenever neither model held it out, so it is
                # the molecule's similarity to itself, 1.0, by construction.
                # The `familiarity_min == 1.0` column is therefore 72.9 per
                # cent artefact on random (806 of 1,105) and 98.2 per cent on
                # scaffold (854 of 870), not the stereo twins
                # the project notes:279-281 describes.
                #
                # The corrected construction, which the committed file already
                # carries enough columns to recover:
                #   stratum = ("both_held_out" if (in_a and in_b)
                #              else "neither_held_out" if not (in_a or in_b)
                #              else "one_held_out")
                #   fam = (float(min(famil[a][i], famil[b][i]))
                #          if (in_a or in_b) else float("nan"))
                #
                # WHAT IT COSTS A READING, not just a count. Re-stratified in
                # the scaffold layer-3 means are both 0.6104 (n=71), truly-one
                # 0.4975 (n=1,850), neither 0.4999 (n=854). BOTH-HELD-OUT
                # AGREES MORE THAN TRULY-ONE, which is the opposite of the
                # asymmetric-exposure reading in
                # the project notes:171 and
                # the project notes:266-270, and truly-one is
                # indistinguishable from neither at -0.0023. The gap is
                # between the small strict set and everything else: a
                # sample-size effect, not an exposure effect.
                #
                # AND DROPPING THE ARTEFACT ROWS RECOVERS A CLAIM: over all
                # three layers the scaffold familiarity-against-agreement
                # Spearman moves from -0.0187 at p = 0.089 to -0.0902 at
                # p = 7.02e-12.
                stratum = "both_held_out" if (in_a and in_b) else "one_held_out"
                fam = float(min(famil[a][i], famil[b][i]))
                for li in range(n_layers):
                    agree_rows.append(dict(
                        regime=regime, seed_a=a, seed_b=b, layer=li + 1,
                        smiles=s, n_atoms=union_mols[i].GetNumAtoms(),
                        stratum=stratum, held_out_by_a=in_a, held_out_by_b=in_b,
                        familiarity_min=fam,
                        attn_corr=corr_or_nan(maps[a][i][li], maps[b][i][li])))

    hd = pd.DataFrame(head_rows)
    hd.to_csv(OUT_HEADS, index=False)
    print(f"\n  wrote {OUT_HEADS}  ({len(hd)} rows)")
    ag = pd.DataFrame(agree_rows)
    ag.to_csv(OUT_AGREE, index=False)
    print(f"  wrote {OUT_AGREE}  ({len(ag)} rows)")

    summarise(hd, ag, pd.DataFrame(sanity))


# --------------------------------------------------------------------------- #
#  Aggregates, the comparison with E2's case studies, the note
# --------------------------------------------------------------------------- #
def summarise(hd, ag, sn):
    rows = []

    def add(**kw):
        rows.append(kw)

    # E2's case-study values, read from its CSVs rather than retyped.
    case_hs = case_sa = None
    if os.path.exists(E2_HEADS_CSV) and os.path.exists(E2_LAYER_CSV):
        e2h = pd.read_csv(E2_HEADS_CSV)
        e2l = pd.read_csv(E2_LAYER_CSV)
        case_hs = e2h.groupby(["regime", "layer"])["mean_pairwise_head_corr"].mean()
        case_sa = e2l.groupby(["regime", "layer"])["layer_seed_agreement"].mean()
        print(f"\n  E2 case-study values read from {E2_HEADS_CSV} and {E2_LAYER_CSV}")
    else:
        print("\n  E2 case-study CSVs absent; the comparison columns will be empty")

    def case_value(table, regime, layer):
        if table is not None and (regime, layer) in table.index:
            return float(table.loc[(regime, layer)])
        return np.nan

    print("\n" + "-" * 78)
    print("  1. HEAD SPECIALISATION over each model's own test split")
    print("     mean pairwise correlation between the 8 heads; test split first,")
    print("     E2's six case studies beside it")
    hs = hd.groupby(["regime", "layer"])["mean_pairwise_head_corr"]
    for (regime, layer), g in hs:
        cs = case_value(case_hs, regime, layer)
        add(measure="head_specialisation", regime=regime, layer=layer,
            stratum="own_test_split", n=int(g.notna().sum()),
            value=float(g.mean()), spread=pop_std(g), case_study_value=cs)
        print(f"    {regime:9s} layer {layer}   {g.mean():.3f} +/- "
              f"{pop_std(g):.3f}  (n={int(g.notna().sum())})   case studies {cs:.3f}")

    print("\n  self-attention by layer, test split")
    for layer, g in hd.groupby("layer")["mean_self_attn"]:
        add(measure="self_attention", regime="both", layer=layer,
            stratum="own_test_split", n=int(g.notna().sum()),
            value=float(g.mean()), spread=pop_std(g), case_study_value=np.nan)
        print(f"    layer {layer}   {g.mean():.3f} +/- {pop_std(g):.3f}")

    print("\n  2. SEED AGREEMENT, strict: molecules held out by BOTH models")
    print("     correlation of head-averaged atom maps; E2's case studies beside it")
    strict = ag[ag["stratum"] == "both_held_out"]
    for (regime, layer), g in strict.groupby(["regime", "layer"])["attn_corr"]:
        cs = case_value(case_sa, regime, layer)
        add(measure="seed_agreement", regime=regime, layer=layer,
            stratum="both_held_out", n=int(g.notna().sum()),
            value=float(g.mean()), spread=pop_std(g), case_study_value=cs)
        print(f"    {regime:9s} layer {layer}   {g.mean():.3f} +/- "
              f"{pop_std(g):.3f}  (n={int(g.notna().sum())} molecule-pair maps)"
              f"   case studies {cs:.3f}")
    print("     per seed pair, layer 3:")
    last = int(ag["layer"].max())
    for (regime, a, b), g in strict[strict["layer"] == last].groupby(
            ["regime", "seed_a", "seed_b"])["attn_corr"]:
        print(f"      {regime:9s} {a} & {b}   {g.mean():.3f}  (n={len(g)})")

    print("\n  3. SEED AGREEMENT, stratified over the union of the test splits")
    print("     both_held_out against one_held_out (the other model trained on it)")
    for (regime, layer, stratum), g in ag.groupby(
            ["regime", "layer", "stratum"])["attn_corr"]:
        if stratum == "both_held_out":
            continue        # already recorded above
        add(measure="seed_agreement", regime=regime, layer=layer,
            stratum=stratum, n=int(g.notna().sum()),
            value=float(g.mean()), spread=pop_std(g), case_study_value=np.nan)
    for (regime, layer), g in ag.groupby(["regime", "layer"]):
        b = g[g.stratum == "both_held_out"]["attn_corr"]
        o = g[g.stratum == "one_held_out"]["attn_corr"]
        print(f"    {regime:9s} layer {layer}   both held out {b.mean():.3f} "
              f"(n={b.notna().sum()})   one held out {o.mean():.3f} "
              f"(n={o.notna().sum()})   delta {o.mean() - b.mean():+.3f}")

    print("\n  4. SEED AGREEMENT AGAINST FAMILIARITY (layer 3, all union molecules)")
    print("     familiarity = min over the pair of max Tanimoto to that model's pool")
    from scipy.stats import spearmanr
    a3 = ag[ag["layer"] == last].copy()
    a3["fam_bin"] = pd.cut(a3["familiarity_min"], FAMILIARITY_BINS,
                           labels=FAMILIARITY_LABELS, right=False)
    for regime, g in a3.groupby("regime"):
        g = g.dropna(subset=["attn_corr"])
        rho, p = spearmanr(g["familiarity_min"], g["attn_corr"])
        add(measure="spearman_agreement_vs_familiarity", regime=regime,
            layer=last, stratum="all_union", n=len(g), value=float(rho),
            spread=float(p), case_study_value=np.nan)
        print(f"    {regime:9s} Spearman rho {rho:+.3f} (p={p:.2e}, n={len(g)})")
        for fb, gg in g.groupby("fam_bin", observed=False):
            add(measure="seed_agreement_by_familiarity", regime=regime,
                layer=last, stratum=str(fb), n=int(gg["attn_corr"].notna().sum()),
                value=float(gg["attn_corr"].mean()) if len(gg) else np.nan,
                spread=pop_std(gg["attn_corr"]), case_study_value=np.nan)
            print(f"      familiarity {str(fb):10s} agreement "
                  f"{gg['attn_corr'].mean():.3f}  (n={len(gg)})")
    # Same, strict stratum only, so the familiarity effect is not confounded
    # with the trained-on effect.
    for regime, g in a3[a3.stratum == "both_held_out"].groupby("regime"):
        g = g.dropna(subset=["attn_corr"])
        rho, p = spearmanr(g["familiarity_min"], g["attn_corr"])
        add(measure="spearman_agreement_vs_familiarity", regime=regime,
            layer=last, stratum="both_held_out", n=len(g), value=float(rho),
            spread=float(p), case_study_value=np.nan)
        print(f"    {regime:9s} strict stratum only: rho {rho:+.3f} "
              f"(p={p:.2e}, n={len(g)})")

    print("\n  5. sanity: GAT-branch test RMSE per reloaded checkpoint")
    for _, r in sn.iterrows():
        print(f"    {r['regime']:9s} seed {int(r['seed'])}   test RMSE "
              f"{r['gat_test_rmse']:.3f} (n={int(r['n_test'])})   trained-on "
              f"RMSE {r['gat_rmse_on_trained']:.3f}")
    print("-" * 78)

    sm = pd.DataFrame(rows)
    sm.to_csv(OUT_SUMMARY, index=False)
    print(f"  wrote {OUT_SUMMARY}  ({len(sm)} rows)")

    figure(a3)
    write_note(sm, sn, last)


def figure(a3):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, regime in zip(axes, REGIMES):
        g = a3[a3.regime == regime]
        for stratum, col, lab in [("one_held_out", "#bbbbbb",
                                   "held out by one model, trained on by the other"),
                                  ("both_held_out", "#d62728",
                                   "held out by both models")]:
            gg = g[g.stratum == stratum]
            ax.scatter(gg["familiarity_min"], gg["attn_corr"], s=9, alpha=0.6,
                       color=col, label=f"{lab} (n={len(gg)})")
        ax.set_title(f"{regime} split, layer {int(a3['layer'].max())}")
        ax.set_xlabel("familiarity: min over the pair of max Tanimoto to the model's pool")
        ax.axvline(0.5, color="#888", lw=0.8, ls="--")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("seed agreement (corr. of atom maps)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Do two independently trained GATs look at the same atoms? "
                 "Every molecule in the union of the three test splits, "
                 "every seed pair", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {OUT_FIG}")


def write_note(sm, sn, last):
    def tab(measure, stratum=None):
        g = sm[sm.measure == measure]
        if stratum is not None:
            g = g[g.stratum == stratum]
        return g

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# E2 on the held-out test split (N1)\n\n")
        f.write("E2's two headline statistics re-measured over each model's own "
                "held-out test split instead of the six case studies, five of "
                "which are out of domain. Same six cached GATs, same attention "
                "forward imported from `06_e2_attention.py`, nothing retrained. "
                "Spread is population std (ddof=0) over molecule maps.\n\n")

        f.write("## Head specialization, own test split\n\n")
        f.write("Mean pairwise correlation between the eight heads' atom maps, "
                "per molecule, then averaged over the 332 held-out molecules "
                "and the three seeds. The case-study column is E2's value over "
                "its six molecules, read from E2's CSV.\n\n")
        f.write("| regime | layer | test split | n | case studies |\n|---|---|---|---|---|\n")
        for _, r in tab("head_specialisation").iterrows():
            f.write(f"| {r.regime} | {int(r.layer)} | {r.value:.3f} +/- "
                    f"{r.spread:.3f} | {int(r.n)} | {r.case_study_value:.3f} |\n")

        f.write("\n## Self-attention by layer, own test split\n\n")
        f.write("| layer | mean | spread |\n|---|---|---|\n")
        for _, r in tab("self_attention").iterrows():
            f.write(f"| {int(r.layer)} | {r.value:.3f} | {r.spread:.3f} |\n")

        f.write("\n## Seed agreement, strict: molecules held out by both models\n\n")
        f.write("Correlation between head-averaged atom maps from two models "
                "that share a regime and differ only in seed, over the pairwise "
                "intersections of their test splits, pooled per regime. These "
                "are the only molecules neither model trained on.\n\n")
        f.write("| regime | layer | test split, both held out | n | case studies |\n"
                "|---|---|---|---|---|\n")
        for _, r in tab("seed_agreement", "both_held_out").iterrows():
            f.write(f"| {r.regime} | {int(r.layer)} | {r.value:.3f} +/- "
                    f"{r.spread:.3f} | {int(r.n)} | {r.case_study_value:.3f} |\n")

        f.write("\n## Seed agreement, stratified over the union of the test splits\n\n")
        f.write("Every molecule held out by at least one seed, scored by all "
                "three models. `one_held_out` means the other model of the pair "
                "trained on the molecule.\n\n")
        f.write("| regime | layer | both held out | n | one held out | n |\n"
                "|---|---|---|---|---|---|\n")
        b = tab("seed_agreement", "both_held_out").set_index(["regime", "layer"])
        o = tab("seed_agreement", "one_held_out").set_index(["regime", "layer"])
        for key in b.index:
            f.write(f"| {key[0]} | {int(key[1])} | {b.loc[key, 'value']:.3f} | "
                    f"{int(b.loc[key, 'n'])} | {o.loc[key, 'value']:.3f} | "
                    f"{int(o.loc[key, 'n'])} |\n")

        f.write(f"\n## Seed agreement against familiarity, layer {last}\n\n")
        f.write("Familiarity is the min over the pair of each model's max "
                "Tanimoto (Morgan r=2, 2048 bits) from the molecule to that "
                "model's train+val pool. Spearman rho is over all union "
                "molecules and, separately, over the strict stratum only.\n\n")
        f.write("| regime | stratum | Spearman rho | p | n |\n|---|---|---|---|---|\n")
        for _, r in tab("spearman_agreement_vs_familiarity").iterrows():
            f.write(f"| {r.regime} | {r.stratum} | {r.value:+.3f} | "
                    f"{r.spread:.2e} | {int(r.n)} |\n")
        f.write("\n| regime | familiarity bin | agreement | n |\n|---|---|---|---|\n")
        for _, r in tab("seed_agreement_by_familiarity").iterrows():
            v = "n/a" if np.isnan(r.value) else f"{r.value:.3f}"
            f.write(f"| {r.regime} | {r.stratum} | {v} | {int(r.n)} |\n")

        f.write("\n## Sanity check, not a result\n\n")
        f.write("GAT-branch RMSE of each reloaded checkpoint on its own test "
                "split, to confirm the checkpoint and the rebuilt descriptor "
                "scaler pair correctly. Compare with the published GAT-only "
                "test RMSE in `code/training/results/`; do not quote these.\n\n")
        f.write("| regime | seed | test RMSE | n | RMSE on trained-on molecules | n |\n"
                "|---|---|---|---|---|---|\n")
        for _, r in sn.iterrows():
            f.write(f"| {r.regime} | {int(r.seed)} | {r.gat_test_rmse:.3f} | "
                    f"{int(r.n_test)} | {r.gat_rmse_on_trained:.3f} | "
                    f"{int(r.n_trained_on)} |\n")

        f.write("\n## What this does and does not settle\n\n")
        f.write("It settles what E2's two statistics are on in-domain, held-out "
                "chemistry, which is what a limitation quoted in the paper "
                "should rest on; the case studies are illustrations from here "
                "on. It does not change what attention is: a within-layer "
                "weighting, not an attribution to the output. E3 and E4 remain "
                "the evidence for what moves the prediction.\n\n")
        f.write(f"## Figure\n\n- `{OUT_FIG}`\n")
    print(f"  wrote {OUT_MD}")
    print("\nDone. No GAT was trained; the checkpoints were read from "
          "code/tam-chemberta/cache/ read-only.")


if __name__ == "__main__":
    main()
