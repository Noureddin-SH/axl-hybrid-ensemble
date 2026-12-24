"""
12_e5_descriptor_attribution.py  --  explainability arm E5: does the GRAPH
                                     branch lean on the six descriptors the way
                                     the TABULAR branch does?


THE QUESTION, AND WHY IT IS WORTH A SCRIPT
------------------------------------------
Three findings in this project sit unconnected:

  * SHAP says the six global descriptors dominate the TABULAR branch, above all
    2,048 Morgan bits (paper, Section VI-F; reproduced by E1).
  * The descriptor audit  says those descriptors are largely SIZE
    proxies: MolWt against heavy-atom count at r = 0.988.
  * The novel-compound ranking tracks heavy-atom count at rho +0.865.

Nobody has asked whether the GRAPH branch does the same thing. If it does, the
project has the mechanism behind its own headline size effect instead of only
the correlation. If it does not, that is more interesting still: the stack is
averaging two different behaviours, and the ensemble's advantage has an
explanation it currently lacks.

It also feeds ablation arm 6, which removes the descriptors from the stacked
model. E5 predicts what arm 6 should find; arm 6 tests it. Running them in that
order makes them a hypothesis and its test rather than two separate results.

WHERE THE ATTRIBUTION IS TAKEN, AND WHY NOT WHERE E3 TOOK IT
-------------------------------------------------------------
E3 already attributes to the six descriptors, so it is fair to ask what E5
adds. E3 attributes the NODE FEATURE MATRIX and the descriptors in one pass,
and its node baseline is a featureless atom while its descriptor baseline is
the training mean. Those two are not on a common footing, so E3's node-versus-
descriptor magnitudes cannot be compared directly and this script does not use
them for the headline.

E5 attributes at the HEAD INPUT instead, which is the one place in the network
where the two pathways meet as peers:

    z = cat[ global_mean_pool(x), global_max_pool(x), glob ]     (2H + 6)
        \________________ graph pathway ______________/   \_desc_/

Both slices are activations of the same vector, entering the same linear layer,
and both take the SAME baseline: the mean z over the model's own training pool.
That makes "how much of this prediction came through the graph pathway against
the descriptor pathway" a question with an arithmetic answer.

`fc1 -> bn1 -> relu -> dropout -> fc2 -> bn2 -> relu -> fc3` is a pure function
of z once the model is in eval mode (dropout is identity, BatchNorm uses its
running statistics), so integrated gradients over it is exact in the usual
sense and costs no graph recomputation.

WHAT IS CONTROLLED
------------------
  1. completeness: attributions must sum to head(z) - head(baseline). A method
     that fails this is not measuring what it claims.
  2. the head reconstruction: head(z) computed from the intercepted z must
     equal model(data) to floating-point tolerance, or the interception is
     wrong and everything downstream is fiction.
  3. checkpoint identity: ndim, config, regime and seed verified before use.
  4. trap 8: graph counts checked against row counts.

NO TRAINING. The six frozen `phase5_gat_final_*.pt` are read from
`code/tam-chemberta/cache/` read-only, exactly as E1 to E4 read them.

  Run:  cd code/important-improvements
        python -u 12_e5_descriptor_attribution.py      (GPU if present, minutes)

Outputs (results/):
  e5_pathway_split_pIC50.csv      per configuration, the two pathways
  e5_descriptors_pIC50.csv        per configuration, the six descriptors named
  e5_permolecule_pIC50.csv        per molecule, both pathway shares
  e5_completeness_pIC50.csv       the correctness check
  e5_descriptor_attribution_pIC50.md
  figures/e5_pathway_split.png
"""
import os

import numpy as np
import pandas as pd

import tam_config as C

import torch
from torch_geometric.loader import DataLoader as GeoLoader
from torch_geometric.nn import global_mean_pool, global_max_pool

from rdkit import RDLogger

import axl_common
from axl_common import get_split, REGIMES, SEEDS
from axl_gat import (HybridGAT, build_graphs, scale_graphs,
                     GAT_OPTUNA, EDGE_DIM, device)

axl_common.MASTER_CSV = C.MASTER_CSV       # trap 1: set it ON the module
RDLogger.DisableLog("rdApp.*")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt            # noqa: E402

IG_STEPS = 256          # midpoint Riemann sum, the step count E3 measured
BATCH = 64              # molecules per IG batch
ABS_TOLERANCE = 0.05    # pIC50 units, completeness; matches E3
RECON_TOLERANCE = 1e-3  # head(z) against model(data)

DESC_NAMES = ["MolWt", "MolLogP", "TPSA", "NumHDonors",
              "NumHAcceptors", "NumRotatableBonds"]

OUT_SPLIT = f"{C.RESULTS_DIR}/e5_pathway_split_{C.TRACK}.csv"
OUT_DESC = f"{C.RESULTS_DIR}/e5_descriptors_{C.TRACK}.csv"
OUT_MOL = f"{C.RESULTS_DIR}/e5_permolecule_{C.TRACK}.csv"
OUT_COMP = f"{C.RESULTS_DIR}/e5_completeness_{C.TRACK}.csv"
OUT_MD = f"{C.RESULTS_DIR}/e5_descriptor_attribution_{C.TRACK}.md"
OUT_FIG = f"{C.FIG_DIR}/e5_pathway_split.png"
E1_SHAP = f"{C.RESULTS_DIR}/e1_shap_reproduced_{C.TRACK}.csv"


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


# --------------------------------------------------------------------------- #
#  The head, isolated
# --------------------------------------------------------------------------- #
def head_input(model, data):
    """The 2H+6 vector the head actually receives. Mirrors `_body` exactly."""
    x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
    batch = data.batch
    glob = data.global_features.squeeze(1)
    x = torch.nn.functional.elu(
        model.gat_layers[0](x, edge_index, edge_attr=edge_attr))
    for i in range(1, model.num_layers):
        res = x
        x = torch.nn.functional.elu(
            model.gat_layers[i](x, edge_index, edge_attr=edge_attr))
        x = x + res
    return torch.cat([global_mean_pool(x, batch),
                      global_max_pool(x, batch), glob], dim=1)


def head_forward(model, z):
    """head(z) -> prediction. Pure in eval mode: dropout is identity, BN frozen."""
    h = torch.nn.functional.relu(model.bn1(model.fc1(z)))
    h = torch.nn.functional.relu(model.bn2(model.fc2(h)))
    return model.fc3(h).view(-1)


def integrated_gradients(model, z, baseline, steps=IG_STEPS):
    """IG of head_forward from `baseline` to each row of `z`. Midpoint rule."""
    delta = z - baseline
    total = torch.zeros_like(z)
    for k in range(steps):
        alpha = (k + 0.5) / steps
        point = (baseline + alpha * delta).detach().requires_grad_(True)
        out = head_forward(model, point).sum()
        grad, = torch.autograd.grad(out, point)
        total = total + grad.detach()
    return delta * total / steps


def main():
    header(f"E5: descriptor attribution inside the GAT branch (track {C.TRACK})")
    print(f"  device       : {device}")
    print(f"  IG steps     : {IG_STEPS} (midpoint), baseline = train-mean head input")
    print(f"  models       : frozen phase5_gat_final_*.pt, read-only, nothing retrained")

    H = GAT_OPTUNA["hidden_dim"]
    n_graph = 2 * H
    split_rows, desc_rows, mol_rows, comp_rows = [], [], [], []

    for regime in REGIMES:
        for seed in SEEDS:
            print(f"\n--- {regime} seed {seed} " + "-" * 48)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)
            C.log_count("train+val pool", len(tr) + len(va), len(full))
            full_g = build_graphs(full)
            assert len(full_g) == len(full), "trap 8: graphs lost on the pool"
            te_g = build_graphs(te)
            assert len(te_g) == len(te), "trap 8: graphs lost on test"
            full_s, te_s = scale_graphs(full_g, te_g)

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

            # --- baseline: the mean head input over this model's own pool ---
            zs = []
            with torch.no_grad():
                for batch in GeoLoader(full_s, batch_size=128, shuffle=False):
                    zs.append(head_input(model, batch.to(device)).cpu())
            z_pool = torch.cat(zs)
            baseline = z_pool.mean(dim=0, keepdim=True).to(device)
            print(f"  baseline from {len(z_pool)} pool molecules, "
                  f"dim {z_pool.shape[1]} = {n_graph} graph + 6 descriptors")

            # --- test split: z, the model's own prediction, and the control ---
            z_list, pred_list = [], []
            with torch.no_grad():
                for batch in GeoLoader(te_s, batch_size=128, shuffle=False):
                    b = batch.to(device)
                    z_list.append(head_input(model, b).cpu())
                    pred_list.append(model(b).cpu())
            z_te = torch.cat(z_list).to(device)
            pred_true = torch.cat(pred_list).numpy()

            with torch.no_grad():
                pred_head = head_forward(model, z_te).cpu().numpy()
            d_recon = float(np.abs(pred_head - pred_true).max())
            print(f"  control 2: head(z) reproduces model(data) to {d_recon:.2e}")
            if d_recon > RECON_TOLERANCE:
                raise SystemExit(
                    f"[{regime} seed {seed}] the intercepted head input does "
                    f"not reproduce the model's own output (max abs diff "
                    f"{d_recon:.3e}). Every attribution below would be fiction.")

            with torch.no_grad():
                f_base = float(head_forward(model, baseline).cpu().numpy()[0])

            # --- integrated gradients, in batches -------------------------- #
            attrs = []
            for i in range(0, len(z_te), BATCH):
                zb = z_te[i:i + BATCH]
                attrs.append(integrated_gradients(
                    model, zb, baseline.expand_as(zb)).cpu())
            attr = torch.cat(attrs).numpy()

            # --- control 1: completeness ----------------------------------- #
            gap = pred_head - f_base
            comp_err = np.abs(attr.sum(axis=1) - gap)
            print(f"  control 1: completeness max abs error {comp_err.max():.4f} "
                  f"(tolerance {ABS_TOLERANCE}), median gap {np.median(np.abs(gap)):.3f}")
            comp_rows.append(dict(regime=regime, seed=seed, n=len(gap),
                                  max_abs_err=float(comp_err.max()),
                                  mean_abs_err=float(comp_err.mean()),
                                  median_abs_gap=float(np.median(np.abs(gap))),
                                  head_recon_max_abs=d_recon,
                                  f_baseline=f_base))
            if comp_err.max() > ABS_TOLERANCE:
                raise SystemExit(
                    f"[{regime} seed {seed}] integrated gradients fails "
                    f"completeness by {comp_err.max():.4f}. Raise IG_STEPS "
                    f"rather than reporting these numbers.")

            # --- the split ------------------------------------------------- #
            a_graph = attr[:, :n_graph]
            a_desc = attr[:, n_graph:]
            abs_graph = np.abs(a_graph).sum(axis=1)
            abs_desc = np.abs(a_desc).sum(axis=1)
            tot = abs_graph + abs_desc
            share = abs_desc / np.where(tot > 0, tot, np.nan)

            split_rows.append(dict(
                regime=regime, seed=seed, n=len(gap),
                graph_abs_per_molecule=float(abs_graph.mean()),
                desc_abs_per_molecule=float(abs_desc.mean()),
                desc_share_of_abs=float(np.nanmean(share)),
                graph_signed_per_molecule=float(a_graph.sum(axis=1).mean()),
                desc_signed_per_molecule=float(a_desc.sum(axis=1).mean()),
                desc_abs_per_unit=float(abs_desc.mean() / 6),
                graph_abs_per_unit=float(abs_graph.mean() / n_graph)))
            print(f"  descriptor share of absolute attribution: "
                  f"{np.nanmean(share):.4f}  "
                  f"(graph {abs_graph.mean():.3f}, desc {abs_desc.mean():.3f})")

            for j, nm in enumerate(DESC_NAMES):
                desc_rows.append(dict(
                    regime=regime, seed=seed, descriptor=nm,
                    signed_per_molecule=float(a_desc[:, j].mean()),
                    absolute_per_molecule=float(np.abs(a_desc[:, j]).mean())))

            for k in range(len(gap)):
                mol_rows.append(dict(
                    regime=regime, seed=seed, idx=k,
                    y_true=float(te["pIC50"].iloc[k]),
                    prediction=float(pred_head[k]),
                    graph_abs=float(abs_graph[k]), desc_abs=float(abs_desc[k]),
                    desc_share=float(share[k])))

    sp = pd.DataFrame(split_rows)
    ds = pd.DataFrame(desc_rows)
    ml = pd.DataFrame(mol_rows)
    cp = pd.DataFrame(comp_rows)
    for df, path in ((sp, OUT_SPLIT), (ds, OUT_DESC),
                     (ml, OUT_MOL), (cp, OUT_COMP)):
        df.to_csv(path, index=False, lineterminator="\n")

    header("Result")
    print("  Per regime, mean +/- population std over the three seeds:\n")
    print(f"  {'regime':>9s} {'desc share':>12s} {'graph |a|':>11s} "
          f"{'desc |a|':>10s}")
    for regime in REGIMES:
        g = sp[sp.regime == regime]
        print(f"  {regime:>9s} {g.desc_share_of_abs.mean():>7.4f} +/- "
              f"{g.desc_share_of_abs.std(ddof=0):<6.4f} "
              f"{g.graph_abs_per_molecule.mean():>8.3f}   "
              f"{g.desc_abs_per_molecule.mean():>8.3f}")

    print("\n  The six descriptors, mean absolute attribution per molecule:")
    dd = ds.groupby("descriptor").absolute_per_molecule.agg(["mean", "std"])
    for nm in DESC_NAMES:
        print(f"    {nm:>18s}  {dd.loc[nm, 'mean']:.4f} +/- {dd.loc[nm, 'std']:.4f}")

    tab_share = tabular_share()
    if tab_share is not None:
        print(f"\n  For contrast, the TABULAR branch (E1's reproduced SHAP):")
        print(f"    the same six descriptors carry {tab_share:.4f} of the "
              f"mean-absolute-SHAP mass over all 2,054 features")

    make_figure(sp, ds)
    write_report(sp, ds, ml, cp, tab_share)
    header("Done")
    for p in (OUT_SPLIT, OUT_DESC, OUT_MOL, OUT_COMP, OUT_MD, OUT_FIG):
        print(f"  -> {p}")


def tabular_share():
    """The descriptors' share of mean |SHAP| in the tabular branch, from E1."""
    if not os.path.exists(E1_SHAP):
        print(f"  [note] {E1_SHAP} absent; the tabular contrast is skipped")
        return None
    s = pd.read_csv(E1_SHAP)
    tot = s.mean_abs_shap.sum()
    desc = s[s.feature.isin(DESC_NAMES)].mean_abs_shap.sum()
    return float(desc / tot) if tot > 0 else None


def make_figure(sp, ds):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    regs = list(REGIMES)
    means = [sp[sp.regime == r].desc_share_of_abs.mean() for r in regs]
    errs = [sp[sp.regime == r].desc_share_of_abs.std(ddof=0) for r in regs]
    ax.bar(regs, means, yerr=errs, color=["#2a78d6", "#eb6834"], alpha=0.85,
           error_kw=dict(ecolor="#5c5c55", lw=1, capsize=4))
    ax.set_ylabel("descriptor share of |attribution| at the head input")
    ax.set_title("A. How much of the GAT branch runs through the\nsix descriptors",
                 loc="left", color="#1a1a19")

    ax = axes[1]
    dd = ds.groupby("descriptor").absolute_per_molecule.agg(["mean", "std"])
    dd = dd.reindex(DESC_NAMES)
    y = np.arange(len(dd))[::-1]
    ax.barh(y, dd["mean"], xerr=dd["std"], color="#2e9e6b", alpha=0.85,
            error_kw=dict(ecolor="#5c5c55", lw=1, capsize=3))
    ax.set_yticks(y)
    ax.set_yticklabels(dd.index, fontsize=9)
    ax.set_xlabel("mean |attribution| per molecule")
    ax.set_title("B. Which descriptor, if any", loc="left", color="#1a1a19")

    for a in axes:
        a.tick_params(colors="#5c5c55")
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def write_report(sp, ds, ml, cp, tab_share):
    L, A = [], None
    L = []
    A = L.append
    A("# E5: descriptor attribution inside the GAT branch")
    A("")
    A("Integrated gradients at the **head input**, the one place where the "
      "graph pathway and the descriptor pathway meet as peers: both are "
      "slices of the same vector entering the same linear layer, and both "
      "take the same baseline, the mean head input over the model's own "
      "training pool. E3's node-versus-descriptor magnitudes are not "
      "comparable this way, which is why E5 exists as a separate arm.")
    A("")
    A(f"{len(SEEDS)} seeds x {len(REGIMES)} regimes, frozen checkpoints, "
      f"nothing retrained. {IG_STEPS}-step midpoint rule.")
    A("")
    A("## Controls")
    A("")
    A("| control | result |")
    A("|---|---|")
    A("| head(z) reproduces model(data) | max abs %.2e over all 6 |"
      % cp.head_recon_max_abs.max())
    A("| completeness: attributions sum to head(z) - head(baseline) | max abs "
      "error %.4f, tolerance %.2f |" % (cp.max_abs_err.max(), ABS_TOLERANCE))
    A("| checkpoint ndim, config, regime, seed | verified, all 6 |")
    A("| trap 8: graph count against row count | pass, all 6 |")
    A("")
    A("## The answer")
    A("")
    A("| regime | descriptor share of absolute attribution | graph pathway | descriptor pathway |")
    A("|---|---|---|---|")
    for regime in REGIMES:
        g = sp[sp.regime == regime]
        A("| %s | **%.4f +/- %.4f** | %.3f | %.3f |"
          % (regime, g.desc_share_of_abs.mean(), g.desc_share_of_abs.std(ddof=0),
             g.graph_abs_per_molecule.mean(), g.desc_abs_per_molecule.mean()))
    A("")
    if tab_share is not None:
        A("For contrast, in the **tabular** branch the same six descriptors "
          "carry **%.4f** of the mean-absolute-SHAP mass over all 2,054 "
          "features (E1's reproduced artefact). The two branches are not "
          "doing the same thing." % tab_share)
        A("")
    A("Per-unit, which is the fairer comparison because the graph pathway has "
      "%d units against the descriptors' 6:" % (2 * GAT_OPTUNA["hidden_dim"]))
    A("")
    A("| regime | per graph unit | per descriptor |")
    A("|---|---|---|")
    for regime in REGIMES:
        g = sp[sp.regime == regime]
        A("| %s | %.5f | %.5f |" % (regime, g.graph_abs_per_unit.mean(),
                                    g.desc_abs_per_unit.mean()))
    A("")
    A("## The six descriptors")
    A("")
    A("| descriptor | mean absolute attribution | +/- |")
    A("|---|---|---|")
    dd = ds.groupby("descriptor").absolute_per_molecule.agg(["mean", "std"])
    for nm in DESC_NAMES:
        A("| %s | %.4f | %.4f |" % (nm, dd.loc[nm, "mean"], dd.loc[nm, "std"]))
    A("")
    A("## What this licenses, and what it does not")
    A("")
    A("**It is a statement about pathways, not about importance in the "
      "everyday sense.** A small attribution means the head's output moves "
      "little along that slice between the baseline and this molecule. It "
      "does not mean the quantity is irrelevant to the chemistry, and it does "
      "not mean removing it is free: the graph pathway may already carry the "
      "same information, which is exactly what ablation arm 6 tests by "
      "removing the descriptors and retraining.")
    A("")
    A("**The baseline is the training-mean molecule, not emptiness.** Every "
      "number here is an attribution against an average compound, so a "
      "descriptor that matters uniformly across the corpus contributes little "
      "by construction. State that before quoting the share.")
    A("")
    A("**Arm 6 is the test.** If the descriptor pathway is negligible here, "
      "arm 6 should cost little; if arm 6 costs a lot anyway, the descriptors "
      "are reaching the prediction through a route this attribution does not "
      "see, and that is a finding in itself.")
    A("")
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
