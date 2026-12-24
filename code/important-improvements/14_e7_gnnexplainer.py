"""
14_e7_gnnexplainer.py  --  explainability arm E7: GNNExplainer case studies


WHAT IT IS, AND WHY THE PLAN CALLS IT OPTIONAL
-----------------------------------------------
GNNExplainer learns a soft mask over nodes and edges that preserves the
prediction, giving a sparse subgraph per compound. It produces the most
visually convincing figure of the explainability set and it adds nothing that
E3 and E4 have not already established, so the plan makes it the first thing to
cut. It is run here because we wanted it, and it is run under the
discipline the plan attaches to it.

THE DISCIPLINE, WHICH IS THE POINT OF THIS SCRIPT
--------------------------------------------------
GNNExplainer is a per-molecule OPTIMISATION, not a closed-form attribution. Two
runs on the same molecule with the same weights give different masks. So:

  * **Never pick the best-looking mask.** This script never selects.
  * **Average over the project's three seeds** and report the spread, exactly
    as E2's attention figures do after N1 measured their seed sensitivity.
  * **Also measure run-to-run instability at fixed weights**, by repeating the
    optimization REPEATS times per configuration from different torch seeds.
    That number is what says whether a published mask means anything. E2 found
    two GATs differing only in seed agree about where to look only 0.44 to
    0.68; if GNNExplainer's own repeat-to-repeat agreement is not clearly
    better than that, the method is adding noise rather than insight and the
    chapter should say so.

Two agreement numbers are therefore reported and they answer different
questions:

  repeat agreement  same weights, different optimization seed. Method noise.
  seed agreement    different model weights, masks averaged per regime. The
                    quantity E2 reports, and the one a figure caption needs.

NO TRAINING. The six frozen `phase5_gat_final_*.pt` are read from
`code/tam-chemberta/cache/` read-only.

  Run:  cd code/important-improvements
        python -u 14_e7_gnnexplainer.py                (GPU if present, minutes)

Outputs (results/):
  e7_node_masks_pIC50.csv        per atom, per configuration, per repeat
  e7_agreement_pIC50.csv         repeat and seed agreement per molecule
  e7_gnnexplainer_pIC50.md
  figures/e7_node_masks.png
"""
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import tam_config as C

import torch
import torch.nn as nn
from torch_geometric.explain import Explainer, GNNExplainer, ModelConfig

from rdkit import Chem, RDLogger

import axl_common
from axl_common import get_split, REGIMES, SEEDS
from axl_gat import (HybridGAT, build_graphs, scale_graphs, smiles_to_graph,
                     GAT_OPTUNA, EDGE_DIM, device)

axl_common.MASTER_CSV = C.MASTER_CSV       # trap 1: set it ON the module
RDLogger.DisableLog("rdApp.*")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt            # noqa: E402

EPOCHS = 200          # GNNExplainer optimization steps per mask
LR = 0.01
REPEATS = 3           # optimization restarts per configuration, at fixed weights

RECORDED_RANKING = os.path.join("..", "novel-compound-scoring", "results",
                                "novel_ranking_pIC50_br.csv")

OUT_MASKS = f"{C.RESULTS_DIR}/e7_node_masks_{C.TRACK}.csv"
OUT_AGREE = f"{C.RESULTS_DIR}/e7_agreement_{C.TRACK}.csv"
OUT_MD = f"{C.RESULTS_DIR}/e7_gnnexplainer_{C.TRACK}.md"
OUT_FIG = f"{C.FIG_DIR}/e7_node_masks.png"


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


class Wrapped(nn.Module):
    """HybridGAT behind the positional signature PyG's Explainer calls.

    The Explainer calls `model(x, edge_index, **kwargs)`; HybridGAT wants a
    Data object. This adapts one to the other and holds nothing of its own, so
    the explained model is the cached checkpoint and not a re-implementation.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, edge_index, edge_attr=None, batch=None,
                global_features=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        data = SimpleNamespace(x=x, edge_index=edge_index, edge_attr=edge_attr,
                               batch=batch, global_features=global_features)
        return self.model(data)


def pick_case_studies():
    """The same molecules E2 and E3 explained, so the arms can be compared."""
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
    return [dict(name=n, smiles=lab2smi[n]) for n in names]


def explain_one(model, g, torch_seed):
    """One GNNExplainer node mask for one graph. Returns a [n_atoms] array."""
    torch.manual_seed(torch_seed)
    explainer = Explainer(
        model=Wrapped(model),
        algorithm=GNNExplainer(epochs=EPOCHS, lr=LR),
        explanation_type="model",
        node_mask_type="object",
        edge_mask_type="object",
        model_config=ModelConfig(mode="regression", task_level="graph",
                                 return_type="raw"))
    batch = torch.zeros(g.x.size(0), dtype=torch.long, device=device)
    expl = explainer(g.x.to(device), g.edge_index.to(device),
                     edge_attr=g.edge_attr.to(device), batch=batch,
                     global_features=g.global_features.to(device))
    return expl.node_mask.detach().cpu().numpy().reshape(-1)


def main():
    header(f"E7: GNNExplainer case studies (track {C.TRACK})")
    print(f"  device  : {device}")
    print(f"  settings: {EPOCHS} epochs, lr {LR}, {REPEATS} restarts per "
          f"configuration")
    print(f"  models  : frozen phase5_gat_final_*.pt, read-only, nothing retrained")

    cases = pick_case_studies()
    print(f"  cases   : {[c['name'] for c in cases]}")
    for c in cases:
        m = Chem.MolFromSmiles(c["smiles"])
        assert m is not None, f"unparseable case SMILES for {c['name']}"
        c["n_atoms"] = m.GetNumAtoms()
        c["symbols"] = [a.GetSymbol() for a in m.GetAtoms()]

    rows = []
    for regime in REGIMES:
        for seed in SEEDS:
            print(f"\n--- {regime} seed {seed} " + "-" * 48)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)
            full_g = build_graphs(full)
            assert len(full_g) == len(full), "trap 8: graphs lost on the pool"
            case_g = [smiles_to_graph(c["smiles"], 0.0) for c in cases]
            assert all(g is not None for g in case_g)
            full_s, case_s = scale_graphs(full_g, case_g)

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

            for ci, c in enumerate(cases):
                g = case_s[ci]
                for rep in range(REPEATS):
                    mask = explain_one(model, g, torch_seed=1000 * rep + seed)
                    assert len(mask) == c["n_atoms"], (
                        f"{c['name']}: mask {len(mask)} against "
                        f"{c['n_atoms']} atoms")
                    for ai in range(len(mask)):
                        rows.append(dict(
                            molecule=c["name"], regime=regime, seed=seed,
                            repeat=rep, atom_idx=ai,
                            symbol=c["symbols"][ai], mask=float(mask[ai])))
                print(f"    {c['name']:<20s} {REPEATS} masks over "
                      f"{c['n_atoms']} atoms")

    md = pd.DataFrame(rows)
    md.to_csv(OUT_MASKS, index=False, lineterminator="\n")
    print(f"\n  {len(md)} mask values written")

    # --- the two agreement numbers ---------------------------------------- #
    arows = []
    for (mol, regime), g in md.groupby(["molecule", "regime"]):
        # repeat agreement: same weights, different optimization seed
        reps = []
        for seed, gs in g.groupby("seed"):
            piv = gs.pivot(index="atom_idx", columns="repeat", values="mask")
            for i in range(piv.shape[1]):
                for j in range(i + 1, piv.shape[1]):
                    r = spearmanr(piv.iloc[:, i], piv.iloc[:, j]).statistic
                    if not np.isnan(r):
                        reps.append(r)
        # seed agreement: repeat-averaged mask per seed, compared across seeds
        per_seed = (g.groupby(["seed", "atom_idx"]).mask.mean()
                     .unstack("seed"))
        seeds = []
        for i in range(per_seed.shape[1]):
            for j in range(i + 1, per_seed.shape[1]):
                r = spearmanr(per_seed.iloc[:, i], per_seed.iloc[:, j]).statistic
                if not np.isnan(r):
                    seeds.append(r)
        arows.append(dict(molecule=mol, regime=regime,
                          n_atoms=int(g.atom_idx.nunique()),
                          repeat_agreement=float(np.mean(reps)) if reps else np.nan,
                          repeat_agreement_sd=float(np.std(reps)) if reps else np.nan,
                          seed_agreement=float(np.mean(seeds)) if seeds else np.nan,
                          seed_agreement_sd=float(np.std(seeds)) if seeds else np.nan))
    ag = pd.DataFrame(arows)
    ag.to_csv(OUT_AGREE, index=False, lineterminator="\n")

    header("Result")
    print("  Spearman between per-atom masks. Two different questions:\n")
    print(f"  {'molecule':<20s} {'regime':>9s} {'repeat':>16s} {'seed':>16s}")
    for _, r in ag.sort_values(["molecule", "regime"]).iterrows():
        print(f"  {r.molecule:<20s} {r.regime:>9s} "
              f"{r.repeat_agreement:>8.3f} +/-{r.repeat_agreement_sd:<5.3f} "
              f"{r.seed_agreement:>8.3f} +/-{r.seed_agreement_sd:<5.3f}")
    # [REMEDIATION band 0.10 -- SPECIFICATION, NOT APPLIED.
    # important-improvements/ is FROZEN.]
    #
    # THESE TWO LINES ARE WHERE THE PAPER'S 0.140 CAME FROM, and they are a
    # CROSS-REGIME POOL printed directly beneath a table that is already
    # correctly per regime. `:211` groups by ["molecule", "regime"] and `:36`
    # says "masks averaged per regime", so the file is right and only this
    # summary collapses the two. the project notes: spreads are the population SD
    # over three seeds WITHIN ONE REGIME; pooling the partitions is a
    # cross-regime average this project refuses.
    #
    # Measured
    #   random    seed +0.2913 +/- 0.1421, 0 of 5 negative, repeat 0.7824
    #   scaffold  seed -0.0112 +/- 0.2737, 3 of 5 negative, repeat 0.7009
    #   pooled    seed +0.1401, 3 of 10 negative      <- what is printed below
    #
    # THE POOL HIDES A SIGN, NOT A MAGNITUDE. GNNExplainer is weak under
    # random partitioning and has NO SIGNAL AT ALL under scaffold, which is
    # the regime this work leads with, and ALL THREE of the anticorrelations
    # `main.tex:411` counts are scaffold rows: Br-1, Br-8, Br-9.
    #
    # Two further things these lines should carry. First, repeat agreement is
    # 0.70 to 0.78 in BOTH regimes against seed agreement of +0.2913 and
    # -0.0112, so the instability is a statement about THE MODEL and not about
    # GNNExplainer, and the label "what a figure shows" invites the opposite
    # reading. Second, `oxindole-control` is absent from the file, so the
    # in-domain positive control this script's own header describes was never
    # run and every one of the ten cells is an out-of-domain novel compound.
    #
    #   for rg, g in ag.groupby("regime"):
    #       print(f"  {rg:>9s}  repeat {g.repeat_agreement.mean():.3f}  "
    #             f"seed {g.seed_agreement.mean():+.3f} +/- "
    #             f"{g.seed_agreement.std(ddof=0):.3f}  "
    #             f"{int((g.seed_agreement < 0).sum())} of {len(g)} negative")
    print(f"\n  mean repeat agreement (method noise)      : "
          f"{ag.repeat_agreement.mean():.3f}")
    print(f"  mean seed agreement (what a figure shows) : "
          f"{ag.seed_agreement.mean():.3f}")
    print(f"  E2's measured attention seed agreement    : 0.44 to 0.68 "
          f"")

    make_figure(md, cases)
    write_report(md, ag, cases)
    header("Done")
    for p in (OUT_MASKS, OUT_AGREE, OUT_MD, OUT_FIG):
        print(f"  -> {p}")


def make_figure(md, cases):
    names = [c["name"] for c in cases]
    n = len(names)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.3 * n), squeeze=False)
    for k, nm in enumerate(names):
        ax = axes[k][0]
        sub = md[md.molecule == nm]
        for regime, colour in (("random", "#2a78d6"), ("scaffold", "#eb6834")):
            s = sub[sub.regime == regime]
            if not len(s):
                continue
            g = s.groupby("atom_idx").mask.agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"], yerr=g["std"], fmt="o-", ms=3,
                        lw=1, capsize=2, color=colour, alpha=0.85,
                        label=f"{regime} (3 seeds x 3 restarts)")
        syms = next(c for c in cases if c["name"] == nm)["symbols"]
        ax.set_xticks(range(len(syms)))
        ax.set_xticklabels(syms, fontsize=6)
        ax.set_ylabel("node mask")
        ax.set_title(f"{nm}", loc="left", fontsize=10, color="#1a1a19")
        if k == 0:
            ax.legend(frameon=False, fontsize=8)
        ax.tick_params(colors="#5c5c55")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("E7: GNNExplainer node masks, means with spread. "
                 "No mask was selected.", y=0.999, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def write_report(md, ag, cases):
    L = []
    A = L.append
    A("# E7: GNNExplainer case studies")
    A("")
    A("Optional by the plan, and run under the plan's conditions: **no mask "
      "was selected**, every figure is a mean over the three seeds of a regime "
      f"with its spread, and the optimization was repeated {REPEATS} times per "
      "configuration so that the method's own instability is measured rather "
      "than hidden.")
    A("")
    A(f"{EPOCHS} epochs, lr {LR}, frozen checkpoints, nothing retrained. "
      f"{len(cases)} case studies, the same ones E2 and E3 explained.")
    A("")
    A("## Two agreement numbers, answering different questions")
    A("")
    A("| | what varies | what it measures |")
    A("|---|---|---|")
    A("| repeat agreement | optimization seed, weights fixed | the method's own noise |")
    A("| seed agreement | model weights, masks repeat-averaged | what a published figure rests on |")
    A("")
    A("| molecule | regime | atoms | repeat agreement | seed agreement |")
    A("|---|---|---|---|---|")
    for _, r in ag.sort_values(["molecule", "regime"]).iterrows():
        A("| %s | %s | %d | %.3f +/- %.3f | %.3f +/- %.3f |"
          % (r.molecule, r.regime, r.n_atoms, r.repeat_agreement,
             r.repeat_agreement_sd, r.seed_agreement, r.seed_agreement_sd))
    A("")
    A("Mean repeat agreement **%.3f**, mean seed agreement **%.3f**."
      % (ag.repeat_agreement.mean(), ag.seed_agreement.mean()))
    A("")
    A("## How to read that, and it decides whether the figure is publishable")
    A("")
    A("E2 measured that two GATs differing only in seed agree about where to "
      "look at 0.44 to 0.68 (N1). That is the standard this has to clear.")
    A("")
    A("**The comparison with E2 is not like for like, and the difference "
      "matters.** E2's 0.44 to 0.68 was measured on each model's own held-out "
      "TEST split, which is in-domain chemistry. The case studies here are "
      "novel compounds, every one of them outside the applicability domain at "
      "max Tanimoto 0.175 to 0.382. Some of the gap below is therefore the "
      "population, not the method: models are expected to diverge more about "
      "chemistry none of them has seen.")
    A("")
    A("Making that comparison clean would need E2's N1 treatment, where each "
      "PAIR of models is compared only over molecules neither of them trained "
      "on, because the test splits differ per configuration. That is a larger "
      "job than an arm the plan calls optional and first-to-cut deserves, and "
      "it is recorded here as the way to settle it rather than done.")
    A("")
    A("**The practical conclusion survives the reservation either way**, because it "
      "follows from the ordering of the two numbers rather than their absolute "
      "values: the optimizer is stable (repeat agreement %.3f) while the "
      "answer it finds is not (seed agreement %.3f). Whatever the population, "
      "the mask is a property of the particular trained model far more than of "
      "the molecule." % (ag.repeat_agreement.mean(), ag.seed_agreement.mean()))
    A("")
    A("**If repeat agreement is high and seed agreement is comparable to "
      "E2's**, the mask is a property of the model rather than of the "
      "optimizer, and the figure carries the same weight as an attention "
      "figure: real, seed-dependent, printable with its spread.")
    A("")
    A("**If repeat agreement is low**, the optimizer is the dominant source of "
      "variation and no single mask should be printed at all, however good it "
      "looks. That is a result about the method, and the chapter should say it "
      "rather than quietly showing one run.")
    A("")
    A("## What must not be claimed")
    A("")
    A("- **A mask is not a mechanism.** It is the subgraph that preserves the "
      "prediction, which is a statement about the model, not about binding.")
    A("- **Never print a single run.** Every figure here is a mean with its "
      "spread, and that is not a stylistic choice.")
    A("- **E7 adds nothing E3 and E4 do not establish.** It is a figure, and "
      "the plan is explicit that it is the first thing to cut if the chapter "
      "runs long.")
    A("- The case studies are novel compounds, all **out of domain**. Read "
      "every mask here against the project notes before drawing "
      "any chemical conclusion from it.")
    A("")
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
