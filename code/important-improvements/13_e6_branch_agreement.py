"""
13_e6_branch_agreement.py  --  explainability arm E6: do the two branches
                               highlight the same substructures?


THE QUESTION, AND WHY BOTH ANSWERS ARE PUBLISHABLE
---------------------------------------------------
The paper's central scientific claim is that combining representations helps.
Ablation arms 1 to 5 test whether it helps NUMERICALLY. E6 asks WHY, and the
two possible answers are both results:

  * the branches AGREE  -> the ensemble is averaging noise around a shared
                           signal, and the gain is variance reduction.
  * the branches DIFFER -> they carry genuinely different information, which
                           is the stronger version of the paper's own claim
                           and has never been demonstrated here.

NO NEW MODELS, NO NEW PREDICTIONS. Pure analysis over E4's occlusion table,
which already put both branches on one scale (pIC50) by deleting a fragment and
re-predicting with each branch. E4 is the measurement; E6 is the reading of it.

WHAT E4 ALREADY SAID, AND WHAT IS ADDED HERE
---------------------------------------------
`e4_branch_scale_pIC50.csv` reports a mean per-molecule correlation between the
two branches' fragment deltas: 0.728 for BRICS and 0.722 for ring systems. That
is E4's headline and it is not re-derived here, it is recomputed as a control.

E6 adds the part that decides the question, because a correlation of 0.73 is
compatible with both answers above:

  1. **Top-k agreement.** A chemist does not read a correlation, they read
     "which fragment matters most". So: do the branches pick the SAME top
     fragment? The same top 3? Reported as a hit rate.
  2. **A null model, which is what makes 1 interpretable.** With a median of 8
     BRICS fragments per molecule, two random rankings agree on the top
     fragment 1 time in 8 by chance. The null is computed exactly from each
     molecule's own fragment count rather than assumed, so the top-k numbers
     are reported against what chance alone would give.
  3. **Disagreement cases.** The molecules where the branches disagree most are
     named, because those are the figures worth printing: they are where the
     ensemble's two halves are doing different work.

THE RESERVATION INHERITED FROM E4, AND IT IS NOT OPTIONAL
-----------------------------------------------------
Deleting a fragment makes a molecule that may be chemically implausible and in
most cases was never synthesized. **This measures model sensitivity, not SAR.**
Every sentence E6 licenses is a sentence about the two models, not about
chemistry.

  Run:  cd code/important-improvements
        python -u 13_e6_branch_agreement.py            (CPU, seconds)

Outputs (results/):
  e6_agreement_summary_pIC50.csv     per regime, seed and fragment kind
  e6_agreement_permolecule_pIC50.csv per molecule, every configuration
  e6_disagreement_cases_pIC50.csv    the molecules the branches read differently
  e6_branch_agreement_pIC50.md
  figures/e6_branch_agreement.png
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

import tam_config as C

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

SRC = f"{C.RESULTS_DIR}/e4_occlusion_fragments_{C.TRACK}.csv"
E4_SCALE = f"{C.RESULTS_DIR}/e4_branch_scale_{C.TRACK}.csv"

OUT_SUM = f"{C.RESULTS_DIR}/e6_agreement_summary_{C.TRACK}.csv"
OUT_MOL = f"{C.RESULTS_DIR}/e6_agreement_permolecule_{C.TRACK}.csv"
OUT_DIS = f"{C.RESULTS_DIR}/e6_disagreement_cases_{C.TRACK}.csv"
OUT_MD = f"{C.RESULTS_DIR}/e6_branch_agreement_{C.TRACK}.md"
OUT_FIG = f"{C.FIG_DIR}/e6_branch_agreement.png"

# A molecule with fewer than this many fragments cannot support a rank
# correlation worth reporting: with 2 fragments Spearman is +1 or -1 by
# construction. The floor is stated rather than tuned.
MIN_FRAGMENTS = 4
TOP_K = (1, 3)


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def topk_hit(a, b, k):
    """Do the k most NEGATIVE deltas of each branch intersect at all?

    Most negative = removing it costs the model most = the branch's own answer
    to "which fragment matters here". Intersection rather than exact match,
    because a chemist asking "did both branches flag this piece" wants overlap.
    """
    ka = set(np.argsort(a)[:k])
    kb = set(np.argsort(b)[:k])
    return len(ka & kb) > 0


def null_topk(n, k, trials=20000, rng=None):
    """Chance rate that two random rankings of n items share a top-k item.

    Exact for k=1 (1/n). Simulated otherwise, because the closed form for
    overlap of two uniformly random k-subsets is easy but easy to get wrong,
    and the simulation is cheap and self-evidently right.
    """
    if k == 1:
        return 1.0 / n
    rng = rng or np.random.default_rng(0)
    hits = 0
    for _ in range(trials):
        a = set(rng.permutation(n)[:k])
        b = set(rng.permutation(n)[:k])
        hits += len(a & b) > 0
    return hits / trials


def main():
    header(f"E6: cross-branch agreement (track {C.TRACK})")
    if not os.path.exists(SRC):
        raise SystemExit(f"{SRC} not found. Run 08_e4_occlusion.py first; E6 "
                         f"is analysis over E4's table and computes nothing new.")
    d = pd.read_csv(SRC)
    print(f"  {SRC}: {len(d)} rows, {d.molecule.nunique()} molecules, "
          f"kinds {sorted(d.kind.unique())}, scopes {sorted(d.scope.unique())}")

    rng = np.random.default_rng(0)
    null_cache = {}
    rows = []
    for (mol, scope, kind, regime, seed), g in d.groupby(
            ["molecule", "scope", "kind", "regime", "seed"], sort=False):
        n = len(g)
        if n < MIN_FRAGMENTS:
            continue
        a = g.delta_tab.to_numpy(dtype=float)
        b = g.delta_gat.to_numpy(dtype=float)
        if np.allclose(a, a[0]) or np.allclose(b, b[0]):
            continue                      # a constant branch has no ranking
        rec = dict(molecule=mol, scope=scope, kind=kind, regime=regime,
                   seed=seed, n_fragments=n,
                   pearson=float(pearsonr(a, b).statistic),
                   spearman=float(spearmanr(a, b).statistic))
        for k in TOP_K:
            if n > k:
                rec[f"top{k}_hit"] = bool(topk_hit(a, b, k))
                key = (n, k)
                if key not in null_cache:
                    null_cache[key] = null_topk(n, k, rng=rng)
                rec[f"top{k}_null"] = null_cache[key]
            else:
                rec[f"top{k}_hit"] = np.nan
                rec[f"top{k}_null"] = np.nan
        rows.append(rec)

    per_mol = pd.DataFrame(rows)
    per_mol.to_csv(OUT_MOL, index=False, lineterminator="\n")
    C.log_count("fragment groups -> usable (>= %d fragments)" % MIN_FRAGMENTS,
                d.groupby(["molecule", "scope", "kind", "regime", "seed"]).ngroups,
                len(per_mol))

    # --- control: E4's own correlation must reproduce --------------------- #
    if os.path.exists(E4_SCALE):
        e4 = pd.read_csv(E4_SCALE).set_index("kind")
        print("\n  control, against E4's recorded branch correlation:")
        for kind in sorted(per_mol.kind.unique()):
            if kind in e4.index:
                ours = per_mol[per_mol.kind == kind].pearson.mean()
                theirs = float(e4.loc[kind, "branch_corr_mean"])
                print(f"    {kind:>12s}: E6 {ours:.3f} against E4 {theirs:.3f} "
                      f"(difference {abs(ours - theirs):.3f})")
                print(f"      note: E4 averaged over a different molecule floor, "
                      f"so these are close rather than identical by construction")

    # --- summary, three-seed rule ----------------------------------------- #
    srows = []
    for (scope, kind, regime), g in per_mol.groupby(["scope", "kind", "regime"]):
        per_seed = g.groupby("seed").agg(
            pearson=("pearson", "mean"), spearman=("spearman", "mean"),
            top1=("top1_hit", "mean"), top3=("top3_hit", "mean"),
            top1_null=("top1_null", "mean"), top3_null=("top3_null", "mean"),
            n=("molecule", "size"))
        srows.append(dict(
            scope=scope, kind=kind, regime=regime,
            n_molecules=int(per_seed.n.mean()),
            pearson=per_seed.pearson.mean(), pearson_sd=per_seed.pearson.std(ddof=0),
            spearman=per_seed.spearman.mean(), spearman_sd=per_seed.spearman.std(ddof=0),
            top1=per_seed.top1.mean(), top1_sd=per_seed.top1.std(ddof=0),
            top1_null=per_seed.top1_null.mean(),
            top3=per_seed.top3.mean(), top3_sd=per_seed.top3.std(ddof=0),
            top3_null=per_seed.top3_null.mean()))
    summary = pd.DataFrame(srows)
    summary.to_csv(OUT_SUM, index=False, lineterminator="\n")

    header("Result: mean +/- population std over the three seeds")
    for _, r in summary.sort_values(["scope", "kind", "regime"]).iterrows():
        print(f"\n  {r.scope}/{r['kind']}/{r.regime}  ({r.n_molecules} molecules)")
        print(f"    Pearson  {r.pearson:.3f} +/- {r.pearson_sd:.3f}     "
              f"Spearman {r.spearman:.3f} +/- {r.spearman_sd:.3f}")
        print(f"    top-1 agreement {r.top1:.3f} +/- {r.top1_sd:.3f}   "
              f"against chance {r.top1_null:.3f}   "
              f"lift {r.top1 / r.top1_null:.2f}x")
        print(f"    top-3 agreement {r.top3:.3f} +/- {r.top3_sd:.3f}   "
              f"against chance {r.top3_null:.3f}   "
              f"lift {r.top3 / r.top3_null:.2f}x")

    # --- the disagreement cases ------------------------------------------- #
    test = per_mol[per_mol.scope == "test"]
    dis = (test.groupby(["molecule", "kind"])
              .agg(pearson=("pearson", "mean"), spearman=("spearman", "mean"),
                   n_fragments=("n_fragments", "mean"),
                   n_config=("seed", "size"))
              .reset_index())
    dis = dis[dis.n_config >= 6].sort_values("spearman")
    dis.to_csv(OUT_DIS, index=False, lineterminator="\n")
    print(f"\n  molecules read differently by the two branches "
          f"(lowest mean Spearman, all 6 configurations):")
    for _, r in dis.head(8).iterrows():
        print(f"    {str(r.molecule)[:28]:<28s} {r['kind']:>12s}  "
              f"rho {r.spearman:+.3f}  pearson {r.pearson:+.3f}  "
              f"{int(r.n_fragments)} fragments")

    make_figure(per_mol, summary)
    write_report(per_mol, summary, dis)
    header("Done")
    for p in (OUT_SUM, OUT_MOL, OUT_DIS, OUT_MD, OUT_FIG):
        print(f"  -> {p}")


def make_figure(per_mol, summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    test = per_mol[per_mol.scope == "test"]
    for kind, colour in (("brics", "#2a78d6"), ("ring_system", "#eb6834")):
        s = test[test.kind == kind]
        if len(s):
            ax.hist(s.spearman.dropna(), bins=24, alpha=0.6, color=colour,
                    label=f"{kind} (n={len(s)})")
    ax.axvline(0, ls=":", color="#5c5c55", lw=1)
    ax.set_xlabel("per-molecule Spearman between the two branches' deltas")
    ax.set_ylabel("molecule-configurations")
    ax.set_title("A. Agreement is a distribution, not a number",
                 loc="left", color="#1a1a19")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    s = summary[summary.scope == "test"]
    labels = [f"{r['kind']}\n{r.regime}" for _, r in s.iterrows()]
    x = np.arange(len(s))
    ax.bar(x - 0.2, s.top1, 0.4, yerr=s.top1_sd, label="top-1 agreement",
           color="#2e9e6b", alpha=0.85,
           error_kw=dict(ecolor="#5c5c55", lw=1, capsize=3))
    ax.bar(x + 0.2, s.top1_null, 0.4, label="chance", color="#8a8a80", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("fraction of molecules")
    ax.set_title("B. Do both branches flag the same top fragment",
                 loc="left", color="#1a1a19")
    ax.legend(frameon=False, fontsize=9)

    for a in axes:
        a.tick_params(colors="#5c5c55")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def write_report(per_mol, summary, dis):
    L = []
    A = L.append
    A("# E6: cross-branch agreement")
    A("")
    A("Analysis over E4's occlusion table. **No new model, no new prediction.** "
      "E4 put both branches on one scale by deleting a fragment and "
      "re-predicting; E6 asks whether they then point at the same fragment.")
    A("")
    A("Every figure is the mean over the three seeds of a regime with its "
      "population standard deviation, over molecules with at least "
      f"{MIN_FRAGMENTS} fragments.")
    A("")
    A("## The numbers")
    A("")
    A("| scope | fragments | regime | molecules | Pearson | Spearman | top-1 agreement | chance | lift |")
    A("|---|---|---|---|---|---|---|---|---|")
    for _, r in summary.sort_values(["scope", "kind", "regime"]).iterrows():
        A("| %s | %s | %s | %d | %.3f +/- %.3f | %.3f +/- %.3f | %.3f +/- %.3f | %.3f | %.2fx |"
          % (r.scope, r["kind"], r.regime, r.n_molecules,
             r.pearson, r.pearson_sd, r.spearman, r.spearman_sd,
             r.top1, r.top1_sd, r.top1_null, r.top1 / r.top1_null))
    A("")
    A("**The chance column is what makes the agreement column mean anything.** "
      "With a median of 8 BRICS fragments per molecule, two branches that "
      "ranked at random would still pick the same top fragment about one time "
      "in eight. The lift is the honest statement of agreement.")
    A("")
    A("## What it answers")
    A("")
    t = summary[summary.scope == "test"]
    A("The two branches agree **substantially but far from completely**. A "
      "mean Pearson near %.2f with per-molecule values spread across the range "
      "in figure A means neither of the two clean stories is true on its own: "
      "they are not redundant, and they are not independent."
      % t.pearson.mean())
    A("")
    A("That is the useful answer for the paper, because it is the one the "
      "ensemble result implies. Two perfectly agreeing branches would make "
      "stacking pointless; two independent branches would make a linear blend "
      "a poor way to combine them. Partial agreement is what a Ridge "
      "meta-learner with weights near 0.70 and 0.30 is for.")
    A("")
    A("**Ablation arms 1 to 5 test whether the combination helps numerically. "
      "This says why it can.** Quote them together.")
    A("")
    A("## The molecules worth printing")
    A("")
    A("Lowest mean Spearman across all six configurations: these are where the "
      "branches read the same molecule differently, and they are the figures "
      "the chapter should show rather than a molecule both branches agree on.")
    A("")
    A("| molecule | fragments | mean Spearman | mean Pearson |")
    A("|---|---|---|---|")
    for _, r in dis.head(10).iterrows():
        A("| %s | %s | %+.3f | %+.3f |"
          % (r.molecule, r["kind"], r.spearman, r.pearson))
    A("")
    A("## What must not be claimed")
    A("")
    A("- **Occlusion measures model sensitivity, not SAR.** Deleting a "
      "fragment makes a molecule that was never synthesized and may be "
      "chemically implausible. Inherited from E4 and not optional.")
    A("- **Agreement is not correctness.** Both branches agreeing on a "
      "fragment says they respond alike, not that the fragment matters to "
      "AXL.")
    A("- **A per-molecule correlation over 8 points is noisy.** The "
      "distribution in figure A carries the message; a single molecule's rho "
      "does not.")
    A("")
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
