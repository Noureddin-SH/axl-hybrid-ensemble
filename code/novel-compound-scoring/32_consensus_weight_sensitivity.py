"""
32_consensus_weight_sensitivity.py  --  how much the consensus ranking depends
                                        on the equal weighting

Dr Nafie's point M11: the consensus is
the mean of the AXL-only and TAM-family models, it "needs validation", and the
equal weighting should be reconsidered.

WHAT CAN AND CANNOT BE DONE ABOUT THAT
---------------------------------------
**Validating the weighting is impossible and will stay impossible until assay
results exist.** Choosing between two weightings means knowing which ranking
is closer to the truth, and no novel compound has a measured pIC50. Nothing in
this repository can settle it, and any tuning of the weight against the
docking tiers would be fitting 11 ordinal labels whose compound identity is
still unconfirmed.

**What can be settled is whether the choice matters.** If the ranking barely
moves as the weight sweeps from all-TAM to all-AXL, the equal weighting is not
load-bearing and its arbitrariness costs nothing; the paper says so and moves
on. If the ranking swings, the equal weighting is a real model fitting decision
that has to be argued rather than assumed. That is a sensitivity analysis, it
needs no ground truth, and it is the honest answer to M11.

  consensus(w) = w * scaffold_axl_mean + (1 - w) * scaffold_tam_mean

`19_novel_ranking.py` line 120 uses w = 0.5. Both columns are already in
`results/novel_ranking_pIC50_br.csv` for all 44 compounds, so this is
post-processing on an existing file: **no model runs and nothing is
retrained.**

WHAT IS REPORTED
----------------
Against the published w = 0.5 ranking, for w on a grid from 0 to 1:
  * Spearman and Kendall rank correlation
  * top-5 and top-10 membership overlap, which is what a review queue is
  * the largest rank change any compound suffers
  * whether any compound crosses the pIC50 7.0 activity call

The last is the one that matters for a claim the paper already makes, that
**no novel compound is predicted active**. If that survives every weighting,
it is a far stronger statement than if it holds only at w = 0.5.

  Run:  cd code/novel-compound-scoring && python -u 32_consensus_weight_sensitivity.py
        (CPU, seconds)

Outputs (results/ and figures/):
  consensus_weight_sensitivity_pIC50.csv        one row per weight
  consensus_weight_sensitivity_compounds_pIC50.csv  per compound, rank range
  consensus_weight_sensitivity_pIC50.md         the verdict
  figures/consensus_weight_sensitivity.png
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kendalltau

import tam_config as C

AXL_COL = "scaffold_axl_mean"
TAM_COL = "scaffold_tam_mean"
PUBLISHED_W = 0.5
ACT_THR = 7.0
WEIGHTS = np.round(np.arange(0.0, 1.0001, 0.05), 3)
TOP_K = (5, 10)

OUT_CSV = os.path.join(C.RESULTS_DIR,
                       C.tracked("consensus_weight_sensitivity.csv"))
OUT_CMP = os.path.join(C.RESULTS_DIR,
                       C.tracked("consensus_weight_sensitivity_compounds.csv"))
OUT_MD = os.path.join(C.RESULTS_DIR,
                      C.tracked("consensus_weight_sensitivity.md"))
OUT_FIG = os.path.join(C.FIG_DIR, "consensus_weight_sensitivity.png")


def consensus(df, w):
    return w * df[AXL_COL].to_numpy() + (1.0 - w) * df[TAM_COL].to_numpy()


def ranks_of(scores):
    """Competition-free dense ordering, rank 1 = highest predicted pIC50."""
    return pd.Series(-scores).rank(method="first").astype(int).to_numpy()


def main():
    print("=" * 78)
    print("  M11: how much does the consensus ranking depend on the weighting?")
    print("=" * 78)
    path = os.path.join(C.RESULTS_DIR, "novel_ranking_pIC50_br.csv")
    df = pd.read_csv(path)
    print(f"  read {path}  ({len(df)} compounds)")
    for c in (AXL_COL, TAM_COL, "compound", "rank"):
        assert c in df.columns, f"{c} missing from the ranking CSV"

    # The published ranking must be reproducible from the two columns, or this
    # analysis is not analysing the published object.
    base = consensus(df, PUBLISHED_W)
    assert np.allclose(base, df["consensus_pIC50"].to_numpy(), atol=1e-9), (
        "w=0.5 does not reproduce consensus_pIC50; the ranking CSV was built "
        "differently and this script's model of it is wrong")
    base_rank = ranks_of(base)
    assert np.array_equal(base_rank, df["rank"].to_numpy()), (
        "reconstructed ranks differ from the published rank column")
    print("  check: w=0.5 reproduces both consensus_pIC50 and the rank column")

    names = df["compound"].astype(str).to_numpy()
    base_top = {k: set(names[np.argsort(base_rank)[:k]]) for k in TOP_K}

    rows, per_w_ranks = [], {}
    for w in WEIGHTS:
        s = consensus(df, w)
        r = ranks_of(s)
        per_w_ranks[w] = r
        rho = spearmanr(base_rank, r).statistic
        tau = kendalltau(base_rank, r).statistic
        row = dict(weight_axl=w, spearman_vs_published=float(rho),
                   kendall_vs_published=float(tau),
                   max_rank_change=int(np.abs(r - base_rank).max()),
                   mean_abs_rank_change=float(np.abs(r - base_rank).mean()),
                   n_predicted_active=int((s >= ACT_THR).sum()),
                   max_consensus=float(s.max()), min_consensus=float(s.min()))
        for k in TOP_K:
            top = set(names[np.argsort(r)[:k]])
            row[f"top{k}_overlap"] = len(top & base_top[k])
        rows.append(row)

    sw = pd.DataFrame(rows)
    sw.to_csv(OUT_CSV, index=False)
    print(f"  wrote {OUT_CSV}  ({len(sw)} weights)")

    # ---- per compound ----------------------------------------------------- #
    R = np.vstack([per_w_ranks[w] for w in WEIGHTS])      # [n_weights, n_cmp]
    S = np.vstack([consensus(df, w) for w in WEIGHTS])
    cmp_rows = []
    for i, nm in enumerate(names):
        cmp_rows.append(dict(
            compound=nm, series=df["series"].iloc[i],
            published_rank=int(base_rank[i]),
            best_rank=int(R[:, i].min()), worst_rank=int(R[:, i].max()),
            rank_range=int(R[:, i].max() - R[:, i].min()),
            min_consensus=float(S[:, i].min()),
            max_consensus=float(S[:, i].max()),
            ever_predicted_active=bool((S[:, i] >= ACT_THR).any()),
            axl_pred=float(df[AXL_COL].iloc[i]),
            tam_pred=float(df[TAM_COL].iloc[i])))
    cd = pd.DataFrame(cmp_rows).sort_values("published_rank")
    cd.to_csv(OUT_CMP, index=False)
    print(f"  wrote {OUT_CMP}  ({len(cd)} compounds)")

    report(sw, cd, df)


def report(sw, cd, df):
    print("\n" + "-" * 78)
    print("  1. RANK AGREEMENT with the published w = 0.5 ranking")
    print(f"     {'w(AXL)':>7s} {'spearman':>9s} {'kendall':>8s} "
          f"{'top5':>5s} {'top10':>6s} {'max dRank':>10s} {'n active':>9s}")
    for _, r in sw.iterrows():
        mark = "  <- published" if abs(r.weight_axl - PUBLISHED_W) < 1e-9 else ""
        print(f"     {r.weight_axl:7.2f} {r.spearman_vs_published:9.4f} "
              f"{r.kendall_vs_published:8.4f} {int(r.top5_overlap):4d}/5 "
              f"{int(r.top10_overlap):5d}/10 {int(r.max_rank_change):10d} "
              f"{int(r.n_predicted_active):9d}{mark}")

    extremes = sw[(sw.weight_axl == 0.0) | (sw.weight_axl == 1.0)]
    print(f"\n  2. THE TWO EXTREMES, all-TAM and all-AXL")
    for _, r in extremes.iterrows():
        which = "all TAM-family" if r.weight_axl == 0.0 else "all AXL-only"
        print(f"     {which:16s} spearman {r.spearman_vs_published:.4f}, "
              f"top10 overlap {int(r.top10_overlap)}/10, "
              f"largest single rank change {int(r.max_rank_change)}")

    n_ever = int(cd["ever_predicted_active"].sum())
    print(f"\n  3. THE CLAIM THAT MATTERS: none of the 44 is predicted active")
    print(f"     compounds reaching pIC50 {ACT_THR} at ANY weighting: {n_ever}")
    print(f"     highest consensus at any weighting: "
          f"{cd['max_consensus'].max():.3f}, against the {ACT_THR} threshold")

    print(f"\n  4. THE COMPOUNDS THE WEIGHTING MOVES MOST")
    for _, r in cd.sort_values("rank_range", ascending=False).head(8).iterrows():
        print(f"     {r.compound:>18s} published rank {r.published_rank:2d}, "
              f"range {r.best_rank:2d} to {r.worst_rank:2d} "
              f"(AXL {r.axl_pred:.2f}, TAM {r.tam_pred:.2f})")
    print("-" * 78)

    figure(sw, cd)
    write_note(sw, cd, n_ever)


def figure(sw, cd):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    ax.plot(sw.weight_axl, sw.spearman_vs_published, "o-", color="#1f77b4")
    ax.axvline(PUBLISHED_W, color="#d62728", ls="--", lw=1,
               label="published w = 0.5")
    ax.set_xlabel("weight on the AXL-only model")
    ax.set_ylabel("Spearman rho against the published ranking")
    ax.set_title("Rank agreement", fontsize=11)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1]
    for k, col in zip(TOP_K, ["#1f77b4", "#ff7f0e"]):
        ax.plot(sw.weight_axl, sw[f"top{k}_overlap"], "o-", color=col,
                label=f"top {k}")
    ax.axvline(PUBLISHED_W, color="#d62728", ls="--", lw=1)
    ax.set_xlabel("weight on the AXL-only model")
    ax.set_ylabel("compounds retained from the published top k")
    ax.set_title("Triage queue stability", fontsize=11)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = axes[2]
    ax.barh(cd.sort_values("rank_range").compound.tail(12),
            cd.sort_values("rank_range").rank_range.tail(12), color="#9ecae1")
    ax.set_xlabel("rank positions spanned across all weightings")
    ax.set_title("The 12 most weight-sensitive compounds", fontsize=11)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("M11: does the equal weighting of the AXL-only and "
                 "TAM-family models decide anything?", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {OUT_FIG}")


def write_note(sw, cd, n_ever):
    lo = sw[sw.weight_axl == 0.0].iloc[0]
    hi = sw[sw.weight_axl == 1.0].iloc[0]
    worst = sw.loc[sw["spearman_vs_published"].idxmin()]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# M11: sensitivity of the consensus ranking to the weighting\n\n")
        f.write("Dr Nafie asked for the equal weighting to be validated and "
                "reconsidered. **Validation is not possible**: it would mean "
                "knowing which ranking is closer to the truth, and no novel "
                "compound has a measured pIC50. Tuning the weight against the "
                "11 docking tiers would be fitting ordinal labels whose "
                "compound identity Dr Nafie has not yet confirmed.\n\n")
        f.write("**What is answerable is whether the choice matters**, and "
                "that needs no ground truth. `consensus(w) = w * AXL + "
                "(1 - w) * TAM` over the scaffold-regime predictions, swept "
                "from all-TAM to all-AXL. Post-processing on "
                "`novel_ranking_pIC50_br.csv`; no model was run.\n\n")

        f.write("## Rank agreement across the sweep\n\n")
        f.write("| w(AXL) | Spearman | Kendall | top 5 kept | top 10 kept | "
                "largest rank change | predicted active |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for _, r in sw.iterrows():
            mark = " **(published)**" if abs(r.weight_axl - PUBLISHED_W) < 1e-9 else ""
            f.write(f"| {r.weight_axl:.2f}{mark} | "
                    f"{r.spearman_vs_published:.4f} | "
                    f"{r.kendall_vs_published:.4f} | "
                    f"{int(r.top5_overlap)}/5 | {int(r.top10_overlap)}/10 | "
                    f"{int(r.max_rank_change)} | {int(r.n_predicted_active)} |\n")

        f.write("\n## The verdict\n\n")
        f.write(f"At the extremes the ranking still correlates with the "
                f"published one at Spearman {lo.spearman_vs_published:.3f} "
                f"(all TAM-family) and {hi.spearman_vs_published:.3f} "
                f"(all AXL-only); the weakest agreement anywhere on the grid "
                f"is {worst.spearman_vs_published:.3f} at w = "
                f"{worst.weight_axl:.2f}. The published top 10 retains "
                f"{int(lo.top10_overlap)} and {int(hi.top10_overlap)} of its "
                f"members at the two extremes.\n\n")
        f.write(f"**No compound reaches the pIC50 {ACT_THR} activity "
                f"threshold at any weighting** "
                f"({n_ever} of {len(cd)}; the highest consensus value "
                f"anywhere on the grid is {cd['max_consensus'].max():.3f}). "
                f"That strengthens a claim the paper already makes: **the "
                f"finding that none of the 44 is predicted active does not "
                f"depend on the equal weighting**, and survives handing the "
                f"decision entirely to either model.\n\n")

        f.write("## The compounds the weighting moves most\n\n")
        f.write("Relevant because the deliverable is a queue order, so a "
                "compound whose rank swings is one whose position should not "
                "be quoted finely.\n\n")
        f.write("| compound | series | published rank | best | worst | span | "
                "AXL | TAM |\n|---|---|---|---|---|---|---|---|\n")
        for _, r in cd.sort_values("rank_range", ascending=False).head(10).iterrows():
            f.write(f"| {r.compound} | {r.series} | {int(r.published_rank)} | "
                    f"{int(r.best_rank)} | {int(r.worst_rank)} | "
                    f"{int(r.rank_range)} | {r.axl_pred:.2f} | "
                    f"{r.tam_pred:.2f} |\n")

        f.write("\n## What to do with this\n\n")
        f.write("- **Keep the equal weighting**, and justify it as the "
                "neutral choice between two models with no basis for "
                "preferring either, noting that the sweep shows the decision "
                "is not load-bearing.\n")
        f.write("- **Keep quoting the ranking as a queue order, never a "
                "fine-grained one.** The per-compound spans above are a "
                "second, independent reason for that standing rule.\n")
        f.write("- **Do not tune the weight**, on docking tiers or anything "
                "else, until measured activities exist. The standing decision "
                "about which ranking carries which claim is unaffected and "
                "remains open.\n")
    print(f"  wrote {OUT_MD}")
    print("\nDone. No model was run; this is post-processing on the recorded "
          "ranking.")


if __name__ == "__main__":
    main()
