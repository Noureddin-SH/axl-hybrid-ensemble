"""
19_novel_ranking.py  --  one row per compound, both models, for docking review

Phase 5 and phase 5b each wrote one row per compound PER CONFIGURATION: 30
compounds x 2 regimes x 3 seeds = 180 rows each. That is the right shape for
analysis and the wrong shape for handing to a chemist. This collapses both into
a single table, one row per compound, and orders it.

  Run:  python -u 19_novel_ranking.py        (CPU, seconds)


HOW THE SEEDS ARE AGGREGATED, AND WHY
-------------------------------------
**Mean, not median.** With only three seeds a median is the middle value and
discards two thirds of the information. The per-seed spread here is small
(standard deviations of 0.03 to 0.19) and roughly symmetric, so the mean is both
more efficient and consistent with `record_result`, which reports mean +/-
population std everywhere else in this project. Population std (ddof=0), same as
the rest of the harness.

Regimes are NOT averaged into the headline. the project notes forbids
pooling regimes for metrics, and while a deliverable ranking is not a metric, the
two regimes are different experiments and mixing them silently would be the same
mistake in a new coat. The scaffold regime is the headline because arm 3C showed
it is the honest one; the random regime is carried as its own columns.


THE CONSENSUS COLUMN
--------------------
`consensus_pIC50` is the mean of the two models' scaffold-regime predictions.
Neither model has a claim to being the better one: arm 3D measured them as
indistinguishable on AXL accuracy (scaffold -0.0094 +/- 0.0200), so preferring
either would be arbitrary. Averaging two blind estimators does not make them
sighted, but it does stop a single model's idiosyncrasy from driving the order.

`rank_spread` is how far the two models disagree about a compound's position.
A large spread marks a compound whose rank is unstable, which is exactly the
information a review list should carry and usually does not.


WHAT THIS TABLE IS NOT
----------------------
It is not a prediction of activity. All 30 compounds sit outside both models'
applicability domain, arm 3C measured MCC 0.000 out of domain, and arm 3B's
honest interval at the documented boundary is about +/- 1.66 pIC50, roughly a
factor of 2,000 in IC50. Compounds whose intervals overlap, which is nearly all
of them, are not distinguishable by either model. The column exists to order a
queue, not to justify excluding anything from it.
"""
import tam_config as cfg

import numpy as np
import pandas as pd

PHASE5_CSV = f"{cfg.RESULTS_DIR}/phase5_novel_predictions_{cfg.OUT_TRACK}.csv"
PHASE5B_CSV = f"{cfg.RESULTS_DIR}/phase5b_tam_novel_predictions_{cfg.OUT_TRACK}.csv"
ARM3B_CSV = f"{cfg.RESULTS_DIR}/phase3_arm3b_conformal_{cfg.TRACK}.csv"
OUT_CSV = f"{cfg.RESULTS_DIR}/novel_ranking_{cfg.OUT_TRACK}.csv"
OUT_MD = f"{cfg.RESULTS_DIR}/novel_ranking_{cfg.OUT_TRACK}.md"

HEADLINE_REGIME = "scaffold"
FAMILIAR_THR = 0.40
ACT_THR = 7.0
HEADLINE_LEVEL = 0.90


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def agg_model(path, pred_col, tag):
    """-> one row per compound per regime: mean and population std over seeds."""
    d = pd.read_csv(path)
    n_before = len(d)
    g = (d.groupby(["compound", "series", "regime"])
           .agg(**{f"{tag}_mean": (pred_col, "mean"),
                   f"{tag}_std": (pred_col, lambda s: s.std(ddof=0)),
                   f"{tag}_n": (pred_col, "size")})
           .reset_index())
    print(f"  {path}")
    print(f"    {n_before} rows -> {len(g)} compound-regime groups "
          f"({g[f'{tag}_n'].min()} to {g[f'{tag}_n'].max()} seeds each)")
    if not (g[f"{tag}_n"] == 3).all():
        raise SystemExit(f"{path}: not every compound-regime group has 3 seeds.")
    return g


def main():
    header(f"Novel compound ranking, one row per compound ({cfg.TRACK})")
    print("  aggregation: MEAN over 3 seeds, population std (ddof=0)")
    print(f"  headline regime: {HEADLINE_REGIME} (arm 3C: the honest one)")

    axl = agg_model(PHASE5_CSV, "predicted", "axl")
    tam = agg_model(PHASE5B_CSV, "predicted", "tam")

    # maxT and domain flag come from the phase 5b table, which carries both the
    # AXL-only and augmented coordinates.
    p5b = pd.read_csv(PHASE5B_CSV)
    dom = (p5b.groupby(["compound", "regime"])
              .agg(maxT_axl=("maxT_axl", "mean"),
                   maxT_tam=("maxT_aug", "mean"))
              .reset_index())

    m = axl.merge(tam, on=["compound", "series", "regime"], how="outer")
    m = m.merge(dom, on=["compound", "regime"], how="left")
    if m[["axl_mean", "tam_mean"]].isna().any().any():
        raise SystemExit("a compound is missing from one of the two models.")

    # Wide: one row per compound, regimes as columns.
    wide = None
    for regime in ("scaffold", "random"):
        sub = m[m.regime == regime].drop(columns=["regime", "axl_n", "tam_n"])
        sub = sub.rename(columns={c: f"{regime}_{c}" for c in sub.columns
                                  if c not in ("compound", "series")})
        wide = sub if wide is None else wide.merge(sub, on=["compound", "series"])

    hr = HEADLINE_REGIME
    wide["consensus_pIC50"] = (wide[f"{hr}_axl_mean"] + wide[f"{hr}_tam_mean"]) / 2
    wide["model_disagreement"] = (wide[f"{hr}_tam_mean"]
                                  - wide[f"{hr}_axl_mean"])
    wide["maxT"] = wide[f"{hr}_maxT_tam"]
    wide["in_domain"] = wide["maxT"] >= FAMILIAR_THR
    wide["predicted_active"] = wide["consensus_pIC50"] >= ACT_THR

    # Arm 3B's far-bucket half-width, the honest interval for these compounds.
    b3 = pd.read_csv(ARM3B_CSV)
    hw = float(b3[(b3.kind == "bucket") & (b3.scheme == "fixed")
                  & (b3.level == HEADLINE_LEVEL) & (b3.bucket == "far")
                  & (b3.regime == hr)].halfwidth.mean())
    wide["interval_halfwidth"] = hw
    wide["lower_90"] = wide.consensus_pIC50 - hw
    wide["upper_90"] = wide.consensus_pIC50 + hw
    print(f"\n  arm 3B far-bucket half-width at {HEADLINE_LEVEL:.0%}, "
          f"{hr} regime: +/- {hw:.3f}")

    wide = wide.sort_values("consensus_pIC50", ascending=False).reset_index(drop=True)
    wide.insert(0, "rank", np.arange(1, len(wide) + 1))
    wide["rank_axl"] = wide[f"{hr}_axl_mean"].rank(ascending=False).astype(int)
    wide["rank_tam"] = wide[f"{hr}_tam_mean"].rank(ascending=False).astype(int)
    wide["rank_spread"] = (wide.rank_axl - wide.rank_tam).abs()

    cols = ["rank", "compound", "series", "consensus_pIC50",
            "lower_90", "upper_90", "interval_halfwidth",
            "rank_axl", "rank_tam", "rank_spread", "model_disagreement",
            f"{hr}_axl_mean", f"{hr}_axl_std", f"{hr}_tam_mean", f"{hr}_tam_std",
            "random_axl_mean", "random_axl_std", "random_tam_mean",
            "random_tam_std", "maxT", f"{hr}_maxT_axl", "in_domain",
            "predicted_active"]
    smiles = pd.read_csv(PHASE5B_CSV)[["compound", "smiles"]].drop_duplicates()
    wide = wide.merge(smiles, on="compound", how="left")
    wide = wide[cols + ["smiles"]]
    wide.to_csv(OUT_CSV, index=False)

    summarise(wide, hw)
    write_report(wide, hw)
    header("Done")
    print(f"  ranking -> {OUT_CSV}")
    print(f"  notes   -> {OUT_MD}")


def summarise(w, hw):
    header("Ranked for docking review (consensus of both models, scaffold)")
    print(f"  {'rank':>4s} {'compound':>9s} {'series':>7s} {'consensus':>10s} "
          f"{'90% interval':>18s} {'AXL':>5s} {'TAM':>5s} {'spread':>7s} "
          f"{'maxT':>6s}")
    for _, r in w.iterrows():
        print(f"  {int(r['rank']):>4d} {str(r.compound):>9s} {r.series:>7s} "
              f"{r.consensus_pIC50:>10.3f} "
              f"{'[%.2f, %.2f]' % (r.lower_90, r.upper_90):>18s} "
              f"{int(r.rank_axl):>5d} {int(r.rank_tam):>5d} "
              f"{int(r.rank_spread):>7d} {r.maxT:>6.3f}")

    print(f"\n  out of domain: {int((~w.in_domain).sum())} of {len(w)}")
    print(f"  predicted active at pIC50 >= {ACT_THR}: "
          f"{int(w.predicted_active.sum())} of {len(w)}")
    print(f"  every interval is +/- {hw:.3f}, so the full spread of consensus "
          f"values ({w.consensus_pIC50.max() - w.consensus_pIC50.min():.3f}) is")
    print("  smaller than a single compound's uncertainty. Read the order, "
          "not the gaps.")
    big = w[w.rank_spread >= 8]
    print(f"\n  compounds the two models rank very differently "
          f"(spread >= 8): {len(big)}")
    for _, r in big.iterrows():
        print(f"    {str(r.compound):>5s}  AXL rank {int(r.rank_axl):2d}, "
              f"TAM rank {int(r.rank_tam):2d}  (disagreement "
              f"{r.model_disagreement:+.3f} pIC50)")
    print(f"\n  top 10 series balance: "
          f"{int((w.head(10).series == 'B').sum())} B-series, "
          f"{int((w.head(10).series == 'f').sum())} f-series")


def write_report(w, hw):
    hr = HEADLINE_REGIME
    L = []
    A = L.append
    A(f"# Novel compound ranking for docking review ({cfg.TRACK})")
    A("")
    A("One row per compound. Seeds aggregated by **mean** over three seeds, "
      "population std reported alongside. The scaffold regime is the headline "
      "because arm 3C showed it is the honest one; the random regime is "
      "carried in its own columns rather than averaged in.")
    A("")
    A("`consensus_pIC50` is the mean of the two models' scaffold predictions. "
      "Arm 3D measured the AXL-only and TAM-family ensembles as "
      "indistinguishable in accuracy (scaffold -0.0094 +/- 0.0200), so "
      "preferring either would be arbitrary.")
    A("")

    A("## Read this before using the order")
    A("")
    A(f"- **All {len(w)} compounds are outside both models' applicability "
      f"domain.** Max Tanimoto runs {w.maxT.min():.3f} to {w.maxT.max():.3f} "
      f"against a 0.40 boundary and a training internal median of 0.853.")
    A("- **The active/inactive call carries no signal here.** Arm 3C measured "
      "MCC 0.000 out of domain. No compound is predicted active and that fact "
      "means nothing.")
    A(f"- **Every interval is +/- {hw:.2f}.** The whole consensus range across "
      f"all 30 compounds is {w.consensus_pIC50.max() - w.consensus_pIC50.min():.2f} "
      f"pIC50, which is smaller than one compound's uncertainty. **The gaps "
      f"between neighbouring ranks are not real.**")
    A("- **The order is a weak prior, not a screen.** Use it to sequence a "
      "queue, never to exclude a compound from docking.")
    A("")

    A("## The ranking")
    A("")
    A("| rank | compound | series | consensus pIC50 | 90% interval "
      "| AXL rank | TAM rank | spread | maxT |")
    A("|---|---|---|---|---|---|---|---|---|")
    for _, r in w.iterrows():
        A("| %d | %s | %s | %.3f | [%.2f, %.2f] | %d | %d | %d | %.3f |"
          % (int(r["rank"]), r.compound, r.series, r.consensus_pIC50,
             r.lower_90, r.upper_90, int(r.rank_axl), int(r.rank_tam),
             int(r.rank_spread), r.maxT))
    A("")

    A("## Where the two models disagree")
    A("")
    A("`rank_spread` is how many positions apart the two models place a "
      "compound. A large spread marks an unstable rank, which is information a "
      "review list should carry.")
    A("")
    big = w[w.rank_spread >= 8].sort_values("rank_spread", ascending=False)
    if len(big):
        A("| compound | AXL rank | TAM rank | spread | disagreement (pIC50) |")
        A("|---|---|---|---|---|")
        for _, r in big.iterrows():
            A("| %s | %d | %d | %d | %+.3f |"
              % (r.compound, int(r.rank_axl), int(r.rank_tam),
                 int(r.rank_spread), r.model_disagreement))
        A("")
    A("Overall rank agreement between the two models is high but not "
      "complete. Both are extrapolating with no demonstrated out-of-domain "
      "skill, so a disagreement is not evidence that either is right.")
    A("")

    A("## Columns")
    A("")
    A("| column | meaning |")
    A("|---|---|")
    A("| `consensus_pIC50` | mean of both models, scaffold regime. **The sort key.** |")
    A("| `lower_90`, `upper_90` | arm 3B conformal interval at 90% |")
    A("| `rank_axl`, `rank_tam` | position under each model separately |")
    A("| `rank_spread` | how far apart the two models place it |")
    A("| `model_disagreement` | TAM minus AXL prediction, signed |")
    A(f"| `{hr}_axl_mean`, `{hr}_axl_std` | AXL-only model, scaffold, mean +/- population std over 3 seeds |")
    A(f"| `{hr}_tam_mean`, `{hr}_tam_std` | TAM-family model, same |")
    A("| `random_*` | the same four numbers under the random regime |")
    A("| `maxT` | max Tanimoto to the TAM-family training set |")
    A(f"| `{hr}_maxT_axl` | max Tanimoto to the AXL-only training set |")
    A("| `in_domain` | maxT >= 0.40. False for all 30 |")
    A("| `predicted_active` | consensus >= 7.0. False for all 30, and uninformative |")
    A("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
