"""
23_prediction_ranges.py  --  min, max and mean predicted pIC50 per compound

Dr Karam asked  whether the minimum, maximum and average predicted
pIC50 can be obtained. They can, from files that already exist: phase 5 and
phase 5b both save one row per compound PER CONFIGURATION, so the spread across
configurations is already on disk and nothing needs re-running.

  Run:  python -u 23_prediction_ranges.py        (CPU, seconds)

Writes `results/novel_prediction_ranges_{OUT_TRACK}.{csv,md}` and modifies
nothing. Reads the same two prediction files that `19_novel_ranking.py` reads.


WHAT "MIN" AND "MAX" MEAN HERE, AND WHAT THEY DO NOT
-----------------------------------------------------
Each compound has 12 predictions: 2 models (AXL-only, TAM-family) x 2 regimes
(random, scaffold) x 3 seeds (42, 79, 137). This reports the smallest, largest
and mean of those 12, and the same three within each model.

**The spread across configurations is not the uncertainty of the prediction.**
It measures how much the answer moves when the training partition and the
training set change, which is typically 0.3 to 1.0 pIC50 here. The calibrated
uncertainty is arm 3B's conformal half-width, **+/- 1.633 at 90%**, which is
several times wider. Presenting the configuration range as an interval would
understate the uncertainty by roughly a factor of four, on compounds where arm
3C measured MCC 0.000 out of domain. Both are therefore printed side by side in
the output, and the conformal interval is the one that carries the reservation.

The headline ranking is unaffected: `19_novel_ranking.py` ranks on the mean of
the two models' SCAFFOLD predictions and never pools the two regimes. The
12-configuration mean in this table pools everything and is descriptive only, so
the two columns will differ slightly and that is expected, not a discrepancy.
"""
import tam_config as cfg

import numpy as np
import pandas as pd

AXL_CSV = f"{cfg.RESULTS_DIR}/phase5_novel_predictions_{cfg.OUT_TRACK}.csv"
TAM_CSV = f"{cfg.RESULTS_DIR}/phase5b_tam_novel_predictions_{cfg.OUT_TRACK}.csv"
RANK_CSV = f"{cfg.RESULTS_DIR}/novel_ranking_{cfg.OUT_TRACK}.csv"

OUT_CSV = f"{cfg.RESULTS_DIR}/novel_prediction_ranges_{cfg.OUT_TRACK}.csv"
OUT_MD = f"{cfg.RESULTS_DIR}/novel_prediction_ranges_{cfg.OUT_TRACK}.md"

ACT_THR = 7.0


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def log_count(stage, n_before, n_after):
    dropped = n_before - n_after
    flag = "" if dropped == 0 else "   <-- DROPPED %d" % dropped
    print("  %-46s %5d -> %5d%s" % (stage, n_before, n_after, flag))


def main():
    header("Inputs")
    axl = pd.read_csv(AXL_CSV)
    tam = pd.read_csv(TAM_CSV)
    rank = pd.read_csv(RANK_CSV)
    print(f"  {AXL_CSV:<58s} {len(axl):4d} rows")
    print(f"  {TAM_CSV:<58s} {len(tam):4d} rows")
    print(f"  {RANK_CSV:<58s} {len(rank):4d} rows")

    axl = axl.assign(model="AXL-only")[
        ["compound", "series", "regime", "seed", "predicted", "model"]]
    tam = tam.assign(model="TAM-family")[
        ["compound", "series", "regime", "seed", "predicted", "model"]]
    both = pd.concat([axl, tam], ignore_index=True)
    log_count("AXL rows + TAM rows -> pooled", len(axl) + len(tam), len(both))

    n_cfg = both.groupby("compound").predicted.size()
    if n_cfg.nunique() != 1:
        raise SystemExit(f"compounds have different configuration counts: "
                         f"{sorted(n_cfg.unique())}")
    print(f"  configurations per compound: {int(n_cfg.iloc[0])} "
          f"(2 models x 2 regimes x 3 seeds)")

    header("Per compound, across all 12 configurations")
    g = both.groupby(["compound", "series"]).predicted
    out = pd.DataFrame({
        "min_pIC50": g.min(), "mean_pIC50": g.mean(), "max_pIC50": g.max(),
        "std_pIC50": g.std(ddof=0), "range_pIC50": g.max() - g.min(),
        "n_config_at_or_above_7": g.apply(lambda s: int((s >= ACT_THR).sum())),
    }).reset_index()

    for tag, sub in (("axl", axl), ("tam", tam)):
        gg = sub.groupby("compound").predicted
        out = out.merge(
            pd.DataFrame({f"min_{tag}": gg.min(), f"mean_{tag}": gg.mean(),
                          f"max_{tag}": gg.max()}).reset_index(),
            on="compound", how="left")

    keep = ["compound", "consensus_pIC50", "rank", "maxT", "in_domain",
            "lower_90", "upper_90", "interval_halfwidth"]
    out = out.merge(rank[keep], on="compound", how="left")
    out = out.sort_values("rank").reset_index(drop=True)

    cols = ["rank", "compound", "series", "min_pIC50", "mean_pIC50",
            "max_pIC50", "range_pIC50", "std_pIC50", "n_config_at_or_above_7",
            "consensus_pIC50", "lower_90", "upper_90", "maxT", "in_domain",
            "min_axl", "mean_axl", "max_axl", "min_tam", "mean_tam", "max_tam"]
    out = out[cols]
    out.to_csv(OUT_CSV, index=False)
    print(out[["rank", "compound", "series", "min_pIC50", "mean_pIC50",
               "max_pIC50", "range_pIC50", "n_config_at_or_above_7"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n  wrote {OUT_CSV}")

    header("Across the whole set")
    hw = float(out.interval_halfwidth.iloc[0]) if "interval_halfwidth" in out \
        else float(rank.interval_halfwidth.iloc[0])
    hw = float(rank.interval_halfwidth.iloc[0])
    stats = {
        "lowest single prediction (any configuration)": both.predicted.min(),
        "highest single prediction (any configuration)": both.predicted.max(),
        "mean over every compound and configuration": both.predicted.mean(),
        "lowest consensus score": rank.consensus_pIC50.min(),
        "highest consensus score": rank.consensus_pIC50.max(),
        "mean consensus score": rank.consensus_pIC50.mean(),
    }
    for k, v in stats.items():
        print(f"  {k:<48s} {v:.3f}")
    print(f"  {'mean spread across the 12 per compound':<48s} "
          f"{out.range_pIC50.mean():.3f}")
    print(f"  {'widest spread for one compound':<48s} "
          f"{out.range_pIC50.max():.3f}  ({out.loc[out.range_pIC50.idxmax(), 'compound']})")
    print(f"  {'conformal half-width, 90%':<48s} {hw:.3f}")
    print(f"  {'ratio, conformal to mean spread':<48s} "
          f"{2 * hw / out.range_pIC50.mean():.2f}x")

    n_any = int((out.n_config_at_or_above_7 > 0).sum())
    n_mean = int((out.mean_pIC50 >= ACT_THR).sum())
    n_cons = int((rank.consensus_pIC50 >= ACT_THR).sum())
    print(f"\n  compounds with at least one configuration >= 7.0 : {n_any}")
    print(f"  compounds whose 12-configuration mean >= 7.0     : {n_mean}")
    print(f"  compounds whose consensus score >= 7.0           : {n_cons}")

    # ------------------------------------------------------------- markdown  #
    L = []
    A = L.append
    A(f"# Predicted pIC50: minimum, mean and maximum ({cfg.OUT_TRACK})")
    A("")
    A(f"Generated by `23_prediction_ranges.py` from the saved per-configuration "
      f"predictions. Nothing was re-run. Each compound has "
      f"**{int(n_cfg.iloc[0])} predictions**: 2 models x 2 regimes x 3 seeds.")
    A("")
    A("## Read this before quoting the range")
    A("")
    A(f"The spread across configurations averages "
      f"**{out.range_pIC50.mean():.3f}** pIC50 and reaches "
      f"{out.range_pIC50.max():.3f} at its widest. It says how much the answer "
      f"moves when the training partition and the training set change. It is "
      f"**not** the uncertainty of the prediction. The calibrated 90% interval "
      f"from arm 3B is **+/- {hw:.3f}**, about "
      f"{2 * hw / out.range_pIC50.mean():.1f} times wider than the "
      f"configuration spread, and it is the number that belongs beside a "
      f"prediction. Every compound here is outside the applicability domain, "
      f"where arm 3C measured MCC 0.000.")
    A("")
    A("## Whole set")
    A("")
    A("| quantity | value |")
    A("|---|---|")
    for k, v in stats.items():
        A(f"| {k} | {v:.3f} |")
    A(f"| compounds with at least one configuration >= 7.0 | {n_any} |")
    A(f"| compounds whose 12-configuration mean >= 7.0 | {n_mean} |")
    A(f"| compounds whose consensus score >= 7.0 | {n_cons} |")
    A("")
    A("The first of those three rows is the one that is easy to misread. A "
      "single configuration reaching 7.0 is one seed under one split of one "
      "model. The reported number in this project is a mean over three seeds, "
      "and by that measure nothing reaches 7.0.")
    A("")
    A("## Per compound")
    A("")
    A("| rank | compound | series | min | mean | max | spread | configs >= 7.0 "
      "| consensus | 90% interval |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in out.iterrows():
        A("| %d | %s | %s | %.3f | %.3f | %.3f | %.3f | %d | %.3f | %.2f to %.2f |"
          % (r["rank"], r.compound, r.series, r.min_pIC50, r.mean_pIC50,
             r.max_pIC50, r.range_pIC50, r.n_config_at_or_above_7,
             r.consensus_pIC50, r.lower_90, r.upper_90))
    A("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"  wrote {OUT_MD}")


if __name__ == "__main__":
    main()
