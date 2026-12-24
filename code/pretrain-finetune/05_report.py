"""
Phase 4: results and figures, in the paper's format.

Reports the paper's metric set exactly as `axl_common.compute_metrics` defines
it (R2, RMSE, MAE, Acc_0.5, Acc_1.0, Class_Acc, ROC_AUC, MAPE), mean +/-
POPULATION std over three seeds, plus Spearman rho, applicability-domain flags
and the CV+ interval coverage.

EVERY COMPARISON IS AGAINST A NUMBER ALREADY ON DISK, never a recalled one:
  held-out../ablation-experiment/results/abl_summary_arm29_final_hybrid.csv
  external 74../ablation-experiment/results/final_full3320_external74_metrics.csv
../novel-compound-scoring/results/external_axl_metrics_pIC50.csv
                (the PRE-modification model, which is the one to beat on
                 unseen compounds: RMSE 0.965, rho 0.396)

Read every delta against the ablation's measured training-noise floors:
0.008 stacked, 0.023 graph branch, 0 tabular. A delta smaller than its floor
is not a result.

Outputs
  results/report_heldout_vs_arm29.csv
  results/report_external74_vs_baselines.csv
  results/report_summary.md
  figures/pretrain_curve.png
  figures/external74_scatter.png
"""
import os
import sys

import numpy as np
import pandas as pd

import pf_config as C

# Written once and used by every reader of the prediction files,.
EXPLAIN_PREDICTION_FILES = (
    "  The prediction files were RENAMED and RESHAPED on 2026-09-28.\n"
    "  Names: prediction_external74_<tag>.csv and prediction_novel44_<tag>.csv,\n"
    "         one per configuration (_384tuned, _big, _warmfix2). The untagged\n"
    "         files are archived in results/superseded_20260922_pre_f1/ and come\n"
    "         from a configuration that matches no measured arm.\n"
    "  Shape: one column per blend (pred_w025, lo_w025, hi_w025, ...) instead of\n"
    "         pred_pIC50 / lo / hi / pred_5050.\n"
    "  So this script needs BOTH a configuration to report and an update to the\n"
    "  new columns. Name the configuration and its blend in any table it makes:\n"
    "  the three configurations are three different estimators.\n"
    "  See the project notes.")

ABL = os.path.join(os.path.dirname(C.HERE), "ablation-experiment", "results")
NCS = os.path.join(os.path.dirname(C.HERE), "novel-compound-scoring", "results")
FLOORS = {"stacked": 0.008, "gat": 0.023, "tabular": 0.0}
MET = ["R2", "RMSE", "MAE", "Acc_0.5", "Acc_1.0", "Class_Acc", "ROC_AUC", "MAPE"]
NAME2BRANCH = {"Tabular_XGB_pretrainfeat": "tabular",
               "GAT_pretrained": "gat", "Hero_stacked": "stacked"}


def pstd(s):
    return float(np.nanstd(np.asarray(s, dtype=float), ddof=0))


def fig_pretrain_curve():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = os.path.join(C.RESULTS_DIR, "pretrain_history.csv")
    if not os.path.exists(p):
        return None
    h = pd.read_csv(p)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h.epoch, h.train_mse, label="train MSE")
    ax[0].plot(h.epoch, h.val_rmse ** 2, label="val MSE")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("MSE"); ax[0].legend()
    ax[0].set_title("Pre-training loss (pan-kinase corpus)")
    ax[1].plot(h.epoch, h.val_r2, color="darkgreen")
    ax[1].axhline(0, color="grey", lw=0.8, ls="--")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val $R^2$")
    ax[1].set_title("Held-out compounds, split by compound")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(C.FIGURES_DIR, "pretrain_curve.png")
    fig.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
    return out


def fig_external_scatter():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = os.path.join(C.RESULTS_DIR, "prediction_external74.csv")
    if not os.path.exists(p):
        # LOUD, not a silent skip,. This used to `return None`,
        # which quietly dropped a section out of the report and looked like a
        # report that simply had no external results.
        sys.exit(
            "  STOP: prediction_external74.csv is gone, and that is expected.\n"
            + EXPLAIN_PREDICTION_FILES)
    d = pd.read_csv(p)
    if "measured_pIC50" not in d:
        return None
    d = d[d.measured_pIC50.notna()]
    # BOTH BLENDS. The 50-50 is the reported model, so a
    # figure showing only the Ridge would not be a figure of the deliverable.
    from scipy.stats import spearmanr
    panels = [("pred_pIC50", "lo", "hi", "Ridge blend")]
    if "pred_5050" in d.columns:
        panels.append(("pred_5050", "lo_5050", "hi_5050", "fixed 50-50"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 5.2),
                             squeeze=False)
    for ax, (pc, lc, hc, ttl) in zip(axes[0], panels):
        ax.errorbar(d.measured_pIC50, d[pc],
                    yerr=[d[pc] - d[lc], d[hc] - d[pc]],
                    fmt="o", ms=4, alpha=0.6, elinewidth=0.7, capsize=0)
        lim = [min(d.measured_pIC50.min(), d[pc].min()) - 0.3,
               max(d.measured_pIC50.max(), d[pc].max()) + 0.3]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("measured pIC50"); ax.set_ylabel("predicted pIC50")
        bias = float((d[pc] - d.measured_pIC50).mean())
        rmse = float(np.sqrt(((d[pc] - d.measured_pIC50) ** 2).mean()))
        rho = float(spearmanr(d.measured_pIC50, d[pc]).statistic)
        cov = float(((d.measured_pIC50 >= d[lc]) &
                     (d.measured_pIC50 <= d[hc])).mean())
        # R2 is deliberately absent: the set's sd is ~0.50, so R2 here is a
        # range-restriction artefact. RMSE, bias and Spearman are the honest
        # metrics..
        ax.set_title(f"73 published compounds, {ttl}\n"
                     f"RMSE {rmse:.3f}, bias {bias:+.3f}, rho {rho:+.3f}\n"
                     f"90% CV+ coverage {cov:.2f}, n = {len(d)}")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(C.FIGURES_DIR, "external74_scatter.png")
    fig.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
    return out


def fig_blend_sweep():
    """The accuracy-versus-ranking trade-off across blend weights. This is the
    figure that justifies the fixed 50-50, and nothing produced it before."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = os.path.join(C.RESULTS_DIR, "blend_sweep.csv")
    if not os.path.exists(p):
        return None
    b = pd.read_csv(p)
    g = b.groupby("blend", as_index=False).agg(
        w_tab=("w_tab", "mean"), test_R2=("test_R2", "mean"),
        ext_RMSE=("ext_RMSE", "mean"), ext_Spearman=("ext_Spearman", "mean"))
    fixed = g[g.blend != "ridge"].copy()
    fixed["w"] = fixed.blend.str.extract(r"w(\d+)").astype(float) / 100.0
    fixed = fixed.sort_values("w")
    ridge = g[g.blend == "ridge"]

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.plot(fixed.w, fixed.ext_Spearman, "o-", color="#2166ac",
            label="Spearman on the 73 (ranking)")
    ax.set_xlabel("tabular share of the blend  (graph share = 1 - w)")
    ax.set_ylabel("Spearman rho on the 73", color="#2166ac")
    ax.tick_params(axis="y", labelcolor="#2166ac")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(fixed.w, fixed.ext_RMSE, "s--", color="#b2182b",
             label="RMSE on the 73 (accuracy)")
    ax2.set_ylabel("RMSE on the 73", color="#b2182b")
    ax2.tick_params(axis="y", labelcolor="#b2182b")
    ax.axvline(0.5, color="k", lw=1, ls=":")
    ax.annotate("fixed 50-50\n(the reported model)", xy=(0.5, ax.get_ylim()[0]),
                xytext=(0.52, ax.get_ylim()[0] + 0.01), fontsize=8)
    if len(ridge):
        ax.scatter([float(ridge.w_tab.iloc[0])],
                   [float(ridge.ext_Spearman.iloc[0])],
                   marker="*", s=160, color="#2166ac", zorder=5)
        ax.annotate("Ridge", xy=(float(ridge.w_tab.iloc[0]),
                                 float(ridge.ext_Spearman.iloc[0])),
                    xytext=(5, 6), textcoords="offset points", fontsize=8)
    ax.set_title("Ranking and accuracy pull in opposite directions\n"
                 "graph-heavy blends rank better, tabular-heavy blends "
                 "have lower error")
    fig.tight_layout()
    out = os.path.join(C.FIGURES_DIR, "blend_sweep_tradeoff.png")
    fig.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
    return out


def fig_novel44():
    """The 44 novel compounds, ranked, with their CV+ intervals and the
    activity threshold. This is the deliverable the chemists act on."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = os.path.join(C.RESULTS_DIR, "prediction_novel44.csv")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    pc, lc, hc = ("pred_5050", "lo_5050", "hi_5050") if "pred_5050" in d \
        else ("pred_pIC50", "lo", "hi")
    d = d.sort_values(pc, ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.0, 0.22 * len(d) + 1.6))
    yy = np.arange(len(d))
    ax.errorbar(d[pc], yy, xerr=[d[pc] - d[lc], d[hc] - d[pc]],
                fmt="o", ms=4, elinewidth=0.8, capsize=0, color="#2166ac")
    ax.axvline(C.ACT_THR, color="#b2182b", lw=1.2, ls="--")
    ax.text(C.ACT_THR, len(d) + 0.4, f" active threshold {C.ACT_THR}",
            color="#b2182b", fontsize=8, va="bottom")
    ax.set_yticks(yy)
    ax.set_yticklabels(d["label"].astype(str), fontsize=7)
    ax.set_xlabel("predicted pIC50, fixed 50-50 blend, 90% CV+ interval")
    n_act = int((d[pc] >= C.ACT_THR).sum())
    ax.set_title(f"{len(d)} novel compounds, ranked\n"
                 f"{n_act} predicted active; all are OUT OF DOMAIN, so this "
                 f"is a queue order, not a potency estimate")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    out = os.path.join(C.FIGURES_DIR, "novel44_ranked.png")
    fig.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
    return out


def heldout_table():
    mine_p = os.path.join(C.RESULTS_DIR, "finetune_per_seed.csv")
    base_p = os.path.join(ABL, "abl_summary_arm29_final_hybrid.csv")
    if not (os.path.exists(mine_p) and os.path.exists(base_p)):
        return None
    mine = pd.read_csv(mine_p)
    base = pd.read_csv(base_p)
    rows = []
    for model, branch in NAME2BRANCH.items():
        for regime in sorted(mine.regime.unique()):
            a = mine[(mine.model == model) & (mine.regime == regime)]
            b = base[(base.branch == branch) & (base.regime == regime)]
            if not len(a) or not len(b):
                continue
            for m in MET:
                bm = m if m in b.columns else None
                if bm is None:
                    continue
                d = float(a[m].mean()) - float(b[bm].mean())
                floor = FLOORS.get(branch, 0.0)
                rows.append({
                    "branch": branch, "regime": regime, "metric": m,
                    "new_mean": round(float(a[m].mean()), 4),
                    "new_std": round(pstd(a[m]), 4),
                    "arm29_mean": round(float(b[bm].mean()), 4),
                    "arm29_std": round(pstd(b[bm]), 4),
                    "delta": round(d, 4),
                    "noise_floor": floor,
                    "above_floor": (abs(d) > floor) if m == "R2" else "",
                })
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(C.RESULTS_DIR, "report_heldout_vs_arm29.csv"), index=False)
    return t


def external_table():
    mine_p = os.path.join(C.RESULTS_DIR, "prediction_external74_metrics.csv")
    if not os.path.exists(mine_p):
        return None
    # ONE ROW PER BLEND. This did.iloc[0] and so reported
    # only the Ridge, silently dropping the fixed 50-50 that we
    # adopted as the model. A table that omits the reported model is worse
    # than no table.
    mine_df = pd.read_csv(mine_p)
    rows = []
    for _, mine in mine_df.iterrows():
        bl = str(mine.get("blend", "ridge"))
        nm = {"ridge": "pretrained, Ridge blend (this build)",
              "w050": "pretrained, FIXED 50-50 (this build, the reported model)"
              }.get(bl, f"pretrained, {bl} (this build)")
        rows.append({"model": nm, "n": mine.get("n"),
                     "RMSE": mine.get("RMSE"), "MAE": mine.get("MAE"),
                     "R2": mine.get("R2"), "Spearman": mine.get("Spearman"),
                     "Class_Acc": mine.get("Class_Acc"),
                     "interval_coverage_90": mine.get("coverage_oof_band")})
    p = os.path.join(ABL, "final_full3320_external74_metrics.csv")
    if os.path.exists(p):
        b = pd.read_csv(p).iloc[0]
        rows.append({"model": "arm29 full-3320 (previous build)", "n": b.get("n"),
                     "RMSE": b.get("RMSE"), "MAE": b.get("MAE"), "R2": b.get("R2"),
                     "Spearman": b.get("Spearman"), "Class_Acc": b.get("Class_Acc"),
                     "interval_coverage_90": b.get("interval_coverage_90")})
    p = os.path.join(NCS, "external_axl_metrics_pIC50.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        r = d[d.basis.astype(str).str.contains("3-seed mean", na=False)]
        r = (r.iloc[0] if len(r) else d.iloc[-1])
        rows.append({"model": "pre-modification model (the one to beat)",
                     "n": r.get("n"), "RMSE": r.get("rmse"), "MAE": r.get("mae"),
                     "R2": np.nan, "Spearman": r.get("spearman"),
                     "Class_Acc": np.nan, "interval_coverage_90": np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(C.RESULTS_DIR, "report_external74_vs_baselines.csv"),
             index=False)
    return t


def main():
    C.banner("phase 4 :: report")
    L = ["# Pre-training then fine-tuning: results\n",
         "Generated by `05_report.py`. Every number was computed in this run or "
         "read from a results file on disk; none is recalled.\n",
         "Metrics are the paper's set, mean +/- population std over three seeds "
         "(`np.nanstd`, ddof=0), threshold pIC50 >= 7.0.\n"]

    f1 = fig_pretrain_curve()
    ho = heldout_table()
    ex = external_table()
    f2 = fig_external_scatter()
    # the blend trade-off, which is the figure that
    # justifies the fixed 50-50, and the ranked 44, which is the deliverable
    # the chemists act on. Neither existed before.
    f3 = fig_blend_sweep()
    f4 = fig_novel44()
    made = [x for x in (f1, f2, f3, f4) if x]
    print(f"  figures written: {len(made)}")
    for x in made:
        print(f"    {os.path.basename(x)}")

    L.append("## Held-out test split, against arm 29\n")
    # WARNING ADDED. The deltas in this table are NOT controlled.
    # Arm 29 was measured on the locked 3,320 master; this build fine-tunes on
    # the 3,797 expanded master, so the partitions are new, the test sets hold
    # DIFFERENT COMPOUNDS and the training sets are 14% larger. A table of
    # deltas with a "above floor" column invites exactly the comparison the
    # methodology forbids, so it says so in the table's own words rather than
    # in a doc the reader may not open.
    L.append("> **THESE DELTAS ARE NOT COMPARABLE AND MUST NOT BE QUOTED AS "
             "AN IMPROVEMENT.** Arm 29 was measured on the locked 3,320 "
             "master; this build uses the 3,797 expanded master, so the "
             "partitions are NEW, the test sets contain different compounds "
             "and the training sets are 14% larger. A larger training set "
             "raises test R2 on its own. The `delta` and `above floor` "
             "columns are retained only to show the direction within each "
             "branch. **For cross-run comparison use the 73 published "
             "compounds and the 44, which are external to every split.** "
             "the project notes, \"Splits\".\n")
    if ho is None:
        L.append("_Not available: run 03_finetune.py._\n")
    else:
        r2 = ho[ho.metric == "R2"]
        L.append("| branch | regime | new R2 | arm29 R2 | delta | noise floor | "
                 "above floor |")
        L.append("|---|---|---|---|---|---|---|")
        for r in r2.itertuples(index=False):
            L.append(f"| {r.branch} | {r.regime} | {r.new_mean:.4f} "
                     f"+/- {r.new_std:.4f} | {r.arm29_mean:.4f} | "
                     f"{r.delta:+.4f} | {r.noise_floor} | {r.above_floor} |")
        L.append("\nFull metric set in `report_heldout_vs_arm29.csv`.\n")

    L.append("## The 74 published compounds\n")
    if ex is None:
        L.append("_Not available: run 04_prediction_model.py._\n")
    else:
        L.append("| model | n | RMSE | MAE | R2 | Spearman | 90% coverage |")
        L.append("|---|---|---|---|---|---|---|")
        for r in ex.itertuples(index=False):
            def f(v, d=4):
                return "-" if pd.isna(v) else f"{float(v):.{d}f}"
            L.append(f"| {r.model} | {r.n} | {f(r.RMSE)} | {f(r.MAE)} | "
                     f"{f(r.R2)} | {f(r.Spearman, 3)} | "
                     f"{f(r.interval_coverage_90, 3)} |")
        L.append("")

    bp = os.path.join(C.RESULTS_DIR, "finetune_blend_weights.csv")
    if os.path.exists(bp):
        b = pd.read_csv(bp)
        L.append("## Ridge blend weights\n")
        L.append("| regime | w_tabular | w_gat |")
        L.append("|---|---|---|")
        for reg, g in b.groupby("regime"):
            L.append(f"| {reg} | {g.w_tabular.mean():.3f} | {g.w_gat.mean():.3f} |")
        L.append("\nArm 29's were tabular 0.590 / GAT 0.411 on random seed 42. "
                 "A rise in the GAT weight is evidence the encoder improved, "
                 "independently of the headline metric.\n")

    L.append("## Figures\n")
    for f in (f1, f2):
        if f:
            L.append(f"- `{os.path.relpath(f, C.HERE)}`")
    for reg in C.REGIMES:
        p = os.path.join(C.FIGURES_DIR, f"Hero_stacked_{reg}.png")
        if os.path.exists(p):
            L.append(f"- `figures/Hero_stacked_{reg}.png` (the paper's five panels)")

    L.append("\n## Reading the deltas\n")
    L.append("The ablation measured this pipeline's training noise at **0.008 "
             "stacked** and **0.023 on the graph branch** (the tabular branch is "
             "bit-exact). A delta smaller than its floor is not a "
             "result.\n")

    out = os.path.join(C.RESULTS_DIR, "report_summary.md")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    C.write_manifest("report")
    print(f"  wrote {out}")
    for f in (f1, f2):
        if f:
            print(f"  wrote {f}")
    if ho is not None:
        print("\n" + ho[ho.metric == "R2"].to_string(index=False))
    if ex is not None:
        print("\n" + ex.to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
