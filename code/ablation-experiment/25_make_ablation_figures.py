"""
25_make_ablation_figures.py  --  figures for the ablation arms, print-ready

Every number plotted here already exists in results/*.csv. This script computes
nothing and trains nothing: it reads the summaries and draws. It is safe to run
at any time, and it is the only script in this folder that writes to figures/.

  Run:  cd code/ablation-experiment
        python -u 25_make_ablation_figures.py
        python -u 25_make_ablation_figures.py --force     (overwrite its own)

DO NOT RUN IT WHILE AN ARM IS STILL RUNNING. Not because it would corrupt
anything, but because a half-written summary makes a figure that looks finished
and is not. It checks and warns.

WHAT IT DRAWS
-------------
  fig1  R2 per arm, mean and population std, both regimes, in two panels:
        the descriptors-alone family against arm 2, and the with-fingerprint
        family against arm 3. The headline.
  fig2  PER-SEED deltas against the relevant bar. This is the honest figure and
        the one that matters: the with-fingerprint arms have a positive mean on
        the scaffold split that comes almost entirely from seed 137, and a mean
        bar chart hides that completely.
  fig3  Each descriptor block alone against the same block beside the
        fingerprint. The redundancy story in one picture: a large spread on the
        left collapses to nothing on the right.
  fig4  The selection funnel, 216 descriptors down to what survived each filter.
  fig5  The stacked arms as deltas against arm 5, per branch. Includes arms 19
        to 21 automatically once they exist, and says so when they do not.

COLOUR, AND WHY THESE VALUES
----------------------------
Categorical slots 1 to 3 of the reference data-viz palette, in fixed order,
never cycled: blue #2a78d6, orange #eb6834, aqua #1baf7a. Those three are the
documented all-pairs-validated subset, which is the requirement for dot and
scatter forms where any pair can end up adjacent. Deltas use the diverging
pair, blue for positive against red #e34948 for negative with a neutral gray
zero line, because the quantity has a real midpoint and the sign is the point.
The funnel uses the single-hue blue sequential ramp, light to dark, because it
encodes magnitude rather than identity. Text is ink, never the series colour.

Figures are print targets in a paper, so light surface only; there is no dark
mode to select. 300 dpi, PNG, into figures/, per the project's figure rules.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")          # never opens a window; SHOW_FIGURES stays False
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS, FIGS = "results", "figures"
DPI = 300

# Reference palette, light mode. Categorical slots 1-3 only: past three the
# fourth slot puts yellow beside orange and fails the all-pairs floors.
C_BLUE, C_ORANGE, C_AQUA = "#2a78d6", "#eb6834", "#1baf7a"
C_RED = "#e34948"                     # diverging negative pole
INK, INK_2, INK_MUTED = "#0b0b0b", "#52514e", "#8a8983"
SURFACE, GRID = "#fcfcfb", "#e6e5e1"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#104281"]

REGIME_COLOR = {"random": C_BLUE, "scaffold": C_ORANGE}
BRANCH_COLOR = {"tabular": C_BLUE, "gat": C_ORANGE, "stacked": C_AQUA}

ALONE = [("arm12_desc_curated_alone", "curated 94"),
         ("arm14_desc_all_alone", "all 216"),
         ("arm16_desc_ortho_alone", "size-orthogonal")]
WITH_FP = [("arm13_desc_curated_fp", "curated 94"),
           ("arm15_desc_all_fp", "all 216, no fr_*"),
           ("arm17_desc_ortho_fp", "size-orthogonal"),
           ("arm18_desc_all_fp_strict", "all 216, 0.85 cut")]
BAR_ALONE, BAR_FP = "arm2_xgb_desc", "arm3_xgb_both"
STACKED_DELTA = [("arm6_no_desc", "no descriptors"),
                 ("arm7_stereo", "stereochemistry"),
                 ("arm21_stereo_hybrid_ring", "stereo + hybrid + ring"),
                 ("arm19_stereo_hybrid", "stereo + hybridisation"),
                 ("arm20_stereo_ring", "stereo + ring")]
STACKED_BASE = "arm5_stacked"
REGIMES = ("random", "scaffold")


def style(ax, xlabel=None, ylabel=None, title=None):
    """Recessive axes and grid; the data carries the ink."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, color=GRID)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left", pad=8)


def load(arm):
    p = os.path.join(RESULTS, f"abl_summary_{arm}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def agg(df, regime, col="R2", branch=None):
    """(mean, population std) over the three seeds. ddof=0 is the invariant."""
    d = df[df.regime == regime]
    if branch is not None:
        d = d[d.branch == branch]
    return d[col].mean(), d[col].std(ddof=0)


def per_seed(df, regime, branch=None):
    d = df[df.regime == regime]
    if branch is not None:
        d = d[d.branch == branch]
    return d.set_index("seed")["R2"]


def save(fig, name, force):
    os.makedirs(FIGS, exist_ok=True)
    path = os.path.join(FIGS, name)
    if os.path.exists(path) and not force:
        plt.close(fig)
        raise SystemExit(
            f"REFUSING: {path} exists. This script only ever overwrites its "
            f"own output, and only when --force is passed.")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  -> {path}")


# --------------------------------------------------------------------------- #
#  fig1. R2 per arm, two families, each against its own bar
# --------------------------------------------------------------------------- #
def fig1(force):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    for ax, (arms, bar_arm, title) in zip(axes, [
            (ALONE, BAR_ALONE, "Descriptors alone"),
            (WITH_FP, BAR_FP, "Descriptors beside the Morgan fingerprint")]):
        bar = load(bar_arm)
        rows = [(lab, load(a)) for a, lab in arms]
        rows = [(lab, d) for lab, d in rows if d is not None]
        y = np.arange(len(rows))
        h = 0.36
        for i, regime in enumerate(REGIMES):
            means = [agg(d, regime)[0] for _, d in rows]
            sds = [agg(d, regime)[1] for _, d in rows]
            ax.barh(y + (0.5 - i) * h, means, height=h - 0.03,
                    color=REGIME_COLOR[regime], label=regime,
                    xerr=sds, error_kw=dict(ecolor=INK_MUTED, lw=1.2, capsize=2))
            b = agg(bar, regime)[0]
            ax.axvline(b, color=REGIME_COLOR[regime], lw=1.4, ls=(0, (4, 3)),
                       alpha=0.8, zorder=0)
            ax.text(b, len(rows) - 0.35, f" {bar_arm.split('_')[0]} {b:.3f}",
                    color=INK_2, fontsize=7.5, va="bottom", ha="left")
        ax.set_yticks(y, [lab for lab, _ in rows], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0.45, 0.90)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        style(ax, xlabel="test R2, mean of 3 seeds", title=title)
        leg = ax.legend(frameon=False, fontsize=8, loc="lower right")
        for t in leg.get_texts():
            t.set_color(INK_2)
    fig.suptitle("Widened descriptor blocks against the published six",
                 color=INK, fontsize=11.5, x=0.09, ha="left")
    save(fig, "abl_fig1_descriptor_r2.png", force)


# --------------------------------------------------------------------------- #
#  fig2. Per-seed deltas. The figure that stops the mean from lying.
# --------------------------------------------------------------------------- #
def fig2(force):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE,
                             sharex=True)
    rows = [(lab, a) for a, lab in WITH_FP if load(a) is not None]
    bar = load(BAR_FP)
    for ax, regime in zip(axes, REGIMES):
        b = per_seed(bar, regime)
        for j, (lab, a) in enumerate(rows):
            m = per_seed(load(a), regime)
            deltas = [m[s] - b[s] for s in (42, 79, 137)]
            ax.plot([min(deltas), max(deltas)], [j, j], color=GRID, lw=2,
                    zorder=0, solid_capstyle="round")
            # Label ONLY the seed furthest from zero. Labelling every point
            # collides when two seeds land close together, and a number on
            # every mark is what the selective-label rule exists to prevent.
            # The outlier is also the whole point of this figure.
            far = int(np.argmax(np.abs(deltas)))
            for i_s, (s, d) in enumerate(zip((42, 79, 137), deltas)):
                ax.scatter(d, j, s=70, zorder=3,
                           color=(C_BLUE if d > 0 else C_RED),
                           edgecolor=SURFACE, linewidth=1.6)
                if i_s == far:
                    ax.annotate(f"seed {s}", (d, j), textcoords="offset points",
                                xytext=(0, 11), ha="center", fontsize=7,
                                color=INK_2)
            mean = float(np.mean(deltas))
            ax.scatter(mean, j, marker="|", s=260, color=INK, zorder=4, lw=1.6)
        ax.axvline(0, color=INK_MUTED, lw=1.2)
        ax.set_yticks(range(len(rows)), [lab for lab, _ in rows], fontsize=8.5)
        ax.invert_yaxis()
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        style(ax, xlabel="delta R2 against arm 3, per seed",
              title=f"{regime} split")
    # One legend for the whole figure: sign is encoded by colour, so it is named.
    handles = [plt.Line2D([], [], marker="o", ls="", color=C_BLUE, label="better than arm 3"),
               plt.Line2D([], [], marker="o", ls="", color=C_RED, label="worse than arm 3"),
               plt.Line2D([], [], marker="|", ls="", color=INK, label="mean of 3 seeds")]
    leg = fig.legend(handles=handles, frameon=False, fontsize=8, ncol=3,
                     loc="lower center", bbox_to_anchor=(0.5, -0.04))
    for t in leg.get_texts():
        t.set_color(INK_2)
    fig.suptitle("Each seed separately: the scaffold gain is one partition",
                 color=INK, fontsize=11.5, x=0.09, ha="left")
    save(fig, "abl_fig2_descriptor_perseed_deltas.png", force)


# --------------------------------------------------------------------------- #
#  fig3. Alone against with-fingerprint: the redundancy, in one picture
# --------------------------------------------------------------------------- #
def fig3(force):
    pairs = [("curated 94", "arm12_desc_curated_alone", "arm13_desc_curated_fp"),
             ("all 216", "arm14_desc_all_alone", "arm15_desc_all_fp"),
             ("size-orthogonal", "arm16_desc_ortho_alone", "arm17_desc_ortho_fp")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), facecolor=SURFACE,
                             sharey=True)
    colors = [C_BLUE, C_ORANGE, C_AQUA]
    for ax, regime in zip(axes, REGIMES):
        six_alone = agg(load(BAR_ALONE), regime)[0]
        six_fp = agg(load(BAR_FP), regime)[0]
        ax.plot([0, 1], [six_alone, six_fp], color=INK_MUTED, lw=2, ls=(0, (4, 3)),
                marker="o", ms=8, zorder=2)
        ax.annotate("the published six", (0, six_alone),
                    textcoords="offset points", xytext=(-6, -14),
                    ha="right", fontsize=7.5, color=INK_2)
        for (lab, a_alone, a_fp), c in zip(pairs, colors):
            d1, d2 = load(a_alone), load(a_fp)
            if d1 is None or d2 is None:
                continue
            v1, v2 = agg(d1, regime)[0], agg(d2, regime)[0]
            ax.plot([0, 1], [v1, v2], color=c, lw=2, marker="o", ms=8,
                    label=lab, zorder=3)
        ax.set_xticks([0, 1], ["descriptors\nalone", "beside the\nfingerprint"],
                      fontsize=8.5)
        ax.set_xlim(-0.35, 1.35)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        style(ax, ylabel="test R2" if regime == "random" else None,
              title=f"{regime} split")
    leg = axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    for t in leg.get_texts():
        t.set_color(INK_2)
    fig.suptitle("A large spread on the left collapses to nothing on the right",
                 color=INK, fontsize=11.5, x=0.06, ha="left")
    save(fig, "abl_fig3_alone_vs_fingerprint.png", force)


# --------------------------------------------------------------------------- #
#  fig4. The selection funnel
# --------------------------------------------------------------------------- #
def fig4(force):
    stages = ["start", "after_finite", "after_orthogonal", "after_variance",
              "after_correlation"]
    nice = ["all", "finite", "size-orthogonal", "non-constant", "uncorrelated"]
    arms = [(a, lab) for a, lab in ALONE + WITH_FP
            if os.path.exists(os.path.join(
                RESULTS, f"abl_descriptor_selection_{a}.csv"))]
    if not arms:
        print("  (no selection CSVs; skipping fig4)")
        return
    fig, ax = plt.subplots(figsize=(10, 4.2), facecolor=SURFACE)
    width = 0.8 / len(stages)
    x = np.arange(len(arms))
    for k, (st, lab) in enumerate(zip(stages, nice)):
        vals = []
        for a, _ in arms:
            d = pd.read_csv(os.path.join(
                RESULTS, f"abl_descriptor_selection_{a}.csv"))
            vals.append(d[st].mean())
        ax.bar(x + k * width - 0.4, vals, width=width - 0.02,
               color=SEQ[k + 1], label=lab)
    ax.set_xticks(x, [f"{a.split('_')[0]}\n{lab}" for a, lab in arms],
                  fontsize=7.5)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    style(ax, ylabel="descriptors surviving, mean over folds",
          title="Fold-internal selection, fitted on training rows only")
    leg = ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center")
    for t in leg.get_texts():
        t.set_color(INK_2)
    save(fig, "abl_fig4_selection_funnel.png", force)


# --------------------------------------------------------------------------- #
#  fig5. Stacked arms against arm 5, per branch
# --------------------------------------------------------------------------- #
def fig5(force):
    base = load(STACKED_BASE)
    if base is None:
        print("  (arm 5 missing; skipping fig5)")
        return
    have = [(a, lab) for a, lab in STACKED_DELTA if load(a) is not None]
    missing = [a for a, _ in STACKED_DELTA if load(a) is None]
    if missing:
        print(f"  note: not yet run, omitted from fig5: {', '.join(missing)}")
    if not have:
        return
    branches = [b for b in ("tabular", "gat", "stacked")
                if b in set(base.branch)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.9 + 0.62 * len(have) * len(branches)),
                             facecolor=SURFACE, sharex=True)
    for ax, regime in zip(axes, REGIMES):
        ypos, labels = [], []
        y = 0
        for a, lab in have:
            d = load(a)
            for br in branches:
                bs = per_seed(base, regime, br)
                ms = per_seed(d, regime, br)
                deltas = [ms[s] - bs[s] for s in (42, 79, 137)]
                npos = sum(1 for v in deltas if v > 0)
                for v in deltas:
                    ax.scatter(v, y, s=46, color=(C_BLUE if v > 0 else C_RED),
                               edgecolor=SURFACE, linewidth=1.4, zorder=3)
                ax.scatter(float(np.mean(deltas)), y, marker="|", s=200,
                           color=INK, zorder=4, lw=1.5)
                # Anchored in AXES fraction, not data coordinates. Reading
                # ax.get_xlim() here returns the limits as they stand mid-draw,
                # which put these labels in the middle of the panel and on top
                # of the neighbouring panel's tick labels.
                ax.annotate(f"{npos}/3", (0.985, y), fontsize=6.5,
                            color=INK_MUTED, va="center", ha="right",
                            xycoords=("axes fraction", "data"))
                ypos.append(y)
                labels.append(f"{lab} - {br}")
                y += 1
            y += 0.6
        ax.axvline(0, color=INK_MUTED, lw=1.2)
        # Room on the right so the rightmost dot cannot sit under its n/3 label.
        ax.margins(x=0.13)
        # Only the left panel carries the row labels; the right repeats them.
        if regime == REGIMES[0]:
            ax.set_yticks(ypos, labels, fontsize=7.5)
        else:
            ax.set_yticks(ypos, [""] * len(ypos))
        ax.invert_yaxis()
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        style(ax, xlabel="delta R2 against arm 5, per seed",
              title=f"{regime} split")
    fig.suptitle("Stacked arms against the folder's own baseline",
                 color=INK, fontsize=11.5, x=0.06, ha="left")
    save(fig, "abl_fig5_stacked_deltas.png", force)


def main():
    force = "--force" in sys.argv[1:]
    running = [f for f in os.listdir(RESULTS) if f.endswith("_log.txt")]
    print(f"  reading {RESULTS}/ ; log files present: {len(running)}")
    print("  NOTE: a summary CSV is written only when its arm finishes, so an "
          "arm still\n  running is absent rather than partial. Check the queue "
          "is idle before trusting fig5.\n")
    fig1(force)
    fig2(force)
    fig3(force)
    fig4(force)
    fig5(force)
    print("\n  done. 300 dpi PNG in figures/. Nothing else was written.")


if __name__ == "__main__":
    main()
