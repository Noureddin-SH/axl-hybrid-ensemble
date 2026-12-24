"""Draws the article's result figures from the saved result files.

  Run: cd code/pretrain-finetune
        conda activate drug_discovery
        python -u 36_figures.py            # all figures
        python -u 36_figures.py tradeoff   # one of them

WHY THIS SCRIPT EXISTS. The figures were originally produced by four scripts at
four different times and renamed by hand on their way into the document, so
nothing in the repository reproduced what was on the page. Three of them also
carried labels that belong to the project rather than to the article: an
internal run tag, the internal word for an experimental condition, and a name
for the compound ordering the article does not use. This script draws them all
from the saved result files, with the names the article uses, and is the only
thing that should draw them.

NOTHING HERE RECOMPUTES A RESULT. Every number plotted is read from
`results/`, which is also why this is cheap to run: no model is trained, no
GPU is touched, and the one expensive step is a Morgan bit decode over the
master that takes well under a minute. Two figures reuse the attribution
machinery from scripts 30 and 32 by importing it, rather than reimplementing
it, so there is one definition of a Morgan bit label and one definition of a
substructure in this folder.

OUTPUTS, all into `figures/paper/`, which this script creates:

    ch4_tradeoff.png            the branch-weight sweep, 18 configurations
    ch4_external73.png          predicted against measured on the 73
    ch4_novel44.png             the 44 under the three configurations
    ch4_ig_substructures.png    integrated gradients by substructure
    ch4_shap_beeswarm.png       Shapley values on the tabular branch

NOTHING IS OVERWRITTEN OUTSIDE THAT FOLDER. The figures the draft currently
uses keep their own names in `figures/`, and copying a new one into the paper
is a separate, deliberate step.

THE THREE CONFIGURATIONS, and where their names come from. The paper reports
one model in three configurations. Their internal run tags are deliberately
absent from every label this script writes:

    ranking     blend_sweep_big.csv        blend w000, graph only
    accuracy    blend_sweep_384tuned.csv   blend w025, 25% tabular
    balanced    blend_sweep_warmfix2.csv   blend w050, 50-50

Those three rows reproduce Chapter 4's table exactly, which `--check` verifies
before anything is drawn.
"""

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

import pf_config as C
import figure_style as S

RES = C.RESULTS_DIR
OUT = os.path.join(C.HERE, "figures", "paper")

# The eighteen configurations of the out-of-domain program.
#
# The file for each, and the family it belongs to, are taken from the ARMS
# table in `21_all_arms.py`, which is where that mapping is defined. The
# wording here is the paper's: "configuration", never the internal word, and
# no run tag. `blend_sweep_warmfix.csv` is in that table and was never run, so
# it is absent here too and the count is eighteen rather than nineteen.
#
# FAMILY is only used to order the legend and to group the summary printed at
# the end. It is NOT encoded by colour: the all-pairs colour rule cannot carry
# six categories, so the eighteen are drawn as one neutral cloud and colour is
# reserved for the three configurations the paper reports.
ARCH = os.path.join(RES, "archive_2026-09-21_alltypes_3320")

CONFIGS = [
    # (file, family, reader-facing description)
    (os.path.join(ARCH, "blend_sweep.csv"), "starting point",
     "the model of record, trained on the 3,320-compound master"),
    (os.path.join(RES, "blend_sweep_ctrl169k.csv"), "training data",
     "477 further AXL compounds added"),
    (os.path.join(RES, "blend_sweep_tam.csv"), "training data",
     "1,568 compounds from the two sibling kinases added"),
    (os.path.join(RES, "blend_sweep.csv"), "pre-training and objective",
     "larger pre-training corpus, single endpoint"),
    (os.path.join(RES, "blend_sweep_wupper.csv"), "pre-training and objective",
     "objective reweighted toward potent compounds"),
    (os.path.join(RES, "blend_sweep_rank.csv"), "pre-training and objective",
     "pairwise ranking term added to the loss"),
    (os.path.join(RES, "blend_sweep_cond.csv"), "pre-training and objective",
     "target conditioning in the encoder"),
    (os.path.join(RES, "blend_sweep_bigcond.csv"), "pre-training and objective",
     "target conditioning at the larger encoder"),
    (os.path.join(RES, "blend_sweep_big.csv"), "encoder capacity",
     "encoder widened to 384 units over 4 layers"),
    (os.path.join(RES, "blend_sweep_xl.csv"), "encoder capacity",
     "encoder widened to 512 units"),
    (os.path.join(RES, "blend_sweep_deep.csv"), "encoder capacity",
     "encoder deepened to 5 layers"),
    (os.path.join(RES, "blend_sweep_warm.csv"), "warm-started tabular branch",
     "tabular branch continued from the pan-kinase model"),
    (os.path.join(RES, "blend_sweep_warmfix2.csv"), "warm-started tabular branch",
     "the same, with the base model refitted inside each fold"),
    (os.path.join(RES, "blend_sweep_384tuned.csv"), "hyperparameter search",
     "hyperparameters re-searched to minimize error"),
    (os.path.join(RES, "blend_sweep_384rank.csv"), "hyperparameter search",
     "the same search, maximizing rank correlation"),
    (os.path.join(RES, "blend_sweep_descwide.csv"), "graph input and pooling",
     "94 descriptors into the graph head instead of 6"),
    (os.path.join(RES, "blend_sweep_descproj.csv"), "graph input and pooling",
     "the same block through a learned projection"),
    (os.path.join(RES, "blend_sweep_attnpool.csv"), "graph input and pooling",
     "attention-weighted pooling beside maximum pooling"),
]

# The three reported configurations: file, blend column, and the key that
# figure_style uses for their colour, marker and label.
REPORTED = {
    "ranking":  ("blend_sweep_big.csv", "w000"),
    "accuracy": ("blend_sweep_384tuned.csv", "w025"),
    "balanced": ("blend_sweep_warmfix2.csv", "w050"),
}

# Chapter 4, Table "The three reported configurations". Checked, not assumed.
EXPECTED = {
    "ranking":  dict(rho=0.5027, rmse=0.9178, r2=0.7060),
    "accuracy": dict(rho=0.3818, rmse=0.8651, r2=0.7517),
    "balanced": dict(rho=0.4534, rmse=0.9001, r2=0.7367),
}

# The previous model of record, on the same 73 compounds.
BAR_RHO, BAR_RMSE = 0.3955, 0.9652

# w060 AND w075 RESTORED. The audit (H3) found that this
# list, and the selection rule in 26_final_report.py, silently dropped two of
# the seven blends `15_blend_sweep.py` actually sweeps, with no reason recorded
# anywhere. Every sweep CSV holds them. Leaving them out mattered twice over:
# the accuracy configuration was PICKED on the reduced grid, and this figure's
# trade-off curves stopped short of exactly the region that weakens the
# chapter's claim that no setting moved the two metrics together. The balanced
# arm's w075 point sits at rho 0.424 against the accuracy marker's 0.382, i.e.
# up and to the left of it. Our decision  is to keep the
# reported configuration and DISCLOSE the reduced selection grid, so the figure
# must show the whole swept grid or it argues for a claim the data does not
# support.
BLENDS = ["w000", "w025", "w040", "w050", "w060", "w075", "w100"]
BLEND_TAB = {"w000": 0.0, "w025": 0.25, "w040": 0.40, "w050": 0.50,
             "w060": 0.60, "w075": 0.75, "w100": 1.0}


def _sweep(path):
    """Mean over regimes and seeds, one row per blend, in blend order."""
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    g = (d[d.blend.isin(BLENDS)]
         .groupby("blend")
         .agg(rho=("ext_Spearman", "mean"), rmse=("ext_RMSE", "mean")))
    g = g.reindex([b for b in BLENDS if b in g.index])
    return g if len(g) >= 2 else None


def check_numbers():
    """Refuse to draw anything if the data no longer matches the chapter."""
    print("  verifying the three configurations against Chapter 4's table")
    ok = True
    for name, (fname, blend) in REPORTED.items():
        d = pd.read_csv(os.path.join(RES, fname))
        g = d[d.blend == blend]
        got = dict(rho=g.ext_Spearman.mean(), rmse=g.ext_RMSE.mean(),
                   r2=g[g.regime == "scaffold"].test_R2.mean())
        for k, want in EXPECTED[name].items():
            if abs(got[k] - want) > 5e-4:
                print(f"    MISMATCH {name}.{k}: {got[k]:.4f} vs {want:.4f}")
                ok = False
        print(f"    {name:<9} rho {got['rho']:.4f}  RMSE {got['rmse']:.4f}  "
              f"scaffold R2 {got['r2']:.4f}")
    if not ok:
        sys.exit("  the saved results no longer match the chapter; stopping.")
    print("    all nine values match.\n")


# ---------------------------------------------------------------------- 1/5
def fig_tradeoff():
    """Rank correlation against error, over the branch-weight sweep.

    The point of the figure is the shape of the cloud: every configuration,
    swept across the blend weight, trades ranking quality against absolute
    error, and none reaches the upper-left corner. The identity of an
    individual configuration is not something the chapter ever appeals to, so
    the eighteen are drawn as context in one neutral colour and the three the
    paper reports are drawn on top. The version this replaces gave all
    eighteen their own hue and a legend naming each by its internal tag.
    """
    import matplotlib.pyplot as plt
    S.use()
    fig, ax = plt.subplots(figsize=S.figsize("tradeoff", 0.74))
    S.tidy(ax)

    n_drawn = 0
    for path, family, _desc in CONFIGS:
        g = _sweep(path)
        if g is None:
            print(f"    [missing] {os.path.basename(path)}")
            continue
        ax.plot(g.rmse, g.rho, "-", color=S.CLOUD, lw=0.7, alpha=0.85,
                zorder=2, solid_capstyle="round")
        ax.plot(g.rmse, g.rho, ".", color=S.CLOUD, ms=2.2, zorder=2)
        n_drawn += 1

    # the previous model of record, as a reference cross
    ax.axvline(BAR_RMSE, color=S.REFERENCE, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.axhline(BAR_RHO, color=S.REFERENCE, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.plot([BAR_RMSE], [BAR_RHO], "x", color=S.REFERENCE, ms=5, mew=1.1,
            zorder=6)

    # the three reported configurations, drawn over the cloud
    handles = []
    for key in S.CONFIG_ORDER:
        fname, blend = REPORTED[key]
        g = _sweep(os.path.join(RES, fname))
        col = S.CONFIG_COLOR[key]
        dash = S.CONFIG_DASH[key]
        ln, = ax.plot(g.rmse, g.rho, color=col, lw=1.5, zorder=4,
                      dashes=dash if dash[0] else (1, 0),
                      label=S.CONFIG_LABEL[key])
        ax.plot(g.rmse, g.rho, S.CONFIG_MARKER[key], color=col, ms=3.0,
                mec="white", mew=0.5, zorder=5)
        # the blend the paper actually reports for this configuration
        pt = g.loc[blend]
        ax.plot([pt.rmse], [pt.rho], S.CONFIG_MARKER[key], color=col, ms=7.5,
                mec="white", mew=1.1, zorder=7)
        handles.append(ln)

    ax.set_xlabel("Root mean squared error on the 73 published compounds "
                  "(lower is better)")
    ax.set_ylabel("Spearman $\\rho$ on the 73 published compounds\n"
                  "(higher is better)")

    ax.annotate("Previous model\nof record", xy=(BAR_RMSE, BAR_RHO),
                xytext=(6, -16), textcoords="offset points",
                fontsize=S.plt.rcParams["font.size"] - 0.6,
                color=S.REFERENCE, ha="left", va="top")

    cloud = plt.Line2D([], [], color=S.CLOUD, lw=0.9)
    leg = ax.legend(handles=[cloud] + handles,
                    labels=[f"The other {n_drawn - 3} configurations"]
                           + [f"{S.cap(S.CONFIG_LABEL[k])} ({S.CONFIG_BLEND[k]})"
                              for k in S.CONFIG_ORDER],
                    loc="lower right", handlelength=2.4, borderpad=0.5,
                    labelspacing=0.45)
    for t in leg.get_texts():
        t.set_color(S.INK)

    print(f"    {n_drawn} configurations drawn, each swept across "
          f"{len(BLENDS)} branch weights")
    return S.save(fig, os.path.join(OUT, "ch4_tradeoff.png"))


# ---------------------------------------------------------------------- 2/5
def fig_external73():
    """Predicted against measured on the 73 published compounds.

    Replaces a version whose panels were headed "Model R" and "Model A", which
    reads as two models where the paper reports one model in three
    configurations. All three are shown here, named as the paper names them.
    """
    import matplotlib.pyplot as plt
    S.use()
    keys = S.CONFIG_ORDER
    fig, axes = plt.subplots(1, 3, figsize=S.figsize("external73", 0.40),
                             sharex=True, sharey=True)

    tag = {"ranking": "_big", "accuracy": "_384tuned", "balanced": "_warmfix2"}
    lo, hi = 5.4, 9.9
    for ax, key in zip(axes, keys):
        # Both regimes and all seeds, which is what Chapter 4's table for this
        # set averages over; a scaffold-only panel would not match its numbers.
        f = os.path.join(RES, f"blend_sweep_preds_ext74{tag[key]}.csv")
        d = pd.read_csv(f)
        w = BLEND_TAB[REPORTED[key][1]]
        pred = w * d["tab"] + (1 - w) * d["gat"]
        # GROUPED BY COMPOUND. This grouped by the MEASURED
        # value (`groupby("m")`), which merges every compound that shares a
        # measured pIC50 into one point: the audit (M21) measured 50 points
        # drawn for 73 compounds, and the per-panel mean bias in the title
        # computed over those 50 merged points rather than over the compounds.
        # The label column identifies the compound, and averaging over it is
        # what was intended: six partitions per compound, one point each.
        p = (pd.DataFrame({"label": d["label"], "m": d["measured"], "p": pred})
             .groupby("label", as_index=False)
             .agg(m=("m", "mean"), p=("p", "mean")))
        if p["label"].nunique() != len(p):
            raise SystemExit("    label grouping did not collapse to one row "
                             "per compound")
        col = S.CONFIG_COLOR[key]
        S.tidy(ax)
        ax.plot([lo, hi], [lo, hi], ls=(0, (3, 2)), lw=0.7, color=S.INK_FAINT,
                zorder=1)
        ax.plot(p.m, p.p, S.CONFIG_MARKER[key], color=col, ms=3.1, alpha=0.8,
                mec="white", mew=0.35, zorder=3)
        bias = (p.p - p.m).mean()
        ax.set_title(f"{S.cap(S.CONFIG_LABEL[key])}\n{S.CONFIG_BLEND[key]}, "
                     f"mean bias {bias:+.2f}", color=S.INK, pad=4)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("Measured p$\\mathrm{IC}_{50}$")
    axes[0].set_ylabel("Predicted p$\\mathrm{IC}_{50}$")
    # The COUNT IS PRINTED, rather than asserted in prose. The
    # previous line said "73 compounds" while the figure drew 50.
    print(f"    {len(p)} points drawn per panel, one per compound, both "
          f"regimes averaged over seeds")
    return S.save(fig, os.path.join(OUT, "ch4_external73.png"))


# ---------------------------------------------------------------------- 3/5
def fig_novel44():
    """The 44 novel compounds under the three configurations.

    Replaces a version that labelled the ordering with a word the paper does
    not use for it. The ordering is a synthesis priority, and the figure says
    that in those words.
    """
    import matplotlib.pyplot as plt
    S.use()
    d = pd.read_csv(os.path.join(RES, "for_supervisors_novel44_prediction_models.csv"))
    d = d.sort_values("predicted_pIC50_ranking").reset_index(drop=True)
    y = np.arange(len(d))

    fig, ax = plt.subplots(figsize=S.figsize("novel44", 1.45))
    S.tidy(ax, grid_axis="x")

    # the ranking configuration's 90% out-of-fold residual band
    ax.barh(y, d.interval_high_ranking - d.interval_low_ranking,
            left=d.interval_low_ranking, height=0.55, color=S.GRID,
            zorder=1, label="90% out-of-fold residual band, ranking "
                            "configuration")

    col_of = {"ranking": "predicted_pIC50_ranking",
              "accuracy": "predicted_pIC50_accuracy",
              "balanced": "predicted_pIC50_general"}
    for key in S.CONFIG_ORDER:
        ax.plot(d[col_of[key]], y, S.CONFIG_MARKER[key], ms=3.4,
                color=S.CONFIG_COLOR[key], mec="white", mew=0.4, ls="none",
                zorder=4, label=f"{S.cap(S.CONFIG_LABEL[key])} "
                                f"({S.CONFIG_BLEND[key]})")

    ax.axvline(7.0, color=S.REFERENCE, lw=0.8, ls=(0, (3, 2)), zorder=2)
    # Set along the line, so it cannot land on a compound's markers however
    # the predictions fall.
    ax.text(7.0, len(d) * 0.44, " Activity threshold, p$\\mathrm{IC}_{50}$ 7.0",
            fontsize=S.plt.rcParams["font.size"] - 0.8, color=S.REFERENCE,
            va="center", ha="left", rotation=90,
            bbox=dict(fc="white", ec="none", pad=1.2))

    ax.set_yticks(y)
    ax.set_yticklabels(d.compound, fontsize=S.plt.rcParams["font.size"] - 1.3)
    ax.set_ylim(-0.8, len(d) - 0.2)
    ax.set_xlabel("Predicted p$\\mathrm{IC}_{50}$")
    # Above the plot: with 44 rows there is no reliably empty corner inside it.
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=2,
                    handlelength=1.6, labelspacing=0.45, columnspacing=1.4,
                    borderpad=0.4)
    for t in leg.get_texts():
        t.set_color(S.INK)
    print(f"    {len(d)} compounds, three prediction models")
    return S.save(fig, os.path.join(OUT, "ch4_novel44.png"))


# ---------------------------------------------------------------------- 4/5
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _arm_setup():
    """The configuration scripts 30 and 32 establish before they split.

    Both set the experimental arm, overwrite its feature dictionary with the
    searched feature set, and then point `axl_common.MASTER_CSV` at the
    expanded master. That last assignment has to be made on the module, since
    that is where the loader reads it; a local name would silently leave the
    split pointing at the smaller master. Omitting this produced a test split
    with 146 substructures against the 155 of the saved summary, and 138 of
    141 shared rows disagreeing, which is what a wrong split looks like.
    """
    import ablation_config as A
    A.set_arm("optuna_search")
    A.FEATURES["optuna_search"] = dict(C.SEARCH_FEATURES)
    import axl_common
    axl_common.MASTER_CSV = C.RUN_MASTER_CSV
    return axl_common


def fig_ig_substructures():
    """Integrated-gradient attribution, summed over each substructure's atoms.

    The per-compound values are not saved by script 32, only their summary, so
    they are rebuilt here from the per-atom attributions it does save, using
    that script's own definition of a substructure. Nothing is recomputed from
    a model: `xai_ig_atoms.csv` is read as it stands.

    Replaces a version that named the model by its internal run tag in the
    title and spelled one word in British English.
    """
    import matplotlib.pyplot as plt
    S.use()
    axl_common = _arm_setup()
    from axl_common import get_split
    ig32 = _load("ig32", os.path.join(C.HERE,
                                      "32_xai_gat_integrated_gradients.py"))

    atoms = pd.read_csv(os.path.join(RES, "xai_ig_atoms.csv"))
    atoms = atoms[atoms["set"] == "test"]
    rows = []
    for seed in C.SEEDS:
        axl_common.set_seed(seed)
        _tr, _va, te = get_split("scaffold", seed)
        smi = [str(s) for s in te["Isomeric_SMILES"]]
        vocab = ig32.substructure_atoms(smi)
        sub = atoms[atoms["seed"] == seed]
        lut = {(int(r.compound_index), int(r.atom_index)): r.attribution
               for r in sub.itertuples()}
        for name, hits in vocab.items():
            for ci, aset in hits.items():
                vals = [lut[(ci, a)] for a in aset if (ci, a) in lut]
                if vals:
                    rows.append(dict(seed=seed, substructure=name,
                                     compound_index=ci,
                                     attribution=float(np.sum(vals))))
    agg = pd.DataFrame(rows)

    # Verify the rebuild against the summary script 32 saved. The per-compound
    # values are reconstructed here, so this is the check that the
    # reconstruction is the same aggregation and not merely a similar one.
    saved = pd.read_csv(os.path.join(RES, "xai_ig_substructure_summary.csv"))
    saved = saved[saved["set"] == "test"].set_index("substructure")
    saved = saved[[f"attr_mean_seed{s}" for s in C.SEEDS]]
    saved.columns = list(C.SEEDS)
    mine = (agg.groupby(["substructure", "seed"])["attribution"].mean()
               .unstack("seed"))
    shared = mine.index.intersection(saved.index)
    a, b = mine.loc[shared].to_numpy(), saved.loc[shared].to_numpy()
    # A NaN means that substructure was not scored for that seed. The two must
    # agree on WHERE the gaps are as well as on the values, or a vacuous match
    # could pass: NaN compares false against any tolerance.
    gaps_agree = bool((np.isnan(a) == np.isnan(b)).all())
    both = ~np.isnan(a) & ~np.isnan(b)
    worst = float(np.abs(a[both] - b[both]).max()) if both.any() else float("inf")
    if len(shared) != len(saved) or not gaps_agree or worst > 1e-6:
        sys.exit(f"    STOP: the rebuild does not match "
                 f"xai_ig_substructure_summary.csv: {len(shared)} of "
                 f"{len(saved)} substructures shared, gaps agree "
                 f"{gaps_agree}, worst difference {worst:.3e}. The split or "
                 f"the feature set is wrong.")
    print(f"    rebuild matches the saved summary: {len(shared)} "
          f"substructures, {int(both.sum())} values, worst difference "
          f"{worst:.1e}")

    # The support rule and the row count are script 32's, so that this figure
    # and the sentence in Chapter 4 that counts its rows stay in step: a
    # substructure must be scored in at least MIN_SCORED compounds per seed,
    # and the TOP_N largest by absolute mean attribution are drawn.
    MIN_SCORED, TOP_N = 15, 18
    n_by = agg.groupby("substructure")["attribution"].size() / len(C.SEEDS)
    agg = agg[agg.substructure.isin(n_by[n_by >= MIN_SCORED].index)]
    all_means = agg.groupby("substructure")["attribution"].mean()
    order = list(all_means.reindex(
        all_means.abs().sort_values(ascending=False).head(TOP_N).index)
        .sort_values().index)
    agg = agg[agg.substructure.isin(order)]
    per_seed = (agg.groupby(["substructure", "seed"])["attribution"].mean()
                   .unstack("seed"))
    # SUPPORT, per seed rather than pooled (audit L108).
    # This was `size() // len(C.SEEDS)`, the pooled count divided by three,
    # which is the AVERAGE per seed and not the per-seed support the caption
    # claims. Where a substructure is missing from one seed entirely, the two
    # differ. The smallest per-seed count is what "scored in at least n
    # compounds per seed" means, so that is what is drawn.
    per_seed_n = (agg.groupby(["substructure", "seed"])["attribution"].size()
                  .unstack("seed"))
    counts = per_seed_n.min(axis=1).fillna(0).astype(int)
    means = all_means.loc[order]
    # A substructure whose seeds disagree in sign carries no claim.
    #
    # NaN IS NOT A NEGATIVE SIGN (audit L108). This was
    # `(signs > 0).sum(axis=1).between(1, len(C.SEEDS) - 1)`, and a NaN
    # compares false against `> 0`, so a substructure scored POSITIVE by two
    # seeds and simply absent from the third counted as two positives out of
    # three and was greyed as sign-varying. The audit found
    # `ring: c1ccc2c(c1)CCNC2` greyed that way, at +0.952, NaN and +0.859:
    # three seeds that do not disagree about anything. Sign variation is now
    # judged only over the seeds that actually scored the substructure, and
    # needs a genuine positive AND a genuine negative among them.
    signs = per_seed.loc[order]
    n_pos = (signs > 0).sum(axis=1)
    n_neg = (signs < 0).sum(axis=1)
    varies = (n_pos > 0) & (n_neg > 0)
    n_partial = int((signs.isna().any(axis=1)).sum())
    if n_partial:
        print(f"    {n_partial} of {len(order)} substructures are missing "
              f"from at least one seed; they are judged on the seeds that "
              f"scored them, not greyed for the gap")
    print(f"    {int(varies.sum())} of {len(order)} substructures genuinely "
          f"change sign across seeds")

    fig, ax = plt.subplots(figsize=S.figsize("ig_substructures", 1.28))
    S.tidy(ax, grid_axis="x")
    rng = np.random.default_rng(0)
    for i, name in enumerate(order):
        v = agg[agg.substructure == name]["attribution"].values
        jit = rng.uniform(-0.17, 0.17, size=len(v))
        grey = bool(varies[name])
        ax.plot(v, i + jit, ".", ms=1.7, alpha=0.5,
                color=S.INK_FAINT if grey else S.CONFIG_COLOR["accuracy"],
                zorder=3)
        ax.plot([means[name]], [i], "|", ms=9, mew=1.4,
                color=S.INK_SOFT if grey else S.CONFIG_COLOR["ranking"],
                zorder=5)
    ax.axvline(0, color=S.INK_SOFT, lw=0.7, zorder=2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{n}  (n={counts[n]})" for n in order],
                       fontsize=S.plt.rcParams["font.size"] - 1.2)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel("Summed integrated-gradient attribution over the "
                  "substructure's atoms\n(right of zero raises the predicted "
                  "p$\\mathrm{IC}_{50}$)")
    pt = plt.Line2D([], [], ls="none", marker=".", ms=4,
                    color=S.CONFIG_COLOR["accuracy"])
    pg = plt.Line2D([], [], ls="none", marker=".", ms=4, color=S.INK_FAINT)
    mk = plt.Line2D([], [], ls="none", marker="|", ms=8, mew=1.4,
                    color=S.CONFIG_COLOR["ranking"])
    leg = ax.legend(
        [pt, mk, pg],
        ["one compound; all three seeds agree on the sign",
         "mean over the compounds in that row",
         f"sign varies between seeds, no claim "
         f"({int(varies.sum())} of {len(order)} rows)"],
        loc="lower left", bbox_to_anchor=(0, 1.005), handlelength=1.4,
        labelspacing=0.45, borderpad=0.4)
    for t in leg.get_texts():
        t.set_color(S.INK)
    print(f"    {len(order)} substructures, {len(agg)} compound-substructure "
          f"attributions")
    return S.save(fig, os.path.join(OUT, "ch4_ig_substructures.png"))


# ---------------------------------------------------------------------- 5/5
def fig_shap_beeswarm():
    """Shapley values on the tabular branch, one point per compound.

    The per-compound values are not saved, so they are recomputed here with
    exact tree Shapley from the saved booster. That is arithmetic over a
    stored model, not a retrain: no fitting happens and no GPU is used.

    Replaces a version whose title named the model by its internal run tag.
    """
    import matplotlib.pyplot as plt
    import xgboost as xgb
    S.use()
    axl_common = _arm_setup()
    from axl_common import get_split, featurize_tabular, n_morgan
    sh30 = _load("sh30", os.path.join(C.HERE, "30_xai_shap_beeswarm.py"))

    seed = 42
    ckpt = os.path.join(C.CKPT_DIR,
                        f"xai_xgb_384tuned_xai_scaffold_{seed}.json")
    if not os.path.exists(ckpt):
        print(f"    [skipped] no booster at {os.path.basename(ckpt)}")
        return None

    from sklearn.preprocessing import StandardScaler
    axl_common.set_seed(seed)
    tr, va, te = get_split("scaffold", seed)
    full = pd.concat([tr, va], ignore_index=True)
    nb = n_morgan()
    Xfull, _ = featurize_tabular(full["Isomeric_SMILES"])
    Xraw, _ = featurize_tabular(te["Isomeric_SMILES"])

    # The descriptor block is scaled on the training rows and the Morgan bits
    # are left raw, which is what the model was fitted on. Feeding it the
    # unscaled block gives Shapley values for a model that was never trained,
    # and silently: the numbers come back, they are simply not this model's.
    sc = StandardScaler().fit(Xfull[:, nb:])
    Xte = np.hstack([Xraw[:, :nb], sc.transform(Xraw[:, nb:])])

    bst = xgb.Booster()
    bst.load_model(ckpt)
    contrib = bst.predict(xgb.DMatrix(Xte), pred_contribs=True)[:, :-1]

    # Bit labels come from the master's own bit occupancy, as in script 30,
    # and honour its dominance rule: a bit is named for a substructure only
    # where one atom environment accounts for 90% of its occurrences.
    labels = sh30.bit_labels(nb, axl_common._load_master()["Isomeric_SMILES"])
    # The descriptor columns carry their own RDKit names; labelling them by
    # position would throw away the only part of this figure a chemist can
    # read directly.
    import descriptor_blocks as D
    dnames = D.curated_names()
    names = []
    for j in range(Xte.shape[1]):
        if j < nb:
            names.append(labels.get(j, f"bit {j}"))
        else:
            k = j - nb
            names.append(dnames[k] if k < len(dnames) else f"descriptor {k}")

    # Verify against the mean absolute Shapley values script 30 saved for this
    # seed. If the scaling or the split were wrong, this is where it shows.
    mabs = np.abs(contrib).mean(axis=0)
    saved = pd.read_csv(os.path.join(RES, "xai_shap_values_test.csv"))
    col = f"mean_abs_shap_seed{seed}"
    if col in saved.columns:
        ref = saved.set_index("feature")[col]
        got = pd.Series(mabs, index=names)
        got = got[~got.index.duplicated()]
        shared = ref.index.intersection(got.index)
        worst = float((got.loc[shared] - ref.loc[shared]).abs().max())
        if worst > 1e-5:
            sys.exit(f"    STOP: Shapley values differ from "
                     f"xai_shap_values_test.csv by {worst:.3e} over "
                     f"{len(shared)} features. The split, the feature set or "
                     f"the descriptor scaling is wrong.")
        print(f"    matches the saved Shapley values over {len(shared)} "
              f"features (worst difference {worst:.1e})")

    top = np.argsort(mabs)[::-1][:20][::-1]
    fig, ax = plt.subplots(figsize=S.figsize("shap_beeswarm", 1.22))
    S.tidy(ax, grid_axis="x")
    rng = np.random.default_rng(0)
    cmap = plt.get_cmap("coolwarm")
    for i, j in enumerate(top):
        sv, fv = contrib[:, j], Xte[:, j]
        rngv = np.ptp(fv)
        norm = (fv - fv.min()) / rngv if rngv > 0 else np.full_like(fv, 0.5)
        ax.scatter(sv, i + rng.uniform(-0.18, 0.18, len(sv)), s=1.6,
                   c=cmap(norm), alpha=0.65, linewidths=0, zorder=3)
    ax.axvline(0, color=S.INK_SOFT, lw=0.7, zorder=2)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([names[j] for j in top],
                       fontsize=S.plt.rcParams["font.size"] - 1.2)
    ax.set_ylim(-0.7, len(top) - 0.3)
    ax.set_xlabel("Shapley contribution to the predicted "
                  "p$\\mathrm{IC}_{50}$")
    sm = plt.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, pad=0.015, fraction=0.030, ticks=[0, 1])
    cb.ax.set_yticklabels(["Low", "High"],
                          fontsize=S.plt.rcParams["font.size"] - 1)
    cb.set_label("Feature value", fontsize=S.plt.rcParams["font.size"] - 0.6)
    cb.outline.set_linewidth(0)
    print(f"    {Xte.shape[0]} compounds, top {len(top)} features of "
          f"{Xte.shape[1]}")
    return S.save(fig, os.path.join(OUT, "ch4_shap_beeswarm.png"))


FIGURES = {
    "tradeoff": fig_tradeoff,
    "external73": fig_external73,
    "novel44": fig_novel44,
    "ig_substructures": fig_ig_substructures,
    "shap_beeswarm": fig_shap_beeswarm,
}


def main():
    want = [a for a in sys.argv[1:] if not a.startswith("-")] or list(FIGURES)
    os.makedirs(OUT, exist_ok=True)
    C.banner("Chapter 4 figures")
    check_numbers()
    for key in want:
        if key not in FIGURES:
            print(f"  unknown figure: {key}")
            continue
        print(f"  {key}")
        try:
            p = FIGURES[key]()
        except Exception as exc:                      # keep going
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            continue
        if p:
            mb = os.path.getsize(p) / 1e6
            print(f"    -> {os.path.relpath(p, C.HERE)}  ({mb:.2f} MB)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
