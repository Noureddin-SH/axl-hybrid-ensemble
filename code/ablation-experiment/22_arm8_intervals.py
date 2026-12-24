"""
22_arm8_intervals.py  --  arm 8: CV+ intervals across the arms

Arm 8 of the project notes. **It is not an ablation**: it removes no
component. It is a second axis reported over the same arms, and numbering it in
the series is a convenience. Say that in the write-up or invite a fair
objection.

  Run:  cd code/ablation-experiment
        python -u 22_arm8_intervals.py          (CPU, minutes)

WHY IT EARNS A PLACE
--------------------
The ablation as specified measures accuracy only, and the deliverable is not a
point estimate: it is a ranked shortlist carrying an interval, and the interval
is what the applicability-domain chapter leans on. An arm that removes a branch,
leaves R2 unchanged and widens the interval by 30% has said something no
accuracy column can.

WHAT IT COMPUTES, PER ARM, REGIME, SEED AND LEVEL
--------------------------------------------------
  CV+              Barber et al. 2021 equation (4), from each fold model's
                   predictions on the test rows. Guarantees 1 - 2*alpha, NOT
                   1 - alpha; the wording rule in
                   the project notes applies here too.
  arm 3B style     the symmetric out-of-fold residual quantile, which is what
                   the novel-compound deliverable actually carries. Reported
                   beside CV+ so the approximation can be judged against a
                   proof-carrying method on the same rows.

Coverage and mean width at alpha giving 80, 90 and 95% nominal, both regimes.

THE INPUT, AND WHY IT COULD NOT BE RECONSTRUCTED LATER
-------------------------------------------------------
Every arm persisted `fold_test` of shape (n_folds, n_test) at run time. CV+
needs each fold model's prediction ON THE TEST SET, which arm 3A did not save,
which is why arm 3B had to fall back to an approximation in the first place.
Nothing here retrains anything; if an arm's npz lacks `fold_test`, that arm is
skipped and named rather than silently omitted.

WHAT ARM 8 WILL NOT DO
----------------------
It does not extend CV+ to the 44 novel compounds: `fold_test` covers each arm's
own test split, not the novel set, and exchangeability would not survive the
trip out of domain. The deliverable keeps arm 3B's approximate +/- 1.633.

Outputs (results/):
  abl_arm8_intervals.csv     one row per arm, regime, seed, branch, level
  abl_arm8_summary.csv       the three-seed means
  abl_arm8_intervals.md
  figures/abl_arm8_intervals.png
"""
import glob
import os
import re

import numpy as np
import pandas as pd

import ablation_config as A

# Arm 8 reads every arm's directory, so it selects an arm only to satisfy the
# no-default rule. It never writes a cache and never trains.
A.set_arm("arm5_stacked")

import matplotlib                                        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402

RESULTS_DIR = "results"
FIG_DIR = "figures"
CACHE_ROOT = "cache"
LEVELS = (0.80, 0.90, 0.95)

OUT_CSV = os.path.join(RESULTS_DIR, "abl_arm8_intervals.csv")
OUT_SUM = os.path.join(RESULTS_DIR, "abl_arm8_summary.csv")
OUT_MD = os.path.join(RESULTS_DIR, "abl_arm8_intervals.md")
OUT_FIG = os.path.join(FIG_DIR, "abl_arm8_intervals.png")

PAT = re.compile(r"abl_(?P<arm>.+?)_(?P<regime>random|scaffold)_seed(?P<seed>\d+)"
                 r"(?P<extra>_depth\d+)?\.npz$")


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def cvplus_interval(fold_pred_test, resid, fold_of_cal, alpha):
    """CV+ bounds. Barber et al. 2021, equation (4). Guarantees 1 - 2*alpha."""
    n = len(resid)
    M = fold_pred_test[fold_of_cal, :]
    lo_pool = M - resid[:, None]
    hi_pool = M + resid[:, None]
    k_lo = min(max(int(np.floor(alpha * (n + 1))), 1), n)
    k_hi = min(max(int(np.ceil((1.0 - alpha) * (n + 1))), 1), n)
    return np.sort(lo_pool, axis=0)[k_lo - 1], np.sort(hi_pool, axis=0)[k_hi - 1]


def quantile_interval(pred_test, resid, alpha):
    """The arm 3B style interval: symmetric quantile of the OOF residuals."""
    n = len(resid)
    q = min(max(int(np.ceil((1.0 - alpha) * (n + 1))) - 1, 0), n - 1)
    hw = float(np.sort(resid)[q])
    return pred_test - hw, pred_test + hw, hw


def fold_assignment(n_full, n_splits, seed):
    """Which fold each calibration row was held out in. Mirrors KFold exactly."""
    from sklearn.model_selection import KFold
    fold_of = np.zeros(n_full, dtype=int)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, vli) in enumerate(kf.split(np.arange(n_full))):
        fold_of[vli] = k
    return fold_of


def main():
    header("Arm 8: CV+ intervals across the arms")
    files = sorted(glob.glob(os.path.join(CACHE_ROOT, "*", "abl_*.npz")))
    print(f"  {len(files)} arm result files under {CACHE_ROOT}/")
    if not files:
        raise SystemExit("no arm results found. Run the arms first.")

    rows, skipped = [], []
    for path in files:
        m = PAT.search(os.path.basename(path))
        if not m:
            continue
        arm, regime, seed = m["arm"], m["regime"], int(m["seed"])
        if m["extra"]:
            continue                       # the depth sweep is not an arm 8 subject
        d = np.load(path, allow_pickle=True)
        y_full = np.asarray(d["y_full"], dtype=float)
        y_test = np.asarray(d["y_test"], dtype=float)
        fold_of = fold_assignment(len(y_full), 5, seed)

        # Which branches this file carries. The tabular arms hold one.
        branches = []
        if "fold_test" in d.files and "oof" in d.files:
            branches.append(("tabular", d["oof"], d["test"], d["fold_test"]))
        for name, o, t, f in (("tabular", "oof_tab", "test_tab", "fold_test_tab"),
                              ("gat", "oof_gat", "test_gat", "fold_test_gat")):
            if o in d.files and f in d.files:
                branches.append((name, d[o], d[t], d[f]))
        if "fold_test" in d.files and "test_ens" in d.files:
            oof_ens = None
            if "oof_tab" in d.files and "oof_gat" in d.files and "weights" in d.files:
                w = np.asarray(d["weights"], dtype=float)
                oof_ens = w[0] * d["oof_tab"] + w[1] * d["oof_gat"] + w[2]
            if oof_ens is not None:
                branches.append(("stacked", oof_ens, d["test_ens"], d["fold_test"]))
        if not branches:
            skipped.append((path, "no fold_test"))
            continue

        for bname, oof, test, foldtest in branches:
            oof = np.asarray(oof, dtype=float)
            test = np.asarray(test, dtype=float)
            foldtest = np.asarray(foldtest, dtype=float)
            if foldtest.ndim != 2 or foldtest.shape[1] != len(y_test):
                skipped.append((path, f"{bname}: fold_test shape {foldtest.shape}"))
                continue
            resid = np.abs(oof - y_full)
            for level in LEVELS:
                alpha = 1.0 - level
                lo, hi = cvplus_interval(foldtest, resid, fold_of, alpha / 2)
                cov = float(np.mean((y_test >= lo) & (y_test <= hi)))
                width = float(np.mean(hi - lo))
                qlo, qhi, hw = quantile_interval(test, resid, alpha)
                qcov = float(np.mean((y_test >= qlo) & (y_test <= qhi)))
                rows.append(dict(
                    arm=arm, regime=regime, seed=seed, branch=bname,
                    level=level, n_test=len(y_test),
                    cvplus_coverage=cov, cvplus_mean_width=width,
                    quantile_coverage=qcov, quantile_mean_width=2 * hw,
                    quantile_halfwidth=hw))

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False, lineterminator="\n")
    print(f"  {len(out)} interval rows")
    if skipped:
        print(f"  SKIPPED {len(skipped)}:")
        for p, why in skipped[:10]:
            print(f"    {p}: {why}")

    summary = (out.groupby(["arm", "branch", "regime", "level"])
                  .agg(n_seeds=("seed", "nunique"),
                       cvplus_coverage=("cvplus_coverage", "mean"),
                       cvplus_coverage_sd=("cvplus_coverage", lambda s: s.std(ddof=0)),
                       cvplus_mean_width=("cvplus_mean_width", "mean"),
                       quantile_coverage=("quantile_coverage", "mean"),
                       quantile_mean_width=("quantile_mean_width", "mean"))
                  .reset_index())
    summary.to_csv(OUT_SUM, index=False, lineterminator="\n")

    header("Coverage and width at the 90% level, mean over three seeds")
    s90 = summary[summary.level == 0.90].sort_values(
        ["branch", "regime", "arm"])
    print(f"  {'arm':<22s} {'branch':>8s} {'regime':>9s} "
          f"{'CV+ cov':>8s} {'CV+ width':>10s} {'q cov':>7s} {'q width':>8s}")
    for _, r in s90.iterrows():
        print(f"  {r.arm:<22s} {r.branch:>8s} {r.regime:>9s} "
              f"{r.cvplus_coverage:>8.3f} {r.cvplus_mean_width:>10.3f} "
              f"{r.quantile_coverage:>7.3f} {r.quantile_mean_width:>8.3f}")

    make_figure(s90)
    write_report(out, summary, skipped)
    header("Done")
    for p in (OUT_CSV, OUT_SUM, OUT_MD, OUT_FIG):
        print(f"  -> {p}")


def make_figure(s90):
    if s90.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, regime in zip(axes, ("random", "scaffold")):
        s = s90[s90.regime == regime]
        if s.empty:
            continue
        labels = [f"{r.arm}\n{r.branch}" for _, r in s.iterrows()]
        x = np.arange(len(s))
        ax.bar(x, s.cvplus_mean_width, color="#2a78d6", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6, rotation=90)
        ax.set_ylabel("CV+ mean width at 90%")
        ax2 = ax.twinx()
        ax2.plot(x, s.cvplus_coverage, "o-", color="#eb6834", ms=4, lw=1)
        ax2.axhline(0.90, ls="--", color="#5c5c55", lw=1)
        ax2.set_ylabel("coverage", color="#eb6834")
        ax2.set_ylim(0.5, 1.02)
        ax.set_title(f"{regime}: width is the message, not coverage",
                     loc="left", color="#1a1a19")
        for sp in ("top",):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def write_report(out, summary, skipped):
    L = []
    A_ = L.append
    A_("# Arm 8: CV+ intervals across the arms")
    A_("")
    A_("**Arm 8 is not an ablation.** It removes no component; it is a second "
       "axis reported over the same arms, and its number is a convenience. "
       "Say so in the write-up.")
    A_("")
    A_("CV+ is Barber et al. 2021 equation (4), computed from each fold "
       "model's predictions on the test rows, which every arm persisted at run "
       "time as `fold_test`. **CV+ guarantees 1 - 2*alpha, not 1 - alpha**; "
       "the standing wording rule the project notes applies "
       "here unchanged.")
    A_("")
    A_("The arm 3B style interval, a symmetric quantile of the out-of-fold "
       "residuals, is reported beside it because that is what the "
       "novel-compound deliverable actually carries. This is the comparison "
       "that says how good the approximation is on rows where both can be "
       "computed.")
    A_("")
    A_("## At the 90% level, mean over three seeds")
    A_("")
    A_("| arm | branch | regime | CV+ coverage | CV+ width | quantile coverage | quantile width |")
    A_("|---|---|---|---|---|---|---|")
    s90 = summary[summary.level == 0.90].sort_values(["branch", "regime", "arm"])
    for _, r in s90.iterrows():
        A_("| %s | %s | %s | %.3f | %.3f | %.3f | %.3f |"
           % (r.arm, r.branch, r.regime, r.cvplus_coverage,
              r.cvplus_mean_width, r.quantile_coverage, r.quantile_mean_width))
    A_("")
    A_("## What to read from it")
    A_("")
    A_("**Width, not coverage, is the message.** CV+ is built to cover; if it "
       "did not, the implementation would be wrong. The informative column is "
       "how wide an interval each branch composition needs to get there, "
       "because that is the quantity a shortlist carries.")
    A_("")
    A_("## What arm 8 does not do")
    A_("")
    A_("- It does not extend CV+ to the 44 novel compounds. `fold_test` covers "
       "each arm's own test split, and exchangeability would not survive the "
       "trip out of domain. The deliverable keeps arm 3B's approximate "
       "+/- 1.633.")
    A_("- It does not make any other interval finite-sample.")
    A_("- It is not evidence about accuracy. Read it beside the arm summaries, "
       "never instead of them.")
    A_("")
    if skipped:
        A_("## Skipped inputs")
        A_("")
        for p, why in skipped:
            A_(f"- `{p}`: {why}")
        A_("")
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
