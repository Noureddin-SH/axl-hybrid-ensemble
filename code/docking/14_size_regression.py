"""
14_size_regression.py  --  the 68% figure, as a script.

WHY THIS EXISTS. "Molecular size explains 68% of the docking ranking" is quoted
in `PROTOCOL.md` as a standing claim, and it was never reproducible: it came
from a one-off calculation with no script behind it. This is that script. It
trains nothing, docks nothing, and reads only saved results.

WHAT IT REPORTS, over the 44 novel compounds:
  * R2 and Spearman of best affinity against heavy-atom count
  * the slope in kcal/mol per heavy atom
  * the same against rotatable bonds, for comparison
  * a two-predictor fit, to show which of the two carries the effect
  * the same three statistics PER SERIES, because a confound that is really a
    between-series effect is a different claim from one that holds within a
    series

WHY THE PER-SERIES SPLIT MATTERS. The Br compounds are large and score well; the
f compounds are small and score poorly. A regression over all 44 cannot tell a
size effect apart from a series effect, because series and size are themselves
correlated here. If the slope survives within each series it is a size effect.
If it does not, the honest claim is narrower than the one currently standing.

Run:  conda activate docking && python 14_size_regression.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
BYCOMP = os.path.join(HERE, "results", "docking_novel_44_by_compound.csv")
OUT = os.path.join(HERE, "results", "size_regression.txt")


def series_of(label):
    s = str(label)
    return "Br" if s.startswith("Br") else ("B" if s.startswith("B") else "f")


def fit(x, y):
    """OLS of y on x with an intercept. Returns slope, R2, Spearman."""
    X = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rho = float(spearmanr(x, y).statistic)
    return float(beta[1]), r2, rho


def main():
    if os.path.exists(OUT):
        sys.exit(f"  STOP: {OUT} exists and this script never overwrites.")
    if not os.path.exists(BYCOMP):
        sys.exit(f"  STOP: {BYCOMP} not found")
    d = pd.read_csv(BYCOMP)
    d = d[d["affinity_best"].notna()].copy()
    d["series"] = [series_of(x) for x in d["label"]]
    print(f"  {len(d)} compounds read from "
          f"{os.path.relpath(BYCOMP, HERE)}")

    y = d["affinity_best"].to_numpy(float)
    hv = d["n_heavy"].to_numpy(float)
    rot = d["n_rot"].to_numpy(float)

    s_h, r2_h, rho_h = fit(hv, y)
    s_r, r2_r, rho_r = fit(rot, y)

    # two predictors together
    X2 = np.column_stack([np.ones(len(d)), hv, rot])
    b2, *_ = np.linalg.lstsq(X2, y, rcond=None)
    p2 = X2 @ b2
    r2_both = 1.0 - ((y - p2) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    L = ["molecular size against docking affinity, the 44 novel compounds",
         "=" * 70,
         f"source {os.path.relpath(BYCOMP, HERE)}, n = {len(d)}",
         "affinity is the best pose's, in kcal/mol, so a NEGATIVE slope means",
         "bigger compounds score better.",
         "",
         "ALL 44 TOGETHER",
         f"  heavy atoms      R2 {r2_h:.3f}   Spearman {rho_h:+.3f}   "
         f"slope {s_h:+.4f} kcal/mol per atom",
         f"  rotatable bonds  R2 {r2_r:.3f}   Spearman {rho_r:+.3f}   "
         f"slope {s_r:+.4f} kcal/mol per bond",
         f"  both together    R2 {r2_both:.3f}   "
         f"(heavy {b2[1]:+.4f}, rot {b2[2]:+.4f} per unit)",
         "",
         "THE STANDING CLAIM is R2 = 0.683, Spearman -0.788, -0.151 kcal/mol per",
         "heavy atom, recorded 2026-09-27 without a script. Compare the heavy-atom",
         "row above against it; any difference is a defect in one of the two and",
         "this script is the reproducible one.",
         "",
         "PER SERIES, because series and size are correlated here",
         f"  {'series':>8}{'n':>4}{'mean heavy':>12}{'R2':>8}{'Spearman':>10}"
         f"{'slope':>10}"]
    for s, g in d.groupby("series"):
        if len(g) < 4:
            L.append(f"  {s:>8}{len(g):>4}{g.n_heavy.mean():12.1f}"
                     f"{'n/a':>8}{'n/a':>10}{'n/a':>10}   too few")
            continue
        sl, r2, rho = fit(g["n_heavy"].to_numpy(float),
                          g["affinity_best"].to_numpy(float))
        L.append(f"  {s:>8}{len(g):>4}{g.n_heavy.mean():12.1f}{r2:8.3f}"
                 f"{rho:+10.3f}{sl:+10.4f}")
    L += ["",
          "HOW TO READ THE SPLIT. If the slope holds within each series, size is",
          "the driver and the claim stands as written. If it collapses within",
          "series while the pooled fit stays strong, then what the pooled fit",
          "measures is that the Br series is both larger and better scoring, which",
          "is a weaker and different statement. Say which one the numbers above",
          "support rather than quoting the pooled R2 alone.",
          "",
          "NOTE ON THE f SERIES. Its 24 rows include the two B-series precursors,",
          "which `series_of` cannot separate by prefix; the 22 true f compounds",
          "match ^[0-9]+f$. That affects the per-series rows by at most two",
          "compounds and is left as is so this script matches the convention the",
          "rest of the folder uses."]
    open(OUT, "w", newline="\n").write("\n".join(L) + "\n")
    print(f"  heavy atoms: R2 {r2_h:.3f}, Spearman {rho_h:+.3f}, "
          f"slope {s_h:+.4f}")
    print(f"  wrote {os.path.relpath(OUT, HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
