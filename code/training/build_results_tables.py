"""Turns results/model_results.csv into the two LaTeX tables of the benchmark.

Pandas only, no torch. Run it after the model scripts have filled results/.

Writes results/results_tables.tex and prints both tables: one per regime, one
row per model, sorted by mean R^2. Each cell is a mean and a population
standard deviation over the three seeds, and the best point estimate in a
column is bold.

The caption says what the bold means and what it does not. Three seeds give
wide error bars, so rows whose intervals overlap are not distinguished and the
full table is printed rather than a ranking.

Edit COLUMNS to change which metrics appear. Set SORT_BY_R2 = False to use the
fixed order in ROSTER instead.
"""
import os
import numpy as np
import pandas as pd

RESULTS_CSV = os.path.join("results", "model_results.csv")
OUT_TEX = os.path.join("results", "results_tables.tex")
SORT_BY_R2 = True

# (metric_key, column header, decimals, better)   better in {"max","min"}
COLUMNS = [
    ("R2",        r"$R^2$ $\uparrow$",              3, "max"),
    ("RMSE",      r"RMSE $\downarrow$",             3, "min"),
    ("MAE",       r"MAE $\downarrow$",              3, "min"),
    ("Acc_0.5",   r"Acc$\pm$0.5 (\%) $\uparrow$",   1, "max"),
    ("Acc_1.0",   r"Acc$\pm$1.0 (\%) $\uparrow$",   1, "max"),
    ("Class_Acc", r"Class.\ Acc (\%) $\uparrow$",   1, "max"),
    ("ROC_AUC",   r"ROC-AUC $\uparrow$",            3, "max"),
]

# fixed presentation order if SORT_BY_R2 is False (paper roster, hero first)
ROSTER = [
    "Parallel GAT + XGBoost (5-fold stacked)",
    "Parallel GAT + XGBoost (5-fold, 50-50)",
    "Parallel GAT + SVR (5-fold stacked)",
    "XGBoost (Optuna)", "SVR (Baseline)", "SVR (Optuna)",
    "Random Forest (Baseline)", "XGBoost (Baseline)",
    "MLP Hybrid", "Sequential GAT + SVR (Optuna)",
    "Sequential GAT + SVR (Baseline)", "MLP Base",
    "Sequential GAT + XGBoost (Baseline)", "Sequential GAT + XGBoost (Optuna)",
    "GAT (Optuna)", "GAT (Baseline)", "CNN", "GCN (Baseline)", "ChemBERTa",
]

CAPTION = {
    "random":
        "Random-split test performance (mean $\\pm$ std over 3 seeds). "
        "Bold marks the best point estimate per column; models whose $\\pm$std "
        "intervals overlap are not statistically distinguished.",
    "scaffold":
        "Scaffold-split test performance (mean $\\pm$ std over 3 seeds). The "
        "scaffold split holds out whole Murcko scaffolds and is the harder, more "
        "realistic generalization test. Bold marks the best point estimate per "
        "column; overlapping $\\pm$std intervals are not statistically distinguished.",
}


def _esc(s):
    return s.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def _cell(mean, std, dec):
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "--"
    if std is None or np.isnan(std) or std == 0:
        return f"{mean:.{dec}f}"
    return f"{mean:.{dec}f} $\\pm$ {std:.{dec}f}"


def build_table(df, regime):
    sub = df[df["Regime"] == regime].copy()
    if sub.empty:
        return ""
    if SORT_BY_R2:
        sub = sub.sort_values("R2_mean", ascending=False)
    else:
        order = {m: i for i, m in enumerate(ROSTER)}
        sub["_o"] = sub["Model"].map(lambda m: order.get(m, 1e9))
        sub = sub.sort_values("_o")
    sub = sub.reset_index(drop=True)

    best = {}
    for key, _, _, better in COLUMNS:
        col = pd.to_numeric(sub[f"{key}_mean"], errors="coerce")
        best[key] = col.max() if better == "max" else col.min()

    ncol = len(COLUMNS)
    L = [r"\begin{table*}[t]", r"\centering", r"\scriptsize",
         r"\setlength{\tabcolsep}{4pt}",
         r"\caption{" + CAPTION[regime] + "}",
         r"\label{tab:results_" + regime + "}",
         r"\begin{tabular}{l" + "c" * ncol + "}", r"\toprule",
         " & ".join(["Model"] + [h for _, h, _, _ in COLUMNS]) + r" \\",
         r"\midrule"]
    for _, r in sub.iterrows():
        cells = [_esc(str(r["Model"]))]
        for key, _, dec, _ in COLUMNS:
            m = float(r[f"{key}_mean"]) if pd.notna(r[f"{key}_mean"]) else np.nan
            s = float(r[f"{key}_std"]) if pd.notna(r[f"{key}_std"]) else np.nan
            txt = _cell(m, s, dec)
            if not np.isnan(m) and not np.isnan(best[key]) and abs(m - best[key]) < 1e-9:
                txt = r"\textbf{" + txt + "}"
            cells.append(txt)
        L.append(" & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(L)


def main():
    if not os.path.exists(RESULTS_CSV):
        raise SystemExit(f"missing {RESULTS_CSV} -- run the model scripts first")
    df = pd.read_csv(RESULTS_CSV)
    blocks = []
    for regime in ("random", "scaffold"):
        t = build_table(df, regime)
        if t:
            blocks.append(t)
            print(t, "\n")
    if not blocks:
        raise SystemExit("no rows for random/scaffold in results -- nothing to build")
    with open(OUT_TEX, "w") as f:
        f.write("% Auto-generated by build_results_tables.py from "
                "results/model_results.csv\n% Requires \\usepackage{booktabs}.\n\n")
        f.write("\n\n".join(blocks) + "\n")
    print(f"Wrote {OUT_TEX}  ({len(blocks)} table(s))")


if __name__ == "__main__":
    main()
