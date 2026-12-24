"""Renders the curation funnel table from curation_counts.csv.

Run it after scripts 1 to 7, which write that file as they go.

Prints the headline funnel, acquired to pooled to master to cleaned, with a
grouped dump underneath for checking, and writes curation_table.tex.
"""
import os
import csv

LOG = os.environ.get("CURATION_LOG", "curation_counts.csv")
TEX = "curation_table.tex"

# preferred display order + human labels
STAGE_ORDER = ["ChEMBL", "BindingDB", "PubChem", "Papyrus", "GtoPdb",
               "Combine", "Clean-isomeric", "Clean-pchembl"]
STAGE_LABEL = {"Combine": "Integration (pool + dedup)",
               "Clean-isomeric": "Standardization (IC50 master)",
               "Clean-pchembl": "Standardization (pchembl master)"}


def esc(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("->", r"$\rightarrow$"), ("<", r"\textless{}"),
                 (">", r"\textgreater{}"), ("~", r"\textasciitilde{}")]:
        s = s.replace(a, b)
    return s


def load():
    if not os.path.exists(LOG):
        raise SystemExit(f"{LOG} not found. Run the instrumented pipeline (1-7) first.")
    with open(LOG, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{LOG} is empty. Run the instrumented pipeline (1-7) first.")
    return rows


def headline(rows):
    def get(stage, step_sub):
        for r in rows:
            if r["stage"] == stage and step_sub in r["step"]:
                return int(r["n_out"])
        return None
    sources = ["ChEMBL", "BindingDB", "PubChem", "Papyrus", "GtoPdb"]
    acquired = {s: get(s, "saved (exact file)") for s in sources}
    acquired = {k: v for k, v in acquired.items() if v is not None}
    print("Headline funnel")
    print("  per-source exact records acquired:")
    for s, v in acquired.items():
        print(f"     {s:10s} {v}")
    if acquired:
        print(f"     {'TOTAL':10s} {sum(acquired.values())}")
    for stage, sub, lab in [("Combine", "pooled & parsed", "pooled & parsed (canonical)"),
                            ("Combine", "master (median", "unique structures (median dedup)"),
                            ("Clean-isomeric", "post-salt re-dedup", "final curated set")]:
        v = get(stage, sub)
        if v is not None:
            print(f"  {lab:38s} {v}")


def latex(rows):
    present = [s for s in STAGE_ORDER if any(r["stage"] == s for r in rows)]
    L = []
    L.append(r"\begin{table}[!ht]")
    L.append(r"\centering")
    L.append(r"\footnotesize")
    L.append(r"\renewcommand{\arraystretch}{1.15}")
    L.append(r"\caption{Data curation provenance. Records retained and removed at "
             r"each step, per source and across the integration and standardization "
             r"stages.}")
    L.append(r"\label{tab:curation}")
    L.append(r"\begin{tabular}{@{}llrr@{}}")
    L.append(r"\toprule")
    L.append(r"\textbf{Stage} & \textbf{Step} & \textbf{Kept} & \textbf{Removed} \\")
    L.append(r"\midrule")
    for si, stage in enumerate(present):
        srows = [r for r in rows if r["stage"] == stage]
        label = STAGE_LABEL.get(stage, stage)
        for j, r in enumerate(srows):
            stage_cell = r"\textbf{" + esc(label) + "}" if j == 0 else ""
            removed = r["n_removed"]
            removed = esc(removed) if removed not in ("", None) else "--"
            L.append(f"{stage_cell} & {esc(r['step'])} & {r['n_out']} & {removed} \\\\")
        if si != len(present) - 1:
            L.append(r"\midrule")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{table}")
    return "\n".join(L)


def main():
    rows = load()
    headline(rows)
    print("\nGrouped dump:")
    for stage in [s for s in STAGE_ORDER if any(r["stage"] == s for r in rows)]:
        print(f"  [{stage}]")
        for r in rows:
            if r["stage"] == stage:
                rm = f"  (-{r['n_removed']})" if r["n_removed"] not in ("", None) else ""
                note = f"   # {r['note']}" if r["note"] else ""
                print(f"     {r['step']:32s} {r['n_out']:>7}{rm}{note}")
    open(TEX, "w").write(latex(rows) + "\n")
    print(f"\nLaTeX table -> {TEX}")


if __name__ == "__main__":
    main()
