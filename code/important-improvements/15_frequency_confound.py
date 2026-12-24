"""
15_frequency_confound.py  --  plan item 3.2: is attribution just frequency?

  Run:  cd code/important-improvements
        python -u 15_frequency_confound.py

THE QUESTION. The obvious objection to any attribution: the model may only
have learned what is COMMON, so the most-attributed features would simply be
the most frequent ones. the project notes item 3.2 takes this
check from `Huang2022KinaseShapley` as that plan describes it: attribution
should not track how often a feature occurs.

READS ONLY what E1, E3 and plan item 1.4 already wrote to results/; trains
and loads no model.
  E1   e1_shap_reproduced_pIC50.csv   mean |SHAP|, XGBoost branch, the
                                      published model (random split, seed 42,
                                      10% test split)
  1.4  morgan_bit_decode_pIC50.csv    per-bit frequency over the 3,320 master
  E3   e3_columns_testset_pIC50.csv   integrated gradients per named node
                                      column, six cached GATs, each model's
                                      own test split, two baselines

THE MECHANICAL PART, separated out rather than ignored.
  * A GAT column's attribution per MOLECULE grows with how many atoms carry
    it. The fair GAT test is attribution per OCCURRENCE
    (`absolute_per_active_value`) against frequency.
  * For a binary fingerprint bit, mean |SHAP| over compounds is shaped by
    p(1-p) even at a fixed effect, because a bit that is almost never (or
    almost always) set moves few predictions away from the mean. Only the
    summary was saved, so the effect is approximated as
    mean|SHAP| / (2 p (1 - p)), an additive single-feature approximation,
    labelled as such wherever it is used.

WRITES (refuses to overwrite either):
  results/freq_confound_pIC50.md
  results/freq_confound_pIC50.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RES = "results"
OUT_MD = os.path.join(RES, "freq_confound_pIC50.md")
OUT_CSV = os.path.join(RES, "freq_confound_pIC50.csv")


def main():
    for p in (OUT_MD, OUT_CSV):
        if os.path.exists(p):
            raise SystemExit(f"REFUSING: {p} exists. Move it aside to rerun.")

    # ---- E1, fingerprint branch ------------------------------------------
    shap = pd.read_csv(os.path.join(RES, "e1_shap_reproduced_pIC50.csv"))
    dec = pd.read_csv(os.path.join(RES, "morgan_bit_decode_pIC50.csv"))
    bits = shap[shap.feature.str.startswith("Bit ")].copy()
    bits["bit"] = bits.feature.str.slice(4).astype(int)
    n0 = len(bits)
    m = bits.merge(dec[["bit", "n_molecules", "pct_molecules"]], on="bit",
                   how="inner")
    print(f"  [E1] {n0} bit rows, {len(m)} after joining the decode table")
    m = m[m.n_molecules > 0]
    print(f"  [E1] {len(m)} bits set in at least one master molecule")
    used = m[m.mean_abs_shap > 0].copy()
    print(f"  [E1] {len(used)} of those carry non-zero SHAP (used by XGBoost)")
    used["p"] = used.pct_molecules / 100.0
    used["pq"] = used.p * (1 - used.p)
    n1 = len(used)
    used = used[used.pq > 0].copy()
    print(f"  [E1] {n1} -> {len(used)} after dropping bits set in every molecule")
    used["effect_approx"] = used.mean_abs_shap / (2 * used.pq)

    rows = []
    r_raw = spearmanr(used.mean_abs_shap, used.p).statistic
    r_pq = spearmanr(used.mean_abs_shap, used.pq).statistic
    r_eff = spearmanr(used.effect_approx, used.p).statistic
    for q, r in (("mean|SHAP| vs frequency", r_raw),
                 ("mean|SHAP| vs p(1-p)", r_pq),
                 ("effect approx vs frequency", r_eff)):
        rows.append(dict(branch="E1 XGBoost", model="random_42", baseline="-",
                         quantity=q, n=len(used), spearman=r))

    used["freq_pct_rank"] = used.p.rank(pct=True)
    top = used.sort_values("mean_abs_shap", ascending=False).head(30)
    most_common30 = set(used.sort_values("p", ascending=False).head(30).bit)
    overlap = len(set(top.bit) & most_common30)

    # ---- E3, graph branch --------------------------------------------------
    e3 = pd.read_csv(os.path.join(RES, "e3_columns_testset_pIC50.csv"))
    nodes = e3[(e3.kind == "node") & (e3.atoms_with_bit_set_per_molecule > 0)]
    print(f"  [E3] {len(e3)} rows -> {len(nodes)} node-column rows with a "
          f"non-zero frequency")
    # Per-occurrence exists ONLY against the zero baseline. There, E3's
    # "active values" are the atoms carrying the bit. Against the train-mean
    # baseline every atom differs from the baseline, so the denominator is
    # all atoms and per-occurrence is per-molecule over a constant: the same
    # ranking, not a second test. Caught on the first run of this script.
    for (base, reg, seed), g in nodes.groupby(["baseline", "regime", "seed"]):
        pairs = [("per-molecule abs IG vs frequency", "absolute_per_molecule")]
        if base == "zero":
            pairs.insert(0, ("per-occurrence abs IG vs frequency",
                             "absolute_per_active_value"))
        for qty, col in pairs:
            rows.append(dict(branch="E3 GAT", model=f"{reg}_{seed}",
                             baseline=base, quantity=qty, n=len(g),
                             spearman=spearmanr(
                                 g[col],
                                 g.atoms_with_bit_set_per_molecule).statistic))
    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False, lineterminator="\n")

    e3s = (out[out.branch == "E3 GAT"]
           .groupby(["baseline", "quantity"]).spearman
           .agg(mean="mean", sd=lambda s: s.std(ddof=0), min="min", max="max",
                positive=lambda s: int((s > 0).sum()), n="size"))
    print(e3s.round(3).to_string())

    # ---- the note ------------------------------------------------------------
    L = ["# Frequency confound check (plan item 3.2)", "",
         "Generated by `15_frequency_confound.py` from existing E1, E3 and "
         "item 1.4 outputs. No model was trained or loaded.", "",
         "## Fingerprint branch (E1: XGBoost, published model, random split "
         "seed 42, 10% test split)", "",
         f"{len(used)} Morgan bits carry non-zero SHAP and vary across the "
         f"master. Spearman across those bits:", "",
         "| quantity | Spearman |", "|---|---|",
         f"| mean abs SHAP vs frequency | {r_raw:+.3f} |",
         f"| mean abs SHAP vs p(1-p) | {r_pq:+.3f} |",
         f"| approximate effect, mean abs SHAP / 2p(1-p), vs frequency | "
         f"{r_eff:+.3f} |", "",
         f"The 30 highest-SHAP bits sit at a median frequency percentile of "
         f"{100 * top.freq_pct_rank.median():.0f} among these bits (range "
         f"{100 * top.freq_pct_rank.min():.0f} to "
         f"{100 * top.freq_pct_rank.max():.0f}); {overlap} of them are among "
         f"the 30 most frequent.", "",
         "The approximate effect assumes each bit acts additively and alone; "
         "it is an approximation, not a measured conditional SHAP.", "",
         "## Graph branch (E3: integrated gradients, six cached GATs, own test "
         "splits)", "",
         "Spearman across the node columns (element, degree, hydrogens, "
         "aromatic, formal charge), one value per model:", "",
         "| baseline | quantity | mean | sd | min | max | positive of 6 |",
         "|---|---|---|---|---|---|---|"]
    for (b, q), r in e3s.iterrows():
        L.append(f"| {b} | {q} | {r['mean']:+.3f} | {r['sd']:.3f} | "
                 f"{r['min']:+.3f} | {r['max']:+.3f} | {int(r.positive)} |")
    L += ["", "Per-molecule attribution grows with occurrence count by "
          "construction; per-occurrence attribution is the test, and it is "
          "defined only against the zero baseline, where E3's active values "
          "are the atoms carrying the bit. Against the train-mean baseline "
          "every atom differs from the baseline, so no per-occurrence figure "
          "is reported for it.", "",
          "## Reservations", "",
          "- Per-occurrence values for rare columns rest on few atoms and are "
          "noisy; Spearman is rank-based, which limits but does not remove "
          "their influence.",
          "- E1 and E3 explain the paper-era models (the published hero for "
          "E1, the six cached phase-5 GATs for E3), not the model the paper "
          "now reports. Re-running this check on the reported model's "
          "attributions is part of the deferred explainability work."]
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"\n  E1: mean|SHAP| vs freq {r_raw:+.3f} | vs p(1-p) {r_pq:+.3f} | "
          f"effect approx vs freq {r_eff:+.3f}")
    print(f"  E1 top 30: median freq percentile "
          f"{100 * top.freq_pct_rank.median():.0f}, {overlap} in the 30 most "
          f"frequent")
    print(f"  -> {OUT_MD}\n  -> {OUT_CSV}")


if __name__ == "__main__":
    sys.exit(main())
