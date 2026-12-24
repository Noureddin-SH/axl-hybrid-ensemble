"""
26_docking_rank_accuracy.py
Tier-block ranking accuracy of the Br-series predictions against the docking
report supplied by Dr Nafie.

Inputs
------
1. `docking_binding_interactions-Report.pdf` (this folder), read once by hand and
   transcribed into DOCKING_TIERS below. It carries no binding energies, only one
   H-bond partner per compound, annotated into three activity tiers.
2. `results/novel_ranking_pIC50_br.csv`, the recorded 44-compound ranking. Full
   precision, so no ties need breaking. Nothing is re-run and no model is loaded.

Assumptions, both stated by us
-------------------------------------------------
* The PDF is ground truth for this calculation.
* `BY-nn` in the PDF is `Br-nn` in our files. BY-01..BY-11 therefore covers
  Br-1..Br-11, and Br-12 was not docked. It is excluded, leaving n = 11.

The metric
----------
Order the tiers active > moderate > inactive. Their sizes (4, 5, 2) cut the 11
ranking positions into three consecutive blocks:

    positions  1..4   belong to `active`
    positions  5..9   belong to `moderate`
    positions 10..11  belong to `inactive`

A compound is CORRECT when the position it actually received falls inside its own
tier's block, and WRONG otherwise. Order within a block is irrelevant by
construction, which is the point: the model is scored on whether it sorts the
tiers, not on whether it sorts inside them.

    accuracy = correct / 11

Reported for all three recorded rankings (consensus, AXL-only, TAM-family) so
that no ranking is selected after seeing the answer.

Baseline
--------
Under a uniform random ordering the expected number correct is
sum_t n_t * (n_t / N), because a compound of tier t lands in its own block with
probability n_t / N. For (4, 5, 2) over 11 that is 45/11 = 4.091, i.e. 37.19%.
The Monte Carlo below reports how often a random ordering matches or beats the
model, using a fixed seed.

Outputs
-------
results/docking_rank_accuracy_pIC50_br.md
results/docking_rank_accuracy_pIC50_br.csv
"""

import os
import numpy as np
import pandas as pd

RESULTS_DIR = "results"
RANKING_CSV = os.path.join(RESULTS_DIR, "novel_ranking_pIC50_br.csv")
N_PERM = 200_000
PERM_SEED = 42

# --------------------------------------------------------------------------- #
#  Transcribed from docking_binding_interactions-Report.pdf
# --------------------------------------------------------------------------- #
# tier        residue    PDF wording
# active      Met 623    hinge region, ATP site, "More active"
# active      Asp 690    DFG motif, activation loop, "active"
# moderate    Asp 627    near ATP pocket, "moderately active"
# inactive    none       "No interaction at all"
DOCKING_TIERS = {
    "Br-1":  "active",    # BY-01, 1 H-B with Met 623
    "Br-2":  "active",    # BY-02, 1 H-B with Met 623
    "Br-3":  "moderate",  # BY-03, 1 H-B with Asp 627
    "Br-4":  "moderate",  # BY-04, 1 H-B with Asp 627
    "Br-5":  "active",    # BY-05, 1 H-B with Asp 690
    "Br-6":  "moderate",  # BY-06, 1 H-B with Asp 627
    "Br-7":  "inactive",  # BY-07, no interaction at all
    "Br-8":  "inactive",  # BY-08, no interaction at all
    "Br-9":  "moderate",  # BY-09, 1 H-B with Asp 627
    "Br-10": "moderate",  # BY-10, 1 H-B with Asp 627
    "Br-11": "active",    # BY-11, 1 H-B with Asp 690
}
TIER_ORDER = ["active", "moderate", "inactive"]

# Which prediction column drives which ranking, all from the one recorded file.
RANKINGS = {
    "consensus":  "consensus_pIC50",
    "AXL-only":   "scaffold_axl_mean",
    "TAM-family": "scaffold_tam_mean",
}


def tier_blocks(tiers_in_order):
    """Tier -> (first_position, last_position), 1-indexed, from the tier sizes."""
    blocks, start = {}, 1
    for t in TIER_ORDER:
        n = sum(1 for v in tiers_in_order if v == t)
        blocks[t] = (start, start + n - 1)
        start += n
    return blocks


def score(order, tier_of, blocks):
    """order: compounds best-first. Returns (n_correct, per-compound rows)."""
    rows = []
    for pos, comp in enumerate(order, start=1):
        t = tier_of[comp]
        lo, hi = blocks[t]
        ok = lo <= pos <= hi
        # "5 to 9" and not "5-9": Excel silently turns "5-9" into the date 9-May.
        rows.append(dict(position=pos, compound=comp, docking_tier=t,
                         allowed_positions="positions %d to %d" % (lo, hi),
                         correct=bool(ok)))
    return sum(r["correct"] for r in rows), rows


def write_explained(path, docked, blocks, summary, detail, n, exp_correct):
    """A single sheet carrying the method, the working and the answer, readable
    by someone who has never seen this script. Not machine-readable by design."""
    import csv

    def k(c):
        return int(c.split("-")[1])

    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Br-series ranking accuracy against the docking report"])
        w.writerow(["source of truth", "docking_binding_interactions-Report.pdf"])
        w.writerow(["source of ranking", RANKING_CSV])
        w.writerow(["compounds", "%d (Br-1 to Br-11; Br-12 was not docked)" % n])
        w.writerow(["assumption", "BY-nn in the report is Br-nn in our files"])
        w.writerow([])

        w.writerow(["STEP 1: read the tiers off the docking report"])
        w.writerow(["tier", "how many", "compounds", "docking evidence"])
        ev = {"active": "H-bond with Met 623 (hinge) or Asp 690 (DFG motif)",
              "moderate": "H-bond with Asp 627 (near the ATP pocket)",
              "inactive": "no interaction at all"}
        for t in TIER_ORDER:
            mem = sorted((c for c in docked if DOCKING_TIERS[c] == t), key=k)
            w.writerow([t, len(mem), " ".join(mem), ev[t]])
        w.writerow([])

        w.writerow(["STEP 2: turn the tier sizes into blocks of ranking positions"])
        w.writerow(["tier", "how many", "allowed positions"])
        for t in TIER_ORDER:
            lo, hi = blocks[t]
            w.writerow([t, hi - lo + 1, "positions %d to %d" % (lo, hi)])
        w.writerow(["rule", "a compound is correct if its position falls inside "
                            "its own tier's block; order inside a block does not "
                            "matter"])
        w.writerow([])

        w.writerow(["STEP 3: score each ranking"])
        dd = pd.DataFrame(detail)
        for s in summary:
            w.writerow([])
            w.writerow(["ranking", s["ranking"]])
            w.writerow(["position", "compound", "predicted pIC50", "docking tier",
                        "allowed positions", "verdict"])
            for _, r in dd[dd["ranking"] == s["ranking"]].iterrows():
                w.writerow([r["position"], r["compound"], r["predicted_pIC50"],
                            r["docking_tier"], r["allowed_positions"], r["verdict"]])
            w.writerow(["correct", s["correct"]])
            w.writerow(["out of", s["n"]])
            w.writerow(["ACCURACY", "%.1f%%" % s["accuracy_pct"],
                        "= %d / %d" % (s["correct"], s["n"])])
        w.writerow([])

        w.writerow(["STEP 4: compare against random ordering"])
        w.writerow(["a random shuffle scores, on average",
                    "%.1f%%" % (100 * exp_correct / n),
                    "= (4x4 + 5x5 + 2x2) / 11 / 11, since a compound of a tier of "
                    "size m lands in its own block with probability m/11"])
        for s in summary:
            w.writerow([s["ranking"], "%.1f%%" % s["accuracy_pct"],
                        "fraction of random orderings that do as well or better: "
                        "%.3f" % s["p_random_ge_model"]])
        w.writerow([])
        w.writerow(["READ THIS WITH THE NUMBER"])
        w.writerow(["With 11 compounds the 95% range on an accuracy of this size "
                    "spans roughly 15% to 65%, which includes the random baseline. "
                    "The supported claim is that no ranking signal is detectable "
                    "at this sample size, not that the model is worse than random."])


def main():
    docked = list(DOCKING_TIERS)
    tiers = [DOCKING_TIERS[c] for c in docked]
    blocks = tier_blocks(tiers)
    n = len(docked)

    print("[load] %s" % RANKING_CSV)
    df = pd.read_csv(RANKING_CSV)
    print("[load] rows in recorded ranking: %d" % len(df))
    df = df[df["compound"].isin(docked)].copy()
    print("[filter] rows kept (docked Br compounds): %d" % len(df))
    missing = set(docked) - set(df["compound"])
    assert not missing, "missing from ranking file: %s" % sorted(missing)
    assert len(df) == n, "expected %d rows, got %d" % (n, len(df))

    print("\n[tiers] block layout from tier sizes")
    for t in TIER_ORDER:
        lo, hi = blocks[t]
        members = sorted((c for c in docked if DOCKING_TIERS[c] == t),
                         key=lambda s: int(s.split("-")[1]))
        print("  %-9s n=%d  positions %d-%d  %s" % (t, hi - lo + 1, lo, hi, members))

    exp_correct = sum((sum(1 for v in tiers if v == t) ** 2) / n for t in TIER_ORDER)
    print("\n[baseline] expected correct under a random ordering: "
          "%.4f / %d = %.2f%%" % (exp_correct, n, 100 * exp_correct / n))

    rng = np.random.default_rng(PERM_SEED)
    tier_arr = np.array(tiers)
    lo_arr = np.array([blocks[t][0] for t in tier_arr])
    hi_arr = np.array([blocks[t][1] for t in tier_arr])

    summary, detail = [], []
    for label, col in RANKINGS.items():
        d = df.sort_values(col, ascending=False)
        order = d["compound"].tolist()
        n_ok, rows = score(order, DOCKING_TIERS, blocks)
        acc = 100.0 * n_ok / n

        # Monte Carlo: how often does a random ordering match or beat this?
        perm_hits = 0
        for _ in range(N_PERM):
            p = rng.permutation(n) + 1                 # random positions 1..n
            perm_hits += int(((p >= lo_arr) & (p <= hi_arr)).sum() >= n_ok)
        p_val = perm_hits / N_PERM

        print("\n=== %s  (%s) ===" % (label, col))
        print("%3s  %-7s %7s  %-9s %-18s  verdict"
              % ("pos", "compound", "pred", "tier", "allowed"))
        for r, (_, row) in zip(rows, d.iterrows()):
            print("%3d  %-7s %7.3f  %-9s %-18s  %s"
                  % (r["position"], r["compound"], row[col], r["docking_tier"],
                     r["allowed_positions"], "correct" if r["correct"] else "WRONG"))
            detail.append(dict(
                ranking=label,
                position=r["position"],
                compound=r["compound"],
                predicted_pIC50=round(float(row[col]), 3),
                docking_tier=r["docking_tier"],
                allowed_positions=r["allowed_positions"],
                verdict="correct" if r["correct"] else "wrong"))
        # Diagnostic only, never a recommendation: scoring the ranking upside
        # down tells us whether the disagreement is noise or a systematic
        # inversion. A reversed score well above the forward one means the model
        # is ordering these compounds against the docking, not independently of
        # it.
        n_rev, _ = score(order[::-1], DOCKING_TIERS, blocks)
        acc_rev = 100.0 * n_rev / n

        print("  accuracy = %d/%d = %.1f%%   (random ordering: %.1f%%, "
              "P(random >= model) = %.3f)"
              % (n_ok, n, acc, 100 * exp_correct / n, p_val))
        print("  same ranking reversed = %d/%d = %.1f%%  [diagnostic]"
              % (n_rev, n, acc_rev))
        summary.append(dict(ranking=label, column=col, correct=n_ok, n=n,
                            accuracy_pct=round(acc, 1),
                            chance_pct=round(100 * exp_correct / n, 1),
                            p_random_ge_model=round(p_val, 4),
                            reversed_accuracy_pct=round(acc_rev, 1)))

    os.makedirs(RESULTS_DIR, exist_ok=True)

    csv_path = os.path.join(RESULTS_DIR, "docking_rank_accuracy_pIC50_br.csv")
    pd.DataFrame(detail).to_csv(csv_path, index=False)
    print("\n[write] %s" % csv_path)

    summary_path = os.path.join(RESULTS_DIR, "docking_rank_accuracy_summary_pIC50_br.csv")
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    print("[write] %s" % summary_path)

    # One self-contained sheet: the method, the working, and the answer, so the
    # file can be opened by someone who has not seen this script.
    exp_path = os.path.join(RESULTS_DIR, "docking_rank_accuracy_explained_pIC50_br.csv")
    write_explained(exp_path, docked, blocks, summary, detail, n, exp_correct)
    print("[write] %s" % exp_path)

    md_path = os.path.join(RESULTS_DIR, "docking_rank_accuracy_pIC50_br.md")
    with open(md_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Br-series ranking accuracy against the docking tiers\n\n")
        f.write("Generated by `26_docking_rank_accuracy.py`. n = %d "
                "(Br-1 to Br-11; Br-12 was not docked). Nothing was re-run.\n\n" % n)
        f.write("Tiers transcribed from `docking_binding_interactions-Report.pdf`, "
                "assuming `BY-nn` is `Br-nn`.\n\n")
        f.write("## Block layout\n\n| tier | n | positions | compounds |\n|---|---|---|---|\n")
        for t in TIER_ORDER:
            lo, hi = blocks[t]
            members = ", ".join(sorted((c for c in docked if DOCKING_TIERS[c] == t),
                                       key=lambda s: int(s.split("-")[1])))
            f.write("| %s | %d | %d-%d | %s |\n" % (t, hi - lo + 1, lo, hi, members))
        f.write("\n## Result\n\n")
        f.write("| ranking | correct | n | accuracy | random ordering | "
                "P(random >= model) | reversed [diagnostic] |"
                "\n|---|---|---|---|---|---|---|\n")
        for s in summary:
            f.write("| %s | %d | %d | **%.1f%%** | %.1f%% | %.3f | %.1f%% |\n"
                    % (s["ranking"], s["correct"], s["n"], s["accuracy_pct"],
                       s["chance_pct"], s["p_random_ge_model"],
                       s["reversed_accuracy_pct"]))
        f.write("\n## Per compound\n\n")
        dd = pd.DataFrame(detail)
        for label in RANKINGS:
            f.write("\n### %s\n\n| position | compound | predicted pIC50 | "
                    "docking tier | allowed positions | verdict |\n"
                    "|---|---|---|---|---|---|\n" % label)
            for _, r in dd[dd["ranking"] == label].iterrows():
                f.write("| %d | %s | %.3f | %s | %s | %s |\n"
                        % (r["position"], r["compound"], r["predicted_pIC50"],
                           r["docking_tier"], r["allowed_positions"],
                           r["verdict"] if r["verdict"] == "correct" else "**wrong**"))
    print("[write] %s" % md_path)


if __name__ == "__main__":
    main()
