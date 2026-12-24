"""
One table comparing every arm run.

WHY. Eight arms were run in one day, each writing its own tagged sweep file.
Comparing them by opening eight CSVs invites transcription errors, and the
day already produced three claims that were false because someone read a
number rather than computed it.

This reads whatever exists, skips whatever does not, and prints one table plus
the two comparisons that actually decide anything: performance against the
historical bar, and the one-factor deltas between arms that differ by exactly
one thing.

IT NEVER FABRICATES A MISSING ARM. An arm whose file is absent is listed as
not yet run, never interpolated or inferred.

Run:  conda activate drug_discovery && python 21_all_arms.py
"""
import os
import sys

import numpy as np
import pandas as pd

import pf_config as C

BAR_RHO, BAR_RMSE = 0.3955, 0.9652
ARCH = os.path.join(C.RESULTS_DIR, "archive_2026-09-21_alltypes_3320")

# label -> (file, what differs from the arm before it)
ARMS = [
    ("previous build (169k enc, 3,320 master)",
     os.path.join(ARCH, "blend_sweep.csv"), "the starting point"),
    ("control: 169k encoder, 3,797 master",
     os.path.join(C.RESULTS_DIR, "blend_sweep_ctrl169k.csv"),
     "+477 AXL compounds"),
    ("main run: pIC50 encoder, 3,797 master",
     os.path.join(C.RESULTS_DIR, "blend_sweep.csv"),
     "encoder 169k -> 262k pIC50"),
    ("potency-weighted objective",
     os.path.join(C.RESULTS_DIR, "blend_sweep_wupper.csv"),
     "objective reweighted by potency"),
    ("+ pairwise ranking loss",
     os.path.join(C.RESULTS_DIR, "blend_sweep_rank.csv"),
     "graph branch also optimizes ordering"),
    ("larger encoder 384/8/4",
     os.path.join(C.RESULTS_DIR, "blend_sweep_big.csv"),
     "encoder capacity 1.2M -> 3.0M"),
    ("fixed target conditioning",
     os.path.join(C.RESULTS_DIR, "blend_sweep_cond.csv"),
     "embedding lr x20, no weight decay"),
    ("TAM-expanded master (5,365)",
     os.path.join(C.RESULTS_DIR, "blend_sweep_tam.csv"),
     "+1,568 MERTK/TYRO3 compounds"),
    # ---- the queue. Every one of these varies ONE thing against
    # the 384/8/4 potency-weighted arm, which is the best measured
    # configuration and is named as their control in BASE below.
    ("D: warm-started XGBoost in ensemble",
     os.path.join(C.RESULTS_DIR, "blend_sweep_warm.csv"),
     "tabular branch continues from the pan-kinase base model"),
    ("A1: encoder 512/8/4",
     os.path.join(C.RESULTS_DIR, "blend_sweep_xl.csv"),
     "encoder wider, 384 -> 512 hidden"),
    ("C: 384/8/4 + fixed conditioning",
     os.path.join(C.RESULTS_DIR, "blend_sweep_bigcond.csv"),
     "embedding lr x20, no weight decay, at the larger size"),
    ("B: hyperparameters re-searched at 384/8/4",
     os.path.join(C.RESULTS_DIR, "blend_sweep_384tuned.csv"),
     "lr, dropout, weight decay searched where they are used"),
    ("A2: encoder 384/8/5",
     os.path.join(C.RESULTS_DIR, "blend_sweep_deep.csv"),
     "encoder deeper, 4 -> 5 layers"),
    ("D-fix: warm start, matched feature space",
     os.path.join(C.RESULTS_DIR, "blend_sweep_warmfix.csv"),
     "the frozen trees and the new data now share one feature space"),
    ("B-rank: same search, RANKING objective",
     os.path.join(C.RESULTS_DIR, "blend_sweep_384rank.csv"),
     "the search minimizes Spearman instead of RMSE"),
    ("D-fix2: warm start, base refitted per fold",
     os.path.join(C.RESULTS_DIR, "blend_sweep_warmfix2.csv"),
     "the base model is trained inside each fit's own scaled space"),
    ("F1: wide descriptor block, concatenated raw",
     os.path.join(C.RESULTS_DIR, "blend_sweep_descwide.csv"),
     "graph head takes the curated 94 instead of the nested six"),
    ("F2: wide descriptor block, PROJECTED to 16",
     os.path.join(C.RESULTS_DIR, "blend_sweep_descproj.csv"),
     "the same wide block through a learned layer"),
    ("G1: attention-weighted pooling",
     os.path.join(C.RESULTS_DIR, "blend_sweep_attnpool.csv"),
     "gated mean beside max pooling in the graph branch"),
]

BLENDS = ["w000", "w025", "w040", "w050", "ridge", "w100"]
NICE = {"w000": "graph only", "w025": "25% tab", "w040": "40% tab",
        "w050": "50-50", "ridge": "Ridge", "w100": "tab only"}


def load(p):
    if not os.path.exists(p):
        return None
    b = pd.read_csv(p)
    return b.groupby("blend").agg(rho=("ext_Spearman", "mean"),
                                  rmse=("ext_RMSE", "mean"),
                                  bias=("ext_bias", "mean"),
                                  r2=("test_R2", "mean"))


def main():
    C.banner("all arms :: one comparison table")
    print(f"  bar to beat: Spearman {BAR_RHO} | RMSE {BAR_RMSE}\n")

    got = []
    for label, path, delta in ARMS:
        d = load(path)
        if d is None:
            print(f"  [not run] {label}")
        else:
            got.append((label, d, delta))
    print()

    # ---- the full grid, ranking -------------------------------------------
    print("=" * 100)
    print("SPEARMAN ON THE 73 PUBLISHED COMPOUNDS   (bold-equivalent: > "
          f"{BAR_RHO})")
    print("=" * 100)
    hdr = f"  {'arm':<40}" + "".join(f"{NICE[b]:>11}" for b in BLENDS)
    print(hdr)
    for label, d, _ in got:
        row = f"  {label:<40}"
        for b in BLENDS:
            v = d.rho.get(b, np.nan)
            mark = "*" if (not np.isnan(v) and v > BAR_RHO) else " "
            row += f"{v:>10.4f}{mark}"
        print(row)
    print(f"  {'':<40}" + f"{'* beats the bar':>11}")

    # ---- the full grid, error ---------------------------------------------
    print("\n" + "=" * 100)
    print(f"RMSE ON THE 73   (* = better than {BAR_RMSE})")
    print("=" * 100)
    print(hdr)
    for label, d, _ in got:
        row = f"  {label:<40}"
        for b in BLENDS:
            v = d.rmse.get(b, np.nan)
            mark = "*" if (not np.isnan(v) and v < BAR_RMSE) else " "
            row += f"{v:>10.4f}{mark}"
        print(row)

    # ---- which arms clear BOTH --------------------------------------------
    print("\n" + "=" * 100)
    print("ARMS AND BLENDS THAT CLEAR **BOTH** HALVES OF THE BAR")
    print("=" * 100)
    any_both = False
    for label, d, _ in got:
        for b in BLENDS:
            r, m = d.rho.get(b, np.nan), d.rmse.get(b, np.nan)
            if not np.isnan(r) and r > BAR_RHO and m < BAR_RMSE:
                print(f"  {label:<40} {NICE[b]:<12} rho {r:.4f}  RMSE {m:.4f}")
                any_both = True
    if not any_both:
        print("  none")

    # ---- one-factor deltas, graph-only column -----------------------------
    print("\n" + "=" * 100)
    # This compared each row with the row ABOVE it and
    # carried a prose note saying that was wrong for the later arms. The note
    # was ignored: +0.1495 was reported for the larger encoder, which is its
    # distance from the FAILED ranking-loss arm. Its real control is the
    # potency-weighted arm, and the true effect is +0.0731, about equal to the
    # AXL data expansion rather than twice it. The same error made the
    # conditioning arm look like -0.0723 when it is +0.0008. Every arm now
    # names its own control IN CODE, so the wrong comparison cannot be read.
    print("ONE-FACTOR DELTAS, graph-only blend, each against ITS OWN CONTROL")
    print("=" * 100)
    BASE = {
        "control: 169k encoder, 3,797 master":
            "previous build (169k enc, 3,320 master)",
        "main run: pIC50 encoder, 3,797 master":
            "control: 169k encoder, 3,797 master",
        "potency-weighted objective": "main run: pIC50 encoder, 3,797 master",
        "+ pairwise ranking loss": "potency-weighted objective",
        "larger encoder 384/8/4": "potency-weighted objective",
        "fixed target conditioning": "potency-weighted objective",
        "TAM-expanded master (5,365)": "potency-weighted objective",
        # The queue. All five vary one thing against the larger
        # encoder, which is the best arm measured, NOT against the row above.
        "D: warm-started XGBoost in ensemble": "larger encoder 384/8/4",
        "A1: encoder 512/8/4": "larger encoder 384/8/4",
        "C: 384/8/4 + fixed conditioning": "larger encoder 384/8/4",
        "B: hyperparameters re-searched at 384/8/4": "larger encoder 384/8/4",
        "A2: encoder 384/8/5": "larger encoder 384/8/4",
        # The fix arm's control is the COLD arm, because the question it
        # answers is "does warm-starting help once it is wired correctly".
        # Its OTHER comparison, against the broken warm start, is what the
        # mismatch cost; that one is printed separately below because this
        # table allows each arm only one control.
        "D-fix: warm start, matched feature space": "larger encoder 384/8/4",
        # The rank search's control is item B, NOT the 384/8/4 arm. The two
        # searches share the encoder, dims, master, weighting, trial budget
        # and holdout splits; the objective is the only thing that differs.
        # Compared with anything else the delta would confound the objective
        # with the re-search itself.
        "B-rank: same search, RANKING objective":
            "B: hyperparameters re-searched at 384/8/4",
        # The per-fold fix is controlled against the COLD arm, because the
        # question is whether warm-starting helps once it is wired correctly.
        # Its other comparison, against the broken-feature-space arm, is
        # printed separately below.
        "D-fix2: warm start, base refitted per fold": "larger encoder 384/8/4",
        # The descriptor-fusion pair. F1 varies the BLOCK WIDTH against the
        # incumbent with fusion held raw; F2 varies the FUSION against F1 with
        # the block held wide. Chaining them this way is the only way to
        # attribute either effect.
        "F1: wide descriptor block, concatenated raw": "larger encoder 384/8/4",
        "F2: wide descriptor block, PROJECTED to 16":
            "F1: wide descriptor block, concatenated raw",
        # One factor against the incumbent: only the pooling changes.
        "G1: attention-weighted pooling": "larger encoder 384/8/4",
    }
    vals = {label: d.rho.get("w000", np.nan) for label, d, _ in got}
    for label, d, delta in got:
        v = vals[label]
        base = BASE.get(label)
        if base is None or base not in vals:
            print(f"  {label:<40} {v:>8.4f}     (baseline)  ({delta})")
        else:
            print(f"  {label:<40} {v:>8.4f}  {v - vals[base]:+8.4f}  "
                  f"({delta}; vs {base[:26]})")
    print("\n  Each row names the arm it is compared against. The deltas are "
          "one-factor\n  comparisons and are NOT cumulative down the column.")

    # ---- the one comparison the table above cannot hold --------------------
    # Each arm gets a single control there. The warm-start pair needs two: one
    # against the cold arm (does warm-starting help) and one against the
    # broken warm start (what the feature-space mismatch cost). The second is
    # printed here rather than left for someone to compute by eye, which is
    # how the error happened.
    # The raw-desc arm was REFUSED by 23_scale_gate.py and never ran, so the
    # per-fold arm is preferred here when it exists.
    fix = ("D-fix2: warm start, base refitted per fold"
           if "D-fix2: warm start, base refitted per fold" in vals
           else "D-fix: warm start, matched feature space")
    broke = "D: warm-started XGBoost in ensemble"
    if fix in vals and broke in vals:
        # ON THE TABULAR COLUMN. This printed the
        # graph-only delta, which is meaningless for these two arms: they
        # change the TABULAR branch ONLY, so their graph-only columns are
        # replicates that differ by training noise alone. Its first run
        # printed -0.0273, and that number described GPU non-determinism,
        # not the fix. The real effect is on w100.
        gt = {label: d.rho.get("w100", np.nan) for label, d, _ in got}
        gm = {label: d.rmse.get("w100", np.nan) for label, d, _ in got}
        print("")
        print("  THE WIRING FIX ALONE, on the TABULAR branch (w100): "
              "ranking %+.4f, RMSE %+.4f"
              % (gt[fix] - gt[broke], gm[fix] - gm[broke]))
        print("    %s" % fix)
        print("    vs %s" % broke)
        print("  Both arms warm-start from the same 400 trees and differ "
              "only in whether the")
        print("  frozen trees and the continuation data share a feature "
              "space. The graph-only")
        print("  column is NOT the place to read this: neither arm "
              "touches the graph branch.")

    out = os.path.join(C.RESULTS_DIR, "all_arms_summary.csv")
    rows = []
    for label, d, _ in got:
        for b in BLENDS:
            if b in d.index:
                rows.append(dict(arm=label, blend=b, blend_name=NICE[b],
                                 spearman=round(float(d.rho[b]), 4),
                                 rmse=round(float(d.rmse[b]), 4),
                                 bias=round(float(d.bias[b]), 4),
                                 test_R2=round(float(d.r2[b]), 4),
                                 beats_rho_bar=bool(d.rho[b] > BAR_RHO),
                                 beats_rmse_bar=bool(d.rmse[b] < BAR_RMSE)))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n  wrote {os.path.basename(out)}  ({len(rows)} rows, "
          f"{len(got)} arms)")


if __name__ == "__main__":
    sys.exit(main())
