"""The docking control-set AUC, on the compounds the set actually holds.

This produces the control figures the article quotes. Nothing is re-docked: it
is pandas and RDKit over the affinities already committed in
code/docking/results/control_set_matched.csv. Run it in the drug_discovery
environment; it needs no Vina. About three seconds.

The defect it corrects. The control set holds 20 docked rows but 17 compounds.
Three pairs are one compound twice, and only two of them are caught by an
InChIKey test: ina05 is the iminium form and ina06 the neutral form of the same
molecule, and their keys differ in the first block, so comparing hashes cannot
see that they describe one compound. Their InChI formula and connectivity
layers are character for character identical, as are their pIC50 and their
heavy-atom count. The set is therefore 8 actives against 9 inactives, not 8
against 10.

What it does, in order. It reproduces both earlier computations from the same
file, so the correction rests on an instrument that already agrees with what it
is correcting. It shows what each duplicate test finds: the key test two
groups, the connectivity test three. It reports the corrected figures. And it
reports the sensitivity to which twin survives, since at n = 17 that choice is
not obviously immaterial, so keeping the first row, the better-scoring row and
the worse-scoring row are all computed.

DEFINITIONS, TAKEN FROM THE FROZEN SCRIPTS AND NOT REINVENTED
-------------------------------------------------------------
  AUC               the probability a measured active scores better than a
                    measured inactive, ties counted at 0.5. Taken from
                    26_audit_corrections.py's auc_and_p. 13_control_set.py
                    omits the tie term from its size-corrected AUC; no
                    residual ties occur on this data, so the two agree, and
                    this script checks that rather than assuming it.
  p                 Mann-Whitney U, one-sided. Label it so wherever the AUC
                    is quoted.
  size-corrected    affinity regressed on heavy-atom count by least squares
                    **over the retained rows**, AUC recomputed on the
                    residuals. Refitting on the retained rows is the point: a
                    regression fitted on duplicate-inflated rows is not the
                    regression for this set.
  size R2           1 - var(resid)/var(affinity), **both ddof=0**, this
                    project's population convention. The committed summary's
                    14.7 per cent mixes numpy ddof=0 over pandas ddof=1;
                    `26_audit_corrections.py` already corrected it to 10.2 on
                    n = 20.

No model metric depends on this. The control set asks only whether the docking
scores rank, and the answer is unchanged by the correction: the separation is
better than chance, weak, and not significant.

  Reads: code/docking/results/control_set_matched.csv, read-only
  Writes: results/control_auc_unique.csv and results/control_auc_unique.md
"""
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
from scipy.stats import mannwhitneyu

import config as C

RDLogger.DisableLog("rdApp.*")

SRC = C.frozen("docking", "results", "control_set_matched.csv")

# The 20 rows as docked, so a different control set cannot be scored silently.
# The file interleaves them pair by pair (act01, ina01, act02,...), which is
# the pairing order `13_control_set.py` writes; the guard is on the SET of
# labels, not on the order, because no figure here depends on row order.
EXPECT_LABELS = frozenset(
    [f"act{i:02d}" for i in range(1, 11)] + [f"ina{i:02d}" for i in range(1, 11)])

# What the two frozen computations recorded, so this script checks itself
# against both before it corrects either.
RECORDED = {
    # code/docking/results/control_set_matched_summary.txt
    "n20": dict(n_act=10, n_ina=10, auc=0.640, p=0.1537, auc_r=0.690,
                p_r=0.0810, r2_mixed=0.147),
    # code/docking/results/audit_corrections_20261013.md, the "unique
    # compounds" row
    "inchikey": dict(n_act=8, n_ina=10, auc=0.637, p=0.180, auc_r=0.700,
                     p_r=0.086),
    "r2_pop_n20": 0.102,
}


def auc_and_p(a, b):
    """P(a scores lower, i.e. better, than b), ties at 0.5, with the one-sided
    Mann-Whitney p. `code/docking/26_audit_corrections.py:73-81`."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    wins = sum(1 for x in a for y in b if x < y)
    ties = sum(1 for x in a for y in b if x == y)
    auc = (wins + 0.5 * ties) / (len(a) * len(b))
    p = float(mannwhitneyu(a, b, alternative="less").pvalue)
    return auc, p, ties


def size_residuals(frame):
    """Least squares on [1, n_heavy], fitted over the rows given."""
    X = np.column_stack([np.ones(len(frame)),
                         np.asarray(frame["n_heavy"], dtype=float)])
    y = np.asarray(frame["affinity"], dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta, y


def score(frame, label):
    """Every figure the paper quotes, on one frame."""
    a = frame[frame["group"] == "active"]
    b = frame[frame["group"] == "inactive"]
    auc, p, ties = auc_and_p(a["affinity"], b["affinity"])
    resid, y = size_residuals(frame)
    f = frame.assign(_r=resid)
    auc_r, p_r, ties_r = auc_and_p(f[f["group"] == "active"]["_r"],
                                   f[f["group"] == "inactive"]["_r"])
    r2_pop = 1.0 - float(np.var(resid, ddof=0)) / float(np.var(y, ddof=0))
    # The committed summary's own arithmetic: numpy ddof=0 over pandas ddof=1.
    r2_mixed = 1.0 - float(np.var(resid, ddof=0)) / float(
        pd.Series(y).var())
    gap = float(a["n_heavy"].mean() - b["n_heavy"].mean())
    return dict(set=label, n_active=len(a), n_inactive=len(b),
                auc_raw=round(auc, 4), p_raw_one_sided=round(p, 4),
                auc_size_corrected=round(auc_r, 4),
                p_size_corrected_one_sided=round(p_r, 4),
                size_r2_population=round(r2_pop, 4),
                size_r2_as_recorded=round(r2_mixed, 4),
                mean_heavy_gap=round(gap, 3),
                mean_affinity_active=round(float(a["affinity"].mean()), 4),
                mean_affinity_inactive=round(float(b["affinity"].mean()), 4),
                ties_raw=ties, ties_residual=ties_r)


def keys(smiles):
    """(full InChIKey, formula+connectivity layers). The second is what a
    hashed key cannot give you."""
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return None, None
    k = inchi.MolToInchiKey(m) or None
    s = inchi.MolToInchi(m) or ""
    parts = s.split("/")
    # InChI=1S / formula / c-layer. Everything after that is hydrogen
    # placement, protonation, stereo: the layers a tautomer or an iminium
    # moves and a connectivity test should not.
    conn = "/".join(parts[:3]) if len(parts) >= 3 else None
    return k, conn


def main():
    C.assert_input(SRC)
    d = pd.read_csv(SRC)
    done = d[d["affinity"].notna()].copy()
    if len(done) != 20 or set(done["label"]) != set(EXPECT_LABELS):
        raise SystemExit(
            f"  STOP: {SRC} does not hold the 20 docked control rows. "
            f"Found {len(done)}: {sorted(done['label'])[:6]}... "
            f"This script scores THAT set and nothing else.")

    kk = [keys(s) for s in done["smiles"]]
    done["inchikey"] = [a for a, _ in kk]
    done["conn"] = [b for _, b in kk]
    if done["inchikey"].isna().any() or done["conn"].isna().any():
        raise SystemExit("  STOP: RDKit failed on at least one control SMILES; "
                         "a silent drop here would change n.")

    print("\n  BAND 0.3  --  docking control set, deduplicated on connectivity")
    print("  " + "-" * 72)
    print(f"  {SRC}")
    print(f"  {len(done)} docked rows, {done['conn'].nunique()} compounds")

    # ---------------------------------------------------- what each test sees
    by_key = done.groupby("inchikey").filter(lambda g: len(g) > 1)
    by_conn = done.groupby("conn").filter(lambda g: len(g) > 1)
    print(f"\n  duplicate groups found by InChIKey      : "
          f"{by_key['inchikey'].nunique()}  "
          f"({', '.join(sorted(by_key['label']))})")
    print(f"  duplicate groups found by connectivity  : "
          f"{by_conn['conn'].nunique()}  "
          f"({', '.join(sorted(by_conn['label']))})")
    extra = sorted(set(by_conn["label"]) - set(by_key["label"]))
    print(f"  seen ONLY by connectivity               : {', '.join(extra)}")
    for _, g in by_conn.groupby("conn"):
        if set(g["label"]) & set(extra):
            print("    the pair a hashed key cannot catch:")
            for r in g.itertuples(index=False):
                print(f"      {r.label}  key {r.inchikey}  pIC50 {r.pIC50:.6f}"
                      f"  heavy {r.n_heavy}  affinity {r.affinity:+.3f}")
    ok = (by_key["inchikey"].nunique() == 2
          and by_conn["conn"].nunique() == 3
          and extra == ["ina05", "ina06"])
    print(f"  G-01 says 2, 3 and ina05/ina06: "
          f"{'match' if ok else 'MISMATCH'}")

    # --------------------------------------------------------- the three sets
    uniq_key = done.drop_duplicates("inchikey")          # what 26_ did
    uniq_conn_first = done.drop_duplicates("conn")       # the correction
    # Which twin survives: by affinity within each connectivity group.
    srt = done.sort_values("affinity")
    uniq_conn_best = srt.drop_duplicates("conn")                    # lowest
    uniq_conn_worst = srt.iloc[::-1].drop_duplicates("conn")        # highest

    rows = [
        score(done, "as docked, 20 rows"),
        score(uniq_key, "unique by InChIKey (26_audit_corrections.py)"),
        score(uniq_conn_first, "unique by connectivity, keep first"),
        score(uniq_conn_best, "unique by connectivity, keep better score"),
        score(uniq_conn_worst, "unique by connectivity, keep worse score"),
    ]

    print("\n  " + f"{'set':<46s}{'n':>7s}{'AUC':>8s}{'p':>8s}"
                   f"{'AUC_sz':>8s}{'p_sz':>8s}{'sizeR2':>8s}")
    for r in rows:
        print(f"  {r['set']:<46s}{r['n_active']:>3d}v{r['n_inactive']:<3d}"
              f"{r['auc_raw']:>8.3f}{r['p_raw_one_sided']:>8.3f}"
              f"{r['auc_size_corrected']:>8.3f}"
              f"{r['p_size_corrected_one_sided']:>8.3f}"
              f"{100 * r['size_r2_population']:>7.1f}%")

    # ------------------------------------------------- checks against record
    print("\n  Against what the frozen scripts recorded:")
    checks = []
    r20, rk = rows[0], rows[1]
    e20, ek = RECORDED["n20"], RECORDED["inchikey"]
    checks += [
        ("13_control_set, n=20 AUC raw", r20["auc_raw"], e20["auc"], 5e-4),
        ("13_control_set, n=20 p raw", r20["p_raw_one_sided"], e20["p"], 5e-5),
        ("13_control_set, n=20 AUC size-corrected", r20["auc_size_corrected"],
         e20["auc_r"], 5e-4),
        ("13_control_set, n=20 p size-corrected",
         r20["p_size_corrected_one_sided"], e20["p_r"], 5e-5),
        ("13_control_set, n=20 size R2 as recorded",
         r20["size_r2_as_recorded"], e20["r2_mixed"], 5e-4),
        ("26_audit_corrections, size R2 population",
         r20["size_r2_population"], RECORDED["r2_pop_n20"], 5e-4),
        ("26_audit_corrections, 8v10 AUC raw", rk["auc_raw"], ek["auc"], 5e-4),
        ("26_audit_corrections, 8v10 p raw", rk["p_raw_one_sided"], ek["p"],
         5e-4),
        ("26_audit_corrections, 8v10 AUC size-corrected",
         rk["auc_size_corrected"], ek["auc_r"], 5e-4),
        ("26_audit_corrections, 8v10 p size-corrected",
         rk["p_size_corrected_one_sided"], ek["p_r"], 5e-4),
    ]
    checks.append(("26_audit_corrections kept 10 inactives",
                   float(rk["n_inactive"]), 10.0, 1e-9))
    for name, got, exp, tol in checks:
        hit = abs(got - exp) < tol
        ok &= hit
        print(f"    {name:<48s} {got:>9.4f}  recorded {exp:>7.4f}  "
              f"{'match' if hit else 'MISMATCH'}")

    # No residual ties anywhere means `13_control_set.py:281`'s missing tie
    # term does not fire on this data. Said, not assumed.
    tied = [r["set"] for r in rows if r["ties_residual"]]
    print(f"\n  residual ties (where 13_control_set.py:281 would differ): "
          f"{tied if tied else 'none in any set'}")

    out = pd.DataFrame(rows)
    out.insert(0, "source_md5", C.md5(SRC))
    p_csv = C.results("control_auc_unique.csv")
    out.to_csv(p_csv, index=False, lineterminator="\n")
    print(f"\n  wrote {p_csv}")

    corr = rows[2]
    lo = min(r["auc_raw"] for r in rows[2:])
    hi = max(r["auc_raw"] for r in rows[2:])
    lo_r = min(r["auc_size_corrected"] for r in rows[2:])
    hi_r = max(r["auc_size_corrected"] for r in rows[2:])
    md = [
        "# Band 0.3: the docking control-set AUC on 8 unique actives against "
        "9 unique inactives",
        "",
        "Generated by `01_control_auc_unique.py` from "
        "`code/docking/results/control_set_matched.csv`",
        f"(md5 `{C.md5(SRC)}`). **Nothing was re-docked.** Fix-plan item 2; "
        "docking packet G-01.",
        "",
        "| set | n | AUC raw | p (one-sided) | AUC size-corrected | p "
        "(one-sided) | size R2 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['set']} | {r['n_active']} v {r['n_inactive']} | "
            f"{r['auc_raw']:.3f} | {r['p_raw_one_sided']:.3f} | "
            f"{r['auc_size_corrected']:.3f} | "
            f"{r['p_size_corrected_one_sided']:.3f} | "
            f"{100 * r['size_r2_population']:.1f}% |")
    md += [
        "",
        "**Every p is one-sided** (`mannwhitneyu(..., alternative=\"less\")`), "
        "which is how both",
        "frozen scripts computed it, and it must be labelled so wherever the "
        "AUC appears.",
        "",
        "## What to print",
        "",
        f"At 8 unique actives against 9 unique inactives, keeping the first "
        f"row of each",
        f"connectivity group as `26_audit_corrections.py` keeps the first row "
        f"of each key:",
        "",
        f"- **AUC {corr['auc_raw']:.3f}** at one-sided "
        f"**p = {corr['p_raw_one_sided']:.3f}**,",
        f"- **{corr['auc_size_corrected']:.3f}** after regressing out "
        f"heavy-atom count, at one-sided",
        f"  **p = {corr['p_size_corrected_one_sided']:.3f}**,",
        f"- heavy-atom count explains "
        f"**{100 * corr['size_r2_population']:.1f}%** of the affinity "
        f"variance on this set.",
        "",
        "The paper's **0.637 / 0.700 at p = 0.180 / 0.086** was computed on "
        "**8 against 10**,",
        "because `drop_duplicates(\"inchikey\")` cannot see that `ina05` and "
        "`ina06` are the",
        "iminium and neutral forms of one compound: their InChIKeys differ in "
        "the **first**",
        "block, while their InChI formula and connectivity layers are "
        "identical, as are their",
        "`pIC50` (4.812479) and `n_heavy` (39).",
        "",
        "## The sensitivity, and why it is reported",
        "",
        f"At n = 17 which twin survives is a real choice. Over the three rules "
        f"the raw AUC",
        f"spans **{lo:.3f} to {hi:.3f}** and the size-corrected AUC "
        f"**{lo_r:.3f} to {hi_r:.3f}**.",
        "Keeping the first row is the rule the frozen script already used and "
        "is the one to",
        "report; the span is what says how much that choice is worth.",
        "",
        "## What does not change",
        "",
        "**The reading.** The scores separate measured actives from measured "
        "inactives better",
        "than chance, weakly, and not significantly at this sample size. Every "
        "docking score",
        "stays a queue position and a structural cross-check, never a "
        "quantitative ranking",
        "(`code/docking/PROTOCOL.md`). **No reported model metric moves.**",
        "",
        "## The standing claim this amends",
        "",
        "the project notes said \"8 unique actives against 10 unique inactives\" "
        "until 2026-12-13 and",
        "now says 9. The control set is **8 against 9, n = 17**, and pair 6 "
        "duplicates pair 5",
        "**on both sides**.",
        "",
    ]
    p_md = C.results("control_auc_unique.md")
    with open(p_md, "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"  wrote {p_md}")

    if not ok:
        print("\n  AT LEAST ONE CHECK FAILED. The instrument does not "
              "reproduce what it corrects, so nothing here may be quoted.")
        return 1
    print("\n  Both frozen computations reproduce exactly. The corrected "
          "figures stand on an instrument that agrees with what it corrects.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
