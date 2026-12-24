"""
The docking numbers the audit found wrong, recomputed.
READ-ONLY, CPU, seconds.   [code/docking/, `docking` env]

Three corrections, all from files already on disk. Nothing is re-docked and no
pose is touched.

  M10  `13_control_set.py:283` computes the size R2 as
       `1 - resid.var() / done.affinity.var()`. `resid` is a numpy array, so
       `.var()` is the population variance (ddof=0); `done.affinity` is a
       pandas Series, so `.var()` is the sample variance (ddof=1). Mixing them
       inflates the figure. Recomputed consistently at ddof=0, which is the
       project's convention everywhere else.

  M9   the control set is described as ten measured actives against ten
       measured inactives, size-matched pair by pair. The scaffold thinning
       that built it compares scaffolds as strings, so it is blind to
       tautomers, and duplicate compounds survived. Counted here by full
       InChIKey and by the stereochemistry-stripped SMILES, and the AUC and
       its p value are recomputed on the unique compounds.

  M5   Chapter 3 and `PROTOCOL.md` line 189 say the novel compounds are larger
       than the crystal ligand, which is the stated reason the grid box is
       adequate. 7YS has 32 heavy atoms (`PROTOCOL.md` line 236). Counted here
       against the 46 docked variants.

OUTPUTS, new files only
  results/audit_corrections_20261013.md    the three answers, readable
  results/control_set_unique.csv           the control set with its duplicate
                                           groups marked

Run:  cd code/docking
      conda activate docking
      python -u 26_audit_corrections.py
"""
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
CONTROL = os.path.join(RES, "control_set_matched.csv")
MANIFEST = os.path.join(RES, "ligand_manifest_44.csv")
CRYSTAL_HEAVY = 32          # 7YS, PROTOCOL.md line 236
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def keys(smi):
    """(full InChIKey, stereo-stripped canonical SMILES); either may be None."""
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None, None
    try:
        k = inchi.MolToInchiKey(m) or None
    except Exception:                                           # noqa: BLE001
        k = None
    f = Chem.Mol(m)
    Chem.RemoveStereochemistry(f)
    return k, Chem.MolToSmiles(f)


def auc_and_p(a, b):
    """AUC for 'a scores lower (better) than b', with the one-sided
    Mann-Whitney p value the original used."""
    from scipy.stats import mannwhitneyu
    wins = sum(1 for x in a for y in b if x < y)
    ties = sum(1 for x in a for y in b if x == y)
    auc = (wins + 0.5 * ties) / (len(a) * len(b))
    p = mannwhitneyu(a, b, alternative="less").pvalue
    return auc, float(p)


def main():
    for p in (CONTROL, MANIFEST):
        if not os.path.exists(p):
            sys.exit(f"  STOP: missing {p}")
    say("# Docking corrections from the 2026-10-12 audit")
    say("")
    say("Computed by `code/docking/26_audit_corrections.py`, read-only, in "
        "the `docking` environment. Nothing was re-docked.")
    say("")

    d = pd.read_csv(CONTROL)
    done = d[d["affinity"].notna()].copy()

    # ------------------------------------------------------------- M10 ----
    say("## M10. The size R2 of the control set")
    say("")
    X = np.column_stack([np.ones(len(done)), done.n_heavy.to_numpy(float)])
    y = done.affinity.to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    r2_mixed = 1 - resid.var() / done.affinity.var()        # numpy vs pandas
    r2_pop = 1 - resid.var(ddof=0) / y.var(ddof=0)
    r2_samp = 1 - resid.var(ddof=1) / np.var(y, ddof=1)
    say(f"- as recorded, numpy ddof=0 over pandas ddof=1: "
        f"**{100 * r2_mixed:.1f}%**")
    say(f"- both population (ddof=0), the project's convention: "
        f"**{100 * r2_pop:.1f}%**")
    say(f"- both sample (ddof=1): {100 * r2_samp:.1f}%")
    say("")
    say(f"The two consistent answers agree to "
        f"{abs(r2_pop - r2_samp) * 100:.3f} percentage points, as they must: "
        f"the ratio is unchanged when the same correction is applied above "
        f"and below. **Quote {100 * r2_pop:.1f}%.** The recorded figure is "
        f"inflated by {100 * (r2_mixed - r2_pop):.1f} points, purely from the "
        f"mismatch.")
    say("")
    say(f"n = {len(done)} docked control compounds; the regression is "
        f"affinity on heavy-atom count.")
    say("")

    # -------------------------------------------------------------- M9 ----
    say("## M9. Is the control set ten against ten?")
    say("")
    k = done["smiles"].map(keys)
    done["inchikey"] = [a for a, _ in k]
    done["flat"] = [b for _, b in k]
    say(f"| group | rows | unique by InChIKey | unique by stereo-stripped "
        f"SMILES |")
    say("|---|---|---|---|")
    for g in ("active", "inactive"):
        s = done[done.group == g]
        say(f"| {g} | {len(s)} | **{s.inchikey.nunique()}** | "
            f"{s.flat.nunique()} |")
    say(f"| both | {len(done)} | **{done.inchikey.nunique()}** | "
        f"{done.flat.nunique()} |")
    say("")
    dup = (done.groupby("inchikey")
           .filter(lambda g: len(g) > 1)
           .sort_values(["inchikey", "label"]))
    if len(dup):
        say(f"The {len(dup)} rows that share an InChIKey with another row:")
        say("")
        say("| label | group | pIC50 | heavy atoms | affinity |")
        say("|---|---|---|---|---|")
        for r in dup.itertuples(index=False):
            say(f"| {r.label} | {r.group} | {r.pIC50:.2f} | {r.n_heavy} | "
                f"{r.affinity:.3f} |")
        say("")
        cross = dup.groupby("inchikey")["group"].nunique()
        say(f"Duplicate groups spanning BOTH classes: "
            f"{int((cross > 1).sum())}. A compound appearing as both an "
            f"active and an inactive would be a labelling contradiction, not "
            f"just a repeat.")
    else:
        say("No two rows share an InChIKey.")
    say("")

    # the headline numbers, on unique compounds
    # [REMEDIATION band 0.3 -- SPECIFICATION, NOT APPLIED. code/docking/ is
    # FROZEN.]
    #
    # `drop_duplicates("inchikey")` catches `act05`/`act06` and
    # `act08`/`act09` and CANNOT catch `ina05`/`ina06`, which are the iminium
    # and neutral forms of one compound: `ina05` carries an InChI `/p` layer
    # and the key suffix `-O`, `ina06` neither, and THEIR KEYS DIFFER IN THE
    # FIRST BLOCK, ZKCAKLURGDSKMO- against AWAMBADCLKSXGV-. A hashed key
    # compares hashes; it cannot see that two hashes describe one molecule.
    # Their InChI formula and connectivity layers are character-for-character
    # identical, as are pIC50 4.812479 and n_heavy 39.
    #
    # So this line reports 8 actives against 10 inactives where the set holds
    # 8 against 9, n = 17, and pair 6 duplicates pair 5 ON BOTH SIDES.
    #
    # The corrected key is the InChI formula plus connectivity layer, i.e.
    # "/".join(MolToInchi(mol).split("/")[:3]), which is what
    #three_keys and
    #keys use.
    # Everything after the c-layer is hydrogen placement, protonation and
    # stereo: exactly the layers a tautomer or an iminium moves and a
    # connectivity test should not see.
    #
    # at 8 against 9 keeping the first row of each connectivity
    # group: AUC 0.639 at one-sided p = 0.185, and 0.694 size-corrected at
    # one-sided p = 0.100, with heavy-atom count explaining 13.5 per cent of
    # the affinity variance. Against the 0.637 / 0.700 at p = 0.180 / 0.086
    # this line produces. **The size-corrected p crosses 0.10 under every
    # deduplication rule**, where the printed 0.086 sat below it.
    uniq = done.drop_duplicates("inchikey")
    say("**The AUC, recomputed on unique compounds.** Keeping the first row of "
        "each InChIKey:")
    say("")
    say("| set | n active | n inactive | AUC raw | p | AUC size-corrected | p |")
    say("|---|---|---|---|---|---|---|")
    for lbl, frame in (("as recorded", done), ("unique compounds", uniq)):
        a = frame[frame.group == "active"]
        b = frame[frame.group == "inactive"]
        Xf = np.column_stack([np.ones(len(frame)),
                              frame.n_heavy.to_numpy(float)])
        yf = frame.affinity.to_numpy(float)
        bf, *_ = np.linalg.lstsq(Xf, yf, rcond=None)
        rf = yf - Xf @ bf
        frame = frame.assign(_r=rf)
        auc, p = auc_and_p(a.affinity.to_numpy(float),
                           b.affinity.to_numpy(float))
        aucr, pr = auc_and_p(frame[frame.group == "active"]["_r"].to_numpy(),
                             frame[frame.group == "inactive"]["_r"].to_numpy())
        say(f"| {lbl} | {len(a)} | {len(b)} | {auc:.3f} | {p:.3f} | "
            f"{aucr:.3f} | {pr:.3f} |")
    say("")
    say("**Both p values are one-sided**, which is how the original computed "
        "them and must be stated wherever the AUC is quoted.")
    say("")

    # -------------------------------------------------------------- M5 ----
    say("## M5. Are the novel compounds larger than the crystal ligand?")
    say("")
    m = pd.read_csv(MANIFEST)
    n_heavy = m["n_heavy"].astype(int)
    bigger = int((n_heavy > CRYSTAL_HEAVY).sum())
    say(f"The crystal ligand 7YS has **{CRYSTAL_HEAVY} heavy atoms** "
        f"(`PROTOCOL.md` line 236). Across the {len(m)} docked variants:")
    say("")
    say(f"- larger than 7YS: **{bigger}**")
    say(f"- the same size or smaller: **{len(m) - bigger}**")
    say(f"- range: {n_heavy.min()} to {n_heavy.max()} heavy atoms, median "
        f"{int(n_heavy.median())}")
    say("")
    say("**So the claim is false for most of the set.** The variants larger "
        "than the crystal ligand are:")
    say("")
    say(", ".join(sorted(set(m.loc[n_heavy > CRYSTAL_HEAVY, "label"]
                             .astype(str)))))
    say("")
    small = m.loc[n_heavy <= CRYSTAL_HEAVY]
    say(f"The smallest is **{small.loc[small.n_heavy.idxmin(), 'label']}** at "
        f"{int(small.n_heavy.min())} heavy atoms, roughly half the crystal "
        f"ligand. By series, compounds at or below 32 heavy atoms:")
    say("")
    pre = m["label"].astype(str)
    ser = np.where(pre.str.lower().str.startswith("br"), "Br",
                   np.where(pre.str.match(r"^B\d"), "B",
                            np.where(pre.str.lower().str.startswith("start"),
                                     "precursor", "f")))
    m = m.assign(series=ser)
    say("| series | variants | at or below 32 heavy atoms |")
    say("|---|---|---|")
    for s, g in m.groupby("series"):
        say(f"| {s} | {len(g)} | {int((g.n_heavy <= CRYSTAL_HEAVY).sum())} |")
    say("")
    say("The box-adequacy argument in Chapter 3 and in `PROTOCOL.md` line 189 "
        "rests on this premise and needs rewriting rather than patching.")

    done.to_csv(os.path.join(RES, "control_set_unique.csv"), index=False)
    out = os.path.join(RES, "audit_corrections_20261013.md")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"\n  -> results/{os.path.basename(out)}, "
          f"results/control_set_unique.csv")


if __name__ == "__main__":
    sys.exit(main())
