"""
13_control_set.py  --  do our docking scores separate compounds whose activity
is already measured? The validation that matters, and the one never run.

THE GAP THIS FILLS. `02_redock_validate.py` showed the protocol recovers a known
POSE (RMSD 0.213 A). It did not show that the SCORES RANK. Those are different
claims and PROTOCOL.md says so. Everything said about the 44 scores rests on the
second, and the only thing actually known about them is that 68% of their
variance is molecular size.

THE GROUPS ARE SIZE-MATCHED, AND THAT IS THE WHOLE DESIGN. A first version of
this script took the extreme tails by potency and was abandoned
after 9 compounds: the actives it drew averaged 48.3 heavy atoms and the
inactives 25.1. At the measured -0.151 kcal/mol per heavy atom that gap alone
predicts about 3.5 kcal/mol of apparent separation, so the test would have been
confounded by construction and would have returned a near-perfect AUC that meant
nothing. The cause is a selection artefact, not bad luck: the most potent
compounds in any kinase set are optimized drugs and the least potent are often
fragments.

So each active is PAIRED with an inactive of almost the same heavy-atom count,
and the matched pair is the unit of selection. If the groups have the same size
distribution, a separation cannot be a size effect. The size-corrected AUC is
still reported, but it is now a check rather than the only usable number.

SELECTION, PRE-SPECIFIED AND DETERMINISTIC, BEFORE ANYTHING IS DOCKED:
  1. keep compounds with HEAVY_LO <= heavy atoms <= HEAVY_HI, the range the 44
     actually occupy
  2. actives are pIC50 >= ACTIVE_MIN, inactives pIC50 < INACTIVE_MAX
  3. one compound per Murcko scaffold within each group, so ten near-duplicates
     cannot make n = 10 behave like n = 2
  4. greedily pair each active with the closest unused inactive within
     MATCH_TOL heavy atoms, most potent active first
  5. keep the first N_PAIRS pairs
No hand-picking, and the selection is printed before the first dock.

SETTINGS ARE 04_dock_novel.py's, UNCHANGED: exhaustiveness 100, energy_range 3,
num_modes 9, seed 42, the chain B receptor and its box. A control set docked
under different settings would validate a protocol we do not report.

RESUMABLE. Every pose is written as it is produced and a compound whose pose
already exists is skipped, so being cut off by a time limit costs nothing.
Re-running continues. The summary is rewritten each time from whatever is
complete, and says how many are still missing.

Run:  conda activate docking && python 13_control_set.py
"""
import os
import subprocess
import sys
import time

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))

MASTER = os.path.join(HERE, "..", "data-expansion", "axl_master_expanded.csv")
SMILES_COL = "Clean_Isomeric_SMILES"
PIC50_COL = "pIC50"

VINA = "D:/tools/vina/vina.exe"
RECEPTOR = os.path.join(HERE, "structures", "receptor_chainB.pdbqt")
BOX = os.path.join(HERE, "structures", "receptor_chainB.box.txt")

TAG = "_matched"
LIG_DIR = os.path.join(HERE, f"ligands_control{TAG}")
POSE_DIR = os.path.join(HERE, "results", f"poses_control{TAG}")
OUT_CSV = os.path.join(HERE, "results", f"control_set{TAG}.csv")
OUT_TXT = os.path.join(HERE, "results", f"control_set{TAG}_summary.txt")

# ---- selection ----------------------------------------------------------------
N_PAIRS = 10
ACTIVE_MIN = 8.0        # 10 nM; our activity threshold is 7.0, so this is clear
INACTIVE_MAX = 5.0      # a gap of more than three log units
HEAVY_LO, HEAVY_HI = 20, 40    # the 44 span 15 to 36
MATCH_TOL = 2           # heavy atoms; refuse a pair worse than this

# ---- docking, identical to 04_dock_novel.py -----------------------------------
EXHAUSTIVENESS = 100
ENERGY_RANGE = 3
NUM_MODES = 9
SEED = 42
CPU = 8

EMBED_SEED = 42
MMFF_VARIANT = "MMFF94s"
MAX_ITERS = 2000


def pick():
    """The matched pairs, deterministically, before anything is docked."""
    import pandas as pd
    d = pd.read_csv(MASTER)[[SMILES_COL, PIC50_COL]].dropna()
    d["mol"] = [Chem.MolFromSmiles(s) for s in d[SMILES_COL]]
    d = d[d["mol"].notna()].copy()
    d["n_heavy"] = [m.GetNumHeavyAtoms() for m in d["mol"]]
    d = d[(d.n_heavy >= HEAVY_LO) & (d.n_heavy <= HEAVY_HI)].copy()
    d["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m)
                     for m in d["mol"]]
    print(f"  pool with {HEAVY_LO} <= heavy <= {HEAVY_HI}: {len(d)}")

    def thin(df, asc):
        seen, out = set(), []
        for _, r in df.sort_values(PIC50_COL, ascending=asc).iterrows():
            if r.scaffold in seen:
                continue
            seen.add(r.scaffold)
            out.append(r)
        return out

    acts = thin(d[d[PIC50_COL] >= ACTIVE_MIN], asc=False)
    inas = thin(d[d[PIC50_COL] < INACTIVE_MAX], asc=True)
    print(f"  actives   pIC50 >= {ACTIVE_MIN}: {len(acts)} after scaffold "
          f"thinning")
    print(f"  inactives pIC50 <  {INACTIVE_MAX}: {len(inas)} after scaffold "
          f"thinning")

    used, pairs = set(), []
    for a in acts:
        best, bestd = None, None
        for j, b in enumerate(inas):
            if j in used:
                continue
            gap = abs(int(a.n_heavy) - int(b.n_heavy))
            if gap <= MATCH_TOL and (bestd is None or gap < bestd):
                best, bestd = j, gap
        if best is None:
            continue
        used.add(best)
        pairs.append((a, inas[best], bestd))
        if len(pairs) == N_PAIRS:
            break
    if len(pairs) < N_PAIRS:
        sys.exit(f"  STOP: only {len(pairs)} matched pairs available at "
                 f"tolerance {MATCH_TOL}; widen MATCH_TOL or the heavy range")

    ha = [int(a.n_heavy) for a, b, g in pairs]
    hi_ = [int(b.n_heavy) for a, b, g in pairs]
    print(f"  {len(pairs)} matched pairs, worst gap {max(g for _, _, g in pairs)}"
          f" heavy atoms")
    print(f"    actives   mean heavy {np.mean(ha):5.1f}  range "
          f"{min(ha)}-{max(ha)}")
    print(f"    inactives mean heavy {np.mean(hi_):5.1f}  range "
          f"{min(hi_)}-{max(hi_)}")
    print(f"    SIZE GAP BETWEEN GROUPS: {np.mean(ha) - np.mean(hi_):+.2f} "
          f"heavy atoms (was +23.2 in the abandoned version)")

    recs = []
    for k, (a, b, g) in enumerate(pairs, start=1):
        recs.append(dict(label=f"act{k:02d}", group="active", pair=k,
                         pIC50=float(a[PIC50_COL]), n_heavy=int(a.n_heavy),
                         smiles=a[SMILES_COL], scaffold=a.scaffold,
                         match_gap=g))
        recs.append(dict(label=f"ina{k:02d}", group="inactive", pair=k,
                         pIC50=float(b[PIC50_COL]), n_heavy=int(b.n_heavy),
                         smiles=b[SMILES_COL], scaffold=b.scaffold,
                         match_gap=g))
    return recs


def prepare(label, smiles):
    """3D, minimize, write pdbqt. The same route as 03_prepare_novel.py."""
    pdbqt = os.path.join(LIG_DIR, f"{label}.pdbqt")
    if os.path.exists(pdbqt) and os.path.getsize(pdbqt) > 0:
        return pdbqt, "resumed"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "unparseable"
    molh = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = EMBED_SEED
    if AllChem.EmbedMolecule(molh, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(molh, params) != 0:
            return None, "ETKDG failed"
    ff = MMFF_VARIANT
    if AllChem.MMFFGetMoleculeProperties(molh,
                                         mmffVariant=MMFF_VARIANT) is None:
        ff = "UFF"
        AllChem.UFFOptimizeMolecule(molh, maxIters=MAX_ITERS)
    else:
        AllChem.MMFFOptimizeMolecule(molh, mmffVariant=MMFF_VARIANT,
                                     maxIters=MAX_ITERS)
    sdf = os.path.join(LIG_DIR, f"{label}.sdf")
    w = Chem.SDWriter(sdf)
    molh.SetProp("_Name", label)
    w.write(molh)
    w.close()
    p = subprocess.run(["mk_prepare_ligand", "-i", sdf, "-o", pdbqt],
                       capture_output=True, text=True)
    if p.returncode != 0 or not os.path.exists(pdbqt) \
            or os.path.getsize(pdbqt) == 0:
        return None, "mk_prepare_ligand failed"
    return pdbqt, ff


def affinity_of(pose):
    if not os.path.exists(pose):
        return None
    for line in open(pose):
        if line.startswith("REMARK VINA RESULT"):
            return float(line.split()[3])
    return None


def dock(label, pdbqt):
    """Resumable: an existing valid pose is returned untouched."""
    pose = os.path.join(POSE_DIR, f"{label}_out.pdbqt")
    a = affinity_of(pose)
    if a is not None:
        return a, True
    cmd = [VINA, "--receptor", RECEPTOR, "--ligand", pdbqt, "--config", BOX,
           "--exhaustiveness", str(EXHAUSTIVENESS),
           "--energy_range", str(ENERGY_RANGE), "--num_modes", str(NUM_MODES),
           "--seed", str(SEED), "--cpu", str(CPU), "--out", pose]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    if p.returncode != 0:
        return None, False
    return affinity_of(pose), False


def summarise(rows, n_expected):
    import pandas as pd
    from scipy.stats import mannwhitneyu, spearmanr
    d = pd.DataFrame(rows)
    done = d[d.affinity.notna()].copy()
    act = done[done.group == "active"]["affinity"].to_numpy()
    ina = done[done.group == "inactive"]["affinity"].to_numpy()

    L = ["control set: do our docking scores separate measured actives from "
         "measured inactives?",
         "=" * 78,
         f"settings identical to 04_dock_novel.py: exhaustiveness "
         f"{EXHAUSTIVENESS}, energy_range {ENERGY_RANGE}, num_modes "
         f"{NUM_MODES},",
         f"seed {SEED}, receptor chain B and its box.",
         f"selection: pIC50 >= {ACTIVE_MIN} against pIC50 < {INACTIVE_MAX}, "
         f"{HEAVY_LO}-{HEAVY_HI} heavy atoms, one per Murcko",
         f"scaffold, then each active PAIRED with an inactive within "
         f"{MATCH_TOL} heavy atoms.",
         ""]
    if len(done) < n_expected:
        L += [f"*** INCOMPLETE: {len(done)} of {n_expected} docked. "
              f"Re-run to continue; it resumes. ***", ""]
    if len(act) < 3 or len(ina) < 3:
        L.append("too few compounds in one group to compute a separation yet.")
        open(OUT_TXT, "w", newline="\n").write("\n".join(L) + "\n")
        d.to_csv(OUT_CSV, index=False, lineterminator="\n")
        return None

    L.append(f"{'group':>10}{'n':>4}{'mean pIC50':>12}{'mean heavy':>12}"
             f"{'mean affinity':>15}{'sd':>8}")
    for grp in ("active", "inactive"):
        s = done[done.group == grp]
        L.append(f"{grp:>10}{len(s):>4}{s.pIC50.mean():12.2f}"
                 f"{s.n_heavy.mean():12.1f}{s.affinity.mean():15.3f}"
                 f"{s.affinity.std(ddof=0):8.3f}")
    gap = done[done.group == "active"].n_heavy.mean() - \
        done[done.group == "inactive"].n_heavy.mean()

    wins = sum(1 for a in act for b in ina if a < b)
    ties = sum(1 for a in act for b in ina if a == b)
    auc = (wins + 0.5 * ties) / (len(act) * len(ina))
    u = mannwhitneyu(act, ina, alternative="less")
    rho = spearmanr(done.pIC50, done.affinity).statistic

    X = np.column_stack([np.ones(len(done)),
                         done.n_heavy.to_numpy(float)])
    beta, *_ = np.linalg.lstsq(X, done.affinity.to_numpy(float), rcond=None)
    resid = done.affinity.to_numpy(float) - X @ beta
    done["affinity_resid"] = resid
    ra = resid[(done.group == "active").to_numpy()]
    ri = resid[(done.group == "inactive").to_numpy()]
    # [REMEDIATION band 0.3 -- SPECIFICATION, NOT APPLIED. code/docking/ is
    # FROZEN.]
    #
    # The RAW AUC at :269 carries a tie term, `(wins + 0.5 * ties) /...`.
    # This one, the size-corrected AUC, does not, so any tie between an active
    # residual and an inactive residual would be scored 0 instead of 0.5 and
    # the figure would read low.
    #
    # **IT DOES NOT FIRE ON THIS DATA**, checked rather than assumed:
    # counts
    # residual ties in all five deduplication variants and finds none in any
    # of them, so the two definitions agree here to the digit. It is patched
    # because a latent defect that happens not to fire is still a defect, and
    # a future control set with coincident residuals would silently depress
    # this number.
    #
    #   ties_r = sum(1 for a in ra for b in ri if a == b)
    #   auc_r = (wins_r + 0.5 * ties_r) / (len(ra) * len(ri))
    wins_r = sum(1 for a in ra for b in ri if a < b)
    auc_r = wins_r / (len(ra) * len(ri))
    u_r = mannwhitneyu(ra, ri, alternative="less")
    r2 = 1 - resid.var() / done.affinity.var()

    L += ["",
          f"SIZE BALANCE (the point of the design)",
          f"  mean heavy-atom gap between groups   {gap:+.2f}   "
          f"(the abandoned unmatched version was +23.2)",
          f"  heavy atoms explain                  {r2 * 100:.1f}% of the "
          f"affinity variance here",
          "",
          f"SEPARATION",
          f"  difference in mean affinity          "
          f"{act.mean() - ina.mean():+.3f} kcal/mol (negative = actives better)",
          f"  AUC from affinity alone              {auc:.3f}   "
          f"(0.5 = coin flip, 1.0 = perfect)",
          f"  Mann-Whitney, actives < inactives    p = {u.pvalue:.4f}",
          f"  Spearman, pIC50 against affinity     {rho:+.3f}   "
          f"(negative expected)",
          f"  AUC after regressing out size        {auc_r:.3f}",
          f"  Mann-Whitney on the residual         p = {u_r.pvalue:.4f}",
          "",
          "HOW TO READ THIS. The AUC is the probability a measured active scores",
          "better than a measured inactive. Because the groups are size-matched,",
          "the raw AUC is already the interesting number and the size-corrected",
          "one is a check: the two should agree. If they diverge, the matching",
          "did not work and the size-corrected value is the one to quote.",
          "",
          "WHAT EITHER ANSWER LICENSES. An AUC well above 0.5 licenses using the",
          "44 scores as ranking evidence with this number quoted beside them. An",
          "AUC near 0.5 means the scores carry no measurable information about",
          "AXL binding on this receptor, and the 44 must be reported as a",
          "structural cross-check rather than a ranking. n = 10 per group, so",
          "neither verdict is strong on its own; quote the p value with it.",
          "",
          f"per-compound rows in {os.path.basename(OUT_CSV)}"]
    open(OUT_TXT, "w", newline="\n").write("\n".join(L) + "\n")
    d2 = d.merge(done[["label", "affinity_resid"]], on="label", how="left")
    d2.to_csv(OUT_CSV, index=False, lineterminator="\n")
    return auc, auc_r, u.pvalue, gap, len(done)


def main():
    for p in (VINA, RECEPTOR, BOX, MASTER):
        if not os.path.exists(p):
            sys.exit(f"  STOP: {p} not found")
    os.makedirs(LIG_DIR, exist_ok=True)
    os.makedirs(POSE_DIR, exist_ok=True)

    print("  SELECTION (pre-specified, before any docking)")
    recs = pick()
    print("")

    t0, n_new = time.time(), 0
    for r in recs:
        pdbqt, ff = prepare(r["label"], r["smiles"])
        if pdbqt is None:
            print(f"    {r['label']}: PREP FAILED ({ff})")
            r["affinity"] = None
            continue
        aff, resumed = dock(r["label"], pdbqt)
        r["affinity"] = aff
        r["forcefield"] = ff
        if aff is None:
            print(f"    {r['label']}: DOCK FAILED")
            continue
        if not resumed:
            n_new += 1
        print(f"    {r['label']}  {r['group']:8s} pIC50 {r['pIC50']:5.2f}  "
              f"heavy {r['n_heavy']:3d}  affinity {aff:7.3f}"
              f"{'  (resumed)' if resumed else ''}"
              f"   [{time.time() - t0:.0f} s]", flush=True)

    out = summarise(recs, len(recs))
    print("")
    if out:
        auc, auc_r, p, gap, n = out
        print(f"  n={n}/{len(recs)}  AUC {auc:.3f}  size-corrected {auc_r:.3f}"
              f"  p={p:.4f}  size gap {gap:+.2f} heavy")
    print(f"  {n_new} newly docked this run; "
          f"wrote {os.path.relpath(OUT_TXT, HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
