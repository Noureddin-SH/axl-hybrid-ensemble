"""
11_exhaustiveness_probe.py  --  does our exhaustiveness of 100 matter on the
compounds that matter, or only on the easy redock?

THE QUESTION. `02_redock_validate.py` measured exhaustiveness 32 against 100 on
the crystal ligand and found 0.002 A of pose movement and 0.008 kcal/mol of
score. That is the easiest possible case: a deep, known well. the chemistry
co-author's own tooling (`professor-files/vina_1`, arrived) hard-codes
`--exhaustiveness 10`, so the setting became worth testing on the Br series,
which carries five rotatable bonds and no known answer.

WHAT THIS IS NOT. It is NOT an attempt to reproduce his tiers by tuning. That
question is closed: `06_replication_sweep.py` searched 432 cells to p = 0.37 and
`07_chain_sweep.py` 16 cells to p = 0.51, and adding another axis would make a
replication claim weaker rather than stronger. This asks one pre-specified
question about OUR protocol's robustness and reports the answer whichever way it
falls. The tier column is printed because it is free; it does not license a
replication claim.

WHAT IS HELD FIXED. Receptor, box, seed, energy_range, num_modes and the
interaction criteria are the reported run's. `--exhaustiveness` is the only
change, 100 -> 10. `05_interactions.py` is IMPORTED, not copied, and the tier is
computed by its own `residues_for` logic reproduced here against its own
constants, so the pre-registered definition cannot drift.

NOTHING IS OVERWRITTEN. Poses go to results/poses_exh10/, the summary to
results/exhaustiveness_probe.txt, and the script stops if either exists.

Run:  conda activate docking && python 11_exhaustiveness_probe.py
"""
import importlib.util
import os
import statistics as st
import subprocess
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))

VINA = "D:/tools/vina/vina.exe"
RECEPTOR_PDBQT = os.path.join(HERE, "structures", "receptor_chainB.pdbqt")
BOX = os.path.join(HERE, "structures", "receptor_chainB.box.txt")
LIGANDS = os.path.join(HERE, "ligands")
POSE_DIR_100 = os.path.join(HERE, "results", "poses")
POSE_DIR_10 = os.path.join(HERE, "results", "poses_exh10")
OUT = os.path.join(HERE, "results", "exhaustiveness_probe.txt")

# Identical to 04_dock_novel.py except EXHAUSTIVENESS.
EXHAUSTIVENESS = 10
ENERGY_RANGE = 3
NUM_MODES = 9
SEED = 42
CPU = 8

BR = [f"Br-{i}" for i in range(1, 13)]


def load_module(fname, name):
    spec = importlib.util.spec_from_file_location(name,
                                                  os.path.join(HERE, fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def affinities(path):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        if line.startswith("REMARK VINA RESULT"):
            out.append(float(line.split()[3]))
    return out


def dock(label):
    pose = os.path.join(POSE_DIR_10, f"{label}_out.pdbqt")
    lig = os.path.join(LIGANDS, f"{label}.pdbqt")
    if not os.path.exists(lig):
        return None, 0.0
    cmd = [VINA, "--receptor", RECEPTOR_PDBQT, "--ligand", lig,
           "--config", BOX, "--exhaustiveness", str(EXHAUSTIVENESS),
           "--energy_range", str(ENERGY_RANGE), "--num_modes", str(NUM_MODES),
           "--seed", str(SEED), "--cpu", str(CPU), "--out", pose]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if p.returncode != 0:
        return None, 0.0
    return pose, time.time() - t0


def main():
    for p in (OUT, POSE_DIR_10):
        if os.path.exists(p):
            sys.exit(f"  STOP: {p} exists and this script never overwrites.")
    for p in (VINA, RECEPTOR_PDBQT, BOX, POSE_DIR_100):
        if not os.path.exists(p):
            sys.exit(f"  STOP: {p} not found")
    os.makedirs(POSE_DIR_10)

    I = load_module("05_interactions.py", "interactions_mod")
    print(f"  criteria from 05_interactions.py: H...A {I.H_A_MAX}, "
          f"D...A {I.DA_MAX}, angle {I.ANGLE_MIN}, "
          f"acceptors {sorted(I.ACCEPTORS)}, chain {I.CHAIN}")
    print(f"  exhaustiveness {EXHAUSTIVENESS}, against the reported 100; "
          f"seed {SEED}, energy_range {ENERGY_RANGE}, num_modes {NUM_MODES}")

    # the receptor side, exactly as 05_interactions.py builds it
    rec = I.read_pdbqt(RECEPTOR_PDBQT)
    key_atoms = defaultdict(list)
    for a in rec:
        if a["chain"] == I.CHAIN and a["resnum"] in I.KEY:
            key_atoms[I.KEY[a["resnum"]]].append(a)
    rec_pairs = {nm: I.attach_hydrogens(v) for nm, v in key_atoms.items()}
    rec_acc = {nm: [a for a in v if a["type"] in I.ACCEPTORS]
               for nm, v in key_atoms.items()}

    def residues_for(model):
        lp = I.attach_hydrogens(model)
        lacc = [a for a in model if a["type"] in I.ACCEPTORS]
        found = set()
        for nm in I.KEY.values():
            if I.hbonds(lp, rec_acc[nm]) + I.hbonds(rec_pairs[nm], lacc):
                found.add(nm)
        return found

    def tier(path):
        models = I.read_pdbqt(path, models=True)
        if not models:
            return "n/a"
        return I.tier_of(residues_for(models[0]))

    print("")
    rows = []
    for label in BR:
        pose, secs = dock(label)
        if pose is None:
            print(f"    {label:7s} FAILED")
            continue
        old = os.path.join(POSE_DIR_100, f"{label}_out.pdbqt")
        a10, a100 = affinities(pose), affinities(old)
        r = dict(label=label, a10=a10[0] if a10 else None,
                 a100=a100[0] if a100 else None,
                 n10=len(a10), n100=len(a100),
                 t10=tier(pose), t100=tier(old), secs=secs)
        rows.append(r)
        print(f"    {label:7s} exh10 {r['a10']:7.3f}  exh100 {r['a100']:7.3f}"
              f"  delta {r['a10'] - r['a100']:+6.3f}"
              f"   tier {r['t10']:8s} vs {r['t100']:8s}"
              f"{'  CHANGED' if r['t10'] != r['t100'] else ''}"
              f"   {secs:5.1f} s")

    ok = [r for r in rows if r["a10"] is not None and r["a100"] is not None]
    if not ok:
        sys.exit("  STOP: nothing docked")
    d = [r["a10"] - r["a100"] for r in ok]
    changed = [r for r in ok if r["t10"] != r["t100"]]

    lines = ["exhaustiveness probe, the 12 Br compounds",
             "=" * 66,
             "exhaustiveness 10 against the reported 100; everything else",
             f"identical. receptor {os.path.relpath(RECEPTOR_PDBQT, HERE)}, "
             f"seed {SEED}.",
             "",
             f"{'compound':>9}{'exh 10':>9}{'exh 100':>9}{'delta':>8}"
             f"{'modes':>7}{'tier exh10':>13}{'tier exh100':>13}"]
    for r in ok:
        lines.append(f"{r['label']:>9}{r['a10']:9.3f}{r['a100']:9.3f}"
                     f"{r['a10'] - r['a100']:+8.3f}"
                     f"{r['n10']:4d}/{r['n100']:<2d}"
                     f"{r['t10']:>13}{r['t100']:>13}")
    lines += ["",
              f"n = {len(ok)}",
              f"mean delta                {st.mean(d):+.3f} kcal/mol",
              f"mean |delta|              "
              f"{st.mean([abs(x) for x in d]):.3f}",
              f"max  |delta|              {max(abs(x) for x in d):.3f}",
              f"worse at exh 10           {sum(1 for x in d if x > 0)} of "
              f"{len(ok)}",
              f"tier changed              {len(changed)} of {len(ok)}"
              + (f"  ({', '.join(r['label'] for r in changed)})"
                 if changed else ""),
              f"total wall time           {sum(r['secs'] for r in ok):.0f} s",
              "",
              "HOW TO READ THE DELTA. A positive delta means exhaustiveness 10",
              "returned a WORSE (less negative) score, i.e. it missed the",
              "minimum the 100 search found. Exhaustiveness does not change the",
              "scoring function, only how reliably the search finds its",
              "minimum, so a delta is a search failure and not a different",
              "estimate of binding.",
              "",
              "THIS PROBE DOES NOT LICENSE ANY CLAIM ABOUT REPRODUCING",
              "DR NAFIE'S TIERS. See the docstring."]
    open(OUT, "w", newline="\n").write("\n".join(lines) + "\n")
    print("")
    print(f"  mean |delta| {st.mean([abs(x) for x in d]):.3f} kcal/mol, "
          f"max {max(abs(x) for x in d):.3f}; tier changed on "
          f"{len(changed)} of {len(ok)}")
    print(f"  wrote {os.path.relpath(OUT, HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
