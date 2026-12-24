"""
04_dock_novel.py  --  dock every prepared ligand variant into the validated site.

  Run:  cd code/docking
        conda activate docking
        python -u 04_dock_novel.py

WHAT IT PRODUCES
  results/poses/<safe>_out.pdbqt            up to 9 poses per ligand
  results/docking_novel_44.csv              one row per VARIANT
  results/docking_novel_44_by_compound.csv  one row per COMPOUND, 44 rows

SETTINGS ARE THE VALIDATED ONES, UNCHANGED. Same receptor pdbqt, same box
config file, and exhaustiveness 100, energy_range 3, num_modes 9, seed 42,
cpu 8. 02_redock_validate.py reproduced the crystal pose at RMSD 0.213 A with
exactly these, so nothing here is a new protocol. Do not vary cpu between the
validation and this run: Vina's parallel decomposition can perturb the search
even at a fixed seed, and holding it at one value makes the question moot.

TWO TABLES, BECAUSE 44 COMPOUNDS GIVE 46 LIGANDS. 13f and 21f each have a
stereocentre the supplied SMILES leaves unspecified, so both enantiomers are
docked (see 03_prepare_novel.py). The per-variant table is the raw record. The
per-compound table takes the BEST (most negative) affinity across a compound's
variants and names which variant won, which is the standard convention when
stereochemistry is unspecified. It is 44 rows and it is the one to quote.

CRASH SAFE AND RESUMABLE. A ligand whose pose file already exists and parses is
skipped, and the CSVs are rewritten after every ligand. Killing this run and
restarting it costs only the ligand in flight. A ligand that fails is recorded,
the run continues, and the script exits non-zero at the end with the list, so
one bad ligand cannot silently shrink the set.
"""
import csv
import hashlib
import os
import subprocess
import sys
import time

VINA = "D:/tools/vina/vina.exe"
RECEPTOR = "structures/receptor_chainB.pdbqt"
BOX = "structures/receptor_chainB.box.txt"

MANIFEST = "results/ligand_manifest_44.csv"
POSE_DIR = "results/poses"
OUT_VARIANT = "results/docking_novel_44.csv"
OUT_COMPOUND = "results/docking_novel_44_by_compound.csv"

EXHAUSTIVENESS = 100
ENERGY_RANGE = 3
NUM_MODES = 9
SEED = 42
CPU = 8

EXPECTED_COMPOUNDS = 44

VARIANT_COLS = (["label", "variant", "safe", "smiles_variant", "n_heavy",
                 "n_rot", "affinity_best"]
                + ["mode_%d" % i for i in range(1, NUM_MODES + 1)]
                + ["n_modes", "seconds", "pose_file", "error"])
COMPOUND_COLS = ["label", "n_variants", "best_variant", "affinity_best",
                 "affinity_worst_variant", "n_heavy", "n_rot", "error"]


def affinities(pdbqt_path):
    """Every pose's affinity, in Vina's own order, best first."""
    out = []
    with open(pdbqt_path) as fh:
        for line in fh:
            if line.startswith("REMARK VINA RESULT:"):
                out.append(float(line.split()[3]))
    return out


def dock_one(rec):
    """Run Vina for one variant unless its pose file is already good. Mutates
    and returns rec."""
    pose = os.path.join(POSE_DIR, rec["safe"] + "_out.pdbqt")
    rec["pose_file"] = pose

    if os.path.exists(pose) and os.path.getsize(pose) > 0 and affinities(pose):
        rec["seconds"] = "resumed"
        print("    %-28s SKIP, pose file already present" % rec["safe"])
    else:
        cmd = [VINA,
               "--receptor", RECEPTOR,
               "--ligand", rec["pdbqt"],
               "--config", BOX,
               "--exhaustiveness", str(EXHAUSTIVENESS),
               "--energy_range", str(ENERGY_RANGE),
               "--num_modes", str(NUM_MODES),
               "--seed", str(SEED),
               "--cpu", str(CPU),
               "--out", pose]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        except subprocess.TimeoutExpired:
            rec["error"] = "vina timed out after 3600 s"
            print("    %-28s TIMEOUT" % rec["safe"])
            return rec
        dt = time.time() - t0
        rec["seconds"] = "%.1f" % dt
        if p.returncode != 0:
            rec["error"] = "vina exited %d: %s" % (p.returncode,
                                                   (p.stderr or "").strip()[:200])
            print("    %-28s FAILED rc=%d" % (rec["safe"], p.returncode))
            return rec

    aff = affinities(pose)
    if not aff:
        rec["error"] = "no VINA RESULT remark in the pose file"
        print("    %-28s FAILED, empty result" % rec["safe"])
        return rec

    rec["affinity_best"] = "%.3f" % aff[0]
    rec["n_modes"] = len(aff)
    for i, a in enumerate(aff[:NUM_MODES], start=1):
        rec["mode_%d" % i] = "%.3f" % a
    if rec["seconds"] != "resumed":
        print("    %-28s %8s kcal/mol   %6s s   %d modes"
              % (rec["safe"], rec["affinity_best"], rec["seconds"], len(aff)))
    return rec


def write_variant_table(recs):
    with open(OUT_VARIANT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=VARIANT_COLS, extrasaction="ignore")
        w.writeheader()
        for r in recs:
            w.writerow(r)


def write_compound_table(recs):
    """Best affinity per compound, across its variants."""
    order, groups = [], {}
    for r in recs:
        if r["label"] not in groups:
            groups[r["label"]] = []
            order.append(r["label"])
        groups[r["label"]].append(r)

    rows = []
    for label in order:
        g = groups[label]
        scored = [r for r in g if r.get("affinity_best")]
        row = {"label": label, "n_variants": len(g), "n_heavy": g[0]["n_heavy"],
               "n_rot": g[0]["n_rot"], "best_variant": "", "affinity_best": "",
               "affinity_worst_variant": "", "error": ""}
        if not scored:
            row["error"] = "; ".join(r["error"] for r in g if r["error"]) or "not docked"
        else:
            by_aff = sorted(scored, key=lambda r: float(r["affinity_best"]))
            row["best_variant"] = by_aff[0]["variant"]
            row["affinity_best"] = by_aff[0]["affinity_best"]
            # The descriptors come from the WINNING variant, not from g[0].
            # Tidied after the audit; it changes no value here,
            # because the only multi-variant compounds are 13f and 21f and
            # their variants are enantiomers, which share both descriptors
            # exactly. It is correct rather than accidentally correct.
            row["n_heavy"] = by_aff[0]["n_heavy"]
            row["n_rot"] = by_aff[0]["n_rot"]
            if len(by_aff) > 1:
                row["affinity_worst_variant"] = by_aff[-1]["affinity_best"]
            missing = [r for r in g if not r.get("affinity_best")]
            if missing:
                row["error"] = "%d of %d variants failed" % (len(missing), len(g))
        rows.append(row)

    with open(OUT_COMPOUND, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COMPOUND_COLS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    return rows


def settings_signature():
    """Every value that determines a pose, as text.

    ADDED after the pipeline audit. This script skips any ligand
    whose pose file already parses, and until now a pose file recorded NOTHING
    about the settings that produced it, so changing the box or the
    exhaustiveness and rerunning into the same POSE_DIR would have silently
    kept the old poses and mixed two protocols in one table. Same class as
    traps 2 and 6. See PROTOCOL.md, "AUDIT OF THE CHAIN B
    PIPELINE".
    """
    md5 = hashlib.md5(open(RECEPTOR, "rb").read()).hexdigest()
    lines = ["receptor        %s" % RECEPTOR,
             "receptor md5    %s" % md5,
             "box             %s" % BOX,
             "exhaustiveness  %d" % EXHAUSTIVENESS,
             "energy_range    %d" % ENERGY_RANGE,
             "num_modes       %d" % NUM_MODES,
             "seed            %d" % SEED,
             "cpu             %d" % CPU]
    for line in open(BOX):
        if line.strip():
            lines.append("box: %s" % line.strip())
    return "".join(l + "\n" for l in lines)


def check_signature():
    """Stop rather than reuse poses that a different protocol produced."""
    path = os.path.join(POSE_DIR, "_SETTINGS.txt")
    now = settings_signature()
    if not os.path.exists(path):
        with open(path, "w", newline="") as fh:
            fh.write(now)
        print("  signature: none found, stamped the current settings into %s"
              % path)
        return
    was = open(path).read()
    if was.splitlines() == now.splitlines():
        print("  signature: matches %s, the poses on disk are reusable" % path)
        return
    differs = [l for l in now.splitlines() if l not in was.splitlines()]
    sys.exit("STOP: %s records different settings from the ones set in this "
             "script, so the poses in %s came from another protocol and must "
             "not be mixed with new ones.\n"
             "  what is different now: %s\n"
             "  Either restore the settings, or point POSE_DIR at a new "
             "directory."
             % (path, POSE_DIR, "; ".join(differs) or "see the file"))


def main():
    for p in (VINA, RECEPTOR, BOX, MANIFEST):
        if not os.path.exists(p):
            sys.exit("STOP: %s is missing" % p)
    os.makedirs(POSE_DIR, exist_ok=True)
    check_signature()

    with open(MANIFEST, encoding="utf-8", newline="") as fh:
        recs = list(csv.DictReader(fh))
    labels = set(r["label"] for r in recs)
    print("  manifest: %d variants of %d compounds" % (len(recs), len(labels)))
    if len(labels) != EXPECTED_COMPOUNDS:
        sys.exit("STOP: manifest covers %d compounds, expected %d. Rerun "
                 "03_prepare_novel.py." % (len(labels), EXPECTED_COMPOUNDS))
    for r in recs:
        if not r["pdbqt"] or not os.path.exists(r["pdbqt"]):
            sys.exit("STOP: %s has no pdbqt on disk. Rerun 03_prepare_novel.py."
                     % r["label"])
        r.setdefault("error", "")
        r["error"] = ""

    print("  settings: exhaustiveness %d, energy_range %d, num_modes %d, "
          "seed %d, cpu %d" % (EXHAUSTIVENESS, ENERGY_RANGE, NUM_MODES, SEED, CPU))
    print("  receptor: %s   box: %s" % (RECEPTOR, BOX))
    print("  docking %d ligands" % len(recs))

    t0 = time.time()
    for i, r in enumerate(recs, start=1):
        print("  [%2d/%2d]" % (i, len(recs)), end=" ")
        dock_one(r)
        write_variant_table(recs)
        write_compound_table(recs)
    total = time.time() - t0

    rows = write_compound_table(recs)
    done = [r for r in recs if r.get("affinity_best")]
    failed = [r for r in recs if r["error"]]
    timed = [float(r["seconds"]) for r in recs
             if r.get("seconds") and r["seconds"] != "resumed"]

    print("\n  docked                             %5d of %d variants"
          % (len(done), len(recs)))
    print("  wall time                          %5.1f min" % (total / 60.0))
    if timed:
        print("  per ligand                         %5.1f s mean, %.1f min total "
              "of vina time" % (sum(timed) / len(timed), sum(timed) / 60.0))
    print("    -> %s" % OUT_VARIANT)
    print("    -> %s  (%d compounds)" % (OUT_COMPOUND, len(rows)))

    scored = [r for r in rows if r["affinity_best"]]
    if scored:
        rank = sorted(scored, key=lambda r: float(r["affinity_best"]))
        print("\n  strongest predicted binders, most negative first:")
        for r in rank[:10]:
            print("    %-24s %8s kcal/mol" % (r["label"], r["affinity_best"]))
        print("  weakest:")
        for r in rank[-3:]:
            print("    %-24s %8s kcal/mol" % (r["label"], r["affinity_best"]))
        print("\n  NOTE: these are Vina scores and nothing here establishes that "
              "they rank\n  this chemotype correctly. The control set from the "
              "3,797 master is the\n  validation that does, and it has not been "
              "run.")

    pairs = [r for r in rows if r["n_variants"] > 1 and r["affinity_worst_variant"]]
    if pairs:
        print("\n  enantiomer pairs, best against the other isomer:")
        for r in pairs:
            print("    %-24s %8s (%s) vs %8s" % (r["label"], r["affinity_best"],
                                                 r["best_variant"],
                                                 r["affinity_worst_variant"]))

    if failed:
        print("\n  FAILED, %d variants:" % len(failed))
        for r in failed:
            print("    %-28s %s" % (r["safe"], r["error"]))
        return 1
    print("\n  ALL %d VARIANTS DOCKED" % len(recs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
