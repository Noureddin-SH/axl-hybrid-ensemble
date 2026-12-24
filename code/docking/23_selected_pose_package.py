"""
23_selected_pose_package.py  --  the deliverable: for every compound, the pose
chosen by INTERACTION quality, exported for ChimeraX, plus one master table.

  Run:  cd code/docking
        conda activate docking
        python -u 22_best_interaction_pose.py      # must run first
        python -u 23_selected_pose_package.py

WHY. On the after `22_best_interaction_pose.py`
showed that selecting a pose by interaction rather than by Vina score takes the
Br series from 0 of 12 with any key-residue contact to 9 of 12. This packages
that: the actual selected pose for every variant as a file a viewer can open,
and one CSV carrying everything a reader needs to judge each row.

WHAT IT PRODUCES, into results/selected_poses/
  <variant>_sel<N>.sdf         the SELECTED pose, bond orders restored
  <variant>_sel<N>_contacts.txt its measured contacts
  cxc/<variant>.cxc            opens receptor + selected pose, labels the bonds
  selected_poses_master.csv    one row per variant, every field below

THE MASTER TABLE JOINS FOUR SOURCES, all read-only:
  docking_novel_44.csv                 label, SMILES, descriptors, affinities
  best_interaction/by_variant.csv      the selection and its geometry
  full_profile/by_variant.csv          ALL residues, not only the three
  for_supervisors_ranking_vs_docking.csv   Dr Nafie's tier, Br series only

THE HONEST COLUMNS, and they are the point. `affinity_model1` is the compound's
docking score and the only affinity that should ever be quoted as such.
`selected_rank` says how far down Vina's list the shown pose sits, and
`affinity_cost` says what that cost. A row selected at rank 2 for 0.06 kcal/mol
is strong; one selected at rank 7 for 1.12 is weak, and both appear here so the
difference can be seen rather than averaged away.

IT DOCKS NOTHING AND OVERWRITES NOTHING. Poses already exist; this reads them.
"""
import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEL = os.environ.get("AXL_SEL_CSV", "results/best_interaction/by_variant.csv")
VARIANTS = "results/docking_novel_44.csv"
PROFILE = "results/full_profile/by_variant.csv"
HIS = os.path.join("..", "novel-compound-scoring", "results",
                   "for_supervisors_ranking_vs_docking.csv")
POSES = "results/poses"
OUTDIR = os.environ.get("AXL_SEL_OUT", "results/selected_poses")
CXCDIR = os.path.join(OUTDIR, "cxc")
RECEPTOR_PDB = "results/chimera/receptor_chainB_withH.pdb"
EXPORTER = "10_export_pose_for_chimera.py"
MASTER = os.path.join(OUTDIR, "selected_poses_master.csv")

COLS = ["label", "variant", "series", "smiles",
        "n_heavy", "n_rot", "n_poses",
        "affinity_model1", "tier_model1", "residues_model1",
        "selected_rank", "tier_selected", "residues_selected",
        "h_a", "d_a", "angle",
        "affinity_selected", "affinity_cost",
        "all_residues_any_acceptor", "halogen_only_residues",
        "his_tier", "agrees_with_his",
        "sdf", "contacts", "cxc"]


def series_of(v):
    v = v.split("_")[0]
    return "Br" if v.startswith("Br-") else ("B" if v[0] in "BS" else "f")


def cxc_for(variant, rank, sdf, note):
    rec = os.path.abspath(RECEPTOR_PDB).replace("\\", "/")
    s = os.path.abspath(sdf).replace("\\", "/")
    which = ("MODEL 1, Vina's best-scoring pose"
             if rank == 1 else
             f"MODEL {rank}, chosen for its INTERACTION, not its score")
    return f"""# {variant}: {which}.
# {note}
# The affinity to quote for this compound is MODEL 1's. See
# selected_poses_master.csv, columns affinity_model1 and affinity_cost.
open {rec}
open {s}
hide #1 atoms
cartoon #1
color #1 gray
show  #1 & #2 :<5 atoms
style #1 & #2 :<5 stick
color #1 & #2 :<5 byhetero
style #2 stick
color #2 byhetero
hbonds #1 restrict #2 reveal true log true color gold dashes 6
label #3 pseudobonds text "{{0.length:.2f}}"
view #2
lighting soft
set bgColor white
"""


def main():
    os.chdir(HERE)
    for p in (SEL, VARIANTS, PROFILE, EXPORTER, RECEPTOR_PDB):
        if not os.path.exists(p):
            sys.exit(f"STOP: {p} is missing. Run 22_best_interaction_pose.py "
                     f"and 21_full_interaction_profile.py first.")
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(CXCDIR, exist_ok=True)

    sel = {r["variant"]: r for r in csv.DictReader(open(SEL))}
    var = {r["safe"]: r for r in csv.DictReader(open(VARIANTS))}
    prof = {r["variant"]: r for r in csv.DictReader(open(PROFILE))}
    his = {}
    if os.path.exists(HIS):
        his = {r["Compound"]: r["Docking result"]
               for r in csv.DictReader(open(HIS))}

    print("=" * 70)
    print("  selected-pose package :: interaction-chosen pose for every variant")
    print("=" * 70)
    print(f"  {len(sel)} variants")

    env = dict(os.environ)
    env["AXL_POSES"] = POSES
    env["AXL_CHIMERA_OUT"] = OUTDIR

    rows, n_new, n_skip = [], 0, 0
    for v in sorted(sel):
        s = sel[v]
        rank = int(s["selected_rank"])
        suffix = "best" if rank == 1 else f"pose{rank}"
        sdf = os.path.join(OUTDIR, f"{v}_{suffix}.sdf")
        txt = os.path.join(OUTDIR, f"{v}_{suffix}_contacts.txt"
                           if rank != 1 else f"{v}_contacts.txt")
        if os.path.exists(sdf):
            n_skip += 1
        else:
            p = subprocess.run([sys.executable, EXPORTER, v, str(rank)],
                               capture_output=True, text=True, env=env)
            if not os.path.exists(sdf):
                print(f"    {v}: export FAILED")
                print("      " + (p.stdout + p.stderr).strip()[:200])
                continue
            n_new += 1

        note = (f"{s['tier_best_interaction']} via {s['residues_selected']}, "
                f"H..A {s['h_a']} A, D..A {s['d_a']} A, {s['angle']} deg, "
                f"affinity cost {s['affinity_cost']} kcal/mol")
        cxc = os.path.join(CXCDIR, f"{v}.cxc")
        with open(cxc, "w", newline="\n") as fh:
            fh.write(cxc_for(v, rank, sdf, note))

        vr = var.get(v, {})
        pr = prof.get(v, {})
        label = vr.get("label", v)
        ht = his.get(label, "")
        rows.append({
            "label": label, "variant": v, "series": series_of(v),
            "smiles": vr.get("smiles_variant", ""),
            "n_heavy": vr.get("n_heavy", ""), "n_rot": vr.get("n_rot", ""),
            "n_poses": s["n_poses"],
            "affinity_model1": s["affinity_model1"],
            "tier_model1": s["tier_model1"],
            "residues_model1": s["residues_model1"],
            "selected_rank": rank,
            "tier_selected": s["tier_best_interaction"],
            "residues_selected": s["residues_selected"],
            "h_a": s["h_a"], "d_a": s["d_a"], "angle": s["angle"],
            "affinity_selected": s["affinity_selected"],
            "affinity_cost": s["affinity_cost"],
            "all_residues_any_acceptor": pr.get("residues_default", ""),
            "halogen_only_residues": pr.get("residues_halogen_only", ""),
            "his_tier": ht,
            "agrees_with_his": ("" if not ht else
                                ("yes" if ht == s["tier_best_interaction"] else "no")),
            "sdf": sdf.replace("\\", "/"),
            "contacts": txt.replace("\\", "/"),
            "cxc": cxc.replace("\\", "/"),
        })

    with open(MASTER, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"  poses exported {n_new}, already present {n_skip}")
    print(f"  -> {MASTER}  ({len(rows)} rows, {len(COLS)} columns)")
    print(f"  -> {CXCDIR}/  ({len(rows)} viewer scripts)")

    from collections import Counter
    c = Counter(r["tier_selected"] for r in rows)
    print()
    print(f"  tiers from the selected poses: {dict(c)}")
    nr1 = sum(1 for r in rows if int(r["selected_rank"]) > 1)
    costs = sorted(float(r["affinity_cost"]) for r in rows
                   if float(r["affinity_cost"]) > 0)
    print(f"  selected below rank 1: {nr1} of {len(rows)}")
    if costs:
        print(f"  affinity cost where nonzero: median {costs[len(costs)//2]:+.3f}, "
              f"worst {costs[-1]:+.3f}")
    agree = [r for r in rows if r["agrees_with_his"]]
    print(f"  of the {len(agree)} he scored, agreement "
          f"{sum(1 for r in agree if r['agrees_with_his']=='yes')}/{len(agree)}"
          f"   (always-Moderate baseline 5/11)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
