#!/usr/bin/env bash
# run_docking.sh  --  the whole docking pipeline, one command.
#
# WHY THIS EXISTS. The protocol was fully specified but not fully executable:
# 01_split_structure.py produces a .pdb and a .sdf, and 02_redock_validate.py
# requires .pdbqt files and a box that NOTHING in 01 to 05 creates. Those two
# preparation commands lived only in PROTOCOL.md as text to copy by hand, so
# "run the scripts in order" did not actually work. This closes that gap.
#
#   bash run_docking.sh            run the whole pipeline
#   bash run_docking.sh --check    check prerequisites and stop
#
# BEFORE THE FIRST RUN ON A NEW MACHINE you need two files that are NOT in the
# repository, because structures/, ligands/ and results/ are all gitignored:
#
#   structures/5U6B.pdb        from https://www.rcsb.org/structure/5U6B
#   structures/7YS_ideal.sdf   the 7YS chemical component definition, from
#                              https://www.rcsb.org/ligand/7YS
#
# You also need AutoDock Vina at the path in VINA below, and the `docking`
# conda environment. NOT `drug_discovery`, which is the model-training environment.
#
# ---------------------------------------------------------------------------
# WHERE THE SETTINGS LIVE, if you need to change one. Every value
# is a named constant at the top of its file; none is buried.
#
#   chain, structure, ligand code   01_split_structure.py lines 39 to 42
#   box padding                     the mk_prepare_receptor call below
#   exhaustiveness, seed, cpu       02_redock_validate.py lines 51 to 55
#                                   04_dock_novel.py       lines 48 to 52
#   H-bond cutoffs and the tiers    05_interactions.py, COV_H / H_A_MAX /
#                                   ANGLE_MIN / DA_MAX / SWEEP
#
# To dock a DIFFERENT CHAIN without editing anything, use 07_chain_sweep.py,
# which already parameterises the chain and builds its own box per chain.
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")"

VINA="D:/tools/vina/vina.exe"
CHAIN="B"
PADDING=8

say() { echo ""; echo "=== $* ==="; }
die() { echo "STOP: $*" >&2; exit 1; }

# ---- prerequisites --------------------------------------------------------
say "checking prerequisites"
[ -f "structures/5U6B.pdb" ] || die "structures/5U6B.pdb is missing. Download it from https://www.rcsb.org/structure/5U6B"
[ -f "structures/7YS_ideal.sdf" ] || die "structures/7YS_ideal.sdf is missing. Download the 7YS component definition from https://www.rcsb.org/ligand/7YS"
[ -x "$VINA" ] || [ -f "$VINA" ] || die "vina not found at $VINA. Edit VINA at the top of this script."
command -v mk_prepare_receptor >/dev/null || die "mk_prepare_receptor not on PATH. Did you 'conda activate docking'?"
python -c "import rdkit, gemmi, meeko" 2>/dev/null || die "rdkit, gemmi or meeko missing. Did you 'conda activate docking'?"
echo "  inputs, vina, meeko and the python packages are all present"

if [ "${1:-}" = "--check" ]; then
  echo ""
  echo "  --check only, nothing was run."
  exit 0
fi

# ---- a rerun must not silently do nothing ---------------------------------
# 04 skips ligands whose poses already parse and 05 refuses to overwrite, so
# running this on a finished tree would appear to succeed while doing nothing.
if [ -d "results/poses" ] && [ -n "$(ls -A results/poses 2>/dev/null)" ]; then
  say "WARNING: results/poses already has files"
  echo "  04_dock_novel.py skips any ligand whose pose file already parses and"
  echo "  05_interactions.py refuses to overwrite its output, so this run would"
  echo "  mostly do nothing."
  echo ""
  echo "  To genuinely re-run, move the old results aside first:"
  echo "      mv results results_\$(date +%Y%m%d_%H%M%S)"
  echo "      mkdir -p results/poses"
  echo ""
  read -r -p "  Continue anyway? [y/N] " ans
  case "$ans" in [yY]*) ;; *) die "stopped at your request" ;; esac
fi

# ---- 1. split the structure ----------------------------------------------
say "1/6  splitting 5U6B into receptor and crystal ligand"
python -u 01_split_structure.py || die "01_split_structure.py failed"

# ---- 2. prepare receptor and box.  THE STEP THAT WAS MISSING -------------
say "2/6  preparing the receptor and deriving the box"
echo "  (this is the step that was only in PROTOCOL.md as text)"
mk_prepare_receptor \
  --read_pdb "structures/receptor_chain${CHAIN}.pdb" \
  -o "structures/receptor_chain${CHAIN}" -p -v \
  --box_enveloping "structures/ligand_7YS_chain${CHAIN}.sdf" \
  --padding "$PADDING" || die "mk_prepare_receptor failed"
mk_prepare_ligand \
  -i "structures/ligand_7YS_chain${CHAIN}.sdf" \
  -o "structures/ligand_7YS_chain${CHAIN}.pdbqt" || die "mk_prepare_ligand failed"
echo "  box:"
sed 's/^/    /' "structures/receptor_chain${CHAIN}.box.txt"

# ---- 3. validate ----------------------------------------------------------
say "3/6  redocking the crystal ligand to validate  (~70 s)"
echo "  this must come back near 0.2 A. If it does not, stop and find out why"
echo "  before docking anything else."
python -u 02_redock_validate.py || die "02_redock_validate.py failed"

# ---- 4. build the ligands -------------------------------------------------
say "4/6  building 3D ligands for the 44 compounds  (~50 s)"
python -u 03_prepare_novel.py || die "03_prepare_novel.py failed"

# ---- 5. dock --------------------------------------------------------------
say "5/6  docking every ligand  (~68 min at full CPU, longer if capped)"
python -u 04_dock_novel.py || die "04_dock_novel.py failed"

# ---- 6. interactions ------------------------------------------------------
say "6/6  hydrogen bonds at Met623 / Asp627 / Asp690"
python -u 05_interactions.py || die "05_interactions.py failed"

say "done"
cat <<'EOF'
  Outputs:
    results/docking_novel_44_by_compound.csv   affinity per compound
    results/interactions_44.csv                interaction tiers
    results/poses/                             every pose

  For the internal files, run:
    python 09_supervisor_csv.py                       the CSV to send
    python ../../tools/build_docking_report.py        the 2-page PDF
EOF
