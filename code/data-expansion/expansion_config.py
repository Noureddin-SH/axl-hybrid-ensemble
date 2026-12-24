"""
Shared configuration for the pan-kinase data expansion.   [code/data-expansion/]

This folder CURATES DATA. It trains nothing, it loads no cached model, and it
writes only inside itself. It follows the read-only pointer pattern of
`code/novel-compound-scoring/`, not the retraining pattern.

Three read-only pointers into other folders. Nothing here ever writes to them.
Every path is printed on every run so a wrong pointer is visible immediately.

Scope decisions, all approved by us:
  1. Pull EVERY human protein kinase, tag receptor tyrosine kinases, and report
     the domain gate both ways on one download.
  2. Pull IC50, Ki, Kd and EC50 with the type retained; deliver the IC50-only
     subset as the headline corpus.
  3. PAINS: flag first, then drop, and keep both files.
  4. Success criterion pre-registered below, before any number is computed.

AXL is EXCLUDED from the corpus entirely. See EXCLUDE_TARGETS.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, "raw")
RESULTS_DIR = os.path.join(HERE, "results")

# ---------------------------------------------------------------- read-only --
_CODE = os.path.dirname(HERE)
NOVEL_44_CSV = os.path.join(_CODE, "novel-compound-scoring",
                            "Novel_compounds_corrected_br.csv")
EXTERNAL_74_CSV = os.path.join(_CODE, "novel-compound-scoring",
                               "external_axl_combined_for_scoring.csv")
MASTER_CSV = os.path.join(_CODE, "novel-compound-scoring",
                          "axl_master_isomeric_clean.csv")

NOVEL_44_SMILES_COL = "Isomeric Canonical SMILES"
EXTERNAL_74_SMILES_COL = "Isomeric Canonical SMILES"
MASTER_SMILES_COL = "Clean_Isomeric_SMILES"

# ------------------------------------------------------------------- scope --
# Eukaryotic protein kinase domain. The classical kinome definition; it misses
# the atypical kinases in Manning's 518 and 01_targets.py reports by how much.
INTERPRO_PKINASE = "IPR000719"
ORGANISM_ID = 9606

# ChEMBL target types to keep. PROTEIN FAMILY is excluded: an activity recorded
# against "Tyrosine-protein kinase" names no protein and cannot be attributed.
KEEP_TARGET_TYPES = ("SINGLE PROTEIN", "PROTEIN COMPLEX", "PROTEIN COMPLEX GROUP")

# UniProt keywords that suggest a receptor tyrosine kinase. KEPT ONLY AS A
# CROSS-CHECK: measured, this rule tags 49 of the canonical 58 and
# misses exactly the catalytically impaired ones, because UniProt withholds the
# "Tyrosine-protein kinase" keyword from pseudokinases (PTK7, ROR1, EPHA10,
# EPHB6, RYK) and the "Receptor" keyword from the LMR family and STYK1. Those
# are still receptor tyrosine kinases structurally and several carry real
# inhibitor literature, so the curated list below is authoritative.
RTK_KEYWORDS = ("Tyrosine-protein kinase", "Receptor", "Transmembrane helix")

# The 58 human receptor tyrosine kinases, 20 subfamilies, after Lemmon and
# Schlessinger (2010). All 58 are present in the IPR000719 kinome, verified
#. Three are borderline and are included with that noted: LMTK2,
# LMTK3 and AATK are "lemur tyrosine kinases" whose activity is serine/threonine,
# and STYK1 lacks a clear extracellular domain.
RTK_GENES = frozenset("""
EGFR ERBB2 ERBB3 ERBB4
INSR IGF1R INSRR
PDGFRA PDGFRB CSF1R KIT FLT3
FLT1 KDR FLT4
FGFR1 FGFR2 FGFR3 FGFR4
PTK7
NTRK1 NTRK2 NTRK3
ROR1 ROR2
MUSK
MET MST1R
AXL MERTK TYRO3
TEK TIE1
EPHA1 EPHA2 EPHA3 EPHA4 EPHA5 EPHA6 EPHA7 EPHA8 EPHA10
EPHB1 EPHB2 EPHB3 EPHB4 EPHB6
RET RYK
DDR1 DDR2
ROS1
LMTK2 LMTK3 AATK
STYK1
ALK LTK
""".split())
RTK_PSEUDOKINASES = frozenset("PTK7 ROR1 EPHA10 EPHB6 RYK".split())
RTK_BORDERLINE = frozenset("LMTK2 LMTK3 AATK STYK1".split())

ACTIVITY_TYPES = ["IC50", "Ki", "Kd", "EC50"]
HEADLINE_TYPE = "IC50"

# ------------------------------------------- physically plausible activity --
# after the four-source corpus was measured at p_value -6.80
# to 17.00. A pIC50 of 17 is an IC50 of 1e-8 nM and -6.8 is 1e15.8 nM: both are
# impossible for a small molecule and are unit errors or mis-parsed records in
# the source databases, not measurements.
#
# The bound is [2, 12]. Below 2 is an IC50 above 10 mM, past the solubility of
# most organic compounds and meaningless as a potency value. Above 12 is
# sub-picomolar, which a handful of covalent or very tight binders approach but
# which in bulk database records is an error. For scale, the locked AXL master
# spans 2.73 to 10.00 and 99% of the corpus sits between 4.1 and 10.0.
#
# It removes 136 of 539,627 rows, 0.025%. The point is not the volume: a pIC50
# of 17 is a large-magnitude regression target that contributes an outsized
# gradient during pre-training.
#
# The master's own curation never needed this filter because its range was
# already sane, so this is an ADDITION for the multi-source corpus, not a
# change to how the master was built.
P_VALUE_RANGE = (2.0, 12.0)


def clip_implausible(df, col="p_value", label=""):
    """Drop rows whose activity is outside P_VALUE_RANGE, printing the count.
    Silent record loss is a standing project trap; this never drops quietly."""
    lo, hi = P_VALUE_RANGE
    v = df[col].astype(float)
    bad = (v < lo) | (v > hi) | ~v.notna()
    n = int(bad.sum())
    if n:
        print(f"    [clip] {label}dropped {n:,} of {len(df):,} rows "
              f"({100.0 * n / max(len(df), 1):.3f}%) outside "
              f"p_value [{lo}, {hi}]")
    return df[~bad].copy()

# AXL. Dropping every AXL record is what keeps the held-out test splits and the
# 74-compound external set out of the pre-training corpus. Six test splits exist
# (three seeds x two regimes), so excluding the target is simpler and safer than
# excluding compounds. the project notes, "How to build Tier 2", step 3.
AXL_TARGET = "CHEMBL4895"
AXL_ACCESSION = "P30530"
EXCLUDE_TARGETS = {AXL_TARGET}

# --------------------------------------------------------------- the gate ---
# Morgan radius 2 / 2048 bits, matching novel-compound-scoring/axl_common.py.
# NOT the selected ablation configuration (8192 bits + chirality): the recorded
# baselines were measured at 2048 and the comparison is the deliverable.
MORGAN_RADIUS = 2
MORGAN_BITS = 2048
DOMAIN_THRESHOLD = 0.40          # below this, calibration is gone

# Pre-registered, before any number was computed.
PASS_SHARE_44 = 0.50             # majority of the 44 above DOMAIN_THRESHOLD
PASS_MEDIAN_SHIFT_44 = 0.10      # and median maxT of the 44 moves by > this

# Recorded baselines against the locked 3,320-compound master, for reference.
BASELINE_44_RANGE = (0.17, 0.38)
BASELINE_74_MEDIAN = 0.643
BASELINE_INTERNAL_TEST_MEDIAN = 0.752


def banner(stage):
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=" * 78)
    print(f"  data-expansion :: {stage}")
    print("=" * 78)
    print(f"  working dir : {HERE}")
    print(f"  raw         : {RAW_DIR}")
    print(f"  results     : {RESULTS_DIR}")
    print("  read-only pointers:")
    for name, p in (("44 novel", NOVEL_44_CSV),
                    ("74 external", EXTERNAL_74_CSV),
                    ("3320 master", MASTER_CSV)):
        print(f"    {name:<12} {p}  [{'ok' if os.path.exists(p) else 'MISSING'}]")
    print(f"  AXL excluded: {sorted(EXCLUDE_TARGETS)}")
    print("=" * 78, flush=True)
