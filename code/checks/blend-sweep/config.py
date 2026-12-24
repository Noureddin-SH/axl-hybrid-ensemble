"""Paths and constants for the blend-sweep trade-off check.

The article says that across the 126 sweep points the low-error,
high-correlation corner stays empty. The figure showing that is already drawn;
what was missing was a number, so 01_tradeoff_points.py re-derives the points
from the committed sweep files and puts a statistic on the claim.

Where the 126 comes from. CONFIGS below holds eighteen entries, read out of
pretrain-finetune/36_figures.py. Two of them share the basename
blend_sweep.csv under different directories and are different runs, so
counting distinct basenames gives seventeen and is wrong. BLENDS holds the
seven fixed weights; the eighth value in each sweep file, "ridge", is the
learned blend rather than a swept one, which is why the count is not 144. Two
further sweep files in that folder are not in CONFIGS and not part of the 126.

The metric columns are ext_Spearman and ext_RMSE averaged over the six
partitions, which is the six-partition estimator on the 73 published
compounds, the one Table 3 prints. Do not mix it with the prediction models'
figures; they are different estimators.

Nothing here trains, opens a cache or draws a figure. Every path it hands out
is read-only and an absent file is an error rather than something to create.
"""

import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.abspath(
    os.environ.get("REM_CODE_ROOT", os.path.join(HERE, "..", "..")))

FROZEN = {
    "pretrain-finetune": os.path.join(CODE_ROOT, "pretrain-finetune"),
    "training": os.path.join(CODE_ROOT, "training"),
}

RESULTS_DIR = os.path.join(HERE, "results")
MASTER_NAME = "axl_master_isomeric_clean.csv"
LOCKED_MASTER_MD5 = "5570629a8a2ee27b21c3261134fd6a67"

SEEDS = [42, 79, 137]
REGIMES = ["random", "scaffold"]
N_PARTITIONS = 6

# The seven fixed weights. The eighth value in each file, "ridge", is the
# learned blend and is deliberately excluded.
BLENDS = ["w000", "w025", "w040", "w050", "w060", "w075", "w100"]

# The tabular branch's share at each blend; the graph branch gets the rest.
BLEND_TAB = {"w000": 0.0, "w025": 0.25, "w040": 0.40, "w050": 0.50,
             "w060": 0.60, "w075": 0.75, "w100": 1.0}

ARCH_SUBDIR = "archive_2026-09-21_alltypes_3320"

# (path under pretrain-finetune/results/, family, description). Eighteen
# entries, and two basenames collide on purpose.
CONFIGS = [
    (ARCH_SUBDIR + "/blend_sweep.csv", "starting point",
     "the model of record, trained on the 3,320-compound master"),
    ("blend_sweep_ctrl169k.csv", "training data",
     "477 further AXL compounds added"),
    ("blend_sweep_tam.csv", "training data",
     "1,568 compounds from the two sibling kinases added"),
    ("blend_sweep.csv", "pre-training and objective",
     "larger pre-training corpus, single endpoint"),
    ("blend_sweep_wupper.csv", "pre-training and objective",
     "objective reweighted toward potent compounds"),
    ("blend_sweep_rank.csv", "pre-training and objective",
     "pairwise ranking term added to the loss"),
    ("blend_sweep_cond.csv", "pre-training and objective",
     "target conditioning in the encoder"),
    ("blend_sweep_bigcond.csv", "pre-training and objective",
     "target conditioning at the larger encoder"),
    ("blend_sweep_big.csv", "encoder capacity",
     "encoder widened to 384 units over 4 layers"),
    ("blend_sweep_xl.csv", "encoder capacity",
     "encoder widened to 512 units"),
    ("blend_sweep_deep.csv", "encoder capacity",
     "encoder deepened to 5 layers"),
    ("blend_sweep_warm.csv", "warm-started tabular branch",
     "tabular branch continued from the pan-kinase model"),
    ("blend_sweep_warmfix2.csv", "warm-started tabular branch",
     "the same, with the base model refitted inside each fold"),
    ("blend_sweep_384tuned.csv", "hyperparameter search",
     "hyperparameters re-searched to minimize error"),
    ("blend_sweep_384rank.csv", "hyperparameter search",
     "the same search, maximizing rank correlation"),
    ("blend_sweep_descwide.csv", "graph input and pooling",
     "94 descriptors into the graph head instead of 6"),
    ("blend_sweep_descproj.csv", "graph input and pooling",
     "the same block through a learned projection"),
    ("blend_sweep_attnpool.csv", "graph input and pooling",
     "attention-weighted pooling beside maximum pooling"),
]

# The three reported configurations: file, blend.
REPORTED = {
    "ranking":  ("blend_sweep_big.csv", "w000"),
    "accuracy": ("blend_sweep_384tuned.csv", "w025"),
    "balanced": ("blend_sweep_warmfix2.csv", "w050"),
}

# Table 3 of the article. Checked against it, not assumed.
EXPECTED = {
    "ranking":  dict(rho=0.5027, rmse=0.9178),
    "accuracy": dict(rho=0.3818, rmse=0.8651),
    "balanced": dict(rho=0.4534, rmse=0.9001),
}

# The previous model of record, on the same 73 compounds.
BAR_RHO, BAR_RMSE = 0.3955, 0.9652


def results(name):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, name)


def src(folder, *parts):
    """A path inside another folder of this repository. Read only."""
    if folder not in FROZEN:
        raise KeyError(f"unknown folder {folder!r}; known: "
                       f"{', '.join(sorted(FROZEN))}")
    p = os.path.join(FROZEN[folder], *parts)
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"{p} is absent. Nothing here creates a file elsewhere in the "
            f"tree. If the layout differs, set REM_CODE_ROOT.")
    return p


def sweep_path(rel):
    """A sweep file under pretrain-finetune/results/."""
    return src("pretrain-finetune", "results", *rel.split("/"))


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def assert_locked_master(quiet=False):
    p = os.path.join(FROZEN["training"], MASTER_NAME)
    if not os.path.exists(p):
        if not quiet:
            print("  [paths] master absent (nothing here reads it)")
        return None
    h = md5(p)
    if h != LOCKED_MASTER_MD5:
        raise AssertionError(
            f"master mismatch in {p}\n  found : {h}\n"
            f"  locked: {LOCKED_MASTER_MD5}")
    if not quiet:
        print(f"  [paths] master checksum OK  {h}")
    return h


def banner(title, reads):
    print("=" * 74)
    print(title)
    print("=" * 74)
    print("  code root : %s" % CODE_ROOT)
    print("  writes to : %s" % RESULTS_DIR)
    for r in reads:
        print("  reads     : %s" % r)
    print("  TRAINS NOTHING. Opens no cache. Draws no figure. Writes into no")
    print("  frozen folder.")
    print("-" * 74)
