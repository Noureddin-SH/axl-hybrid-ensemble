"""Paths and constants for the tautomer deduplication check, random regime.

The masters were deduplicated on the canonical isomeric SMILES string. A
crossing is a test compound whose full InChIKey also appears in train and
validation: InChI normalization catches tautomer and representation
differences the SMILES string does not, so the crossing set is exactly what
the deduplication key missed. This folder measures what removing those
crossings costs under random partitioning; the scaffold figures it reports
alongside were measured separately and are hard-coded below for comparison.

Two things not to confuse. The random regime also has a stereochemical-twin
channel, where the same flat structure appears at a different stereocentre,
and that is a different effect worth about 0.03 in R^2. The two channels are
never added.

One trap. MASTER_CSV is an attribute of the axl_common module, which caches
the master the first time it loads, so it is pointed at the 3,797-compound
file before any call. The predictions here describe that corpus, not the
locked 3,320.

Nothing here trains or opens a cache. Every delta is recomputed from committed
per-compound predictions, and each is reproduced against its committed summary
row before it is believed.
"""

import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.abspath(
    os.environ.get("REM_CODE_ROOT", os.path.join(HERE, "..", "..")))

FROZEN = {
    "pretrain-finetune": os.path.join(CODE_ROOT, "pretrain-finetune"),
    "data-expansion": os.path.join(CODE_ROOT, "data-expansion"),
}

RESULTS_DIR = os.path.join(HERE, "results")

# Both masters are md5-checked, because the whole point is that they are
# different corpora and the predictions describe the second.
LOCKED_NAME = "axl_master_isomeric_clean.csv"       # the locked 3,320
LOCKED_MASTER_MD5 = "5570629a8a2ee27b21c3261134fd6a67"
EXPANDED_NAME = "axl_master_expanded.csv"           # the 3,797
EXPANDED_MASTER_MD5 = "c56d1a2e9deabedb7e5e0787cec28428"

# The three reported configurations under the run tags the result files use.
CONFIGS = [("big", "ranking"),
           ("384tuned", "accuracy"),
           ("warmfix2", "balanced")]
SEEDS = [42, 79, 137]

REGIME = "random"

# The scaffold-regime figures, measured separately, for comparison.
SCAFFOLD_CROSSINGS = {42: 22, 79: 11, 137: 16}
SCAFFOLD_N_TEST = 380
SCAFFOLD_DELTA_R2 = {"ranking": -0.007031,
                     "accuracy": -0.007271,
                     "balanced": -0.006654}


def results(name):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, name)


def frozen(folder, *parts):
    if folder not in FROZEN:
        raise KeyError(f"unknown folder {folder!r}")
    p = os.path.join(FROZEN[folder], *parts)
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"{p} is absent. Nothing here creates a file elsewhere in the tree.")
    return p


def preds_test(tag):
    return frozen("pretrain-finetune", "results",
                  f"blend_sweep_preds_test_{tag}.csv")


def blend_sweep(tag):
    return frozen("pretrain-finetune", "results", f"blend_sweep_{tag}.csv")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def assert_masters(quiet=False):
    for folder, name, want, label in (
            ("pretrain-finetune", LOCKED_NAME, LOCKED_MASTER_MD5, "3,320 locked"),
            ("data-expansion", EXPANDED_NAME, EXPANDED_MASTER_MD5, "3,797 expanded")):
        p = os.path.join(FROZEN[folder], name)
        if not os.path.exists(p):
            raise FileNotFoundError(f"{label} master absent at {p}")
        h = md5(p)
        if h != want:
            raise AssertionError(
                f"{label} master mismatch at {p}\n  found : {h}\n"
                f"  locked: {want}")
        if not quiet:
            print(f"  [rem] {label} master OK  {h}")


def banner(title, reads):
    print("=" * 78)
    print(title)
    print("=" * 78)
    print("  code root : %s" % CODE_ROOT)
    print("  writes to : %s" % RESULTS_DIR)
    for r in reads:
        print("  reads     : %s" % r)
    print("  regime    : %s   (14-tautomer-sensitivity/ did scaffold)" % REGIME)
    print("  TRAINS NOTHING. Opens no cache. Writes into no frozen folder.")
    print("-" * 78)
