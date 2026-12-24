"""
tam_config.py  --  configuration and determinism policy for
                   code/novel-compound-scoring/

Started as a copy of the `code/tam-chemberta/` config. This folder scores and
ranks novel compounds; it does not run the TAM-ChemBERTa experiment. It
enforces full determinism for the same reason that folder does: see the project
notes, "GAT reproducibility at fixed seed". On the GAT branch moved predictions
by up to 1.04 at a fixed seed while XGBoost reproduced bit-exactly.

`axl_common.py`, `axl_gat.py` and `axl_ensemble.py` here are BYTE-IDENTICAL
copies of `code/training/`, exactly as in `code/tam-chemberta/`. Policy lives in
this file instead of being patched into them, so the shared helpers stay clean.
Import this module BEFORE torch if you want the CUBLAS setting to take effect.

TWO CACHE DIRECTORIES, AND THE REASON
-------------------------------------
Trained GAT weights cost roughly 30 GPU-hours and live in
`code/tam-chemberta/cache/`. They are READ from there and never rewritten, so
this folder does not duplicate 433 MB. Anything this folder produces goes in its
own `cache/`.

That deliberately gives up the protection described in trap 2 of the project notes:
cache keys encode regime and seed but not dataset, so separation normally comes
from the per-folder working directory. Reading across folders removes it. The
mitigations are that MODEL_CACHE_DIR is opened read-only, both directories are
printed at the start of every run by `banner()`, and the label check comparing
`y_full` against the current split is kept wherever a script already has one.
"""
import os

# Must be set before torch initializes CUDA, otherwise
# torch.use_deterministic_algorithms(True) raises on cuBLAS GEMM calls.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import random                                                    # noqa: E402
import numpy as np                                               # noqa: E402

# --------------------------------------------------------------------------- #
#  Data
# --------------------------------------------------------------------------- #
# ---- activity track --------------------------------------------------------- #
# The project has TWO parallel masters and they are not interchangeable:
#   pIC50   axl_master_isomeric_clean.csv  3,320 rows, IC50 measurements only
#   pchembl axl_master_pchembl_clean.csv   4,525 rows, IC50+Ki+Kd+EC50 pooled
# Phase 2 must curate TAM data on the SAME track as the AXL master it is being
# added to, or the union mixes two different activity definitions.
TRACK = os.environ.get("TAM_TRACK", "pIC50")
assert TRACK in ("pIC50", "pchembl"), TRACK
ACTIVITY_TYPES = ["IC50"] if TRACK == "pIC50" else ["IC50", "Ki", "Kd", "EC50"]

MASTER_CSV = ("axl_master_isomeric_clean.csv" if TRACK == "pIC50"
              else "axl_master_pchembl_clean.csv")   # locked, 3,320 / 4,525 rows


def tracked(name):
    """Filename with the activity track in it, so the two cannot be confused."""
    stem, _, ext = name.rpartition(".")
    return f"{stem}_{TRACK}.{ext}"

NOVEL_CSV  = os.environ.get("TAM_NOVEL_CSV", "Novel_compounds2.csv")
# ^ 22 f-series + 8 B-series by default. Override to score a different novel
# set   without disturbing the recorded run, e.g. Dr Nafie's
# corrected SMILES.

# Output suffix for the novel-compound chain (scripts 14, 18, 19, 20). Empty by
# default, so the recorded filenames are unchanged. Set TAM_SUFFIX together with
# TAM_NOVEL_CSV so an alternative novel set writes beside the recorded results
# rather than over them. Calibration artefacts (arm 3B) keep plain TRACK: they
# do not depend on which novel compounds are scored.
OUT_TRACK  = TRACK + os.environ.get("TAM_SUFFIX", "")

# Novel_compounds2.csv column names (the file carries a UTF-8 BOM -> utf-8-sig)
NOVEL_LABEL_COL = "Graph label in document"
NOVEL_OBT_COL   = "Obtained SMILES from RCSB"
NOVEL_ISO_COL   = "Isomeric Canonical SMILES"

RESULTS_DIR = "results"
FIG_DIR     = "figures"
CACHE_DIR   = "cache"                 # WRITE: anything this folder produces
ARCHIVE_DIR = "archive"               # superseded outputs, kept not deleted
for _d in (RESULTS_DIR, FIG_DIR, CACHE_DIR, ARCHIVE_DIR):
    os.makedirs(_d, exist_ok=True)

# READ ONLY: the trained GAT weights and out-of-fold caches produced by the
# TAM-ChemBERTa run. Never written to from this folder. Override with
# NCS_MODEL_CACHE if that folder ever moves.
MODEL_CACHE_DIR = os.environ.get("NCS_MODEL_CACHE",
                                 os.path.join("..", "tam-chemberta", "cache"))


def model_cache(name):
    """Path to a read-only artefact in the TAM-ChemBERTa cache.

    Raises rather than silently falling through to a retrain, because a missing
    checkpoint that is quietly ignored is how 30 GPU-hours get spent twice.
    """
    path = os.path.join(MODEL_CACHE_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. MODEL_CACHE_DIR={os.path.abspath(MODEL_CACHE_DIR)}. "
            f"Set NCS_MODEL_CACHE if code/tam-chemberta/cache has moved.")
    return path


def banner():
    """Print the resolved directories.

    Called once at import, so every run in this folder leaves a record of which
    cache it read from. That is the trap 2 mitigation: separation between
    folders normally comes from the working directory, and this folder gives
    that up on purpose to avoid duplicating 433 MB of GAT weights.
    """
    here = os.path.abspath(".")
    models = os.path.abspath(MODEL_CACHE_DIR)
    print(f"[ncs] working dir   = {here}")
    print(f"[ncs] writes cache  = {os.path.abspath(CACHE_DIR)}")
    print(f"[ncs] reads models  = {models}"
          f"{'' if os.path.isdir(models) else '   <-- NOT FOUND'}")


banner()

# --------------------------------------------------------------------------- #
#  ChemBERTa
# --------------------------------------------------------------------------- #
# Same checkpoint the existing run_chemberta.py fine-tunes, so phase 1 and any
# later fine-tuning arm describe the same model family.
CHEMBERTA_MODEL = "DeepChem/ChemBERTa-77M-MTR"
CHEMBERTA_MAXLEN = 128
CHEMBERTA_BATCH = 64          # inference only; larger than the fine-tuning batch

# Local self-contained copy of the encoder, built once by
# 00_prepare_chemberta.py. The HF-cached snapshot ships only pytorch_model.bin,
# which transformers 5.12.1 refuses to load under torch < 2.6 (CVE-2025-32434).
# Converting once keeps phase 1 offline and inside this folder.
CHEMBERTA_LOCAL = os.path.join(CACHE_DIR, "chemberta_local")

# Phase 1 treats ChemBERTa as a FROZEN feature extractor. Fine-tuning is an
# open question deferred to phase 3. See the project notes.
CHEMBERTA_FROZEN = True

SEED = 42


def series_of(label):
    """f-series = the original 22, B-series = the 8 added.

    "S" is the B-series synthetic precursors that arrived with Dr El
    Sayed's corrected SMILES. They are not designed inhibitors, so they are kept
    out of both series rather than inflating either one's aggregates. No label in
    Novel_compounds2.csv starts with "Start", so this branch cannot change any
    recorded result.

    "R" is the Br series, 12 bromoisatin hydrazones supplied. Their
    labels are "Br-1".. "Br-12", which start with "B" and would otherwise be
    counted as B-series and corrupt every B-series aggregate. The branch is
    tested on "Br-" rather than "Br" so a future "Br" with no hyphen still fails
    loudly rather than silently joining the B-series. No label in
    Novel_compounds2.csv or Novel_compounds_corrected.csv starts with "Br-", so
    this cannot change a recorded result either.
    """
    s = str(label)
    if s.startswith("Start"):
        return "S"
    if s.startswith("Br-"):
        return "R"
    return "B" if s.startswith("B") else "f"


def set_deterministic(seed=SEED, warn_only=False):
    """Seed everything and demand deterministic kernels.

    `warn_only=True` downgrades the error for ops with no deterministic CUDA
    implementation into a warning. Phase 1 is pure forward-pass inference and
    runs clean with warn_only=False. Training arms in phase 3 may need
    warn_only=True; if so, record which op forced it rather than flipping the
    flag silently.
    """
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
    return dict(seed=seed, warn_only=warn_only,
                cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))


def log_count(stage, n_before, n_after):
    """Every filter, merge and dropna prints counts before and after."""
    dropped = n_before - n_after
    flag = "" if dropped == 0 else "   <-- DROPPED %d" % dropped
    print("  %-44s %5d -> %5d%s" % (stage, n_before, n_after, flag))
