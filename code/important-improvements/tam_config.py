"""
tam_config.py  --  configuration and determinism policy for
                   code/important-improvements/

Started as a copy of the `code/novel-compound-scoring/` config,
which is the pattern the project notes, "Practicalities", settled
on for this folder. This folder holds the outstanding proposal
commitments that RETRAIN NO GAT: explainability arms E1 to E7, and the stage 1

[REMEDIATION B2, prose only.] This file said "RETRAIN NOTHING" and
the code contradicts it. Scripts 05, 08 and 10 fit **366 XGBoost and Ridge
models** on the cached GAT predictions, which the explainability arms require:
`05_e1_shap_provenance.py:227`, `08_e4_occlusion.py:302` and
`10_mohamed_settings_arms.py:207` each build their own KFold and refit. What
the folder does not do is train a GAT, and that is the claim worth making,
because it is the one the 30 GPU-hours in `code/tam-chemberta/cache/` depend
on. and the project notes were amended  and this
file is the last of the four.

`axl_common.py`, `axl_gat.py` and `axl_ensemble.py` here are BYTE-IDENTICAL
copies of `code/training/`, exactly as in `code/tam-chemberta/` and
`code/novel-compound-scoring/`. Policy lives in this file instead of being
patched into them, so the shared helpers stay clean. In particular the
label-alignment guard added to `code/size-experiment/` and
`code/ablation-experiment/`  is deliberately NOT here: it belongs
in folders that train a GAT, and this one does not.

[REMEDIATION B2.] The original reason read "folders that retrain, and this one
does not", which is not true of the 366 tabular refits above. The guard's
purpose is narrower than "retraining" anyway: it compares the GAT branch's
`y_full` against the split's own labels before the Ridge fit, so it is about
reading a graph cache, not about fitting a model. **Scripts here DO read a
foreign graph cache**, from `code/tam-chemberta/cache/`, which is the exact
condition trap 2 describes, so the honest statement is that the guard is
absent here and the mitigations below stand in for it.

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

NO GAT TRAINING ANYWHERE IN THIS FOLDER
---------------------------------------
If a script here appears to need a GRAPH retrain, that is a signal something is
wrong, not a cost to absorb.

[REMEDIATION B2.] This heading read "NO RETRAINING ANYWHERE IN THIS FOLDER".
Tabular refits do happen here and are required: 366 XGBoost and Ridge fits
across scripts 05, 08 and 10. They are cheap, they are CPU, and they are what
the explainability arms are made of. A graph retrain is the thing that would
mean something had gone wrong.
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
# The project has TWO parallel masters and they are not interchangeable:
#   pIC50   axl_master_isomeric_clean.csv  3,320 rows, IC50 measurements only
#   pchembl axl_master_pchembl_clean.csv   4,525 rows, IC50+Ki+Kd+EC50 pooled
# Everything in this folder describes the published pIC50 track.
TRACK = os.environ.get("TAM_TRACK", "pIC50")
assert TRACK in ("pIC50", "pchembl"), TRACK

MASTER_CSV = ("axl_master_isomeric_clean.csv" if TRACK == "pIC50"
              else "axl_master_pchembl_clean.csv")   # locked, 3,320 / 4,525 rows


def tracked(name):
    """Filename with the activity track in it, so the two cannot be confused."""
    stem, _, ext = name.rpartition(".")
    return f"{stem}_{TRACK}.{ext}"


# READ ONLY: the 44 novel compounds as supplied by Dr Nafie and
# curated in `code/novel-compound-scoring/`. 22 f-series, 8 B-series plus 2
# precursors, 12 Br-series. Nothing here rewrites that folder. Override with
# IMP_NOVEL_CSV.
NOVEL_CSV = os.environ.get(
    "IMP_NOVEL_CSV",
    os.path.join("..", "novel-compound-scoring", "Novel_compounds_corrected_br.csv"))
NOVEL_LABEL_COL = "Graph label in document"
NOVEL_ISO_COL   = "Isomeric Canonical SMILES"   # the file carries a UTF-8 BOM

RESULTS_DIR = "results"
FIG_DIR     = "figures"
CACHE_DIR   = "cache"                 # WRITE: anything this folder produces
ARCHIVE_DIR = "archive"               # superseded outputs, kept not deleted
for _d in (RESULTS_DIR, FIG_DIR, CACHE_DIR, ARCHIVE_DIR):
    os.makedirs(_d, exist_ok=True)

# READ ONLY: the trained GAT weights and out-of-fold caches produced by the
# TAM-ChemBERTa run. Never written to from this folder. Override with
# IMP_MODEL_CACHE if that folder ever moves.
MODEL_CACHE_DIR = os.environ.get("IMP_MODEL_CACHE",
                                 os.path.join("..", "tam-chemberta", "cache"))

# READ ONLY: the published results of the submitted paper. `code/training/` is
# frozen; nothing here writes to it. Used by the stage 1 reporting items, which
# annotate those numbers rather than recomputing them.
PUBLISHED_RESULTS_DIR = os.environ.get(
    "IMP_PUBLISHED_RESULTS", os.path.join("..", "training", "results"))


# READ ONLY: the cached GAT branch behind the submitted paper's numbers. This
# is a FOURTH read-only pointer and it is not the same cache as MODEL_CACHE_DIR.
# `code/training/cache/gat_ensemble_{regime}_seed{seed}.npz` holds the GAT
# out-of-fold and test columns that the published SHAP run stacked; the
# TAM-ChemBERTa cache holds a different experiment's weights. Reproducing a
# published figure has to read the cache that produced it. Never written to.
PUBLISHED_CACHE_DIR = os.environ.get(
    "IMP_PUBLISHED_CACHE", os.path.join("..", "training", "cache"))


def model_cache(name):
    """Path to a read-only artefact in the TAM-ChemBERTa cache.

    Raises rather than silently falling through to a retrain, because a missing
    checkpoint that is quietly ignored is how 30 GPU-hours get spent twice.
    """
    path = os.path.join(MODEL_CACHE_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. MODEL_CACHE_DIR={os.path.abspath(MODEL_CACHE_DIR)}. "
            f"Set IMP_MODEL_CACHE if code/tam-chemberta/cache has moved.")
    return path


def published(name):
    """Path to a read-only file in `code/training/results/`.

    Raises for the same reason `model_cache` does: a reporting item that
    silently finds no published numbers would quietly report nothing.
    """
    path = os.path.join(PUBLISHED_RESULTS_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. PUBLISHED_RESULTS_DIR="
            f"{os.path.abspath(PUBLISHED_RESULTS_DIR)}. Set IMP_PUBLISHED_RESULTS "
            f"if code/training/results has moved.")
    return path


def published_cache(name):
    """Path to a read-only artefact in `code/training/cache/`.

    Raises rather than falling through to a retrain: `code/training/` is frozen
    and a missing npz means the published configuration cannot be reproduced,
    which is a finding to report, not a reason to regenerate one.
    """
    path = os.path.join(PUBLISHED_CACHE_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. PUBLISHED_CACHE_DIR="
            f"{os.path.abspath(PUBLISHED_CACHE_DIR)}. Set IMP_PUBLISHED_CACHE "
            f"if code/training/cache has moved.")
    return path


def assert_same_master(other_folder=os.path.join("..", "training")):
    """Fail loudly if this folder's master is not the one `other_folder` used.

    Any number here that annotates a published number is only valid if both
    describe the same 3,320 compounds. The check is a byte comparison, not a
    row count: trap 8 is the standing reminder that lengths
    cannot distinguish two different datasets.
    """
    import hashlib
    mine = os.path.abspath(MASTER_CSV)
    theirs = os.path.abspath(os.path.join(other_folder, os.path.basename(MASTER_CSV)))
    h = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
    a, b = h(mine), h(theirs)
    if a != b:
        raise AssertionError(
            f"master mismatch: {mine} ({a[:8]}) vs {theirs} ({b[:8]}). "
            f"Numbers computed here cannot annotate numbers computed there.")
    print(f"[imp] master md5    = {a[:8]}  (matches {other_folder})")
    return a


def novel_source():
    """Path to the read-only 44-compound file. Raises rather than scoring a
    silently truncated set; the scored set is 44 and a short read is a bug."""
    if not os.path.exists(NOVEL_CSV):
        raise FileNotFoundError(
            f"{NOVEL_CSV} not found (abs {os.path.abspath(NOVEL_CSV)}). "
            f"Set IMP_NOVEL_CSV if code/novel-compound-scoring/ has moved.")
    return NOVEL_CSV


def banner():
    """Print the resolved directories.

    Called once at import, so every run in this folder leaves a record of which
    cache it read from. That is the trap 2 mitigation: separation between
    folders normally comes from the working directory, and this folder gives
    that up on purpose to avoid duplicating 433 MB of GAT weights.
    """
    here = os.path.abspath(".")
    models = os.path.abspath(MODEL_CACHE_DIR)
    pub = os.path.abspath(PUBLISHED_RESULTS_DIR)
    print(f"[imp] working dir   = {here}")
    print(f"[imp] writes cache  = {os.path.abspath(CACHE_DIR)}")
    print(f"[imp] reads models  = {models}"
          f"{'' if os.path.isdir(models) else '   <-- NOT FOUND'}")
    pubc = os.path.abspath(PUBLISHED_CACHE_DIR)
    print(f"[imp] reads results = {pub}"
          f"{'' if os.path.isdir(pub) else '   <-- NOT FOUND'}")
    print(f"[imp] reads pub cache = {pubc}"
          f"{'' if os.path.isdir(pubc) else '   <-- NOT FOUND'}")


banner()

SEED = 42


def set_deterministic(seed=SEED, warn_only=False):
    """Seed everything and demand deterministic kernels.

    Nothing in this folder trains, so the cost is negligible and figures stay
    reproducible. `warn_only=True` downgrades the error for ops with no
    deterministic CUDA implementation into a warning; if an arm needs it,
    record which op forced it rather than flipping the flag silently.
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
