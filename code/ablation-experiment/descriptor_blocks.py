"""
descriptor_blocks.py  --  the widened descriptor blocks for stage 5.2

WHAT THIS IS
------------ the project notes 5.2, "The concrete descriptor plan", specified.
The published pipeline feeds XGBoost six physicochemical descriptors beside
2,048 Morgan bits. This module builds the three nested blocks that experiment
compares against those six, plus the size-orthogonal block the descriptor audit
specifically asked for.

  D6      the published six.  Already measured: arm2 (alone) and arm3 (+fp).
  CURATED one block per physicochemical axis, the axes six descriptors lack.
  ALL     everything RDKit computes, the literature-comparable block.
  ORTHO   every descriptor with |r| < 0.3 against heavy-atom count, on the
          fold's training rows. The audit concluded from LINEAR correlations
          that such descriptors are useless; this tests that with a model.

WHY THE SELECTION IS FITTED INSIDE THE FOLD
-------------------------------------------
Zero-variance dropping, correlation pruning and the orthogonality filter all
read the data. Fitted once on the full set they leak the validation and test
rows into the feature set, which is the quiet version of the leak the project notes
warns about for scalers. Every filter here therefore takes the fold's TRAINING
rows only and returns column indices the caller applies to all three matrices.

THE THREE RDKIT TRAPS, GUARDED AND COUNTED
------------------------------------------
1. `Ipc` overflows to astronomical values on larger molecules. It is dropped
   at source in favour of `AvgIpc`, which RDKit also provides.
2. `BCUT2D_*` raises on molecules without Gasteiger-assignable atoms.
3. The partial-charge descriptors return NaN on some inputs.

Traps 2 and 3 are caught per descriptor per molecule and recorded as NaN, never
as zero: a zero-filled NaN is a value the model would learn from. Columns that
are non-finite anywhere in a fold's training rows are then dropped whole, which
is the `Alcazar2025FLT3` rule. A residual non-finite in the val or test rows of
a KEPT column is imputed with that fold's training median and COUNTED, and the
runner prints the total. It is never silent.

CACHE
-----
The 217-descriptor matrix is a pure function of the master, so it is computed
once and stored in `cache/descriptor-blocks/`, keyed by the master's md5 and by
CODE_VERSION below. That directory is NOT an arm directory and cannot collide
with one: `ablation_config.set_arm` only accepts names declared in ARMS, so no
arm can ever be pointed at it. Nothing here reads or writes any other folder.
Bump CODE_VERSION if the descriptor list or the failure policy changes; a stale
matrix then rebuilds instead of loading.
"""
import os

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

CODE_VERSION = "1"
CACHE_SUBDIR = os.path.join("cache", "descriptor-blocks")

# Trap 1. AvgIpc is the same quantity without the overflow.
DROP_AT_SOURCE = ("Ipc",)

# --------------------------------------------------------------------------- #
#  The curated block: one group per physicochemical axis.
# --------------------------------------------------------------------------- #
# Transcribed from the project notes 5.2. The plan calls it D50;
# the axes it lists actually come to about ninety names, and the count is
# printed at run time rather than trimmed to match the label. The VSA families
# are the point of this block: they turn LogP and partial charge from one
# averaged number into a distribution over the molecular surface, which is the
# axis on which six descriptors are thinnest.
CURATED_AXES = {
    "bulk": ["MolWt", "HeavyAtomCount", "LabuteASA", "MolMR"],
    "lipophilicity": ["MolLogP"] + [f"SlogP_VSA{i}" for i in range(1, 13)],
    "polarity_hbond": ["TPSA", "NumHDonors", "NumHAcceptors", "NumHeteroatoms"]
                      + [f"PEOE_VSA{i}" for i in range(1, 15)],
    "electronic": ["MaxPartialCharge", "MinPartialCharge",
                   "MaxAbsPartialCharge", "MinAbsPartialCharge"]
                  + [f"BCUT2D_{s}" for s in ("MWHI", "MWLOW", "CHGHI", "CHGLO",
                                             "LOGPHI", "LOGPLOW", "MRHI", "MRLOW")],
    "electrotopological": ["MaxEStateIndex", "MinEStateIndex",
                           "MaxAbsEStateIndex", "MinAbsEStateIndex"]
                          + [f"EState_VSA{i}" for i in range(1, 12)],
    "topology_shape": ["BertzCT", "BalabanJ", "HallKierAlpha", "Chi0", "Chi1"]
                      + [f"Chi{i}n" for i in range(5)]
                      + [f"Chi{i}v" for i in range(5)]
                      + ["Kappa1", "Kappa2", "Kappa3", "Phi", "FractionCSP3"],
    "ring_systems": ["RingCount", "NumAromaticRings", "NumAliphaticRings",
                     "NumSaturatedRings", "NumAromaticHeterocycles",
                     "NumAliphaticHeterocycles", "NumSaturatedHeterocycles",
                     "NumSpiroAtoms", "NumBridgeheadAtoms"],
    "flexibility": ["NumRotatableBonds", "NumAmideBonds"],
    "druglikeness": ["qed"],
}

SIZE_REF = "HeavyAtomCount"        # what ORTHO measures orthogonality against
DESC6 = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
         "NumRotatableBonds"]      # the published six, as RDKit names them


def descriptor_functions():
    """[(name, fn)] for every RDKit descriptor except the ones dropped at source."""
    return [(n, f) for n, f in Descriptors.descList if n not in DROP_AT_SOURCE]


def curated_names():
    out = []
    for names in CURATED_AXES.values():
        out.extend(names)
    return out


def _cache_file(master_md5):
    return os.path.join(CACHE_SUBDIR,
                        f"desc_all_{master_md5[:12]}_v{CODE_VERSION}.npz")


def compute_matrix(smiles, master_md5, verbose=True):
    """SMILES -> (X [n, D] float64 with NaN for failures, names, failure counts).

    Cached on disk, because it is a pure function of the master and of this
    file. Trap 6 applies to it the same way it applies to a GAT
    cache: CODE_VERSION is what invalidates it.
    """
    os.makedirs(CACHE_SUBDIR, exist_ok=True)
    path = _cache_file(master_md5)
    smiles = [str(s) for s in smiles]
    if os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        if [str(x) for x in d["smiles"]] == smiles:
            names = [str(x) for x in d["names"]]
            if verbose:
                print(f"  [desc] loaded {path}  {d['X'].shape}")
            return d["X"], names, dict(zip(names, d["fail"].tolist()))
        if verbose:
            print(f"  [desc] {path} holds a different molecule list; rebuilding")

    RDLogger.DisableLog("rdApp.*")
    funcs = descriptor_functions()
    names = [n for n, _ in funcs]
    X = np.full((len(smiles), len(funcs)), np.nan, dtype=np.float64)
    fail = {n: 0 for n in names}
    n_unparseable = 0
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            n_unparseable += 1          # trap 4: counted, never silent
            continue
        for j, (name, fn) in enumerate(funcs):
            try:
                v = fn(mol)             # traps 2 and 3 land here
            except Exception:
                fail[name] += 1
                continue
            v = float(v) if v is not None else np.nan
            if not np.isfinite(v):
                fail[name] += 1
                continue
            X[i, j] = v
        if verbose and (i + 1) % 500 == 0:
            print(f"  [desc] {i + 1}/{len(smiles)} molecules", flush=True)
    RDLogger.EnableLog("rdApp.*")

    if verbose:
        print(f"  [desc] unparseable SMILES: {n_unparseable} of {len(smiles)}")
        bad = {k: v for k, v in fail.items() if v}
        print(f"  [desc] descriptors failing on at least one molecule: {len(bad)}")
        for k in sorted(bad, key=lambda k: -bad[k])[:12]:
            print(f"           {k:<24s} {bad[k]:>5d}")
    np.savez(path, X=X, names=np.array(names, dtype=object),
             fail=np.array([fail[n] for n in names]),
             smiles=np.array(smiles, dtype=object))
    if verbose:
        print(f"  [desc] cached {path}  {X.shape}")
    return X, names, fail


# --------------------------------------------------------------------------- #
#  Block membership. Applied BEFORE the fold filters, since it is a fixed list.
# --------------------------------------------------------------------------- #
def block_indices(names, block, keep_fr):
    """Column indices of `names` belonging to the requested block.

    `keep_fr` decides the 85 `fr_*` counts, and the plan is explicit that the
    right answer differs by arm rather than being one rule:
      with the fingerprint  -> drop them, the Morgan bits already encode
                               functional-group presence
      descriptors alone     -> keep them, they are the only chemistry present
      the orthogonal block  -> keep them, they are its main source of
                               size-independent signal
    """
    idx = {n: i for i, n in enumerate(names)}
    if block == "curated":
        want = curated_names()
        missing = [n for n in want if n not in idx]
        if missing:
            raise KeyError(
                f"{len(missing)} curated descriptor names are not in this "
                f"RDKit build: {missing[:10]}. Fix CURATED_AXES rather than "
                f"silently running a smaller block.")
        cols = [idx[n] for n in want]
    elif block in ("all", "ortho"):
        cols = list(range(len(names)))
    elif block == "six":
        cols = [idx[n] for n in DESC6]
    else:
        raise ValueError(f"unknown block {block!r}")
    if not keep_fr:
        cols = [c for c in cols if not names[c].startswith("fr_")]
    return np.asarray(cols, dtype=int)


# --------------------------------------------------------------------------- #
#  The fold-internal filters. Every one reads TRAINING rows only.
# --------------------------------------------------------------------------- #
def fold_select(Xtr, names, corr_thr, orthogonal=False, size_thr=0.3):
    """-> (kept column indices into Xtr, a dict of counts for the log).

    The `Alcazar2025FLT3` protocol, in their order: drop what fails, drop what
    does not vary, drop one of any pair correlated above the threshold. They
    went 1,511 to 1,269 this way. The orthogonality filter is ours and runs
    first, because it decides what is even a candidate.
    """
    n0 = Xtr.shape[1]
    keep = np.arange(n0)

    finite = np.isfinite(Xtr).all(axis=0)
    keep = keep[finite[keep]]
    n_after_finite = len(keep)

    if orthogonal:
        if SIZE_REF not in names:
            raise KeyError(f"{SIZE_REF} is not among the descriptors, so the "
                           f"orthogonal block cannot be defined")
        ref = Xtr[:, names.index(SIZE_REF)].astype(float)
        ok = []
        for c in keep:
            col = Xtr[:, c].astype(float)
            if col.std() == 0:
                continue
            r = abs(np.corrcoef(col, ref)[0, 1])
            if np.isfinite(r) and r < size_thr:
                ok.append(c)
        keep = np.asarray(ok, dtype=int)
    n_after_ortho = len(keep)

    var = Xtr[:, keep].std(axis=0)
    keep = keep[var > 0]
    n_after_var = len(keep)

    if len(keep) > 1:
        C = np.corrcoef(Xtr[:, keep], rowvar=False)
        C = np.nan_to_num(C, nan=0.0)
        chosen = []
        for j in range(len(keep)):
            if all(abs(C[j, k]) <= corr_thr for k in chosen):
                chosen.append(j)
        keep = keep[np.asarray(chosen, dtype=int)]
    n_after_corr = len(keep)

    return keep, dict(start=n0, after_finite=n_after_finite,
                      after_orthogonal=n_after_ortho, after_variance=n_after_var,
                      after_correlation=n_after_corr)


def impute_with_training_median(Xtr, *others):
    """Fill residual non-finites in the kept columns; return the count filled.

    A kept column is finite across the fold's training rows by construction, so
    anything filled here is a val or test molecule on which that descriptor
    failed. The median comes from the training rows only, and the caller prints
    the count. This is the one place a missing value becomes a number, and it
    is never zero.
    """
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = 0
    out = []
    for M in others:
        bad = ~np.isfinite(M)
        filled += int(bad.sum())
        M = M.copy()
        if bad.any():
            M[bad] = np.take(med, np.where(bad)[1])
        out.append(M)
    return (Xtr, *out, filled)


def curated_vector(mol):
    """The curated block for ONE molecule, in `curated_names()` order.

    Used by the GAT branch and by `axl_common.featurize_tabular` when the arm
    selects the curated block. Raises rather than zero-filling on a failure:
    the whole master was measured  with zero failures across all
    216 descriptors, so a failure here means something changed and should stop
    the run rather than quietly become a number the model learns from.
    """
    global _CURATED_FNS
    try:
        fns = _CURATED_FNS
    except NameError:
        fns = None
    if fns is None:
        by_name = dict(descriptor_functions())
        missing = [n for n in curated_names() if n not in by_name]
        if missing:
            raise KeyError(f"curated names absent from RDKit: {missing[:5]}")
        fns = [(n, by_name[n]) for n in curated_names()]
        _CURATED_FNS = fns
    out = np.empty(len(fns), dtype=np.float64)
    for i, (name, fn) in enumerate(fns):
        v = fn(mol)
        v = float(v) if v is not None else float("nan")
        if not np.isfinite(v):
            raise ValueError(
                f"descriptor {name} is not finite for this molecule. The master "
                f"was measured with zero such failures, so this needs "
                f"investigating rather than imputing.")
        out[i] = v
    return out


_CURATED_FNS = None


# --------------------------------------------------------------------------- #
#  Nested blocks for the GAT-head descriptor-count sweep ()
# --------------------------------------------------------------------------- #
# The GAT head needs a FIXED width, so its descriptor set cannot be chosen by a
# fold-internal filter the way the tabular branch's is. Choosing it by any
# relationship to the target would leak the test rows into the feature set, so
# the ordering below is **purely structural and data-independent**:
#
#   1. the published six first, so the sweep starts at the known baseline and
#      every larger set contains it;
#   2. then round-robin across the nine physicochemical axes of CURATED_AXES,
#      taking one unused descriptor from each axis in turn.
#
# Round-robin is what makes every prefix maximally diverse: D12 covers nine
# axes rather than twelve members of one. The sets are nested by construction,
# D6 within D12 within D24 within D48 within D94, so the sweep measures one
# quantity (how many) rather than two (how many AND which).
NESTED_SEED = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
               "NumRotatableBonds"]


def nested_gat_names(n):
    """The first `n` names of the nested, data-independent ordering."""
    order = list(NESTED_SEED)
    pools = {ax: [x for x in names if x not in order]
             for ax, names in CURATED_AXES.items()}
    axes = list(CURATED_AXES)
    i = 0
    while len(order) < len(curated_names()):
        ax = axes[i % len(axes)]
        if pools[ax]:
            order.append(pools[ax].pop(0))
        i += 1
        if i > 10000:
            break
    missing = [x for x in NESTED_SEED if x not in curated_names()]
    if missing:
        raise KeyError(f"published six not inside the curated block: {missing}")
    if n > len(order):
        raise ValueError(f"asked for {n} descriptors; the curated block has "
                         f"{len(order)}")
    return order[:n]


def nested_vector(mol, n):
    """The nested block for ONE molecule, in `nested_gat_names(n)` order."""
    want = nested_gat_names(n)
    by_name = dict(descriptor_functions())
    out = np.empty(len(want), dtype=np.float64)
    for i, name in enumerate(want):
        v = by_name[name](mol)
        v = float(v) if v is not None else float("nan")
        if not np.isfinite(v):
            raise ValueError(f"descriptor {name} is not finite for this molecule")
        out[i] = v
    return out
