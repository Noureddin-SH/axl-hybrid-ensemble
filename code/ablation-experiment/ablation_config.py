"""
ablation_config.py  --  per-arm cache isolation for the ablation study

WHY THIS FILE EXISTS
--------------------
`axl_gat.py` in this folder sets `CACHE_DIR = "cache"` and
`axl_ensemble.gat_oof_and_final` keys its cache on
`gat_ensemble_{regime}_seed{seed}.npz`. **The arm is not in that key.** Trap 2
in the project notes says separation between folders comes from the working directory,
not from the filename, and that is true and sufficient between folders. It is
not sufficient *within* this folder, because a single folder now runs several
arms that differ in featurization.

Left alone, arms 4 to 7 would all write and read the same six npz files. Arm 7
changes the node and edge features and would silently load arm 5's cache, or
overwrite it. **The existing label guard would not catch it**: that guard
compares `y_full` against the split's labels, and every arm shares the same
labels. Only the features differ, and the npz stores no features. The failure
is silent, it corrupts the arm comparison that the whole study exists to make,
and it is recoverable only by retraining every arm.

WHAT THIS DOES
--------------
Two layers, because one is not enough:

  1. **A directory per arm.** `cache/arm4_gat_only/`, `cache/arm7_stereo/` and
     so on. Two arms cannot collide on a filename because they never share a
     directory. Visible on disk, so a wrong cache is obvious rather than
     inferred.
  2. **A signature inside every npz.** The arm, the master's md5 and the node
     feature dimension are written into the file and verified on load. This
     catches the case a directory cannot: the same arm re-run after its
     featurizer changed, which is exactly trap 6. A mismatch raises and names
     the file to delete.

The arm is read from the `ABL_ARM` environment variable or set by the runner
through `set_arm`. **There is no default.** A default is how an arm's results
end up in another arm's directory.

  Use, at the top of every arm runner, before importing axl_gat:

      import ablation_config as A
      A.set_arm("arm7_stereo")
      import axl_ensemble            # picks up A.CACHE_DIR through axl_gat

Nothing here reads or writes any other folder's cache. `code/training/` and
`code/tam-chemberta/` are never touched from this folder.
"""
import hashlib
import os

import numpy as np

# The arms of the project notes. The slug is the cache directory name;
# adding an arm means adding it here, which is the point: an arm that is not
# declared cannot quietly share another arm's directory.
ARMS = {
    "arm1_xgb_fp": "XGBoost, Morgan fingerprints only",
    "arm2_xgb_desc": "XGBoost, the six descriptors only",
    "arm3_xgb_both": "XGBoost, fingerprints plus descriptors",
    "arm4_gat_only": "GAT only",
    "arm5_stacked": "stacked GAT plus XGBoost, the baseline the others move against",
    "arm6_no_desc": "stacked without the physicochemical descriptors",
    "arm7_stereo": "stereochemistry on: fingerprint, atom chiral tag, bond E/Z",
    "arm9_ridge_intercept": "Ridge fit_intercept=True",
    "arm10_xgb_depth": "XGBoost max_depth sweep",
    "arm11_count_fp": "count-simulated Morgan fingerprints",
    # Stage 5.2, the widened-descriptor experiment.
    # the project notes, "The concrete descriptor plan".
    # Tabular only: every one is an XGBoost refit over a different
    # descriptor block, and none of them retrains a GAT. Runner is
    # 23_run_arm_descriptors.py, which holds the block definitions.
    "arm12_desc_curated_alone": "94 curated descriptors, one group per axis",
    "arm13_desc_curated_fp": "the curated block beside the Morgan bits",
    "arm14_desc_all_alone": "all 216 RDKit descriptors, fr_* kept",
    "arm15_desc_all_fp": "all 216 minus fr_*, beside the Morgan bits",
    "arm16_desc_ortho_alone": "|r| < 0.3 against heavy-atom count, fr_* kept",
    "arm17_desc_ortho_fp": "the size-orthogonal block beside the Morgan bits",
    "arm18_desc_all_fp_strict": "arm15 with the stricter 0.85 correlation cut",
    # Stage 5.1 / item 20 under our
    # feature-inclusion policy. Each one is arm 7 PLUS the feature named,
    # so the baseline is arm 7 and not arm 5: the chiral tag is staying,
    # and a delta against arm 5 would confound the two changes.
    "arm21_stereo_hybrid_ring": "arm 7 plus hybridization and atom ring membership",
    "arm19_stereo_hybrid": "arm 7 plus hybridization only (M5)",
    "arm20_stereo_ring": "arm 7 plus atom ring membership only (M6)",
    # Arm 22 sweeps the fingerprint; the variant is in the filename, as
    # arm 10 did for max_depth. Arm 23 is the candidate hero: arm 20's
    # featurization plus the curated 94 descriptors in BOTH branches.
    "arm22_fp_sweep": "fingerprint sweep: Morgan bits and radius, AtomPairs, RDKitFP, MACCS",
    "arm23_candidate_hero": "arm 20 plus the curated 94 descriptors and the chosen fingerprint",
    # The split-branch heroes, author's design: the tabular
    # branch takes 8,192 bits and the curated 94; the GAT head differs.
    "arm24_split_gat_nodesc": "8192 bits + curated 94 tabular; GAT head with NO descriptors",
    "arm25_split_gat_six": "8192 bits + curated 94 tabular; GAT head with the published six",
    # The GAT-head descriptor-count sweep,. Same tabular branch
    # as arms 24 and 25 throughout, so with arm 24 (0), arm 25 (6) and
    # arm 23 (94) these give a six-point dose-response curve.
    "arm26_gatdesc12": "8192+94 tabular; GAT head with the nested 12",
    "arm27_gatdesc24": "8192+94 tabular; GAT head with the nested 24",
    "arm28_gatdesc48": "8192+94 tabular; GAT head with the nested 48",
    "arm29_final_hybrid": "the best tabular configuration with the best GAT descriptor count",
    # NOT an ablation arm. The deliverable: arm 29's configuration retrained on
    # all 3,320 compounds for predicting unseen chemistry. Reports no accuracy
    # on its own training data; see the project notes,
    # "The two-model retraining protocol".
    "final_full3320": "arm 29 retrained on all 3,320; the prediction model",
    # The three architecture items queued, each the selected
    # configuration plus one change, measured against arm 29.
    "arm30_third_branch": "a third stacked branch on atom-pair fingerprints",
    "arm31_desc_projection": "descriptors projected through a learned Linear before concatenation",
    "arm32_attention_pool": "attention-weighted pooling beside max pooling",
    # on the because arm31 does not
    # test what it appears to. See the FEATURES entry below for the mechanism.
    "arm33_desc_proj_wide": "the WIDE 94-descriptor block projected into the "
                            "graph head, instead of concatenated raw",
}

MASTER_CSV = "axl_master_isomeric_clean.csv"
_CACHE_ROOT = "cache"

# --------------------------------------------------------------------------- #
#  What each arm changes about the FEATURES.
# --------------------------------------------------------------------------- #
# The arms differ in three places and nowhere else: the Morgan generator, the
# atom vector, and the bond vector, plus whether the six descriptors reach the
# model at all. Declaring that here rather than branching inside the featurizers
# keeps every difference between arms visible in one table, and it is what the
# cache signature's ndim field is checking against.
#
# An arm not named here gets the published configuration, which is deliberate:
# arms 1 to 3 and 5 differ from the hero in WHICH COLUMNS the runner feeds the
# model, not in how a molecule is featurized, so they must featurize identically
# or their comparison against the published rows means nothing.
DEFAULT_FEATURES = dict(
    morgan_chirality=False,   # includeChirality in GetMorganGenerator
    morgan_counts=False,      # countSimulation
    node_chiral_tag=False,    # atom chiral tag appended to the 31-dim vector
    edge_stereo=False,        # bond E/Z appended to the 6-dim vector
    use_descriptors=True,     # the six physicochemical descriptors at the head
    node_hybridization=False, # hybridization one-hot on the atom vector (M5)
    node_ring=False,          # atom-level IsInRing on the atom vector (M6)
    desc_block="six",         # TABULAR branch: "six" or "curated94"
    gat_desc_block=None,      # GAT head: None follows desc_block;
                              # "six", "curated94", "nested" or "none".
    gat_desc_n=None,          # with gat_desc_block='nested': how many,
                              # taken from descriptor_blocks.nested_gat_names
    gat_epochs=None,          # None uses GAT_OPTUNA's 150. Measured:
                              # 5.5% of 165 fold trainings stopped exactly AT 150
                              # and 25.5% at 140+, so the cap truncates training
                              # and is a pure, avoidable variance source.
    gat_head_concat=False,    # False averages all heads at every layer, which is
                              # the published behaviour. E2 measured the 8 heads'
                              # atom maps at 0.03 to 0.29 correlation, so averaging
                              # discards near-orthogonal representations. True
                              # concatenates in every layer but the last.
    gat_desc_proj=None,       # 5.3. None concatenates the descriptors raw, as
                              # published. An int projects them through a
                              # learned Linear to that width first, which is
                              # what Liu2026FerrGAT does and is implicated by
                              # 94 raw descriptors collapsing the graph branch.
    gat_attn_pool=False,      # 5.4. False is the published unweighted
                              # mean-and-max pooling. True adds a gated mean,
                              # which also yields per-atom weights for the
                              # explainability chapter.
                              # taken from descriptor_blocks.nested_gat_names
                              # use_descriptors=False still beats both.
    morgan_bits=2048,         # fingerprint width (arm 22)
    morgan_radius=2,          # fingerprint radius (arm 22)
)

FEATURES = {
    # Arm 7 is stereochemistry ON everywhere it is currently absent. M3 and M7
    # give the fingerprint and the atom tag; M8 is the bond half, which the arm
    # did NOT cover until this was added. the project notes,
    # "What Dr Nafie's twelve-point review actually changed here".
    "arm7_stereo": dict(morgan_chirality=True, node_chiral_tag=True,
                        edge_stereo=True),
    # Arm 6 removes the descriptor block from BOTH branches. The GAT head
    # shrinks from (hidden_dim * 2) + 6 to (hidden_dim * 2); the tabular half
    # is a column slice the runner applies.
    "arm6_no_desc": dict(use_descriptors=False),
    # Arm 11 is M4, count-simulated fingerprints. Tabular only.
    "arm11_count_fp": dict(morgan_counts=True),
    # Arms 19 to 21 inherit arm 7 EXACTLY and add one or both of M5 and M6.
    # Repeating arm 7's three switches rather than referencing them is
    # deliberate: FEATURES is read as a flat table, and an arm whose
    # baseline is implicit is how a delta ends up measuring two changes.
    "arm21_stereo_hybrid_ring": dict(morgan_chirality=True, node_chiral_tag=True,
                                     edge_stereo=True, node_hybridization=True,
                                     node_ring=True),
    "arm19_stereo_hybrid": dict(morgan_chirality=True, node_chiral_tag=True,
                                edge_stereo=True, node_hybridization=True),
    "arm20_stereo_ring": dict(morgan_chirality=True, node_chiral_tag=True,
                              edge_stereo=True, node_ring=True),
    # Arm 22 is tabular and builds its own fingerprints, so it needs only
    # chirality on; its widths are set per variant inside the runner.
    "arm22_fp_sweep": dict(morgan_chirality=True),
    # Arm 23 inherits ARM 20 exactly, not arm 19 and not arm 21.
    # Ring membership is in and hybridization is out, decided on the three
    # feature arms; see the project notes. morgan_bits and
    # morgan_radius are overwritten by the runner from arm 22's choice file.
    "arm23_candidate_hero": dict(morgan_chirality=True, node_chiral_tag=True,
                                 edge_stereo=True, node_ring=True,
                                 desc_block="curated94"),
    # Both inherit arm 20's featurization exactly. They differ from arm 23
    # in the GAT head only, which is the variable arm 23 got wrong: feeding
    # 94 descriptors to the graph branch cost it -0.067 / -0.049 at 0 of 3
    # seeds. Arm 24 removes them; arm 25 restores the published six, which
    # isolates the one step arm 6 never tested at 3 of 3 seeds.
    "arm24_split_gat_nodesc": dict(morgan_chirality=True, node_chiral_tag=True,
                                   edge_stereo=True, node_ring=True,
                                   desc_block="curated94", gat_desc_block="none",
                                   morgan_bits=8192, morgan_radius=2),
    "arm31_desc_projection": dict(morgan_chirality=True, node_chiral_tag=True, edge_stereo=True,
         node_ring=True, desc_block="curated94", morgan_bits=8192,
         morgan_radius=2, gat_desc_block="nested", gat_desc_n=6,
         gat_epochs=300, gat_head_concat=True, gat_desc_proj=16),
    "arm32_attention_pool": dict(morgan_chirality=True, node_chiral_tag=True, edge_stereo=True,
         node_ring=True, desc_block="curated94", morgan_bits=8192,
         morgan_radius=2, gat_desc_block="nested", gat_desc_n=6,
         gat_epochs=300, gat_head_concat=True, gat_attn_pool=True),
    # ---------------------------------------------------------------- arm 33
    # THE FUSION TEST arm31 IS NOT,
    #
    # WHY arm31 IS THE WRONG EXPERIMENT. It projects the SIX nested
    # descriptors, and this folder's own arms already measured that input as
    # worth nothing: arm24 (no descriptors in the head) scores R2 0.7735 and
    # arm25 (six, raw) scores 0.7765, a gap of 0.0030 that sits inside the
    # 0.008 stacked noise floor. Improving the fusion of an input that carries
    # no measurable signal cannot show much.
    #
    # WHERE RAW CONCATENATION ACTUALLY FAILS is the WIDE block, and the
    # mechanism is visible in HybridGAT.__init__:
    #     linear_input_dim = hidden_dim * 2 + desc_width
    # At hidden_dim 256 the graph contributes 512 columns. The curated 94 then
    # occupies 94 / 606 = 15.5% of the head's input, against 6 / 518 = 1.2%
    # for the nested six. A learned projection to 16 takes it to 16 / 528 =
    # 3.0%, the same order as the six-descriptor case.
    #
    # THE HYPOTHESIS, STATED BEFORE THE RUN: the wide block hurts because it
    # SWAMPS the pooled graph vector, not because descriptors are unhelpful.
    # If that is right, projection should recover the loss and this arm lands
    # at or above arm29. If it is wrong, the wide block is simply noisy and
    # projection changes nothing, which is also worth knowing and closes the
    # question either way.
    #
    # PROJECTION WIDTH 16 is taken from arm31 deliberately, so the two arms
    # differ in exactly one thing: which descriptor block is projected.
    "arm33_desc_proj_wide": dict(morgan_chirality=True, node_chiral_tag=True,
         edge_stereo=True, node_ring=True, desc_block="curated94",
         morgan_bits=8192, morgan_radius=2, gat_desc_block="curated94",
         gat_epochs=300, gat_head_concat=True, gat_desc_proj=16),
    "arm25_split_gat_six": dict(morgan_chirality=True, node_chiral_tag=True,
                                edge_stereo=True, node_ring=True,
                                desc_block="curated94", gat_desc_block="six",
                                morgan_bits=8192, morgan_radius=2),
    "arm26_gatdesc12": dict(morgan_chirality=True, node_chiral_tag=True,
          edge_stereo=True, node_ring=True, desc_block="curated94",
          morgan_bits=8192, morgan_radius=2, gat_desc_block="nested", gat_desc_n=12),
    "arm27_gatdesc24": dict(morgan_chirality=True, node_chiral_tag=True,
          edge_stereo=True, node_ring=True, desc_block="curated94",
          morgan_bits=8192, morgan_radius=2, gat_desc_block="nested", gat_desc_n=24),
    "arm28_gatdesc48": dict(morgan_chirality=True, node_chiral_tag=True,
          edge_stereo=True, node_ring=True, desc_block="curated94",
          morgan_bits=8192, morgan_radius=2, gat_desc_block="nested", gat_desc_n=48),
}


def feat(name):
    """The value of one feature switch for the selected arm.

    Raises if no arm is selected, for the same reason `cache_path` does: a
    featurizer silently answering with defaults is how an arm's data ends up
    looking like another arm's.
    """
    _require_arm()
    if name not in DEFAULT_FEATURES:
        raise KeyError(f"unknown feature switch {name!r}; known: "
                       f"{', '.join(sorted(DEFAULT_FEATURES))}")
    return FEATURES.get(ARM, {}).get(name, DEFAULT_FEATURES[name])


def features_banner():
    """Print every switch for the selected arm, so each run records its own."""
    _require_arm()
    changed = {k: feat(k) for k in DEFAULT_FEATURES
               if feat(k) != DEFAULT_FEATURES[k]}
    if changed:
        print(f"  [abl] features   = {changed}  (all others published defaults)")
    else:
        print(f"  [abl] features   = published defaults, unchanged")

ARM = None
CACHE_DIR = None


def set_arm(arm):
    """Select the arm and point CACHE_DIR at its own directory.

    ONE ARM PER PROCESS, enforced. `axl_gat` binds `CACHE_DIR` to this value at
    import time, so switching arms afterwards would leave that module pointing
    at the previous arm's directory while this one moved on: the same
    module-namespace trap as, with a silently misplaced cache
    as the payoff. Arms are hours apart in practice, so one per process costs
    nothing.
    """
    global ARM, CACHE_DIR
    if arm not in ARMS:
        raise ValueError(
            f"unknown arm {arm!r}. Declare it in ablation_config.ARMS first; "
            f"known arms: {', '.join(sorted(ARMS))}")
    if ARM is not None and ARM != arm:
        raise RuntimeError(
            f"this process already selected arm {ARM!r} and cannot switch to "
            f"{arm!r}. axl_gat.CACHE_DIR was bound at import and would still "
            f"point at {ARM!r}. Run one arm per process.")
    ARM = arm
    CACHE_DIR = os.path.join(_CACHE_ROOT, arm)
    os.makedirs(CACHE_DIR, exist_ok=True)
    print(f"[abl] arm          = {arm}  ({ARMS[arm]})")
    print(f"[abl] writes cache = {os.path.abspath(CACHE_DIR)}")
    print(f"[abl] master       = {MASTER_CSV}  md5 {master_md5()[:8]}")
    return CACHE_DIR


def _require_arm():
    if ARM is None:
        raise RuntimeError(
            "no arm selected. Call ablation_config.set_arm(...) or set the "
            "ABL_ARM environment variable BEFORE importing axl_gat. There is "
            "no default on purpose: a default is how one arm's cache ends up "
            "holding another arm's results.")


def master_md5():
    with open(MASTER_CSV, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def cache_path(name):
    _require_arm()
    return os.path.join(CACHE_DIR, name)


def signature(ndim):
    """What must match for a cached npz to be reusable."""
    return np.array([ARM, master_md5(), str(int(ndim))], dtype=object)


def save_npz(name, ndim, **arrays):
    """Save into this arm's directory with the signature embedded."""
    p = cache_path(name)
    np.savez(p, __signature__=signature(ndim), **arrays)
    print(f"  [abl] cached {p}")
    return p


def load_npz(name, ndim):
    """Load only if the signature matches; otherwise raise and say what to do.

    Returns None when the file does not exist, so callers keep their usual
    "compute it then" branch.
    """
    p = cache_path(name)
    if not os.path.exists(p):
        return None
    d = np.load(p, allow_pickle=True)
    if "__signature__" not in d.files:
        raise RuntimeError(
            f"{p} carries no signature, so it predates per-arm caching and "
            f"cannot be attributed to an arm. Delete it and re-run.")
    got = [str(x) for x in d["__signature__"]]
    want = [str(x) for x in signature(ndim)]
    if got != want:
        raise RuntimeError(
            f"cache signature mismatch in {p}\n"
            f"  cached : arm={got[0]} master={got[1][:8]} ndim={got[2]}\n"
            f"  current: arm={want[0]} master={want[1][:8]} ndim={want[2]}\n"
            f"The featurizer, the master or the arm has changed since this "
            f"file was written (trap 6). Delete this file and "
            f"re-run the arm; do not let a stale cache load.")
    return d


if os.environ.get("ABL_ARM"):
    set_arm(os.environ["ABL_ARM"])
