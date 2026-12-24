"""
15_blend_sweep.py  --  is the Ridge meta-learner the right blend, or would a
fixed weight do better on the compounds that actually matter?

THE QUESTION, AUTHOR'S,. The Ridge is fitted to minimize squared
error on out-of-fold predictions drawn from the TRAINING distribution. That is
provably right when deployment matches training. It does not here: the 44 sit
at median max Tanimoto 0.395 against a 303,040-compound kinase corpus.

THE EVIDENCE THAT PROMPTED IT.

  * On the held-out test split the Ridge is worth -0.0003 R2 against a fixed
    50-50 over six splits (0.7897 against 0.7900,
    results/finetune_test_predictions.csv). It buys nothing in domain.
  * On the 74, arm 29 measured tabular Spearman 0.127 against GAT 0.316, with
    the Ridge putting ~0.61 on the TABULAR branch and the blend landing at
    0.175 - inheriting the worse ranker. the project notes calls that
    "a plausible mechanism, not a proven one, and the obvious thing to
    investigate if this is reopened".

WHAT THIS SWEEPS. pred = w * tabular + (1 - w) * graph, for w in
0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0, with the fitted Ridge reported beside
them on identical predictions.

RMSE AND RANKING PULL IN OPPOSITE DIRECTIONS, which is why both are reported
per weight and never combined into one score. The GAT ranks better out of
domain but is badly biased (-1.221 against -0.841), so weighting it up improves
Spearman and worsens RMSE. **The deliverable is a ranked shortlist, not a
potency estimate**, so ranking is the metric that should decide - but that is
ours call and this script does not make it.

TRAP 5 STANDS. `Ridge(alpha=1, fit_intercept=False)` is unchanged and is still
fitted and reported. Nothing here alters a published blend weight; any fixed
weight adopted would be a NEW model reported alongside, never a retroactive
edit to the paper's numbers.

PER-BRANCH PREDICTIONS ARE SAVED so that any future re-weighting is free
instead of another 35 minutes of GPU:
  results/blend_sweep_preds_test.csv
  results/blend_sweep_preds_ext74.csv
  results/blend_sweep_preds_novel44.csv

Outputs: results/blend_sweep.csv, results/blend_sweep_novel44.csv

Run:  cd code/pretrain-finetune
      python -u 15_blend_sweep.py
"""
import os
import time
import json
import faulthandler
# Aliased because _run() uses `gc` as a loop variable for the graph config,
# which makes the bare name local to the whole function.
import gc as _gc

os.environ.setdefault("ABL_ARM", "optuna_search")

import numpy as np
import pandas as pd

import pf_config as C

ENC_DIMS = dict(hidden_dim=256, heads=8, num_layers=3)

# w is the TABULAR share; the graph branch gets 1 - w.
WEIGHTS = [0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0]

# THE CONTROL on the The pIC50 run
# changed the ENCODER and the MASTER together, so its +0.0703 ranking gain on
# the graph branch cannot be attributed to either alone. Running this same
# script with the ARCHIVED 169k encoder on the SAME 3,797 master isolates the
# encoder: every other thing is held fixed. Outputs are tagged so a control
# can never overwrite the run it is being compared against.
import argparse as _argparse
_AP = _argparse.ArgumentParser()
_AP.add_argument("--encoder", default=None,
                 help="encoder checkpoint path; default is the live one")
_AP.add_argument("--tag", default="",
                 help="suffix for every output file, e.g. _ctrl169k")
# POTENCY WEIGHTING. Measured that day: on the 73, bias
# -0.8212 accounts for 75% of the MSE, and removing it would take RMSE from
# 0.9489 to 0.4756. The cause is distributional, not a model fitting defect: the
# training master averages pIC50 6.84 with 14.7% above 8.0, while the 73
# average 8.35 with 80.8% above 8.0. A squared-error objective fitted to the
# master's frequencies regresses potent compounds toward a weak mean.
#
# "flat" reweights the objective so every potency level counts equally rather
# than in proportion to how common it is in the training set. The weights are
# computed from TRAINING labels ONLY and never from the 73 or the 44; using
# the external set's distribution would be fitting on the test set.
_AP.add_argument("--weighting", default="none",
                 choices=["none", "flat", "upper"],
                 help="sample weighting of the objective by pIC50")
# STEP 3,. Both branches minimize squared error while the reported
# metric is Spearman, and Spearman is invariant to the constant offset that
# dominates the error. "rank" adds a pairwise RankNet term to the GRAPH branch
# only: XGBoost's ranking objectives need group structure and stop emitting a
# calibrated pIC50, which would break the blend and the intervals.
_AP.add_argument("--objective", default="mse", choices=["mse", "rank"],
                 help="graph-branch loss: squared error, or squared error "
                      "plus a pairwise ranking term")
# STEP 4. The encoder saturates at 256/8/3 over 36-dim atom features (CKA
# 0.9783 between two corpora), so the only route to a different representation
# is a different architecture. Both the pre-trained encoder and the fine-tuned
# model must use the SAME dims or the weights do not transfer.
_AP.add_argument("--enc-dims", default="256,8,3",
                 help="hidden,heads,layers for the encoder and the fine-tune")
# STEP 5. Swap the fine-tuning master, for the TAM expansion arm.
_AP.add_argument("--master", default=None,
                 help="path to a fine-tuning master; default is the run master")
# QUEUE ITEM D,. Step 8 (20_xgb_warmstart.py) measured continued
# boosting on the TABULAR BRANCH ALONE: ranking -0.0212, but RMSE -0.0784 in
# 6 splits of 6 and bias +0.1146, the largest movement in that bias measured.
# This flag puts the same warm start INSIDE the full ensemble, because a
# branch-level calibration gain may or may not survive the blend.
#
# READ ITS RESULT WITH THIS RESERVATION, which is inherited from step 8 and is
# deliberately reproduced rather than fixed here. The base model was fitted on
# RAW corpus features; the AXL branch scales its 94 descriptors per fold. The
# frozen trees that split on a Morgan bit stay valid (bits are never scaled),
# the ones that split on a descriptor do not. So part of what the base model
# contributes is a roughly constant offset, which is consistent with step 8's
# finding that warm-starting transfers CALIBRATION rather than ordering.
# Fixing the mismatch is a separate experiment; changing it here would mean
# this arm is not a one-factor comparison against step 8.
_AP.add_argument("--xgb-warmstart", action="store_true",
                 help="continue boosting the tabular branch from the "
                      "pan-kinase base model in checkpoints/")
# QUEUE ITEM B,. Read a TAGGED tuned-graph file instead of
# optuna_gat_best.json, so a re-search at a new geometry can be validated
# without redefining what every arm measured  means.
_AP.add_argument("--tuned-gat", default=None,
                 help="path to a tagged optuna_gat_best*.json")
# THE WARM-START FIX,. --xgb-warmstart above inherits a feature-space
# mismatch from step 8: the base model was fitted on RAW corpus descriptors
# while this branch standardizes its 94 descriptors per fold. A frozen tree
# node reading "MolWt < 350" then meets standardized input, so every
# continuation row goes the same way and the tree emits a near-constant. Trees
# splitting on Morgan bits are unaffected, because bits are never scaled.
#
# THIS FLAG WAS THE CHEAP FIX AND ITS GATE REFUSED IT,. It puts the
# CONTINUATION in the base's space by dropping the scaler. See
# --xgb-warmstart-perfold below, which is the fix that was adopted: it moves
# the BASE into the continuation's space instead. The cost estimate that
# originally argued against that option was wrong by an order of magnitude, a
# base fit being 1.3 minutes rather than the many assumed.
#
# IT IS ONLY LEGITIMATE IF SCALING IS A NO-OP FOR THIS BRANCH. Tree splits are
# invariant to a monotone transform and StandardScaler is affine with positive
# scale, so in exact arithmetic the reachable partitions are identical; with
# tree_method="hist" the quantile sketch is equivariant too. Floating point can
# still flip a tie. That is an assumption about an implementation, not a
# theorem about the code, so 23_scale_gate.py MEASURES it and the queue will
# not run this arm unless it passes.
_AP.add_argument("--xgb-raw-desc", action="store_true",
                 help="skip descriptor standardization in the tabular branch, "
                      "so it shares the warm-start base model's feature space")
# THE WARM-START FIX THAT SURVIVED ITS GATE,.
#
# --xgb-raw-desc above was the cheap fix and 23_scale_gate.py REFUSED it.
# Dropping the scaler is not the no-op the theory promised: mean |delta
# Spearman| 0.0147 against a 0.0100 threshold, worst single prediction moving
# 0.152 pIC50. The cause is floating-point tie-breaking at histogram bin
# edges. On scaffold seed 42 the two spaces agreed to 4.77e-07, exactly as the
# monotone-invariance argument predicts; on random seed 42 one bin boundary
# moved, a split flipped, and every tree below that node diverged. So the
# effect is chaotic, not proportional, and an arm using that flag would vary
# two things at once.
#
# THIS FLAG IS THE OTHER IMPLEMENTATION. Instead of moving the AXL data into
# the base model's space, it refits the base model inside the AXL data's
# space: for EVERY fit, the corpus descriptors are transformed by that fit's
# own scaler and a fresh base model is trained. The AXL branch is then
# byte-identical to the cold control and the warm start is the only difference.
#
# WHY PER FIT AND NOT PER SPLIT. Each of the 5 OOF folds fits its scaler on
# its own inner rows and the final refit fits on all of train+val, so a single
# base per split would mismatch the folds slightly. After the gate showed a
# slight mismatch can move a prediction by 0.15, "slightly" is not good
# enough. That is 36 base fits, and at the 1.3 minutes step 8 measured for
# 400 trees over 262,320 compounds it costs about 50 minutes.
_AP.add_argument("--xgb-warmstart-perfold", action="store_true",
                 help="warm start with the base model REFITTED inside each "
                      "fit's own scaled feature space (the correct fix)")
# THE DESCRIPTOR-FUSION ARM,
#
# THE QUESTION. The graph head currently receives six nested descriptors
# CONCATENATED RAW. The architecture this project follows reports a learned
# projection as worth about 1.4% AUC. An arm testing that on the six was
# already defined in `ablation-experiment/`, but it tests the wrong thing:
# that folder's own arms measured six-raw against none at 0.7765 vs 0.7735,
# a gap of 0.0030 that sits INSIDE the 0.008 noise floor, so there is no
# signal there whose fusion could be improved.
#
# WHERE RAW CONCATENATION ACTUALLY FAILS is the WIDE block. In HybridGAT,
# `linear_input_dim = hidden_dim * 2 + desc_width`, so at hidden_dim 384 the
# graph contributes 768 columns and the curated 94 takes 94/862 = 10.9% of
# the head's input, against 6/774 = 0.8% for the nested six. Projected to 16
# it is 16/784 = 2.0%.
#
# HYPOTHESIS, RECORDED BEFORE THE RUN: the wide block hurts because it SWAMPS
# the pooled graph vector, not because descriptors are unhelpful. If so,
# wide-proj16 beats wide-raw and may beat the incumbent six-raw. If not, the
# wide block is simply noisy and projection changes nothing. Either result
# closes the question; the arm in `ablation-experiment/` cannot.
#
# wide-raw exists so the comparison is ONE FACTOR: wide-raw against
# wide-proj16 isolates the PROJECTION with the block held wide.
_AP.add_argument("--gat-desc", default=None,
                 choices=["six-raw", "wide-raw", "wide-proj16"],
                 help="what the GRAPH HEAD receives: the incumbent six "
                      "concatenated raw, the curated 94 raw, or the curated "
                      "94 projected through a learned layer to 16")
# CRASH SAFETY, Arm 1 of the descriptor-
# fusion queue died with rc=139, a segfault with no traceback, after five of
# six splits, and lost all five because every result was held in memory until
# the loop ended. Each split is now written to results/partial/ the moment it
# finishes, and --resume skips a split already written. A split is
# self-contained: set_seed, get_split, KFold, XGBoost and both gat_train calls
# are all seeded by `seed` inside it, so a resumed split is the same procedure
# as an uninterrupted one. A partial written under a DIFFERENT configuration
# is refused, never merged.
_AP.add_argument("--resume", action="store_true",
                 help="skip splits already saved in results/partial/ by a run "
                      "with the SAME configuration; refuses a mismatch")
# ATTENTION-WEIGHTED POOLING,; plan item 5.4
# in the project notes. The graph branch summarises a molecule by
# the plain mean and the max of its atom vectors, so every atom weighs the
# same in the mean. With --attn-pool a learned gate gives each atom a weight
# in (0, 1) and the mean becomes a weighted mean. The max is unchanged, so the
# head's input width does not move, and the gate sits AFTER the encoder, so
# the pre-trained encoder loads exactly as before.
#
# The plan puts the accuracy gain at about 1% AUC, the same order as this
# project's noise, so a null is the likely accuracy result. The other reason
# to run it is the per-atom weights, written to
# blend_sweep_atomweights<tag>.csv for the explainability chapter, from the
# model the paper actually reports.
# EXPLAINABILITY WEIGHTS,. Off by default, so every arm measured
# before this date reruns bit-identically. When on, each split's FINAL models
# (graph and tabular, trained on all of train+val) are written to
# checkpoints/xai_{gat,xgb}<tag>_<regime>_<seed>.{pt,json}. It refuses to
# overwrite an existing file rather than silently replacing weights a figure
# was already built from.
_AP.add_argument("--save-weights", action="store_true",
                 help="persist each split's final graph and tabular models for "
                      "the explainability chapter; never overwrites")
# SPLIT FILTER, for the explainability run only. Six splits cost
# about 3.5 h and the explainability chapter does not need the random regime:
# 20.5% of its held-out compounds have a stereo twin in training
# and the standing rule is to lead with
# scaffold. Scaffold x 3 seeds is 3 splits, about 1 h 45.
#
# A FILTERED RUN PRODUCES A PARTIAL RESULT TABLE. That is why it must carry its
# own --tag: the aggregate CSV it writes covers only the splits it ran and must
# never sit where a full arm's table sits. The guard below enforces it.
_AP.add_argument("--only-regime", default=None, choices=["random", "scaffold"],
                 help="run one split regime instead of both; requires a --tag "
                      "not already used by a full arm")
_AP.add_argument("--attn-pool", action="store_true",
                 help="attention-weighted mean pooling beside max pooling in "
                      "the graph branch; also writes per-atom weights")
_A = _AP.parse_args()
ENC_PATH = _A.encoder or os.path.join(C.CKPT_DIR, "encoder_pretrained.pt")
TAG = _A.tag
WEIGHTING = _A.weighting
OBJECTIVE = _A.objective
_ed = [int(x) for x in _A.enc_dims.split(",")]
ENC_OVERRIDE = dict(hidden_dim=_ed[0], heads=_ed[1], num_layers=_ed[2])
MASTER_OVERRIDE = _A.master
PERFOLD_WARM = bool(_A.xgb_warmstart_perfold)
# None leaves SEARCH_FEATURES untouched, so every arm measured before
# is bit-identical.
GAT_DESC = {
    None: None,
    "six-raw": dict(gat_desc_block="nested", gat_desc_n=6, gat_desc_proj=None),
    "wide-raw": dict(gat_desc_block="curated94", gat_desc_n=None,
                     gat_desc_proj=None),
    "wide-proj16": dict(gat_desc_block="curated94", gat_desc_n=None,
                        gat_desc_proj=16),
}[_A.gat_desc]
ATTN_POOL = bool(_A.attn_pool)
SAVE_WEIGHTS = bool(_A.save_weights)   # explainability weights,
ONLY_REGIME = _A.only_regime           # split filter,

# --xgb-warmstart-perfold implies a warm start; it only changes where the base
# model comes from. Setting both is harmless and means the same thing.
WARMSTART = bool(_A.xgb_warmstart) or PERFOLD_WARM
RAW_DESC = bool(_A.xgb_raw_desc)
if PERFOLD_WARM and RAW_DESC:
    raise SystemExit("--xgb-warmstart-perfold and --xgb-raw-desc are the two "
                     "rival fixes for the same defect. Pick one; running both "
                     "would leave the feature spaces matched for a reason "
                     "nobody could later reconstruct.")
TUNED_GAT_PATH = _A.tuned_gat
RANK_W = 1.0     # weight of the pairwise term relative to squared error
RANK_MIN = 0.10  # ignore pairs whose true potencies differ by less than this

BIN = 0.5      # pIC50 bin width for inverse-frequency weighting
WCAP = 10.0    # no single compound may weigh more than 10x the mean


def potency_weights(y, mode=None):
    """Sample weights from TRAINING labels only. Mean 1, so the effective
    learning rate and the n_estimators scale are unchanged.

    "flat": inverse frequency over BIN-wide pIC50 bins. A compound in a rare
    potency band counts more, so the objective stops being dominated by the
    crowded middle of the training distribution.
    """
    mode = WEIGHTING if mode is None else mode
    y = np.asarray(y, dtype=float)
    if mode == "none":
        return np.ones(len(y))
    if mode == "upper":
        # WHY "flat" IS NOT THE ANSWER, measured before running either:
        # inverse frequency upweights BOTH tails, so the weight share above
        # pIC50 7 went 45.5% -> 44.3%, i.e. nowhere, while the 126 compounds
        # below pIC50 5 took 22.8% of the mass. That cannot fix a NEGATIVE
        # bias and could deepen it.
        #
        # "upper" is a MONOTONE RAMP: weight 1 at or below the training
        # median, rising linearly with potency above it. Monotone in y, one
        # obvious shape, no tuned parameter, and it leaves the weak tail
        # alone. The justification is the deliverable and not the test set:
        # this model exists to find POTENT compounds, so an error at pIC50 4
        # does not matter and an error at pIC50 9 does. The median is taken
        # from TRAINING labels only.
        med = float(np.median(y))
        w = 1.0 + np.maximum(0.0, y - med)
        w = np.minimum(w / w.mean(), WCAP)
        return w / w.mean()

    lo = np.floor(y.min() / BIN) * BIN
    hi = np.ceil(y.max() / BIN) * BIN + BIN
    edges = np.arange(lo, hi + BIN, BIN)
    idx = np.clip(np.digitize(y, edges) - 1, 0, len(edges) - 2)
    cnt = np.bincount(idx, minlength=len(edges) - 1).astype(float)
    w = 1.0 / np.maximum(cnt[idx], 1.0)
    w = w / w.mean()
    # CAP, added before the first run. Uncapped inverse frequency reached 237x
    # on this master: a single compound in a near-empty bin would have
    # dominated the gradient and the tree splits. WCAP bounds any one
    # compound's influence while leaving the shape of the reweighting intact.
    w = np.minimum(w, WCAP)
    return w / w.mean()


def main():
    C.banner("blend sweep :: Ridge against fixed tabular/graph weights")
    lock = C.acquire_lock("blend_sweep" + TAG)
    try:
        _run()
    finally:
        C.release_lock(lock)


def _run():
    # OVERWRITE GUARD,. A filtered or weight-saving run is not a
    # full arm, so it must not land on a full arm's result table. The reported
    # configurations' CSVs carry the numbers the paper quotes and a rerun
    # would replace them with something non-identical: this sweep is NOT
    # deterministic, so even the same configuration re-fits to slightly
    # different predictions.
    if (ONLY_REGIME or SAVE_WEIGHTS):
        _clash = os.path.join(C.RESULTS_DIR, f"blend_sweep{TAG}.csv")
        if os.path.exists(_clash):
            raise SystemExit(
                f"  STOP: {os.path.basename(_clash)} already exists and this is "
                f"a partial or weight-saving run, which must not overwrite a "
                f"full arm's table.\n"
                f"  Use a --tag of its own, for example "
                f"'{TAG or '_arm'}_xai'.")
        if not TAG:
            raise SystemExit(
                "  STOP: --only-regime and --save-weights both require an "
                "explicit --tag, so their partial outputs cannot be mistaken "
                "for a full arm's.")
    import ablation_config as A
    A.set_arm("optuna_search")
    _feat = dict(C.SEARCH_FEATURES)
    if GAT_DESC is not None:
        _feat.update(GAT_DESC)
        print(f"  GAT HEAD : {_A.gat_desc}  ->  "
              f"block={_feat['gat_desc_block']} n={_feat.get('gat_desc_n')} "
              f"proj={_feat.get('gat_desc_proj')}")
    if ATTN_POOL:
        _feat["gat_attn_pool"] = True
        print("  POOLING  : attention-weighted mean beside max "
              "(gat_attn_pool); per-atom weights will be written")
    A.FEATURES["optuna_search"] = _feat

    import torch
    import torch.nn as nn
    from torch_geometric.loader import DataLoader as GeoLoader
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from scipy.stats import spearmanr
    import xgboost as xgb

    import axl_common
    # THE 3,797 EXPANDED MASTER. This is the script that
    # scores the 74 and the 44 for the pIC50 run, so it must fine-tune on the
    # same master 03_finetune.py does or its numbers describe a different
    # model. NEW PARTITIONS follow: the test-split column is comparable only
    # within this run, while the 74 and the 44 stay comparable across runs
    # because they are external to every split.
    axl_common.MASTER_CSV = MASTER_OVERRIDE or C.RUN_MASTER_CSV
    print(f"  MASTER   : {os.path.basename(axl_common.MASTER_CSV)}")
    from axl_common import get_split, featurize_tabular, n_morgan, compute_metrics
    from axl_ensemble import XGB_ENS_PARAMS
    from axl_gat import (build_graphs, scale_graphs, HybridGAT, GAT_OPTUNA,
                         edge_dim)
    # A segfault in native code (RDKit, torch, XGBoost) prints the Python stack
    # of every thread to stderr, which the launchers send to the log; without
    # it rc=139 arrives with no trace, as. Enabled only AFTER
    # torch_geometric has imported, because on Windows faulthandler also
    # reports CAUGHT exceptions, and the known torch-scatter DLL mismatch
    # raises three of them (0xc0000139) at import that are then survived.
    faulthandler.enable(all_threads=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nb = n_morgan()
    print(f"  device: {dev} | fingerprint {nb} bits + curated 94")

    tx, why_x = C.load_tuned_xgb()
    tg, why_g = C.load_tuned_gat(TUNED_GAT_PATH)
    if tx is None or tg is None:
        raise SystemExit(f"  STOP: tabular {why_x}; graph {why_g}")
    print(f"  tuned tabular: {why_x}\n  tuned graph  : {why_g}")
    if TUNED_GAT_PATH:
        print(f"  TUNED GRAPH FROM: {TUNED_GAT_PATH}  (NOT the default "
              f"optuna_gat_best.json)")

    # ---- queue item D: the warm-start base model ---------------------------
    base_booster = None
    corpus = {}
    if PERFOLD_WARM:
        feat = os.path.join(C.CACHE_DIR, "warmstart_corpus_features.npz")
        if not os.path.exists(feat):
            raise SystemExit(
                f"  STOP: --xgb-warmstart-perfold needs {feat}, the featurized "
                f"corpus written by 20_xgb_warmstart.py. Rebuilding it takes "
                f"about 35 minutes; run that script first rather than "
                f"featurising 262,444 compounds again here.")
        _z = np.load(feat)
        _Xc, _yc = _z["X"], _z["y"]
        if _Xc.shape[1] != nb + 94:
            raise SystemExit(
                f"  STOP: corpus feature width {_Xc.shape[1]} != {nb + 94}. "
                f"The corpus and the AXL branch must share a column space "
                f"exactly or the frozen trees read the wrong columns.")
        _bp = {k: v for k, v in tx.items() if k != "early_stopping_rounds"}
        _bp["n_estimators"] = 400          # step 8's BASE_TREES, held fixed
        corpus.update(work=_Xc, desc_raw=_Xc[:, nb:].copy(), y=_yc,
                      params=_bp, n_fits=0)
        # Needed by the best_iteration arithmetic below, exactly as in the
        # fixed-base branch: best_iteration indexes the whole booster, so the
        # base's own trees must be subtracted to get the count of NEW trees.
        n_base = int(_bp["n_estimators"])
        print(f"  XGB WARM START, PER-FOLD BASE: corpus {_Xc.shape}, "
              f"{n_base} trees refitted per fit")
        print(f"                  the base is trained inside EACH fit's own "
              f"scaled space, so\n                  the AXL branch is "
              f"identical to the cold control and the warm\n                  "
              f"start is the only difference. 36 refits, about 50 min.")
    elif WARMSTART:
        base_p = os.path.join(C.CKPT_DIR, "xgb_warmstart_base.json")
        if not os.path.exists(base_p):
            raise SystemExit(
                f"  STOP: --xgb-warmstart needs {base_p}, which is written by "
                f"20_xgb_warmstart.py. Run that first; it is not rebuilt here "
                f"because a second base model fitted with a different seed "
                f"would not be the thing step 8 measured.")
        _bp = {k: v for k, v in tx.items() if k != "early_stopping_rounds"}
        _base = xgb.XGBRegressor(**_bp)
        _base.load_model(base_p)
        base_booster = _base.get_booster()
        n_base = base_booster.num_boosted_rounds()
        print(f"  XGB WARM START: {n_base} frozen trees from {base_p}")
        if RAW_DESC:
            print("                  descriptors RAW, so the frozen trees and "
                  "the new data\n                  share one feature space "
                  "(the 2026-09-23 fix)")
        else:
            print("                  descriptors STANDARDISED while the base "
                  "was fitted RAW:\n                  this reproduces step 8's "
                  "mismatch on purpose, as its control")
        print(f"                  continued boosting appends new trees fitted "
              f"to the residuals;\n                  the pre-trained trees are "
              f"frozen, not adapted")
    else:
        n_base = 0

    if not os.path.exists(ENC_PATH):
        raise SystemExit(f"  STOP: no encoder at {ENC_PATH}")
    enc = torch.load(ENC_PATH, map_location="cpu", weights_only=False)
    _ef = enc.get("features") or enc.get("arm29_features") or {}
    # ENCODER keys only, split out. `gat_desc_block`
    # and `gat_desc_n` set the width of `global_features`, which
    # is concatenated into the HEAD after pooling and cannot
    # affect a single encoder tensor. Checking them here refused a
    # perfectly loadable encoder whenever the descriptor block
    # changed. Atom and bond widths are still checked
    # independently by `assert_encoder_compatible` below.
    if C.encoder_features(_ef) != C.encoder_features(C.SEARCH_FEATURES):
        raise SystemExit("  STOP: encoder graph switches differ from "
                         f"SEARCH_FEATURES.\n  encoder: "
                         f"{C.encoder_features(_ef)}\n  wanted : "
                         f"{C.encoder_features(C.SEARCH_FEATURES)}")
    print(f"  ENCODER  : {ENC_PATH}")
    print(f"             epoch {enc.get('epoch')}, pre-train val_rmse "
          f"{enc.get('val_rmse')}")
    if TAG:
        print(f"  TAGGED RUN, output tag {TAG}: it will NOT overwrite the "
              f"main results")
    _WDESC = {
        "none": "plain squared error, the published behaviour",
        "flat": "inverse frequency over pIC50 bins; weights BOTH tails up",
        "upper": "monotone ramp: weight 1 at or below the training median, "
                 "rising linearly with potency above it",
    }
    print(f"  WEIGHTING: {WEIGHTING}  ({_WDESC.get(WEIGHTING, '?')})")
    print(f"  OBJECTIVE: {OBJECTIVE}"
          + (f"  (squared error + {RANK_W}x pairwise RankNet on pairs "
             f"differing by > {RANK_MIN} pIC50, GRAPH branch only)"
             if OBJECTIVE == "rank" else "  (squared error only)"))
    if WEIGHTING != "none":
        print(f"             cap {WCAP}x, mean 1, bin {BIN}; weights come "
              f"from TRAINING labels ONLY, never the 73 or the 44")

    # The two arms. Only the hyperparameters differ.
    tuned_g = dict(tg); tuned_g.update(ENC_OVERRIDE)
    if ENC_OVERRIDE != ENC_DIMS:
        print(f"  ENC DIMS : {ENC_OVERRIDE}  (NOT the searched 256/8/3; the "
              f"tuned lr, dropout and weight decay are being used outside the "
              f"architecture they were searched in - exploratory arm)")
    inc_g = dict(init="scratch", enc_lr_mult=1.0,
                 hidden_dim=GAT_OPTUNA["hidden_dim"], heads=GAT_OPTUNA["heads"],
                 num_layers=GAT_OPTUNA["num_layers"],
                 dropout=GAT_OPTUNA["dropout_rate"], lr=GAT_OPTUNA["lr"],
                 weight_decay=GAT_OPTUNA["weight_decay"],
                 batch_size=GAT_OPTUNA["batch_size"])
    # TUNED ONLY, to halve the runtime.
    # COST OF THIS: no controlled "before" on the same splits at the same
    # width. Comparison falls back to the historical numbers below, which were
    # measured at a different fingerprint width and training-set size. Treat
    # any delta against them as indicative, not controlled.
    ARMS = {"tuned": (dict(tx), tuned_g)}
    HIST = {"old model of record, the 74": dict(RMSE=0.9652, MAE=0.8314,
                                                Spearman=0.3955, bias=-0.8290),
            "arm 29, the 74": dict(RMSE=1.0961, MAE=0.9658,
                                   Spearman=0.1753, bias=-0.9658)}
    print(f"  ARMS: tuned only (incumbent skipped on instruction)")
    print(f"  tuned graph    : init={tuned_g['init']} "
          f"enc_lr_mult {tuned_g['enc_lr_mult']:.3f} lr {tuned_g['lr']:.5f}\n",
          flush=True)

    novel = pd.read_csv(C.NOVEL_44_CSV)
    ext = pd.read_csv(C.EXTERNAL_74_CSV)
    ext = ext[ext["pIC50"].notna()].reset_index(drop=True)
    y_ext = ext["pIC50"].to_numpy(float)
    print(f"  external {len(ext)} with measured pIC50 | novel {len(novel)}\n",
          flush=True)

    # The scaler from the most recent scale_tab call. PERFOLD_WARM needs it to
    # put the corpus in the same space as the data about to be fitted, and
    # reading it back out beats threading it through every call site and
    # changing signatures the cold path depends on.
    last_scaler = {}
    # Per-atom pooling weights from the most recent gat_train(collect_atoms=
    # True) call, one list per predicted set, one array per molecule. Same
    # read-back pattern as last_scaler, for the same reason.
    last_atoms = {}

    def atom_weights(m, graphs):
        """Per-atom gate weights, sigmoid(gate(x)), for each molecule in
        `graphs`, in order. Read through a forward hook on HybridGAT.gate, so
        the model code is untouched and the values are exactly the ones the
        pooling used. Atom order is RDKit's, as smiles_to_graph builds it."""
        got = {}
        hook = m.gate.register_forward_hook(
            lambda _mod, _inp, out: got.__setitem__("z", out.detach()))
        res = []
        try:
            with torch.no_grad():
                for d in GeoLoader(graphs, batch_size=256):
                    d = d.to(dev)
                    m(d)
                    w = torch.sigmoid(got["z"]).view(-1).cpu().numpy()
                    ptr = d.ptr.cpu().numpy()
                    res += [w[ptr[i]:ptr[i + 1]] for i in range(len(ptr) - 1)]
        finally:
            hook.remove()
        return res

    def scale_tab(A_, *rest):
        # RAW_DESC leaves the 94 descriptors in their natural units so the
        # tabular branch shares the warm-start base model's feature space.
        # Default is off, so every arm measured earlier is unchanged.
        if RAW_DESC:
            last_scaler["sc"] = None
            return [A_] + list(rest)
        sc = StandardScaler().fit(A_[:, nb:])
        last_scaler["sc"] = sc
        out = [np.hstack([A_[:, :nb], sc.transform(A_[:, nb:])])]
        for B_ in rest:
            out.append(np.hstack([B_[:, :nb], sc.transform(B_[:, nb:])]))
        return out

    def base_for(seed):
        """A base booster trained on the corpus in the CURRENT fit's feature
        space. Returns the fixed raw-fitted booster when PERFOLD_WARM is off.

        The corpus matrix is loaded once and only its 94 descriptor columns are
        overwritten per call, so this costs one 99 MB transform rather than a
        2.25 GB copy each time."""
        if not PERFOLD_WARM:
            return base_booster
        sc = last_scaler.get("sc")
        if sc is None:
            raise SystemExit("  STOP: no scaler available for the per-fold "
                             "base refit. scale_tab must run first.")
        corpus["work"][:, nb:] = sc.transform(corpus["desc_raw"])
        m = xgb.XGBRegressor(random_state=42, **corpus["params"])
        m.fit(corpus["work"], corpus["y"])
        corpus["n_fits"] += 1
        return m.get_booster()

    def gat_train(cfg, g_tr, seed, g_preds, collect_atoms=False, save_as=None):
        """`save_as` added for the explainability chapter. It
        persists the trained weights and CANNOT change a number: the state it
        writes is `best_state`, which is already computed and already loaded
        back into the model below, and the save happens after training ends.
        Passing None reproduces the previous behaviour exactly, which is why
        every arm measured earlier is unaffected.

        WHY THIS EXISTS HERE RATHER THAN IN 04_prediction_model.py. That script
        trains through `train_torch_graph`, while this function has its own
        loop: weighted loss, ReduceLROnPlateau at patience 6, the
        GAT_SEARCH epoch cap, and the optional RankNet term. Reproducing a
        reported arm over there would mean copying this loop, and this folder
        has already been bitten by exactly that (see `03_finetune.py`'s
        `fit_tabular` note: an earlier copy diverged and cost 0.0160 R2 while
        looking entirely normal). Saving from the function that IS the arm
        removes the whole failure mode.
        """
        """Nested early stopping on rows carved from g_tr; predict each list in
        g_preds. Returns (predictions, epochs_used). With collect_atoms, also
        leaves the per-atom pooling weights for each list in last_atoms."""
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(g_tr))
        n_es = max(int(0.12 * len(g_tr)), 40)
        es = [g_tr[i] for i in perm[:n_es]]
        inner = [g_tr[i] for i in perm[n_es:]]
        scaled = scale_graphs(inner, es, *g_preds)
        s_in, s_es, s_rest = scaled[0], scaled[1], scaled[2:]
        # scale_graphs rebuilds Data objects and drops extra attributes, so the
        # weights are re-attached AFTER scaling, by position. Order is
        # preserved by scale_graphs, which is what makes this safe.
        if WEIGHTING != "none":
            w_in = potency_weights([float(g.y) for g in s_in])
            for gi, wv in zip(s_in, w_in):
                gi.w = torch.tensor([float(wv)], dtype=torch.float)
        torch.manual_seed(seed)
        m = HybridGAT(node_dim, ed, cfg["hidden_dim"], cfg["heads"],
                      cfg["dropout"], cfg["num_layers"]).to(dev)
        if cfg["init"] == "pretrained":
            m.gat_layers.load_state_dict(enc["gat_layers"], strict=True)
            eid = {id(p) for p in m.gat_layers.parameters()}
            groups = [{"params": list(m.gat_layers.parameters()),
                       "lr": cfg["lr"] * cfg["enc_lr_mult"]},
                      {"params": [p for p in m.parameters() if id(p) not in eid],
                       "lr": cfg["lr"]}]
        else:
            groups = [{"params": list(m.parameters()), "lr": cfg["lr"]}]
        opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min",
                                                           factor=0.5,
                                                           patience=6)
        crit = nn.MSELoss()
        tl = GeoLoader(s_in, batch_size=cfg["batch_size"], shuffle=True)
        el = GeoLoader(s_es, batch_size=256)
        y_es = np.array([float(g.y) for g in s_es])
        best, bad, best_state, best_ep = float("inf"), 0, None, 0
        for epx in range(C.GAT_SEARCH["epoch_cap"]):
            m.train()
            for d in tl:
                d = d.to(dev)
                opt.zero_grad(set_to_none=True)
                pred = m(d)
                yv = d.y.view(-1)
                if WEIGHTING != "none":
                    loss = ((pred - yv) ** 2 * d.w.view(-1)).mean()
                else:
                    loss = crit(pred, d.y)
                if OBJECTIVE == "rank" and pred.numel() > 1:
                    # RankNet pairwise term over every pair in the batch whose
                    # true potencies actually differ. softplus(-s*dp) pushes
                    # the predicted gap to share the sign of the true gap, and
                    # is invariant to a constant offset, which is exactly the
                    # part of the error that squared loss cannot see.
                    dp = pred.view(-1, 1) - pred.view(1, -1)
                    dy = yv.view(-1, 1) - yv.view(1, -1)
                    msk = dy.abs() > RANK_MIN
                    if msk.any():
                        loss = loss + RANK_W * torch.nn.functional.softplus(
                            -torch.sign(dy[msk]) * dp[msk]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                p = np.concatenate([m(d.to(dev)).cpu().numpy() for d in el])
            v = float(np.sqrt(((p - y_es) ** 2).mean()))
            sched.step(v)
            if v < best - 1e-4:
                best, bad, best_ep = v, 0, epx
                best_state = {k: t.detach().clone()
                              for k, t in m.state_dict().items()}
            else:
                bad += 1
                if bad >= C.GAT_SEARCH["patience"]:
                    break
        if best_state is not None:
            m.load_state_dict(best_state)
        if save_as is not None:
            if os.path.exists(save_as):
                raise SystemExit(
                    f"  STOP: {save_as} already exists. Explainability weights "
                    f"are never overwritten; move the old file or change --tag.")
            C.atomic_save({"model": m.state_dict(), "best_epoch": int(best_ep + 1),
                           "cfg": {k: cfg[k] for k in sorted(cfg)},
                           "seed": int(seed), "tag": TAG,
                           "weighting": WEIGHTING, "objective": OBJECTIVE,
                           "encoder": os.path.abspath(ENC_PATH),
                           "enc_dims": ENC_OVERRIDE,
                           "features": dict(C.SEARCH_FEATURES),
                           "node_dim": int(node_dim), "edge_dim": int(ed)},
                          save_as, torch_mod=torch)
            print(f"    saved graph weights -> {os.path.basename(save_as)}",
                  flush=True)
        m.eval()
        outs = []
        with torch.no_grad():
            for s in s_rest:
                outs.append(np.concatenate(
                    [m(d.to(dev)).cpu().numpy()
                     for d in GeoLoader(s, batch_size=256)]))
        if collect_atoms:
            last_atoms["w"] = [atom_weights(m, s) for s in s_rest]
        return outs, best_ep + 1

    rows_t, rows_e, rows_n, rows_x, rows_p, t0 = [], [], [], [], [], time.time()
    rows_a = []            # per-atom pooling weights; filled only with --attn-pool
    global node_dim, ed

    # ---- per-split saves, (see --resume) ------------------------
    # Everything that decides what a split computes. Normalized through JSON
    # so the copy read back from disk compares equal to the one built here.
    run_sig = json.loads(json.dumps(dict(
        tag=TAG, encoder=os.path.abspath(ENC_PATH), enc_dims=ENC_OVERRIDE,
        master=os.path.abspath(axl_common.MASTER_CSV), features=_feat,
        weighting=WEIGHTING, wcap=WCAP, bin=BIN, objective=OBJECTIVE,
        rank_w=RANK_W, rank_min=RANK_MIN, xgb_warmstart=WARMSTART,
        xgb_warmstart_perfold=PERFOLD_WARM, xgb_raw_desc=RAW_DESC,
        tuned_gat_path=TUNED_GAT_PATH, tuned_gat=tuned_g, tuned_xgb=tx,
        weights=WEIGHTS), sort_keys=True, default=str))
    part_dir = os.path.join(C.RESULTS_DIR, "partial")
    os.makedirs(part_dir, exist_ok=True)

    def part_path(regime, seed):
        return os.path.join(part_dir, f"blend_sweep{TAG}_{regime}_{seed}.json")

    # Rows are stored as a column list plus value lists, not as dicts, because
    # atomic_save writes with sort_keys: dict rows would come back with their
    # fields alphabetized and reorder the final CSV's columns. Lists keep order.
    def _pack(rows):
        cols = list(rows[0].keys()) if rows else []
        return dict(cols=cols, vals=[[r[c] for c in cols] for r in rows])

    def _unpack(obj):
        return [dict(zip(obj["cols"], v)) for v in obj["vals"]]

    # Without --resume a saved split for this tag is never silently replaced:
    # either it is a crashed run to continue, or it belongs to a run someone
    # meant to keep. Both are our call.
    _saved = [part_path(r, s) for r in C.REGIMES for s in C.SEEDS
              if os.path.exists(part_path(r, s))]
    if _saved and not _A.resume:
        raise SystemExit(
            f"  STOP: {len(_saved)} saved split(s) for tag '{TAG}' already in "
            f"{part_dir}. Pass --resume to continue that run, or move them "
            f"aside to start clean.")
    resumed = []

    for regime in C.REGIMES:
        if ONLY_REGIME and regime != ONLY_REGIME:
            print(f"  {regime}: SKIPPED by --only-regime {ONLY_REGIME}")
            continue
        for seed in C.SEEDS:
            part = part_path(regime, seed)
            if _A.resume and os.path.exists(part):
                with open(part, encoding="utf-8") as fh:
                    done = json.load(fh)
                if done.get("sig") != run_sig:
                    diff = sorted(k for k in set(run_sig) | set(done.get("sig", {}))
                                  if run_sig.get(k) != done.get("sig", {}).get(k))
                    raise SystemExit(
                        f"  STOP: {part} was written by a DIFFERENT "
                        f"configuration (differs in: {diff}). Refusing to "
                        f"merge it. Move it aside to recompute that split.")
                rows_t += _unpack(done["rows_t"])
                rows_n += _unpack(done["rows_n"])
                rows_x += _unpack(done["rows_x"])
                rows_e += _unpack(done["rows_e"])
                rows_p += _unpack(done["rows_p"])
                # Absent from saves written before --attn-pool existed.
                rows_a += _unpack(done.get("rows_a", dict(cols=[], vals=[])))
                resumed.append(f"{regime}_{seed}")
                print(f"  {regime} seed {seed}: RESUMED from "
                      f"{os.path.basename(part)}, saved {done['written']}",
                      flush=True)
                continue
            mark = (len(rows_t), len(rows_n), len(rows_x), len(rows_e),
                    len(rows_p), len(rows_a))
            axl_common.set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va], ignore_index=True)
            y = full["pIC50"].to_numpy(float)
            y_te = te["pIC50"].to_numpy(float)

            X, _ = featurize_tabular(full["Isomeric_SMILES"])
            Xt, _ = featurize_tabular(te["Isomeric_SMILES"])
            Xe, _ = featurize_tabular(ext[C.ISO_COL])
            Xn, _ = featurize_tabular(novel[C.ISO_COL])

            g_full = build_graphs(full)
            g_te = build_graphs(te)
            g_ext = build_graphs(ext.rename(columns={C.ISO_COL: "Isomeric_SMILES"}))
            nv = novel.rename(columns={C.ISO_COL: "Isomeric_SMILES"}).copy()
            nv["pIC50"] = 0.0
            g_nov = build_graphs(nv)
            node_dim = g_full[0].x.shape[1]
            ed = edge_dim()
            C.assert_encoder_compatible(node_dim, ed, where="14_final_validation")
            if len(g_full) != len(y):
                raise SystemExit(f"  STOP trap 8: {len(g_full)} graphs vs {len(y)} labels")
            print(f"  {regime} seed {seed}: train+val {len(full)}, TEST {len(te)}",
                  flush=True)

            # [REMEDIATION item 2a -- SPECIFICATION, NOT APPLIED.
            # pretrain-finetune/ is FROZEN: it produced the paper's three
            # reported configurations.]
            #
            # THIS IS THE INSTANCE THAT PRODUCED THE REPORTED BLEND WEIGHTS.
            # One splitter serves every arm in the loop below, so the defect is
            # shared by all of them. Under the scaffold-disjoint outer split
            # 69.1 to 69.2 per cent of inner out-of-fold rows share a Murcko
            # framework with their own inner training fold.
            #
            # The corrected line, constructor at
            #83:
            #   folds = scaffold_grouped_folds(full["Isomeric_SMILES"],
            #                                  C.N_FOLDS, seed)
            # and then `for vli in folds:` with
            # `tri = np.setdiff1d(np.arange(len(y)), vli)`.
            # `full` is in scope here, so the SMILES need no plumbing.
            #
            # MEASURED ALREADY, AND FREE: 04_prediction_model.py:725 uses
            # scaffold_folds in production, and its weights move w_tab DOWN by
            # 0.0580, 0.0475 and 0.0400 against this splitter's scaffold-regime
            # weights, on ranking, accuracy and balanced respectively. See
            # and
            # its results/. That is the NEGATIVE claim; a positive rebalancing
            # claim needs run C, which holds everything else fixed.
            #
            # WHAT THIS INVALIDATES: the fitted blend weights under the
            # scaffold regime. WHAT IT DOES NOT TOUCH: the held-out test
            # metrics, since the test split takes part in no fold.
            kf = KFold(C.N_FOLDS, shuffle=True, random_state=seed)
            for arm, (xp, gc) in ARMS.items():
                oof_t, oof_g = np.zeros(len(y)), np.zeros(len(y))
                iters, eps = [], []
                for tri, vli in kf.split(np.arange(len(y))):
                    rng = np.random.RandomState(seed)
                    perm = rng.permutation(len(tri))
                    n_es = max(int(0.12 * len(tri)), 50)
                    es, inner = tri[perm[:n_es]], tri[perm[n_es:]]
                    Xin, Xes, Xvl = scale_tab(X[inner], X[es], X[vli])
                    mm = xgb.XGBRegressor(random_state=seed, **xp)
                    _w = potency_weights(y)
                    mm.fit(Xin, y[inner], sample_weight=_w[inner],
                           eval_set=[(Xes, y[es])],
                           sample_weight_eval_set=[_w[es]], verbose=False,
                           **({"xgb_model": base_for(seed)} if WARMSTART else {}))
                    oof_t[vli] = mm.predict(Xvl)
                    # best_iteration indexes the WHOLE booster, base trees
                    # included: verified on xgboost 3.2.0 in this environment,
                    # (base 40 + best new 10 reported as 50). The
                    # final refit below continues from the same base, so what
                    # it needs is the count of NEW trees, not the total. Taking
                    # the median of totals would append the base's own 400
                    # trees a second time.
                    #
                    # n_base is 0 unless --xgb-warmstart, so this line is
                    # ARITHMETICALLY IDENTICAL to the `iters.append(
                    # mm.best_iteration)` it replaces for every arm measured
                    #. The off-by-one in that convention
                    # (best_iteration is a 0-based index, so the tree count is
                    # one higher) is left exactly as it was: correcting it
                    # here would change the tabular branch of every arm and
                    # quietly invalidate the comparisons.
                    iters.append(max(1, mm.best_iteration - n_base))
                    (pv,), e = gat_train(gc, [g_full[i] for i in tri], seed,
                                         [[g_full[i] for i in vli]])
                    oof_g[vli] = pv
                    eps.append(e)

                meta = Ridge(alpha=1.0, fit_intercept=False).fit(
                    np.column_stack([oof_t, oof_g]), y)

                # refit on 100% of train+val -- both branches, same estimator
                pf = {k: v for k, v in xp.items() if k != "early_stopping_rounds"}
                pf["n_estimators"] = int(np.median(iters))
                Xf, Xtf, Xef, Xnf = scale_tab(X, Xt, Xe, Xn)
                fin = xgb.XGBRegressor(random_state=seed, **pf).fit(
                    Xf, y, sample_weight=potency_weights(y),
                    **({"xgb_model": base_for(seed)} if WARMSTART else {}))
                tab = dict(test=fin.predict(Xtf), ext=fin.predict(Xef),
                           nov=fin.predict(Xnf))
                # SAVE_WEIGHTS,: only this call is persisted, not the
                # per-fold OOF models above. This is the FINAL model of the
                # split, trained on all of train+val, and it is the model whose
                # predictions on test / ext74 / novel44 become the reported
                # numbers. Explaining anything else would explain a model the
                # paper does not quote.
                _g_save = (os.path.join(C.CKPT_DIR,
                                        f"xai_gat{TAG}_{regime}_{seed}.pt")
                           if SAVE_WEIGHTS else None)
                (gt, ge, gn), _ = gat_train(gc, g_full, seed,
                                            [g_te, g_ext, g_nov],
                                            collect_atoms=ATTN_POOL,
                                            save_as=_g_save)
                if SAVE_WEIGHTS:
                    _x_save = os.path.join(C.CKPT_DIR,
                                           f"xai_xgb{TAG}_{regime}_{seed}.json")
                    if os.path.exists(_x_save):
                        raise SystemExit(
                            f"  STOP: {_x_save} already exists. Explainability "
                            f"weights are never overwritten; move it or change "
                            f"--tag.")
                    fin.save_model(_x_save)
                    print(f"    saved tabular model -> "
                          f"{os.path.basename(_x_save)}", flush=True)
                gat = dict(test=gt, ext=ge, nov=gn)

                # Per-atom pooling weights from the FINAL model of this split
                # (trained on all of train+val), one row per atom. `share` is
                # the atom's fraction of the weighted mean, weight / sum over
                # the molecule; the max-pool half is unweighted by design.
                if ATTN_POOL:
                    from rdkit import Chem
                    sets = (("test", te["Isomeric_SMILES"], [None] * len(te)),
                            ("ext73", ext[C.ISO_COL], ext["Label"]),
                            ("novel44", novel[C.ISO_COL],
                             novel["Graph label in document"]))
                    for (set_name, smis, lbls), wl in zip(sets,
                                                          last_atoms["w"]):
                        # build_graphs drops unparseable SMILES, so a count
                        # mismatch would shift every weight onto the wrong
                        # molecule. Stop rather than misattribute.
                        if len(wl) != len(smis):
                            raise SystemExit(
                                f"  STOP: {set_name} has {len(wl)} graphs for "
                                f"{len(smis)} compounds; atom weights would be "
                                f"misattributed.")
                        for smi, lbl, w in zip(smis, lbls, wl):
                            mol = Chem.MolFromSmiles(str(smi))
                            if mol.GetNumAtoms() != len(w):
                                raise SystemExit(
                                    f"  STOP: {smi} has {mol.GetNumAtoms()} "
                                    f"atoms but {len(w)} weights.")
                            tot = float(w.sum())
                            for ai, (atom, wv) in enumerate(
                                    zip(mol.GetAtoms(), w)):
                                rows_a.append(dict(
                                    regime=regime, seed=seed, set=set_name,
                                    label=lbl, smiles=str(smi), atom_idx=ai,
                                    element=atom.GetSymbol(),
                                    weight=float(wv), share=float(wv) / tot))

                # ---- the sweep. Post-hoc reweighting of the SAME two
                # branch predictions, so every weight is compared on identical
                # models and identical folds.
                wr_t, wr_g = float(meta.coef_[0]), float(meta.coef_[1])
                arms = [("ridge", None)] + [(f"w{int(w*100):03d}", w)
                                            for w in WEIGHTS]
                for name, w in arms:
                    if w is None:
                        pr = {k: meta.predict(np.column_stack([tab[k], gat[k]]))
                              for k in ("test", "ext", "nov")}
                    else:
                        pr = {k: w * tab[k] + (1.0 - w) * gat[k]
                              for k in ("test", "ext", "nov")}
                    mt = compute_metrics(y_te, pr["test"])
                    me = compute_metrics(y_ext, pr["ext"])
                    rho = float(spearmanr(y_ext, pr["ext"]).statistic)
                    rows_t.append(dict(
                        regime=regime, seed=seed, blend=name,
                        w_tab=(wr_t if w is None else w),
                        w_gat=(wr_g if w is None else 1.0 - w),
                        test_R2=mt["R2"], test_RMSE=mt["RMSE"],
                        ext_RMSE=me["RMSE"], ext_MAE=me["MAE"],
                        ext_Spearman=rho,
                        ext_bias=float(np.mean(pr["ext"] - y_ext)),
                        nov_mean=float(pr["nov"].mean()),
                        nov_max=float(pr["nov"].max()),
                        nov_n_active=int((pr["nov"] >= C.ACT_THR).sum())))
                    for lbl, pv in zip(novel["Graph label in document"],
                                       pr["nov"]):
                        rows_n.append(dict(regime=regime, seed=seed,
                                           blend=name, label=lbl,
                                           pred=float(pv)))
                # per-branch predictions, saved once, so any future weight is
                # free instead of another 35 minutes of GPU
                for lbl, yt_, a, b in zip(ext["Label"], y_ext, tab["ext"],
                                          gat["ext"]):
                    rows_x.append(dict(regime=regime, seed=seed, label=lbl,
                                       measured=float(yt_), tab=float(a),
                                       gat=float(b)))
                for lbl, a, b in zip(novel["Graph label in document"],
                                     tab["nov"], gat["nov"]):
                    rows_e.append(dict(regime=regime, seed=seed, label=lbl,
                                       tab=float(a), gat=float(b)))
                for yt_, a, b in zip(y_te, tab["test"], gat["test"]):
                    rows_p.append(dict(regime=regime, seed=seed,
                                       measured=float(yt_), tab=float(a),
                                       gat=float(b)))
                print(f"    ridge w_tab {wr_t:.3f} | "
                      f"[{(time.time()-t0)/60:.1f} min]", flush=True)

            # Save this split the moment it is complete. atomic_save writes a
            # temp file and renames it, so a crash cannot leave a half-written
            # split that --resume would then trust.
            C.atomic_save(dict(
                sig=run_sig, regime=regime, seed=seed,
                written=time.strftime("%Y-%m-%d %H:%M:%S"),
                rows_t=_pack(rows_t[mark[0]:]), rows_n=_pack(rows_n[mark[1]:]),
                rows_x=_pack(rows_x[mark[2]:]), rows_e=_pack(rows_e[mark[3]:]),
                rows_p=_pack(rows_p[mark[4]:]),
                rows_a=_pack(rows_a[mark[5]:])), part)
            print(f"    saved {os.path.basename(part)}", flush=True)
            # Hand the finished split's cached GPU memory back to the driver
            # before the next split's CPU featurization. Arm 1 died in exactly
            # that window with the card at 15.9 of 16.4 GB. This changes no
            # arithmetic; whether it was the cause is NOT established.
            _gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    dt = pd.DataFrame(rows_t)
    dt.to_csv(os.path.join(C.RESULTS_DIR, f"blend_sweep{TAG}.csv"), index=False)
    pd.DataFrame(rows_n).to_csv(
        os.path.join(C.RESULTS_DIR, f"blend_sweep_novel44{TAG}.csv"), index=False)
    pd.DataFrame(rows_x).to_csv(
        os.path.join(C.RESULTS_DIR, f"blend_sweep_preds_ext74{TAG}.csv"), index=False)
    pd.DataFrame(rows_e).to_csv(
        os.path.join(C.RESULTS_DIR, f"blend_sweep_preds_novel44{TAG}.csv"), index=False)
    pd.DataFrame(rows_p).to_csv(
        os.path.join(C.RESULTS_DIR, f"blend_sweep_preds_test{TAG}.csv"), index=False)
    if rows_a:
        pd.DataFrame(rows_a).to_csv(
            os.path.join(C.RESULTS_DIR, f"blend_sweep_atomweights{TAG}.csv"),
            index=False)
        print(f"  per-atom pooling weights: {len(rows_a)} rows -> "
              f"results/blend_sweep_atomweights{TAG}.csv")

    # PROVENANCE. This script wrote NO manifest at all, so
    # every arm's result CSV existed with no record of the encoder, the
    # hyperparameters, the flags or the git sha that produced it. The tag in
    # the filename was the only provenance, and a tag is a label, not a
    # record. Tagged, so arms cannot overwrite each other.
    C.write_manifest("blend_sweep" + TAG, extra={
        "tag": TAG or "(none)",
        "encoder": ENC_PATH,
        "enc_dims": ENC_OVERRIDE,
        "weighting": WEIGHTING,
        "objective": OBJECTIVE,
        "xgb_warmstart": WARMSTART,
        "xgb_raw_desc": RAW_DESC,
        "tuned_gat_path": TUNED_GAT_PATH or "(default optuna_gat_best.json)",
        "tuned_gat": tg,
        "tuned_xgb": {k: v for k, v in tx.items() if k != "n_jobs"},
        "master": axl_common.MASTER_CSV,
        "n_base_trees": int(n_base),
        "xgb_warmstart_perfold": PERFOLD_WARM,
        "gat_desc": _A.gat_desc or "six-raw (the incumbent, unchanged)",
        "resumed_splits": resumed or "(none: every split computed in this run)",
        "attn_pool": ATTN_POOL,
        "n_base_refits": int(corpus.get("n_fits", 0)),
        "blends": list(WEIGHTS),
    })

    g = dt.groupby("blend", as_index=False).agg(
        w_tab=("w_tab", "mean"),
        test_R2=("test_R2", "mean"),
        ext_RMSE=("ext_RMSE", "mean"),
        ext_Spearman=("ext_Spearman", "mean"),
        ext_bias=("ext_bias", "mean"),
        nov_mean=("nov_mean", "mean"),
        nov_active=("nov_n_active", "sum"))
    order = {"w000": 0, "w025": 1, "w040": 2, "w050": 3, "w060": 4,
             "w075": 5, "w100": 6, "ridge": 7}
    g = g.sort_values("blend", key=lambda c: c.map(order))

    print()
    print("=" * 78)
    print("  BLEND SWEEP. w_tab is the TABULAR share; the graph branch gets"
          " the rest.")
    print("  Mean over all six splits. The 74 are range-restricted (sd 0.50),")
    print("  so RMSE and Spearman are reported separately and never combined.")
    print()
    print(f"  {'blend':<8}{'w_tab':>7}{'test R2':>10}{'74 RMSE':>10}"
          f"{'74 rho':>9}{'74 bias':>9}{'44 mean':>9}{'44 act':>8}")
    for _, r in g.iterrows():
        print(f"  {r.blend:<8}{r.w_tab:>7.3f}{r.test_R2:>10.4f}"
              f"{r.ext_RMSE:>10.4f}{r.ext_Spearman:>+9.4f}"
              f"{r.ext_bias:>+9.4f}{r.nov_mean:>9.3f}{int(r.nov_active):>8}")

    rid = g[g.blend == "ridge"].iloc[0]
    best_rho = g[g.blend != "ridge"].sort_values("ext_Spearman").iloc[-1]
    best_rmse = g[g.blend != "ridge"].sort_values("ext_RMSE").iloc[0]
    best_r2 = g[g.blend != "ridge"].sort_values("test_R2").iloc[-1]
    print()
    print(f"  Ridge              : w_tab {rid.w_tab:.3f} | test R2 "
          f"{rid.test_R2:.4f} | 74 rho {rid.ext_Spearman:+.4f} | 74 RMSE "
          f"{rid.ext_RMSE:.4f}")
    print(f"  best 74 RANKING    : {best_rho.blend} (w_tab "
          f"{best_rho.w_tab:.2f}) rho {best_rho.ext_Spearman:+.4f} "
          f"({best_rho.ext_Spearman - rid.ext_Spearman:+.4f} vs Ridge)")
    print(f"  best 74 RMSE       : {best_rmse.blend} (w_tab "
          f"{best_rmse.w_tab:.2f}) RMSE {best_rmse.ext_RMSE:.4f} "
          f"({best_rmse.ext_RMSE - rid.ext_RMSE:+.4f} vs Ridge)")
    print(f"  best in-domain R2  : {best_r2.blend} (w_tab "
          f"{best_r2.w_tab:.2f}) R2 {best_r2.test_R2:.4f} "
          f"({best_r2.test_R2 - rid.test_R2:+.4f} vs Ridge)")
    print()
    print("  Read against the floors: stacked training noise 0.008 on R2. A")
    print("  difference smaller than that is not a difference.")
    print("=" * 78)
    print(f"  total {(time.time() - t0) / 60:.1f} min")
    # The tag belongs in this message. Without it a tagged run reports that it
    # wrote the untagged table, which invites a reader to think a result file
    # has been clobbered.
    print(f"  -> results/blend_sweep{TAG}.csv (+ per-branch prediction files)")


if __name__ == "__main__":
    main()
