"""
Pan-kinase pre-training then AXL fine-tuning.   [code/pretrain-finetune/]

WHAT THIS FOLDER IS. A tenth variant under `code/`, created. It
RETRAINS, so per the project notes it carries its own `axl_*.py` copies and its
own `cache/`. The copies were taken from `ablation-experiment/` at birth,
because that folder holds the selected configuration (arm 29). **Never sync them
back, and never point this folder at another folder's cache.**

THE TWO PHASES.
  Phase 1  pre-train the GATv2 ENCODER ONLY on the decontaminated pan-kinase
           corpus, multi-task, with a learned per-target embedding table.
  Phase 2  BOTH branches benefit. The GAT encoder is warm-started from phase 1
           and fine-tuned with a differential learning rate. XGBoost is GIVEN
           what the encoder learned, as extra features: emb512 and kinome452
           from the frozen pre-trained net (02b_embed.py). Ridge is unchanged.

  **CORRECTION,.** This header previously read "XGBoost cannot be
  warm-started (there is no such thing as a warm tree)". **That is FALSE.**
  XGBoost supports continued boosting: passing an existing booster as
  `xgb_model=` to `.fit()` freezes the existing trees and appends new ones
  fitted to the residuals of the new data. Verified in this environment on
  xgboost 3.2.0; on a toy version of this exact setup it cut target-task RMSE
  from 0.2047 to 0.0817.

  **This matters because the false premise justified the feature-injection
  design**, and feature injection is the thing that MEASURABLY FAILED: 964
  encoder columns cost 0.023 to 0.032 test R2 at either fingerprint width
  (06_tabular_probe.py), which is why both XGB_EXTRA_FEATURES flags are off.
  An untested claim closed off the obvious alternative and the alternative
  that was taken lost accuracy.

  Two REAL objections to warm-starting remain, and neither is measured:
  continued boosting freezes the pre-trained trees rather than adapting them,
  so they keep emitting their pan-kinase average and the new trees must correct
  it; and XGBoost has no target embedding, so a model pre-trained across 406
  kinases predicts something like average kinase potency, which is the
  within-compound noise problem in another form. Queued as an experiment
  rather than asserted either way.

THE CONSTRAINT THAT SHAPES EVERYTHING. Pre-trained weights load by tensor shape.
The encoder geometry in phase 1 must equal arm 29's exactly or nothing
transfers. `assert_encoder_compatible` below enforces it rather than trusting it.

THE TWO-MODEL PROTOCOL.
  validation model   train split, 3 seeds, 2 regimes -> EVERY reported metric
  prediction model   refit on all 3,320 -> predictions ONLY, never a metric
"""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")
CACHE_DIR = os.path.join(HERE, "cache")
RESULTS_DIR = os.path.join(HERE, "results")
FIGURES_DIR = os.path.join(HERE, "figures")

# ------------------------------------------------------- read-only pointers --
_CODE = os.path.dirname(HERE)
CORPUS_CSV = os.path.join(_CODE, "data-expansion",
                          "kinase_corpus_ic50_decontam.csv")
CORPUS_ALLTYPES_CSV = os.path.join(_CODE, "data-expansion",
                                   "kinase_corpus_all_types_decontam.csv")
NOVEL_44_CSV = os.path.join(_CODE, "novel-compound-scoring",
                            "Novel_compounds_corrected_br.csv")
EXTERNAL_74_CSV = os.path.join(_CODE, "novel-compound-scoring",
                               "external_axl_combined_for_scoring.csv")
ISO_COL = "Isomeric Canonical SMILES"
MASTER_CSV = "axl_master_isomeric_clean.csv"          # local copy, this folder

# ---------------------------------------------- the expansion --- #
# NOT SUBSTITUTED. CORPUS_CSV and MASTER_CSV above are left exactly as
# they were, because every number measured earlier used them and
# redirecting them would silently change what old scripts reproduce.
#
# CORPUS_MERGED4_CSV  303,040 compounds, four sources (ChEMBL 37 + BindingDB
#                     202609 + Papyrus 05.6 + PubChem), all-types. All-types
#                     beats IC50-only for the 44: median max Tanimoto 0.395
#                     against 0.373, domain gate.
#
#                     **It is decontaminated against the 3,797 master, not the
#                     3,320.** 384 of the 477 new AXL compounds sit in this
#                     corpus under OTHER kinases; banning only the old master
#                     would let pre-training see 384 fine-tuning structures.
#                     Produce it with:
#                       cd code/data-expansion
#                       python 05_decontaminate.py axl_master_expanded.csv
#
# MASTER_EXPANDED_CSV 3,797 = the locked 3,320 plus 477 found in a re-pull.
#                     Two members of the 74 are QUARANTINED out of it
#                     (gilteritinib, SGI-7079). Fine-tuning on it creates NEW
#                     partitions, so its test numbers do not compare with the
#                     paper's; see the project notes, "Splits".
CORPUS_MERGED4_CSV = os.path.join(
    _CODE, "data-expansion", "merged4_kinase_all_types_decontam3797.csv")
MASTER_EXPANDED_CSV = os.path.join(
    _CODE, "data-expansion", "axl_master_expanded.csv")

# ------------------------------------------- the pure-pIC50 corpus -------- #
# "I want this run to be in pIC50, not p
# value." ADDED, NOT SUBSTITUTED: CORPUS_MERGED4_CSV above is left in place so
# every number measured against the all-types corpus stays reproducible.
#
# THE PROBLEM IT SOLVES. `merged4_kinase_all_types_*` mixes four assay types in
# one `p_value` column: pIC50 for IC50 rows, pKi for Ki, pKd for Kd, pEC50 for
# EC50. The fine-tuning master is pIC50 throughout, so pre-training on the
# mixed column trains the encoder against a label whose definition changes from
# row to row. This corpus is IC50 rows only, so p_value IS pIC50 and
# 01_build_graphs.py asserts that rather than trusting the filename.
#
#   397,394 rows | 262,444 compounds | 406 kinases | p_value [2.00, 12.00]
#
# DO NOT SUBSTITUTE `merged4_kinase_ic50_decontam3797.csv` FOR THIS. That file
# is WRONG: ChEMBL's IC50 values were NaN'd out of the merge, costing 5,320
# ChEMBL-only pairs outright and shifting 35,153 more, while `n_records` still
# counted the records whose values were dropped. Measured; every
# divergent row has ChEMBL in its Source and no row without ChEMBL diverges.
# `11_ic50_only.py` filters the VERIFIED-CLEAN all-types file instead, so the
# subset is correct by construction. Decontamination against the 3,797 master
# and the [2, 12] clip are inherited by the subset and re-asserted there.
CORPUS_IC50_ONLY_CSV = os.path.join(
    _CODE, "data-expansion", "merged4_ic50_from_alltypes_decontam3797.csv")

# What this run actually reads. Every stage in the chain reads THESE two names,
# so the corpus and master cannot be changed in one stage and not another.
RUN_CORPUS_CSV = CORPUS_IC50_ONLY_CSV
RUN_MASTER_CSV = MASTER_EXPANDED_CSV

# ------------------------------------------------------------- arm 29 ------ #
# Copied verbatim from 33_final_full3320.py line 151. This IS the selected
# configuration. Changing any switch here breaks weight transfer AND
# comparability with the ablation; do neither without saying so out loud.
ARM = "pretrain_finetune"
ARM29_FEATURES = dict(morgan_chirality=True, node_chiral_tag=True,
                      edge_stereo=True, node_ring=True,
                      desc_block="curated94", morgan_bits=8192,
                      morgan_radius=2, gat_desc_block="nested",
                      gat_desc_n=6, gat_epochs=300,
                      gat_head_concat=True)
# Expected feature widths for arm 29, asserted at load time. "node 36 / edge 10"
# in the project notes and the 33_final_full3320.py header.
EXPECT_NODE_DIM = 36
EXPECT_EDGE_DIM = 10

# ---------------------------------------------- hyperparameter search ----- #
# AUTHOR'S DIRECTION: re-run Optuna on BOTH branches to minimize
# RMSE, at 2,048 Morgan bits with the curated 94 descriptors.
#
# WHY THIS IS OVERDUE RATHER THAN A CONTRADICTION OF THE PAPER.
# the project notes, "Hyperparameters were Optuna-informed, then
# hand-set" (found) records that:
#   - the GATv2 search matching THIS architecture was interrupted at TRIAL 0;
#   - epochs=150 lies outside every searched range and lr=0.002 is a round
#     number, so both were hand-set;
#   - reg_alpha=8.65e-07 lies below the 1e-4 floor of every completed XGBoost
#     search.
# So GAT_OPTUNA was never actually searched for this model. The standing
# wording rule is "selected with Optuna guidance", never "optimized by Optuna".
# A completed search REPLACES that reservation with a real provenance record.
#
# 2,048 bits is ours call. Measured cost against 8,192 on the tabular
# branch alone is -0.0087 R2 (06_tabular_probe.py), and 8,192 was chosen for
# bit occupancy (57% vs 96%) and SHAP readability rather than accuracy.
SEARCH_FEATURES = dict(ARM29_FEATURES, morgan_bits=2048)

# The switches that change a GRAPH. Everything else in the feature dict
# (morgan_bits, morgan_radius, morgan_chirality, desc_block) affects only the
# tabular branch, so an encoder pre-trained under one Morgan width is valid
# under another. This exists because ARM29_FEATURES and SEARCH_FEATURES differ
# ONLY in morgan_bits, and a whole-dict equality check would reject a perfectly
# compatible encoder.
GRAPH_FEATURE_KEYS = ("node_chiral_tag", "edge_stereo", "node_ring",
                      "gat_desc_block", "gat_desc_n", "gat_head_concat")

# SPLIT, and it makes the guard check the
# RIGHT THING rather than a broader thing.
#
# The encoder is `gat_layers`. It consumes atom features and bond features and
# nothing else, so only these four can decide whether pre-trained weights load:
#
#   node_chiral_tag, node_ring   atom feature width
#   edge_stereo                  bond feature width
#   gat_head_concat              the attention layers' own output dims,
#                                via `concat=(cat and not last)` in HybridGAT
#
# `gat_desc_block` and `gat_desc_n` set the width of `global_features`, which
# is concatenated into the HEAD after pooling. They cannot affect a single
# encoder tensor. Treating them as encoder-relevant refused a perfectly
# loadable encoder whenever the descriptor block changed, which is what
# blocked the descriptor-fusion arm.
#
# THIS IS NOT A RELAXATION. `assert_encoder_compatible` still checks the atom
# and bond widths independently at every load, and GRAPH_FEATURE_KEYS above is
# unchanged so anything that wants the full graph fingerprint still has it.
ENCODER_FEATURE_KEYS = ("node_chiral_tag", "edge_stereo", "node_ring",
                        "gat_head_concat")
HEAD_ONLY_FEATURE_KEYS = ("gat_desc_block", "gat_desc_n")


def graph_features(d):
    """The graph-affecting subset of a feature dict, for compatibility checks."""
    return {k: d.get(k) for k in GRAPH_FEATURE_KEYS}


def encoder_features(d):
    """The subset that decides whether a PRE-TRAINED ENCODER can be loaded.

    Use this, not `graph_features`, when the question is "do these weights
    fit". Use `graph_features` when the question is "was this graph built the
    same way", which is a broader and different question.
    """
    return {k: d.get(k) for k in ENCODER_FEATURE_KEYS}

# Optuna must never see the test split. Both studies score on the INNER
# validation data only: the tabular study on 5-fold OOF over train+val, the
# graph study on the val split. The 10% test split is touched once, at final
# evaluation, by 03_finetune.py. Methodology invariant,.
# THREE DEFENSES AGAINST OVERFITTING,
#
# 1. The objective averages 5-fold OOF RMSE over TWO seeds, not one. A search
#    scored on a single partition fits that partition's noise, and 250 trials
#    is more than enough to do it.
# 2. A THIRD SEED IS HELD OUT OF THE SEARCH ENTIRELY (HOLDOUT_SEED). The best
#    configuration is scored on it afterwards. If the search overfitted its own
#    objective, the held-out seed says so, and nothing else would.
# 3. The 10% TEST SPLIT is never loaded by either study. It is touched once, at
#    final evaluation, by 03_finetune.py. Methodology invariant,.
#
# Scaffold is the search regime because it is the honest split and the one this
# model fails on. The winner is re-checked on random as a second generalization
# probe, not used to pick it.
OPTUNA = dict(
    # 250 -> 150, author's call. TPE's returns diminish sharply
    # after ~100 trials; this trades the low-value tail for ~5 hours.
    xgb_trials=150,
    gat_trials=80,
    search_regime="scaffold",
    search_seeds=[42, 79],      # averaged in the objective
    holdout_seed=137,           # NEVER seen by the search
    probe_regime="random",      # second generalization probe for the winner
    gat_epoch_cap=200,
    gat_patience=25,            # real early stopping, unlike train_torch_graph
    storage="sqlite:///optuna_axl.db",
)

# GRAPH SEARCH v2,. The first attempt failed its held-out check by
# optimizing a 332-compound objective whose standard error (0.015) was larger
# than the differences it chased. Everything here follows from that.
GAT_SEARCH = dict(
    trials=35,
    search_regime="scaffold",
    search_seed=42,             # ONE search seed; the 5-fold OOF objective
                                # already gives 2,988 scored compounds, which is
                                # 3x less noisy than two seeds of 332 val rows
    holdout=[("scaffold", 79), ("scaffold", 137),
             ("random", 42), ("random", 79)],   # FOUR unseen splits, not one
    epoch_cap=150,
    patience=20,
)

SEEDS = [42, 79, 137]
REGIMES = ["random", "scaffold"]
N_FOLDS = 5
ACT_THR = 7.0
ALPHA = 0.10                       # 90% CV+ interval

# ------------------------------------------------------- pre-training ------ #
PRETRAIN = dict(
    batch_size=512,                # 64 badly under-uses an A5000 on small graphs
    lr=2e-3,
    weight_decay=1e-5,
    epochs=40,                     # each epoch sees ~50x the AXL set
    warmup_epochs=2,
    target_emb_dim=64,
    head_hidden=256,
    # HAND-SET, never searched. Added here; until then 02_pretrain.py
    # read it from axl_gat.GAT_OPTUNA["dropout_rate"], the OLD FINE-TUNING
    # value, which was never chosen for pre-training and sits under a name that
    # wrongly implies it was optimized. Same number, stated honestly and in one
    # place. Stages 11.2 and 11.3 never ran, so do not describe any PRETRAIN
    # value as optimized.
    dropout=0.207,
    amp=True,                      # bf16 on Ampere
    grad_clip=5.0,
    val_frac=0.05,                 # compound-level, never row-level
    patience=8,
    ckpt_every=2,
    num_workers=0,                 # Windows + PyG: workers cost more than they save
)
# Fine-tuning, differential LR: warm encoder, fresh head.
#
# encoder_lr 1e-4 is Liu2026FerrGAT's, and is 1/20th of the base rate: the
# point is to nudge pre-trained weights, not overwrite them.
#
# head_lr is 2e-3, which is GAT_OPTUNA's lr, NOT Liu2026FerrGAT's 1e-3.
# Reason: the head is freshly initialized and must learn
# from scratch that pIC50 sits near 7.0. At 1e-3 it converges at half arm 29's
# rate while being judged against arm 29 under the same 300-epoch cap, which
# would penalize the pre-trained model for an optimizer setting rather than
# for the encoder. Keeping the head at the rate it has always trained at makes
# the warm encoder the only thing that differs.
FINETUNE = dict(encoder_lr=1e-4, head_lr=2e-3)

# Floors to read any delta against, from the ablation's measured training noise:
# 0.008 stacked, 0.023 graph branch.
# AUTHOR'S DIRECTION: this is a BUILD, not an experiment. One arm,
# configured for the best model we can make. The cold-encoder control is NOT
# re-run, because arm 29's held-out numbers already exist on disk
# (ablation-experiment/results/abl_summary_arm29_final_hybrid.csv, and
# final_full3320_external74_metrics.csv for the 74). The baseline is free.
ARMS = {
    "pretrained": "arm 29, BOTH branches fed by the pan-kinase pre-training",
}

# Both branches benefit,
#   GAT     encoder warm-started from the corpus, differential LR
#   XGBoost arm 29's 8,192 Morgan + 94 descriptors, PLUS emb512 (the frozen
#           encoder's pooled graph embedding) and kinome452 (its predicted
#           pIC50 against all 452 corpus kinases). See 02b_embed.py.
# DECIDED by 06_tabular_probe.py, which measured all four cells of
# {8192, 2048} x {extras, no extras} on the tabular branch, 3 seeds, random
# regime. That branch is bit-exact, so each number is exact, not a sample:
#     8192 + 94, no extras  0.7993   <- best, and it is arm 29 unchanged
#     2048 + 94, no extras  0.7906
#     2048 + 94, + extras   0.7678
#     8192 + 94, + extras   0.7674
# The 964 pre-training columns cost 0.023 to 0.032 at EITHER width, so the
# fingerprint size was not the problem and shrinking it did not help.
# Both flags OFF: the pre-training reaches the model through the GAT
# encoder, which is where it demonstrably works (+0.032 mean on 3 seeds).
XGB_EXTRA_FEATURES = dict(use_emb512=False, use_kinome452=False)


def load_tuned_xgb():
    """The winning XGBoost params from 07_optuna_xgb.py, or None.

    Returns params ready for xgb.XGBRegressor, with the search-only keys
    (objective values, holdout scores, trial counts) stripped out. Refuses to
    return anything if the winner LOST on the held-out seed, because that is
    hyperparameter overfitting and the incumbent should be kept instead.
    """
    p = os.path.join(RESULTS_DIR, "optuna_xgb_best.json")
    if not os.path.exists(p):
        return None, "no search result on disk"
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    ho, inc = d.get("holdout_rmse"), d.get("holdout_rmse_incumbent")
    if ho is not None and inc is not None and ho >= inc:
        return None, (f"REJECTED: held-out seed {d.get('holdout_seed')} RMSE "
                      f"{ho:.4f} is not better than the incumbent's {inc:.4f}. "
                      f"The search overfitted its own objective.")
    drop = {"search_rmse", "per_seed_rmse", "median_best_iteration",
            "holdout_seed", "holdout_rmse", "holdout_rmse_incumbent",
            "probe_regime", "probe_rmse", "probe_rmse_incumbent",
            "n_trials", "regime", "morgan_bits"}
    params = {k: v for k, v in d.items() if k not in drop}
    params.update(n_estimators=3000, tree_method="hist", eval_metric="rmse",
                  early_stopping_rounds=50, n_jobs=-1, verbosity=0)
    return params, f"accepted (held-out {ho:.4f} vs incumbent {inc:.4f})"


def holdout_verdict(deltas):
    """THE ONE acceptance rule for a hyperparameter search.

    WHY IT EXISTS. Until today this repository contained TWO rules that
    disagreed, both dating from commit b0f69df:

      08_optuna_gat.py   `passed = wins == len(v)`   UNANIMITY
      load_tuned_gat     `ho >= inc`                 THE MEAN

    They produced opposite labels on indistinguishable evidence. Item B lost
    one held-out split by +0.0017 and was printed REJECTED, then its sweep ran
    anyway because the mean was negative. The ranking search won its weakest
    split by -0.0016, 0.36 of a standard error, and was printed ACCEPTED. Two
    near-ties of the same size, opposite verdicts, and a log that asserted both
    "REJECTED" and the configuration being used.

    THE RULE. Accept when the mean improvement across the held-out splits
    EXCEEDS ITS OWN UNCERTAINTY: mean(delta) + SE(mean) < 0, where delta is
    tuned minus incumbent and negative is better. SE is the empirical standard
    error of the mean across splits, which measures split-to-split
    disagreement directly instead of inheriting the objective's SE.

    WHY NOT UNANIMITY. It lets one 0.27-sigma loss veto a real improvement, and
    its strictness scales with a holdout count that was never justified (four
    splits, with random 137 omitted for no recorded reason).

    WHY NOT THE BARE MEAN. It ignores consistency: four wildly disagreeing
    splits averaging slightly negative would pass.

    The per-split win count is still reported, as evidence rather than as the
    criterion.

    Returns (accepted: bool, detail: str).
    """
    import statistics
    d = [float(x) for x in deltas]
    n = len(d)
    if n == 0:
        return False, "no held-out splits were scored"
    mean = sum(d) / n
    if n < 2:
        se = float("inf")
        return False, (f"only {n} held-out split; the rule needs at least 2 to "
                       f"estimate its own uncertainty")
    se = statistics.stdev(d) / (n ** 0.5)
    wins = sum(1 for x in d if x < 0)
    ok = (mean + se) < 0
    return ok, (f"mean delta {mean:+.4f}, SE of mean {se:.4f}, "
                f"mean+SE {mean + se:+.4f} -> "
                f"{'ACCEPTED' if ok else 'REJECTED'}; wins {wins}/{n} "
                f"(reported as evidence, not as the criterion)")


def load_tuned_gat(path=None):
    """The winning GAT config from 08_optuna_gat.py, or None, with the same
    held-out-seed veto.

    `path` added for queue item B. A re-search at a NEW encoder
    geometry must not overwrite `optuna_gat_best.json`, because every arm
    measured  reads that file and would silently change meaning.
    So 08_optuna_gat.py writes a TAGGED file and the validating sweep is
    pointed at it explicitly. Default behaviour is unchanged.
    """
    p = path or os.path.join(RESULTS_DIR, "optuna_gat_best.json")
    if not os.path.exists(p):
        return None, "no search result on disk"
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    keep = ("init", "hidden_dim", "heads", "num_layers", "enc_lr_mult",
            "dropout", "lr", "weight_decay", "batch_size")
    params = {k: d[k] for k in keep if k in d}

    # ONE RULE, EVALUATED ONCE,. This used to apply its own
    # mean-based veto while 08_optuna_gat.py printed a unanimity verdict, and
    # the two disagreed. The search now records its verdict and this reads it,
    # so there is no second criterion that can drift away from the first.
    if "accepted" in d:
        det = d.get("acceptance_detail", "no detail recorded")
        if not d["accepted"]:
            return None, f"REJECTED by the search's recorded verdict: {det}"
        return params, f"accepted: {det}"

    # LEGACY FILE, written before the verdict was recorded. Recompute THE SAME
    # rule from the per-split rows the search stored, rather than falling back
    # to the old criterion, which would resurrect the contradiction. Say so
    # out loud: a recomputed verdict and a recorded one are not equal evidence.
    rows = d.get("unseen") or []
    deltas = [r.get("delta") for r in rows if r.get("delta") is not None]
    if not deltas:
        return None, (f"cannot judge {os.path.basename(p)}: it records no "
                      f"per-split held-out deltas, so the acceptance rule "
                      f"cannot be applied. Re-run the search.")
    ok, det = holdout_verdict(deltas)
    if not ok:
        return None, (f"REJECTED (rule RECOMPUTED from a legacy file, which "
                      f"recorded no verdict): {det}")
    return params, (f"accepted (rule RECOMPUTED from a legacy file, which "
                    f"recorded no verdict): {det}")


def acquire_lock(name, stale_after=48 * 3600):
    """One heavy job at a time, per name. Refuses to start if another is live.

    Added after two XGBoost search workers were left running on the same study
    by an imprecise kill. They starved the machine for six hours and silently
    doubled the trial budget. A lock is cheaper than remembering.
    """
    ensure_dirs()
    lock = os.path.join(RESULTS_DIR, f".lock_{name}")
    if os.path.exists(lock):
        try:
            with open(lock, encoding="utf-8") as fh:
                prev = json.load(fh)
            age = time.time() - prev.get("t", 0)
            alive = False
            try:
                out = subprocess.check_output(
                    ["tasklist", "/FI", f"PID eq {prev.get('pid')}"],
                    stderr=subprocess.DEVNULL).decode(errors="replace")
                alive = str(prev.get("pid")) in out
            except Exception:                                   # noqa: BLE001
                alive = age < stale_after
            if alive:
                raise SystemExit(
                    f"REFUSING TO START: '{name}' is already running as PID "
                    f"{prev.get('pid')} since {prev.get('started')}. "
                    f"Stop it first, or delete {lock} if you are sure it is dead.")
            print(f"  [lock] clearing stale lock from PID {prev.get('pid')}")
        except SystemExit:
            raise
        except Exception:                                       # noqa: BLE001
            pass
    atomic_save({"pid": os.getpid(), "t": time.time(),
                 "started": time.strftime("%Y-%m-%d %H:%M:%S")}, lock)
    return lock


def release_lock(lock):
    try:
        os.remove(lock)
    except OSError:
        pass


def ensure_dirs():
    for d in (CKPT_DIR, CACHE_DIR, RESULTS_DIR, FIGURES_DIR):
        os.makedirs(d, exist_ok=True)


# --------------------------------------------------------- crash safety ---- #
def atomic_save(obj, path, torch_mod=None):
    """Write to a temp file then rename. A power cut must not be able to leave a
    half-written checkpoint that still loads. os.replace is atomic on NTFS."""
    tmp = path + ".tmp"
    if torch_mod is not None:
        torch_mod.save(obj, tmp)
    else:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(obj, fh, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)
    return path


def atomic_copy(src, dst):
    tmp = dst + ".tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return dst


# ------------------------------------------------------------ provenance --- #
def _git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE,
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                           # noqa: BLE001
        return "unknown"


def file_md5(path, n=8):
    if not os.path.exists(path):
        return "missing"
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def write_manifest(stage, extra=None):
    """Every run records what produced it, so a number can be traced back."""
    import numpy, pandas, sklearn
    man = {
        "stage": stage,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": _git_sha(),
        "host": platform.node(),
        "python": platform.python_version(),
        "arm29_features": ARM29_FEATURES,
        "pretrain": PRETRAIN,
        "finetune": FINETUNE,
        "seeds": SEEDS,
        # PROVENANCE. These recorded CORPUS_CSV (the
        # 169,502-compound ChEMBL set) and the locked 3,320 master, so every
        # manifest this run wrote would have named data the run never read.
        # A manifest that misreports its inputs is worse than no manifest.
        "corpus_csv": RUN_CORPUS_CSV,
        "corpus_md5": file_md5(RUN_CORPUS_CSV),
        "master_csv": RUN_MASTER_CSV,
        "master_md5": file_md5(RUN_MASTER_CSV),
        "search_features": SEARCH_FEATURES,
        "legacy_corpus_csv": CORPUS_CSV,
        "legacy_master_md5": file_md5(os.path.join(HERE, MASTER_CSV)),
        "novel44_md5": file_md5(NOVEL_44_CSV),
        "external74_md5": file_md5(EXTERNAL_74_CSV),
        "versions": {"numpy": numpy.__version__, "pandas": pandas.__version__,
                     "sklearn": sklearn.__version__},
    }
    try:
        import torch
        man["versions"]["torch"] = torch.__version__
        man["cuda"] = torch.cuda.is_available()
        man["gpu"] = (torch.cuda.get_device_name(0)
                      if torch.cuda.is_available() else None)
    except Exception:                                           # noqa: BLE001
        pass
    if extra:
        man.update(extra)
    p = os.path.join(RESULTS_DIR, f"manifest_{stage}.json")
    atomic_save(man, p)
    return p


# ------------------------------------------------- encoder compatibility --- #
def assert_encoder_compatible(node_dim, edge_dim, where=""):
    """Phase 1 and phase 2 must featurize identically or load_state_dict either
    raises or, with strict=False, silently half-loads. Fail loudly and early."""
    if int(node_dim) != EXPECT_NODE_DIM or int(edge_dim) != EXPECT_EDGE_DIM:
        raise SystemExit(
            f"FEATURE MISMATCH {where}: got node={node_dim} edge={edge_dim}, "
            f"arm 29 requires node={EXPECT_NODE_DIM} edge={EXPECT_EDGE_DIM}. "
            f"The pre-trained encoder would not transfer. Check the feature "
            f"switches in ARM29_FEATURES before doing anything else.")


def banner(stage):
    ensure_dirs()
    print("=" * 78)
    print(f"  pretrain-finetune :: {stage}")
    print("=" * 78)
    print(f"  folder     : {HERE}")
    # THE FILES THIS RUN READS. This printed the 169k
    # corpus and the locked 3,320 master at the head of every log, including
    # the ones that ran on the new data. The log is the record, so a header
    # naming the wrong inputs is a provenance bug, not a cosmetic one.
    for name, p in (("corpus pIC50", RUN_CORPUS_CSV),
                    ("master 3797", RUN_MASTER_CSV),
                    ("44 novel", NOVEL_44_CSV),
                    ("74 external", EXTERNAL_74_CSV)):
        print(f"    {name:<13} {'ok ' if os.path.exists(p) else 'MISSING'} "
              f"md5={file_md5(p)}  {p}")
    print(f"    [legacy, not read by this run: "
          f"{os.path.basename(CORPUS_CSV)}, {MASTER_CSV}]")
    print(f"  features   : {SEARCH_FEATURES}")
    print("=" * 78, flush=True)
