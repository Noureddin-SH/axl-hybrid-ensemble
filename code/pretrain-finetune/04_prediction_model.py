"""The prediction models, one per reported configuration.

The second half of the two-model protocol. A model evaluated for performance
has to withhold a test partition; a model used to predict genuinely unseen
compounds has no reason to. This script fits the second kind: it trains on
every compound in the master and exists only to score chemistry the master
does not contain.

**It reports no accuracy on the master and it cannot**, because its test rows
are inside its training rows. Every quality figure in the article comes from
03_finetune.py instead. The two are different estimators and no comparison
should set a figure from one beside a figure from the other.

The two external sets are the legitimate exception. None of the 74 published
compounds and none of the 44 designed ones appears in the master, verified
here by canonical structure rather than taken on trust, so their errors are
real out-of-sample numbers.

**It is not a full-data model.** With no held-out partition to early-stop the
graph branch on, it reserves a 12% carve from its own training rows, so that
branch sees about 3,341 of the 3,797 compounds. That is deliberate: it buys
the one thing the protocol rests on, which is being the same estimator as the
reported model, and it costs a sentence of disclosure.

Folds. Without a held-out test split the partitioning regime is meaningless.
What survives is how the five cross-validation folds are built, and they do
two jobs: they produce the out-of-fold predictions the ridge is fitted on, and
the residuals the intervals are built from. They are grouped by Bemis-Murcko
framework.

Determinism. The per-compound predictions here are printed in the article to
three decimals, so the run is made bit-reproducible. That costs about 2.75
times the wall time, paid once.

Every setting that defines a configuration is a command-line flag rather than
a constant, because hardcoding them is how this script twice drifted from the
configurations it was supposed to reproduce. A guard compares the resolved
configuration against the requested one, warm-start flags included, and stops
the run on a mismatch.

Outputs, each carrying the run's --tag
  results/prediction_novel44<tag>.csv             44 rows, every blend with
                                                  its interval
  results/prediction_external74<tag>.csv          74 rows, predicted and measured
  results/prediction_external74_metrics<tag>.csv  metrics on the 73 that carry
                                                  a measured pIC50, per blend
  results/prediction_oof_band<tag>.csv            the constant band half-widths.
                                                  NOT CV+: see 35_cvplus_intervals.py
  results/manifest_prediction_model<tag>.json
  checkpoints/pred_final_gat<tag>.pt, pred_final_xgb<tag>.json

The three configurations and the flags that select them:
  ranking   --encoder checkpoints/encoder_pretrained_big.pt --enc-dims 384,8,4
            --weighting upper                          (reported blend: w000)
  accuracy  the same, plus --tuned-gat results/optuna_gat_best_384.json
                                                       (reported blend: w025)
  balanced  the same as ranking, plus --xgb-warmstart-perfold
                                                       (reported blend: w050)
"""
import argparse
import os
import sys
import time
from collections import defaultdict

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # before torch
os.environ.setdefault("ABL_ARM", "pretrained")

import numpy as np
import pandas as pd

import pf_config as C

ARM = "pretrained"

# ------------------------------------------------------------------ the CLI --
# ADDED FOR F1. Every setting below used to be a hardcoded constant,
# and that is exactly how this script drifted away from the reported arms
# twice (the header records the first drift, `assert_matches_a_reported_arm`
# the second). They are parsed at MODULE level, before torch is imported,
# because the arm check and the ported training loop both read them as module
# constants.
#
# THE DEFAULTS ARE THE REPORTED GEOMETRY, not the old ones. Every reported
# configuration is 384/8/4 on `encoder_pretrained_big.pt` with
# `--weighting upper`; the previous defaults (small encoder, 256/8/3, no
# weighting) matched no measured arm and the guard now stops them.
_AP = argparse.ArgumentParser()
_AP.add_argument("--smoke", action="store_true")
# EPOCH CAP AS A FLAG,. `C.GAT_SEARCH["epoch_cap"]` is 150 and is
# SHARED with 15_blend_sweep.py:687, so raising it there would silently change
# every sweep arm. The default below is that same value, so omitting this flag
# reproduces every run made before today exactly.
#
# WHY IT IS NEEDED. The final graph refits of `_big` and `_warmfix2`
# both stopped at best epoch 146 against a cap of 150 with patience 20, which
# means they were cut off by the cap while still improving and never early
# stopped at all. the project notes had already measured this mechanism
# over 165 fold trainings and raised the cap to 300 for arm 29, but that fix
# was never carried to the reported configurations.
_AP.add_argument("--epoch-cap", type=int, default=None,
                 help="graph epoch cap; default is C.GAT_SEARCH['epoch_cap'] "
                      "(150). Arm 29 used 300.")
_AP.add_argument("--encoder",
                 default=os.path.join(C.CKPT_DIR, "encoder_pretrained_big.pt"),
                 help="the pre-trained encoder checkpoint")
_AP.add_argument("--enc-dims", default="384,8,4",
                 help="hidden,heads,layers. OVERRIDES the tuned JSON's dims, "
                      "exactly as 15_blend_sweep.py:534 does; without this the "
                      "guard compares the JSON's 256/8/3 against every "
                      "manifest's 384/8/4 and refuses a correct run.")
_AP.add_argument("--weighting", default="upper",
                 choices=["none", "flat", "upper"],
                 help="sample weighting, applied to BOTH branches")
_AP.add_argument("--tuned-gat", default=None,
                 help="a tagged Optuna result. None means the default "
                      "results/optuna_gat_best.json, which is what _big and "
                      "_warmfix2 use; _384tuned needs optuna_gat_best_384.json")
_AP.add_argument("--xgb-warmstart-perfold", action="store_true",
                 help="refit the 400-tree corpus base inside each fit's own "
                      "scaled space. This one flag is what makes config 3 "
                      "_warmfix2 rather than config 1 _big.")
_AP.add_argument("--nondeterministic", action="store_true",
                 help="DIAGNOSTIC ONLY. Seed exactly as 15_blend_sweep.py "
                      "does and set none of the determinism switches, so a "
                      "--verify-split run differs from the sweep in nothing "
                      "else. A run under this flag is not reproducible and "
                      "must not produce a deliverable; it is refused unless "
                      "--verify-split is also given.")
_AP.add_argument("--verify-split", default=None, metavar="REGIME:SEED",
                 help="STEP 3 OF THE F1 PLAN. Instead of the full master, "
                      "train one of the sweep's splits (e.g. scaffold:42) with "
                      "this script's ported loop and print the test R2 beside "
                      "the measured row from blend_sweep_384tuned_xai.csv. "
                      "Writes no prediction files. This is what licenses the "
                      "claim that the prediction models are the reported arm.")
_AP.add_argument("--check-arm", action="store_true",
                 help="run the arm check and exit, training nothing. Costs a "
                      "torch import. Verifies a configuration before it is "
                      "queued, rather than an hour into it.")
_AP.add_argument("--tag", default="",
                 help="carried by EVERY output. Two configurations with the "
                      "same tag would overwrite each other, so the runner "
                      "always sets it.")
# MASTER AS A FLAG,. The code audit found that
# `data-expansion/09_axl_expansion.py` never applied the PAINS rule to the 477
# compounds it added, so the 3,797 master carries 60 PAINS compounds
#. Our response is a re-cleaned
# master and a SENSITIVITY retrain beside the reported models, which needs this
# script pointed at a different file. `pf_config.RUN_MASTER_CSV` is deliberately
# NOT edited: every stage in the chain reads that name, and changing it there
# would silently redefine what the existing outputs reproduce.
#
# The master is NOT part of `assert_matches_a_reported_arm`'s comparison, so
# without the acknowledgement below a different master would pass the guard in
# silence. It is therefore recorded, printed and carried into the manifest.
_AP.add_argument("--master", default=None,
                 help="train on this master CSV instead of "
                      "pf_config.RUN_MASTER_CSV. Needs --i-know-the-master-"
                      "differs, because no reported arm was measured on it.")
_AP.add_argument("--i-know-the-master-differs", action="store_true",
                 help="required with --master: states that a different "
                      "training set is intended, not a typo.")
# RESUME,. The for the long runs: a crash must
# not cost the whole model. Each fold writes its own state the moment it
# finishes and a resumed run reloads it instead of retraining it. This is
# bit-exact rather than approximate: every fold trains with the same
# FOLD_SEED and `gat_train` re-seeds torch from it, so a fold's result is a
# function of its training rows alone and does not depend on which folds ran
# before it in the same process.
_AP.add_argument("--resume", action="store_true",
                 help="reuse any completed fold's saved state instead of "
                      "retraining it. Needs the same --tag.")
_A = _AP.parse_args()

NONDET = bool(_A.nondeterministic)
if NONDET:
    # Before torch is imported, which is the only moment this matters.
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
if NONDET and not _A.verify_split:
    sys.exit("  STOP: --nondeterministic is a diagnostic and only makes sense "
             "with --verify-split.\n  A prediction model must be "
             "reproducible: its per-compound numbers are printed in the "
             "article.")
VERIFY = None
if _A.verify_split:
    _vp = str(_A.verify_split).replace(",", ":").split(":")
    if len(_vp) != 2 or _vp[0] not in ("random", "scaffold"):
        sys.exit("  STOP: --verify-split wants regime:seed, "
                 "e.g. scaffold:42")
    VERIFY = (_vp[0], int(_vp[1]))
ENCODER_PATH = _A.encoder
WEIGHTING = _A.weighting
TAG = _A.tag
TUNED_GAT_PATH = _A.tuned_gat
PERFOLD_WARM = _A.xgb_warmstart_perfold
RESUME = bool(_A.resume)
MASTER_PATH = _A.master or C.RUN_MASTER_CSV
if _A.master and not getattr(_A, "i_know_the_master_differs"):
    sys.exit("  STOP: --master changes the training set, and no reported arm "
             "was measured on it.\n  The arm check does not compare the "
             "master, so this would otherwise pass in silence.\n  Pass "
             "--i-know-the-master-differs if that is intended.")
_ed = [int(v) for v in str(_A.enc_dims).split(",")]
if len(_ed) != 3:
    sys.exit("  STOP: --enc-dims wants hidden,heads,layers")
ENC_OVERRIDE = dict(hidden_dim=_ed[0], heads=_ed[1], num_layers=_ed[2])

# OBJECTIVE is fixed at "mse" and is NOT a flag. Every reported configuration
# records `objective: mse` in its manifest. The RankNet branch is still copied
# verbatim into `gat_train` below so that the port is a literal copy of the
# function that IS the arm, rather than a copy with a branch quietly removed.
OBJECTIVE = "mse"
RANK_W = 1.0
RANK_MIN = 0.10

# --------------------------------------------- the weighting, copied verbatim
# From 15_blend_sweep.py,. Copied rather than imported because that
# module's name starts with a digit and `potency_weights` is needed before any
# of its module-level argument parsing would run. The constants come with it:
# changing either here without changing them there would make this script a
# different estimator from the arm it is supposed to reproduce.
BIN = 0.5      # pIC50 bin width for inverse-frequency weighting
WCAP = 10.0    # no single compound may weigh more than 10x the mean


def potency_weights(y, mode=None):
    """Sample weights from TRAINING labels only. Mean 1, so the effective
    learning rate and the n_estimators scale are unchanged.

    Verbatim from 15_blend_sweep.py. See that file for why "flat" is not the
    answer and why "upper" is a monotone ramp with no tuned parameter.
    """
    mode = WEIGHTING if mode is None else mode
    y = np.asarray(y, dtype=float)
    if mode == "none":
        return np.ones(len(y))
    if mode == "upper":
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
    w = np.minimum(w, WCAP)
    return w / w.mean()



def set_deterministic(seed):
    import random
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if NONDET:
        # Seeding only, which is precisely what 15_blend_sweep.py does. Do NOT
        # add the switches below back under this flag: the whole value of the
        # control is that it differs from the deterministic run in one thing.
        print("  NON-DETERMINISTIC control run: seeding as the sweep does, "
              "no determinism switches.")
        print("  This run is a DIAGNOSTIC. It is not reproducible and cannot "
              "produce a deliverable.")
        return
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def scaffold_folds(smiles, n_folds, seed):
    """Murcko-scaffold-grouped folds: no scaffold spans two folds."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    groups = defaultdict(list)
    for i, s in enumerate(smiles):
        try:
            m = Chem.MolFromSmiles(str(s))
            k = MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else f"_bad{i}"
        except Exception:                                       # noqa: BLE001
            k = f"_bad{i}"
        groups[k or f"_empty{i}"].append(i)
    keys = sorted(groups, key=lambda k: (-len(groups[k]), k))
    rng = np.random.RandomState(seed)
    rng.shuffle(keys)
    folds = [[] for _ in range(n_folds)]
    for k in sorted(keys, key=lambda k: -len(groups[k])):
        folds[int(np.argmin([len(f) for f in folds]))].extend(groups[k])
    return [np.array(sorted(f)) for f in folds]


def assert_matches_a_reported_arm(tuned_gat):
    """Refuse to run unless this script's configuration matches an arm that was
    actually measured.

    WHY. This script is the deliverable half of the two-model protocol: the
    compounds it scores are the ones printed in the paper. The sweep is the
    comparison half. The two must describe the same model, and they have
    drifted apart TWICE. The header above records the first:  this
    script "had been left on the pre-2026-09-21 setup while the validation
    model moved on, which would have meant the compounds printed in the paper
    were scored by a DIFFERENT and worse model than the one the reported
    metrics describe." It drifted again after the reported arms were selected
, and nothing caught it because nothing was checking.

    So this checks. It compares what this script is about to use against every
    `manifest_blend_sweep_*.json` on disk and stops if none matches. A loud
    stop is the whole point: a silent mismatch produces per-compound numbers
    from a configuration that appears nowhere in the results.
    """
    import ast
    import glob
    import json
    import math

    def _as_int(v):
        """The reconstructed manifests store the fingerprint width as a
        string. Compare numbers as numbers."""
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    def _sig3(v):
        """Three significant figures. A reconstructed manifest recorded
        `graph_lr_printed` as 0.00456 for a run whose real lr was
        0.004559649666889995, so an exact comparison would reject the arm it is
        supposed to recognize."""
        try:
            x = float(v)
        except (TypeError, ValueError):
            return None
        if x == 0.0:
            return 0.0
        return round(x, -int(math.floor(math.log10(abs(x)))) + 2)


    # DEFECT FIXED. `enc_dims` used to be read from `tuned_gat`,
    # whose JSON carries 256/8/3, while every reported manifest carries the
    # 384/8/4 the run is launched with. The guard added to prevent a silent
    # error therefore REFUSED a correctly configured run, and configs 1 and 3
    # both hit it. It now reads ENC_OVERRIDE, which is what the model is
    # actually built with, exactly as 15_blend_sweep.py:534 establishes.
    want = {
        "encoder": os.path.basename(ENCODER_PATH),
        "enc_dims": (int(ENC_OVERRIDE["hidden_dim"]),
                     int(ENC_OVERRIDE["heads"]),
                     int(ENC_OVERRIDE["num_layers"])),
        "weighting": WEIGHTING,
        "morgan_bits": int(C.SEARCH_FEATURES["morgan_bits"]),
        "desc_block": C.SEARCH_FEATURES["desc_block"],
        # SECOND DEFECT FIXED. Without this the guard passed
        # `_warmfix2` while the run was actually `_big`: the two arms differ in
        # NOTHING else, so the check it was supposed to perform was vacuous for
        # the one pair it most needed to separate.
        "warm_perfold": bool(PERFOLD_WARM),
        # FOURTH DEFECT and it was the one that mattered
        # most. The guard compared the architecture but not the
        # HYPERPARAMETERS, so `_big` and `_384tuned` were indistinguishable to
        # it: same encoder, same 384/8/4, same weighting, differing only in the
        # lr, dropout, weight decay and enc_lr_mult that `--tuned-gat` selects.
        # A config 1 run therefore reported "matches manifest_..._384tuned_xai",
        # which is the opposite of what the guard exists to say. lr and
        # enc_lr_mult are enough to separate every reported pair
        # (_big 0.00456 / 0.847 against _384tuned 0.000951 / 0.114) and they
        # are the only two the reconstructed manifests record.
        "gat_lr": _sig3(tuned_gat.get("lr")),
        "gat_enc_lr_mult": _sig3(tuned_gat.get("enc_lr_mult")),
    }
    hits, seen = [], []
    for mp in sorted(glob.glob(os.path.join(C.RESULTS_DIR,
                                            "manifest_blend_sweep_*.json"))):
        try:
            with open(mp, encoding="utf-8") as fh:
                m = json.load(fh)
        except Exception:                                    # noqa: BLE001
            continue
        sf = m.get("search_features") or {}
        # enc_dims is written two ways across the manifests on disk: a dict by
        # 15_blend_sweep.py, and a "384,8,4" string by the reconstructed ones.
        # Both are read rather than one being declared canonical, because the
        # reconstructed manifests are the only record for _big and _384tuned.
        ed = m.get("enc_dims")
        if isinstance(ed, str):
            s = ed.strip()
            if s.startswith("{"):
                # the reconstructed manifests stored str(dict)
                import ast
                try:
                    ed = ast.literal_eval(s)
                except Exception:                            # noqa: BLE001
                    ed = {}
            else:
                parts = [p.strip() for p in s.split(",")]
                ed = ({"hidden_dim": int(parts[0]), "heads": int(parts[1]),
                       "num_layers": int(parts[2])}
                      if len(parts) == 3 and all(p.isdigit() for p in parts)
                      else {})
        if not isinstance(ed, dict):
            ed = {}
        tg_m = m.get("tuned_gat") or {}
        if isinstance(tg_m, str):
            try:
                tg_m = ast.literal_eval(tg_m.strip())
            except Exception:                            # noqa: BLE001
                tg_m = {}
        if not isinstance(tg_m, dict):
            tg_m = {}
        got = {
            "encoder": os.path.basename(str(m.get("encoder", ""))),
            "enc_dims": (ed.get("hidden_dim"), ed.get("heads"),
                         ed.get("num_layers")),
            "weighting": m.get("weighting"),
            # The reconstructed manifests (_big, _384tuned) carry no
            # search_features; they record the width as `fingerprint` and no
            # descriptor block at all. Fall back rather than reporting a
            # difference that is really a missing field, which would make the
            # message point at the wrong thing.
            # THIRD DEFECT the reconstructed manifests
            # store `fingerprint` as the STRING "2048", so this compared
            # "2048" against 2048 and `big_reconstructed` - the ONLY manifest
            # config 1 has - could never match. The guard still passed, by
            # coincidentally matching unrelated arms that share the other
            # fields, which is worse than failing.
            "morgan_bits": _as_int(sf.get("morgan_bits",
                                          m.get("fingerprint"))),
            "desc_block": sf.get("desc_block", want["desc_block"]
                                 if "search_features" not in m else None),
            # The flag is spelled two ways across the manifests on disk:
            # `_big`'s reconstructed one says `warm_start`, `_warmfix2`'s says
            # `xgb_warmstart_perfold`. Both are read rather than one being
            # declared canonical, for the same reason `enc_dims` is.
            "warm_perfold": bool(m.get("xgb_warmstart_perfold",
                                       m.get("warm_start", False))),
            # The full manifests carry a `tuned_gat` dict; the reconstructed
            # ones carry only `graph_lr_printed` and
            # `graph_enc_lr_mult_printed`, parsed out of the run's own banner.
            # Both are read, as with `enc_dims` and the warm-start flag.
            "gat_lr": _sig3(tg_m.get("lr", m.get("graph_lr_printed"))),
            "gat_enc_lr_mult": _sig3(
                tg_m.get("enc_lr_mult", m.get("graph_enc_lr_mult_printed"))),
        }
        seen.append((os.path.basename(mp), got))
        if all(got[k] == want[k] for k in want):
            hits.append(os.path.basename(mp))

    if hits:
        print(f"  ARM CHECK: matches {', '.join(hits)}")
        return
    lines = [f"  STOP: this configuration matches no measured arm.",
             f"  wanted: {want}"]
    for name, got in seen[:12]:
        diff = sorted(k for k in want if got.get(k) != want[k])
        lines.append(f"    {name}: differs in {diff}")
    lines.append("  Point --encoder / --enc-dims / --tuned-gat / --weighting at "
                 "a reported arm, or")
    lines.append("  accept that the paper would print predictions from a "
                 "configuration nothing measured.")
    sys.exit("\n".join(lines))


def main():
    args = _A                       # parsed at module level, see the CLI above
    # EVERY OUTPUT CARRIES THE TAG,. Before this, `sfx` was only
    # ever "" or "_SMOKE", so the three configurations wrote to one set of
    # filenames and would have overwritten each other AND the run.
    sfx = f"{TAG}{'_SMOKE' if args.smoke else ''}"
    if not TAG and not args.smoke and not args.check_arm and not VERIFY:
        raise SystemExit(
            "  STOP: --tag is required. Without it this run writes the "
            "generic prediction_novel44.csv / prediction_external74.csv "
            "names, which is how three configurations would overwrite "
            "each other. Use the arm's tag: _big, _384tuned or _warmfix2.")

    # NOTHING OVERWRITES ANYTHING, checked UP FRONT,. Each writer
    # further down also refuses an existing target, but those checks fire after
    # 55 minutes of GPU time. This one fires in seconds, which is the
    # difference between a typo costing nothing and a typo costing an hour.
    _targets = [os.path.join(C.RESULTS_DIR, f"prediction_novel44{sfx}.csv"),
                os.path.join(C.RESULTS_DIR, f"prediction_external74{sfx}.csv"),
                os.path.join(C.RESULTS_DIR,
                             f"prediction_external74_metrics{sfx}.csv"),
                os.path.join(C.RESULTS_DIR,
                             f"prediction_oof_band{sfx}.csv"),
                os.path.join(C.RESULTS_DIR,
                             f"manifest_prediction_model{sfx}.json"),
                os.path.join(C.CKPT_DIR, f"pred_final_gat{sfx}.pt"),
                os.path.join(C.CKPT_DIR, f"pred_final_xgb{sfx}.json")]
    _targets += [os.path.join(C.CKPT_DIR, f"pred_fold{_k}_gat{sfx}.pt")
                 for _k in range(C.N_FOLDS)]
    _targets += [os.path.join(C.CKPT_DIR, f"pred_fold{_k}_xgb{sfx}.json")
                 for _k in range(C.N_FOLDS)]
    # UNDER --resume, a COMPLETED fold's own files are expected and
    # are the whole point. Everything else still refuses to be overwritten: the
    # deliverables, the manifest and the final models are written once, at the
    # end, so if they exist the run already finished and there is nothing to
    # resume.
    _fold_files = set()
    for _k in range(C.N_FOLDS):
        _fold_files |= {os.path.join(C.CKPT_DIR, f"pred_fold{_k}_gat{sfx}.pt"),
                        os.path.join(C.CKPT_DIR,
                                     f"pred_fold{_k}_xgb{sfx}.json"),
                        os.path.join(C.CKPT_DIR,
                                     f"pred_fold{_k}_state{sfx}.npz")}
    _targets += [p for p in sorted(_fold_files) if p.endswith(".npz")]
    _check = [t for t in _targets
              if not (RESUME and t in _fold_files)]
    _clash = [] if VERIFY else [t for t in _check if os.path.exists(t)]
    if _clash:
        raise SystemExit(
            "  STOP: these outputs already exist and this script never "
            "overwrites.\n  Move them aside or change --tag"
            + (".\n  (--resume reuses completed FOLDS; the final outputs "
               "above mean the run already finished.)" if RESUME else ".")
            + "\n    " + "\n    ".join(os.path.basename(t) for t in _clash))

    C.banner(f"phase 3 :: prediction model (tag {TAG or '(none)'})")
    import ablation_config as A
    A.set_arm(ARM)
    # SEARCH_FEATURES. This read ARM29_FEATURES, i.e.
    # 8,192 Morgan bits, which `36_config_vs_trainsize.py` measured as the
    # CAUSE of the external-ranking collapse: Spearman 0.16 at 8,192 against
    # 0.31 at 2,048. The agreed configuration is 2,048 + the curated 94, and
    # every accepted tuned parameter was searched at that width.
    A.FEATURES[ARM] = dict(C.SEARCH_FEATURES)
    if args.smoke:
        A.FEATURES[ARM]["gat_epochs"] = 3
    A.features_banner()

    set_deterministic(42)
    import torch
    from torch_geometric.loader import DataLoader as GeoLoader
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb

    import axl_common
    # THE 3,797 EXPANDED MASTER. The prediction model must
    # train on the same data the validation model did, or the compounds it
    # scores are judged by a different model than the one the paper reports
    # metrics for. Trap 1: set on axl_common, where _load_master reads it.
    #: MASTER_PATH, which is RUN_MASTER_CSV unless --master was
    # given. Printed, and recorded in the manifest, because the arm check does
    # not compare it.
    axl_common.MASTER_CSV = MASTER_PATH
    # realpath, not the string: the same file reached by a relative path would
    # otherwise be reported as a different training set.
    _same = (os.path.realpath(MASTER_PATH)
             == os.path.realpath(C.RUN_MASTER_CSV))
    print(f"  MASTER   : {os.path.basename(MASTER_PATH)}"
          + ("" if _same
             else "   NOT pf_config.RUN_MASTER_CSV; no reported arm was "
                  "measured on this training set"))
    from axl_common import compute_metrics, featurize_tabular
    # XGB_ENS_PARAMS and GAT_OPTUNA are NOT imported.
    # They are the pre-tuning incumbents and GAT_OPTUNA is misleadingly named:
    # its GATv2 search was interrupted at trial 0 and the values were hand-set.
    # The accepted parameters come from the loaders, which carry a held-out
    # veto and refuse anything that failed it.
    from axl_gat import (build_graphs, scale_graphs, HybridGAT,
                         train_torch_graph, graph_predict, edge_dim)

    TUNED_XGB, _why_x = C.load_tuned_xgb()
    TUNED_GAT, _why_g = C.load_tuned_gat(TUNED_GAT_PATH)
    if TUNED_XGB is None or TUNED_GAT is None:
        raise SystemExit(f"  STOP: tabular {_why_x}; graph {_why_g}")
    TUNED_GAT = dict(TUNED_GAT)
    # ENC_OVERRIDE WINS, and this is the single most important line
    # in the port. 15_blend_sweep.py:534 does `tuned_g.update(ENC_OVERRIDE)`,
    # so the reported arms run the tuned lr / dropout / weight decay at
    # 384/8/4 even though `_big` and `_warmfix2` read a JSON that says 256/8/3.
    # The `setdefault` calls this replaces could not do that: they only filled
    # a missing key, so a run launched with --enc-dims 384,8,4 would have built
    # a 256/8/3 model and quietly been a fourth configuration.
    TUNED_GAT.update(ENC_OVERRIDE)
    print(f"  ENC DIMS : {ENC_OVERRIDE}  (overrides the tuned JSON, as the "
          f"sweep does)")
    print(f"  TUNED GAT: {TUNED_GAT_PATH or 'results/optuna_gat_best.json'}")
    print(f"  WEIGHTING: {WEIGHTING}  (both branches)")
    print(f"  WARM START, PER FOLD: {PERFOLD_WARM}")
    # enc_lr_mult 0.847 replaces C.FINETUNE's hand-set 0.05, which was borrowed
    # from Liu2026FerrGAT, froze the encoder nearly solid and is why the
    # pan-kinase run looked negative.
    HEAD_LR = float(TUNED_GAT["lr"])
    ENC_LR = HEAD_LR * float(TUNED_GAT["enc_lr_mult"])
    GBS = int(TUNED_GAT["batch_size"])
    print(f"  tuned tabular : {_why_x}")
    print(f"  tuned graph   : {_why_g}")
    print(f"  head lr {HEAD_LR:.6g} | encoder lr {ENC_LR:.6g} "
          f"(mult {TUNED_GAT['enc_lr_mult']:.4f}, NOT the hand-set 0.05)")
    sys.path.insert(0, C.HERE)
    from importlib import import_module
    ft = import_module("03_finetune")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    assert_matches_a_reported_arm(TUNED_GAT)
    if args.check_arm:
        print("  --check-arm: this configuration matches a measured arm. "
              "Nothing was trained.")
        return 0

    enc = torch.load(ENCODER_PATH, map_location="cpu", weights_only=False)
    C.assert_encoder_compatible(enc["node_dim"], enc["edge_dim"], where="04_predict")
    extra_tbl, extra_names = ft.load_extra_features()
    n_extra = len(extra_names)

    master = axl_common._load_master()
    # VERIFICATION MODE. The comparison row was measured on the sweep's SPLIT
    # geometry, so the master is replaced by that split's train+val and the
    # held-out test rows are kept aside. Everything else below - the ported
    # loop, the weighting, the blend grid - is untouched, which is the point:
    # what is being verified is this script's own code path.
    verify_te = None
    if VERIFY:
        from axl_common import get_split
        _vr, _vs = VERIFY
        _tr, _va, verify_te = get_split(_vr, _vs)
        master = pd.concat([_tr, _va], ignore_index=True)
        print(f"  VERIFY {_vr} seed {_vs}: train+val {len(master)}, "
              f"TEST {len(verify_te)}")
    novel = pd.read_csv(C.NOVEL_44_CSV)
    ext = pd.read_csv(C.EXTERNAL_74_CSV)
    print(f"\n  master {len(master)} | novel {len(novel)} | external {len(ext)}")

    # ---- the exception has to be earned, so verify it ----------------------
    mset = set(master["Isomeric_SMILES"].astype(str))
    n_in = sum(s in mset for s in novel[C.ISO_COL].astype(str))
    e_in = sum(s in mset for s in ext[C.ISO_COL].astype(str))
    print(f"  novel compounds already in the master   : {n_in}  (must be 0)")
    print(f"  external compounds already in the master: {e_in}  (must be 0)")
    if n_in or e_in:
        sys.exit("a 'held-out' compound is in the training set; its metrics "
                 "would be a training score.")

    y = master["pIC50"].to_numpy(float)
    Xb, _ = featurize_tabular(master["Isomeric_SMILES"])
    if n_extra:
        Eb, miss_m = ft.extra_for(master["Isomeric_SMILES"], extra_tbl, n_extra)
        if miss_m:
            sys.exit(f"{miss_m} master compounds lack pre-training features")
    else:
        Eb = np.zeros((len(master), 0), dtype=np.float32)
    X = np.hstack([Xb, Eb]).astype(np.float32)
    print(f"  tabular matrix: {X.shape[1]:,} features")

    def prep(df, col):
        b, _ = featurize_tabular(df[col])
        if n_extra:
            e, mi = ft.extra_for(df[col], extra_tbl, n_extra)
            if mi:
                sys.exit(f"{mi} prediction compounds lack pre-training features")
        else:
            e = np.zeros((len(df), 0), dtype=np.float32)
        d2 = df.rename(columns={col: "Isomeric_SMILES"}).copy()
        d2["pIC50"] = 0.0
        return np.hstack([b, e]).astype(np.float32), d2

    Xn, ndf = prep(novel, C.ISO_COL)
    Xe, edf = prep(ext, C.ISO_COL)

    X_te = g_te = None
    if VERIFY:
        X_te, _tedf = prep(verify_te, "Isomeric_SMILES")
        g_te = build_graphs(_tedf)
        y_te = verify_te["pIC50"].to_numpy(float)

    g_all = build_graphs(master)
    g_n = build_graphs(ndf)
    g_e = build_graphs(edf)
    if len(g_all) != len(master):
        sys.exit(f"guard 3 FAILED: {len(master)} master rows but {len(g_all)} "
                 f"graphs; branches would be misaligned.")
    y_graph = np.array([float(g.y) for g in g_all])
    if not np.allclose(y_graph, y, atol=1e-8):
        sys.exit("guard 3 FAILED: GAT and tabular branches disagree on labels.")

    if VERIFY:
        # The sweep uses KFold(shuffle, random_state=seed) over an arange, NOT
        # scaffold-grouped folds: those belong to the prediction model, where
        # there is no held-out split and the fold construction is all that is
        # left. Reproducing the measured number means reproducing its folds.
        from sklearn.model_selection import KFold
        _kf = KFold(C.N_FOLDS, shuffle=True, random_state=VERIFY[1])
        folds = [vli for _, vli in _kf.split(np.arange(len(y)))]
        print(f"  KFold folds (the sweep's): {[len(f) for f in folds]}")
        FOLD_SEED = VERIFY[1]
    else:
        folds = scaffold_folds(master["Isomeric_SMILES"], C.N_FOLDS, 42)
        print(f"  scaffold-grouped folds: {[len(f) for f in folds]}")
        FOLD_SEED = 42

    oof_tab = np.zeros(len(y)); oof_gat = np.zeros(len(y))
    fold_eps, resid = [], []
    nb = axl_common.n_morgan()

    def scale(A_, *rest):
        """Descriptors only; Morgan bits stay raw. Mirrors arm 29's fit_tabular
        (21_run_arm_stacked.py). Scaling the binary bits moves R2 by ~0.016.

        variadic, and it records the fitted scaler. The
        per-fold warm start needs THIS fold's scaler to refit the corpus base in
        the same space, which is the whole point of `--xgb-warmstart-perfold`;
        `15_blend_sweep.py`'s `scale_tab` does the same through `last_scaler`.
        """
        sc = StandardScaler().fit(A_[:, nb:])
        last_scaler["sc"] = sc
        out = [np.hstack([A_[:, :nb], sc.transform(A_[:, nb:])])]
        for B_ in rest:
            out.append(np.hstack([B_[:, :nb], sc.transform(B_[:, nb:])]))
        return out

    last_scaler = {}

    # ------------------------------------------ the per-fold warm start ------
    # Config 3 `_warmfix2` and nothing else. Ported from 15_blend_sweep.py,
    # which refuses to rebuild the corpus features rather than spend 35 minutes
    # featurising 262,444 compounds again.
    corpus, n_base = {}, 0
    if PERFOLD_WARM:
        feat = os.path.join(C.CACHE_DIR, "warmstart_corpus_features.npz")
        if not os.path.exists(feat):
            raise SystemExit(
                f"  STOP: --xgb-warmstart-perfold needs {feat}, the featurized "
                f"corpus written by 20_xgb_warmstart.py. Rebuilding it takes "
                f"about 35 minutes; run that script first.")
        _z = np.load(feat)
        _Xc, _yc = _z["X"], _z["y"]
        if _Xc.shape[1] != nb + 94:
            raise SystemExit(
                f"  STOP: corpus feature width {_Xc.shape[1]} != {nb + 94}. "
                f"The corpus and the AXL branch must share a column space "
                f"exactly or the frozen trees read the wrong columns.")
        _bp = {k: v for k, v in TUNED_XGB.items()
               if k != "early_stopping_rounds"}
        _bp["n_estimators"] = 400          # step 8's BASE_TREES, held fixed
        corpus.update(work=_Xc, desc_raw=_Xc[:, nb:].copy(), y=_yc,
                      params=_bp, n_fits=0)
        n_base = int(_bp["n_estimators"])
        print(f"  XGB WARM START, PER-FOLD BASE: corpus {_Xc.shape}, "
              f"{n_base} trees refitted per fit")

    def base_for():
        """The corpus base booster in the CURRENT fit's feature space."""
        sc = last_scaler.get("sc")
        if sc is None:
            raise SystemExit("  STOP: no scaler available for the per-fold "
                             "base refit. scale must run first.")
        corpus["work"][:, nb:] = sc.transform(corpus["desc_raw"])
        mb = xgb.XGBRegressor(random_state=42, **corpus["params"])
        mb.fit(corpus["work"], corpus["y"])
        corpus["n_fits"] += 1
        return mb.get_booster()

    # ---------------------------------------------- the ported GAT loop ------
    # COPIED FROM 15_blend_sweep.py:631, deliberately and with its
    # comments, because that function IS the arm. Copying was the only option:
    # it is a closure inside `_run()` and cannot be imported. The handoff's
    # warning applies here word for word - `03_finetune.py`'s `fit_tabular` was
    # copied once before, diverged, and cost 0.0160 R2 while looking entirely
    # normal - which is why step 3 of the plan verifies this against a measured
    # split instead of trusting it.
    #
    # WHAT COMES WITH IT, and every item is part of the arm:
    #   its OWN 12% early-stopping carve (min 40), independent of the tabular
    #     branch's carve (min 50), exactly as the sweep does it
    #   the weighted squared loss, weights re-attached AFTER scale_graphs
    #   ReduceLROnPlateau(factor 0.5, patience 6)
    #   C.GAT_SEARCH epoch_cap 150 at patience 20, NOT 04's old epochs=300
    #   grad-norm clip 5.0, and the best_state restore
    #   eval batch size 256
    # 04's previous `train_torch_graph` call was a different model and about
    # 2.6x slower.
    import torch.nn as nn
    node_dim = g_all[0].x.shape[1]
    ed = edge_dim()
    # --smoke SHORTENS THIS LOOP,. The ported loop reads
    # C.GAT_SEARCH rather than the `gat_epochs` feature the old loop used, so
    # without this line --smoke exercised every code path at full length, which
    # defeats the purpose of having it.
    _cap = int(args.epoch_cap) if args.epoch_cap else int(
        C.GAT_SEARCH["epoch_cap"])
    EPOCH_CAP = 3 if args.smoke else _cap
    ES_PATIENCE = 2 if args.smoke else int(C.GAT_SEARCH["patience"])
    if not args.smoke:
        print(f"  EPOCH CAP: {EPOCH_CAP} (patience {ES_PATIENCE}); a genuine "
              f"early stop needs a best epoch <= {EPOCH_CAP - ES_PATIENCE}")
    if args.smoke:
        print(f"  SMOKE: epoch cap {EPOCH_CAP}, patience {ES_PATIENCE}. "
              f"Numbers from this run are meaningless by construction.")

    def gat_train(cfg, g_tr, seed, g_preds, save_as=None):
        """Nested early stopping on rows carved from g_tr; predict each list in
        g_preds. Returns (predictions, epochs_used)."""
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
        if cfg.get("init", "pretrained") == "pretrained":
            m.gat_layers.load_state_dict(enc["gat_layers"], strict=True)
            eid = {id(q) for q in m.gat_layers.parameters()}
            groups = [{"params": list(m.gat_layers.parameters()),
                       "lr": cfg["lr"] * cfg["enc_lr_mult"]},
                      {"params": [q for q in m.parameters()
                                  if id(q) not in eid],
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
        for epx in range(EPOCH_CAP):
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
                pv = np.concatenate([m(d.to(dev)).cpu().numpy() for d in el])
            v = float(np.sqrt(((pv - y_es) ** 2).mean()))
            sched.step(v)
            if v < best - 1e-4:
                best, bad, best_ep = v, 0, epx
                best_state = {kk: t.detach().clone()
                              for kk, t in m.state_dict().items()}
            else:
                bad += 1
                if bad >= ES_PATIENCE:
                    break
        if best_state is not None:
            m.load_state_dict(best_state)
        if save_as is not None:
            if os.path.exists(save_as):
                raise SystemExit(
                    f"  STOP: {save_as} already exists and this script never "
                    f"overwrites. Move it aside or change --tag.")
            C.atomic_save({"model": m.state_dict(),
                           "best_epoch": int(best_ep + 1),
                           "cfg": {kk: cfg[kk] for kk in sorted(cfg)},
                           "seed": int(seed), "tag": TAG,
                           "weighting": WEIGHTING, "objective": OBJECTIVE,
                           "encoder": os.path.abspath(ENCODER_PATH),
                           "enc_dims": ENC_OVERRIDE,
                           "features": dict(C.SEARCH_FEATURES),
                           "node_dim": int(node_dim), "edge_dim": int(ed),
                           "trained_on": int(len(s_in)),
                           "es_carve": int(len(s_es))},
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
        return outs, best_ep + 1

    # ------------------------------------------------------ the fold loop ----
    tab_iters = []
    w_all = potency_weights(y)      # from the master's labels, never the 73/44
    for k, iva in enumerate(folds):
        itr = np.setdiff1d(np.arange(len(y)), iva)
        # RESUME,. A fold that finished wrote its own state; reload
        # it rather than spending the GPU time again. The saved fold indices
        # are compared against this run's, so a state file from a different
        # master or a different fold construction is refused instead of
        # silently supplying another split's predictions.
        _state = (None if VERIFY else
                  os.path.join(C.CKPT_DIR, f"pred_fold{k}_state{sfx}.npz"))
        if RESUME and _state and os.path.exists(_state):
            _z = np.load(_state)
            if len(_z["iva"]) != len(iva) or not np.array_equal(_z["iva"],
                                                                iva):
                raise SystemExit(
                    f"  STOP: {os.path.basename(_state)} holds different fold "
                    f"indices from this run's fold {k}.\n  It was written for "
                    f"another master or another fold construction. Move the "
                    f"pred_fold*_{sfx or ''} files aside and start fresh.")
            oof_tab[iva] = _z["oof_tab"]
            oof_gat[iva] = _z["oof_gat"]
            tab_iters.append(int(_z["tab_iter"]))
            fold_eps.append(int(_z["fold_ep"]))
            print(f"    fold {k}: RESUMED from "
                  f"{os.path.basename(_state)}, nothing retrained "
                  f"(tabular {tab_iters[-1]} new trees, graph best epoch "
                  f"{fold_eps[-1]})", flush=True)
            continue
        # NESTED EARLY STOPPING, BOTH BRANCHES (defect 11).
        # Both branches choose their stopping point from rows inside the fold's
        # own training set, never from the rows they are about to be graded on.
        # The measured cost of getting this wrong was +0.0143 OOF inflation,
        # which matters here because BOTH the Ridge weights AND the CV+
        # residuals are fitted on OOF.
        #
        # The two branches carve SEPARATELY,: the tabular one here
        # at 12% / min 50, the graph one inside `gat_train` at 12% / min 40.
        # That asymmetry is not a bug, it is what the sweep does, and matching
        # it is the point of the port.
        rng = np.random.RandomState(FOLD_SEED)
        perm = rng.permutation(len(itr))
        n_es = max(int(0.12 * len(itr)), 50)
        i_es, i_in = itr[perm[:n_es]], itr[perm[n_es:]]

        Xin, Xes = scale(X[i_in], X[i_es])
        _, Xvl = scale(X[i_in], X[iva])
        m = xgb.XGBRegressor(random_state=FOLD_SEED, **TUNED_XGB)
        m.fit(Xin, y[i_in], sample_weight=w_all[i_in],
              eval_set=[(Xes, y[i_es])],
              sample_weight_eval_set=[w_all[i_es]], verbose=False,
              **({"xgb_model": base_for()} if PERFOLD_WARM else {}))
        oof_tab[iva] = m.predict(Xvl)
        # best_iteration indexes the WHOLE booster, base trees included, so the
        # base's own trees are subtracted to get the count of NEW trees. With
        # n_base 0 this is arithmetically identical to `m.best_iteration`, and
        # the off-by-one in that convention is left exactly as the sweep has it.
        tab_iters.append(max(1, m.best_iteration - n_base))

        # THE FOLD MODELS ARE PERSISTED, for the explainability
        # chapter. A prediction model has ONE final model per configuration, so
        # the cross-seed agreement that licenses every existing attribution
        # figure does not exist here; agreement across these five folds is its
        # analogue. Saving costs no GPU time - the state is already in memory -
        # and a verification run saves nothing at all.
        _fold_gat = (None if VERIFY else
                     os.path.join(C.CKPT_DIR, f"pred_fold{k}_gat{sfx}.pt"))
        (pv,), be = gat_train(TUNED_GAT, [g_all[i] for i in itr], FOLD_SEED,
                              [[g_all[i] for i in iva]], save_as=_fold_gat)
        oof_gat[iva] = pv
        fold_eps.append(be)
        if not VERIFY:
            _fold_xgb = os.path.join(C.CKPT_DIR,
                                     f"pred_fold{k}_xgb{sfx}.json")
            if os.path.exists(_fold_xgb):
                raise SystemExit(f"  STOP: {_fold_xgb} already exists and this "
                                 f"script never overwrites. Change --tag.")
            m.save_model(_fold_xgb)
        # THE FOLD'S STATE, written the moment it is complete so a
        # crash costs at most this one fold. The models above are saved for the
        # explainability chapter; these are the numbers the rest of the script
        # needs, which no saved model carries.
        # ATOMIC: np.savez is not, and a crash part-way through the write would
        # leave a truncated file that a resume would load and trust.
        #
        # WRITTEN THROUGH A FILE HANDLE after this cost a
        # fold. Given a PATH whose name does not end in `.npz`, np.savez
        # appends the extension, so `savez(state + ".tmp")` created
        # `..._state.npz.tmp.npz` and the os.replace of `..._state.npz.tmp`
        # then failed with WinError 2 after the fold had trained. Handed an
        # open file object it writes exactly there and renames nothing.
        if _state:
            _tmp = _state + ".tmp"
            with open(_tmp, "wb") as _fh:
                np.savez(_fh, iva=iva, oof_tab=oof_tab[iva],
                         oof_gat=oof_gat[iva], tab_iter=tab_iters[-1],
                         fold_ep=be)
            os.replace(_tmp, _state)
        print(f"    fold {k}: {len(itr)} train / {len(iva)} held out, "
              f"tabular {tab_iters[-1]} new trees, graph best epoch {be}",
              flush=True)

    # -------------------------------------------------- the blend grid -------
    # TRAP 5 STANDS: Ridge(alpha=1, fit_intercept=False) is unchanged and is
    # still fitted and reported.
    #
    # THE WHOLE GRID. The three reported configurations are
    # three DIFFERENT blends of these same two branches - graph only, 25%
    # tabular, 50-50 - so a script that reported only Ridge and 50-50 could not
    # express two of them. Each blend gets its OWN CV+ half-width: reusing one
    # blend's quantile for another would calibrate the interval on a different
    # estimator. This is post-hoc arithmetic on the OOF columns and costs
    # nothing.
    meta = Ridge(alpha=1.0, fit_intercept=False).fit(
        np.column_stack([oof_tab, oof_gat]), y)
    w = meta.coef_
    med_ep = int(np.median(fold_eps))
    print("")
    print(f"  Ridge weights: tabular {w[0]:.3f}  GAT {w[1]:.3f}")
    print(f"  median fold epochs: {med_ep}  (informational: the final graph "
          f"refit early-stops on its own carve, it does not run a fixed count)")

    BLENDS = [0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0]
# RENAMED: this band is NOT CV+. It is the 1-alpha
# quantile of the out-of-fold absolute residuals applied either side
# of the final model's prediction, which carries no finite-sample
# guarantee. Real K-fold CV+ is 35_cvplus_intervals.py. The old name
# claimed a guarantee the arithmetic does not earn.

    def blend_name(wt):
        return f"w{int(round(wt * 100)):03d}"

    oof_of = {"ridge": meta.predict(np.column_stack([oof_tab, oof_gat]))}
    wts = {"ridge": (float(w[0]), float(w[1]))}
    for wt in BLENDS:
        oof_of[blend_name(wt)] = wt * oof_tab + (1.0 - wt) * oof_gat
        wts[blend_name(wt)] = (float(wt), float(1.0 - wt))
    qof = {nm: float(np.quantile(np.abs(y - pr), 1 - C.ALPHA))
           for nm, pr in oof_of.items()}
    print(f"  out-of-fold residual band, {int((1 - C.ALPHA) * 100)}% nominal, per blend:")
    for nm in oof_of:
        print(f"    {nm:6s} w_tab {wts[nm][0]:.3f}  half-width {qof[nm]:.3f}")

    # --------------------------------- refit both branches on the master -----
    pf = {k2: v for k2, v in TUNED_XGB.items()
          if k2 != "early_stopping_rounds"}
    pf["n_estimators"] = int(np.median(tab_iters))
    print(f"  tabular median new-tree count: {pf['n_estimators']}")
    if VERIFY:
        Xs, Xnf, Xef, Xtf = scale(X, Xn, Xe, X_te)
    else:
        Xs, Xnf, Xef = scale(X, Xn, Xe)
        Xtf = None
    xf = xgb.XGBRegressor(**pf, random_state=FOLD_SEED).fit(
        Xs, y, sample_weight=w_all,
        **({"xgb_model": base_for()} if PERFOLD_WARM else {}))
    if not VERIFY:
        xgb_final = os.path.join(C.CKPT_DIR, f"pred_final_xgb{sfx}.json")
        if os.path.exists(xgb_final):
            raise SystemExit(f"  STOP: {xgb_final} already exists and this "
                             f"script never overwrites. Move it aside or "
                             f"change --tag.")
        xf.save_model(xgb_final)

    # OPTION (a) OF THE HANDOFF'S UNAVOIDABLE DECISION, author.
    # The graph branch is refitted through the SAME `gat_train` the arm uses,
    # so it early-stops on its own 12% carve and therefore trains on about 88%
    # of the master, not all of it. That buys the one thing the two-model
    # protocol actually rests on - the same estimator as the reported model -
    # and it costs a footnote. Option (b), a fixed `med_ep` run on all 3,797
    # with no carve, would be literally all-data and a DIFFERENT estimator from
    # every reported metric. The consequence for the write-up is recorded in
    # the project notes: this is not "the full-data prediction
    # model", and the paper must not call it that unqualified.
    if VERIFY:
        (gn_p, ge_p, gt_p), final_ep = gat_train(
            TUNED_GAT, g_all, FOLD_SEED, [g_n, g_e, g_te], save_as=None)
    else:
        gat_final = os.path.join(C.CKPT_DIR, f"pred_final_gat{sfx}.pt")
        # FOLD_SEED, not a literal 42. The two were equal in
        # every run to date, so this changes no number; a hardcoded seed here
        # would silently diverge from the folds if FOLD_SEED ever moved.
        (gn_p, ge_p), final_ep = gat_train(TUNED_GAT, g_all, FOLD_SEED,
                                          [g_n, g_e], save_as=gat_final)
        gt_p = None
    print(f"  final graph refit: best epoch {final_ep}")

    # CAPPED-REFIT CHECK, and the reason it exists is that the
    # run printed "best epoch 146" and nothing looked twice. With
    # patience P a real early stop cannot have its best epoch later than
    # cap - P, so anything above that boundary was truncated by the cap while
    # still improving. The outputs are still written: the run is a valid
    # measurement of a truncated model, and destroying two hours of GPU would
    # not make it a converged one. What must never happen again is that it
    # passes unremarked, so it is shouted here and recorded in the manifest.
    _capped = int(final_ep) > (EPOCH_CAP - ES_PATIENCE)
    _fold_capped = [int(e) for e in fold_eps
                    if int(e) > (EPOCH_CAP - ES_PATIENCE)]
    if _capped or _fold_capped:
        print("")
        print("  " + "!" * 68)
        print("  WARNING: TRAINING WAS TRUNCATED BY THE EPOCH CAP, NOT BY "
              "EARLY STOPPING.")
        if _capped:
            print(f"    the FINAL graph refit stopped at best epoch "
                  f"{final_ep} with cap {EPOCH_CAP} and patience "
                  f"{ES_PATIENCE}:")
            print(f"    a genuine early stop needs <= "
                  f"{EPOCH_CAP - ES_PATIENCE}, so this model was still "
                  f"improving when it was cut off.")
        if _fold_capped:
            print(f"    fold refits also capped: {_fold_capped}")
        print("    The per-compound numbers below are from a model that did "
              "NOT converge.")
        print(f"    Re-run with --epoch-cap {max(300, EPOCH_CAP * 2)} to "
              f"let early stopping decide.")
        print("  " + "!" * 68)
        print("")
    else:
        print(f"  early stopping decided the refit "
              f"({final_ep} <= {EPOCH_CAP - ES_PATIENCE}); not cap-truncated")

    # ------------------------------------------------ STEP 3, the verdict ----
    if VERIFY:
        from sklearn.metrics import r2_score
        tt = xf.predict(Xtf)
        print("")
        print(f"  VERIFICATION, {VERIFY[0]} seed {VERIFY[1]}: this script's "
              f"ported loop against the")
        print(f"  measured row in blend_sweep_384tuned_xai.csv. The project's "
              f"stated noise")
        print(f"  floor is 0.008 R2.")
        ref = {}
        _refp = os.path.join(C.RESULTS_DIR, "blend_sweep_384tuned_xai.csv")
        if os.path.exists(_refp):
            _rd = pd.read_csv(_refp)
            _rd = _rd[(_rd["regime"] == VERIFY[0]) & (_rd["seed"] == VERIFY[1])]
            ref = dict(zip(_rd["blend"].astype(str), _rd["test_R2"]))
        else:
            print(f"  (no {os.path.basename(_refp)} on disk; printing ours "
                  f"only)")
        print("")
        print("    blend   ours      measured   delta     verdict")
        worst, worst_nm = 0.0, ""
        for nm in oof_of:
            wt, wg = wts[nm]
            pr = wt * tt + wg * gt_p
            r2 = float(r2_score(y_te, pr))
            if nm in ref and pd.notna(ref[nm]):
                dl = r2 - float(ref[nm])
                ok = "OK" if abs(dl) <= 0.008 else "OUTSIDE 0.008"
                if abs(dl) > abs(worst):
                    worst, worst_nm = dl, nm
                print(f"    {nm:6s}  {r2:.4f}    {float(ref[nm]):.4f}     "
                      f"{dl:+.4f}   {ok}")
            else:
                print(f"    {nm:6s}  {r2:.4f}    -          -         "
                      f"(not measured)")
        print("")
        if args.smoke:
            print("  SMOKE RUN: this comparison means NOTHING. The graph "
                  "branch trained for 3")
            print("  epochs, so every blend containing it is expected to be "
                  "far outside the")
            print("  noise floor. The one line worth reading is w100, the "
                  "tabular branch on")
            print("  its own, which does not depend on the epoch cap.")
        elif worst_nm:
            if abs(worst) <= 0.008:
                print(f"  VERDICT: every measured blend is within the 0.008 "
                      f"noise floor.")
                print(f"  Largest deviation {worst:+.4f} at {worst_nm}. The "
                      f"port is consistent with")
                print(f"  the arm. NOTE this is consistency, not proof: this "
                      f"run is deterministic")
                print(f"  and the sweep was not, so the two cannot be compared "
                      f"bit for bit.")
            else:
                print(f"  VERDICT: {worst_nm} deviates by {worst:+.4f}, "
                      f"OUTSIDE the 0.008 noise floor.")
                print(f"  DO NOT run the three configurations on this port. "
                      f"Find the difference first;")
                print(f"  `03_finetune.py`'s fit_tabular note records what a "
                      f"silent divergence costs.")
        print("")
        print("  Nothing was written. A verification run produces no "
              "prediction files.")
        return 0

    tn = xf.predict(Xnf)
    te_ = xf.predict(Xef)

    def frame(df, col, tab_p, gat_p):
        out = {"smiles": df[col].to_numpy(),
               "pred_tabular": tab_p, "pred_gat": gat_p}
        for nm in oof_of:
            wt, wg = wts[nm]
            pr = wt * tab_p + wg * gat_p
            out[f"pred_{nm}"] = pr
            out[f"lo_{nm}"] = pr - qof[nm]
            out[f"hi_{nm}"] = pr + qof[nm]
        return pd.DataFrame(out)

    def write_once(df, name):
        path = os.path.join(C.RESULTS_DIR, name)
        if os.path.exists(path):
            raise SystemExit(f"  STOP: {path} already exists and this script "
                             f"never overwrites. Move it or change --tag.")
        df.to_csv(path, index=False)
        print(f"  wrote {name}")
        return path

    rn = frame(novel, C.ISO_COL, tn, gn_p)
    rn.insert(0, "label", novel.iloc[:, 0].to_numpy())
    write_once(rn, f"prediction_novel44{sfx}.csv")

    re_ = frame(ext, C.ISO_COL, te_, ge_p)
    re_.insert(0, "label", ext["Label"].to_numpy() if "Label" in ext else "")
    if "pIC50" in ext:
        re_["measured_pIC50"] = ext["pIC50"].to_numpy()
    write_once(re_, f"prediction_external74{sfx}.csv")

    # ------------------------------------------- metrics on the 73 -----------
    rows = []
    if "measured_pIC50" in re_:
        from scipy.stats import spearmanr
        ok = re_["measured_pIC50"].notna()
        ytrue = re_.loc[ok, "measured_pIC50"].to_numpy()
        for nm in oof_of:
            pr = re_.loc[ok, f"pred_{nm}"].to_numpy()
            mm = compute_metrics(ytrue, pr)
            mm["Spearman"] = float(spearmanr(ytrue, pr).statistic)
            mm["n"] = int(ok.sum())
            mm["blend"] = nm
            mm["w_tab"], mm["w_gat"] = wts[nm]
            mm["oof_band_halfwidth"] = qof[nm]
            mm["coverage_oof_band"] = float(
                ((ytrue >= re_.loc[ok, f"lo_{nm}"].to_numpy()) &
                 (ytrue <= re_.loc[ok, f"hi_{nm}"].to_numpy())).mean())
            rows.append(mm)
        met = pd.DataFrame(rows)
        write_once(met, f"prediction_external74_metrics{sfx}.csv")
        print("")
        print(f"  EXTERNAL, n={int(ok.sum())} of {len(re_)} "
              f"(one compound has no measured pIC50):")
        for r in rows:
            print(f"    {r['blend']:6s} w_tab {r['w_tab']:.2f}  "
                  f"RMSE {r['RMSE']:.4f}  MAE {r['MAE']:.4f}  "
                  f"rho {r['Spearman']:.4f}  "
                  f"band coverage {r['coverage_oof_band']:.3f}")

    # ------------------------------------------- the 44, and the claim -------
    print("")
    print("  THE 44 NOVEL COMPOUNDS, per blend:")
    act = {}
    for nm in oof_of:
        pr = rn[f"pred_{nm}"].to_numpy()
        act[nm] = int((pr >= C.ACT_THR).sum())
        print(f"    {nm:6s} mean {pr.mean():.3f}  max {pr.max():.3f}  "
              f"n >= {C.ACT_THR}: {act[nm]}")
    if any(act.values()):
        print("  *** AT LEAST ONE OF THE 44 IS PREDICTED ACTIVE BY THIS "
              "MODEL. ***")
        print("  The standing claim is that none of the 44 is predicted "
              "active. It was")
        print("  established under the three-seed rule on the SPLIT models, "
              "and this is a")
        print("  single model, so the rule does not transfer directly. Do NOT "
              "restate the")
        print("  claim either way without reading "
              "the project notes first.")
    else:
        print(f"  0 of 44 predicted active at pIC50 >= {C.ACT_THR} under "
              f"every blend, which")
        print("  is consistent with the standing applicability-domain claim.")

    # ------------------------------------------- the half-widths, readable ---
    cvp = pd.DataFrame([
        {"blend": nm, "w_tab": wts[nm][0], "w_gat": wts[nm][1],
         "alpha": C.ALPHA, "nominal_coverage": 1 - C.ALPHA,
         "oof_band_halfwidth": qof[nm], "n_oof_residuals": int(len(y)),
         "folds": "scaffold-grouped",
         "guarantee": "constant band: the 1-alpha quantile of the "
                      "out-of-fold absolute residuals, applied either "
                      "side of the final model's prediction. NOT CV+ "
                      "and carries no finite-sample guarantee. Real "
                      "K-fold CV+ is in cvplus_*.csv from "
                      "35_cvplus_intervals.py."}
        for nm in oof_of])
    write_once(cvp, f"prediction_oof_band{sfx}.csv")

    C.write_manifest(f"prediction_model{sfx}", extra={
        "tag": TAG,
        # THE TRAINING SET, recorded. `write_manifest` already
        # stores pf_config.RUN_MASTER_CSV and its md5, which is the DEFAULT and
        # not necessarily what this run read. These two fields say what it
        # actually trained on.
        "master_used": os.path.abspath(MASTER_PATH),
        "master_used_md5": C.file_md5(MASTER_PATH),
        "master_is_run_default": bool(_same),
        "resumed_from_fold_state": bool(RESUME),
        "encoder": os.path.abspath(ENCODER_PATH),
        "enc_dims": ENC_OVERRIDE,
        "weighting": WEIGHTING,
        "objective": OBJECTIVE,
        "tuned_gat_path": TUNED_GAT_PATH or "(default optuna_gat_best.json)",
        "tuned_gat": {kk: TUNED_GAT[kk] for kk in sorted(TUNED_GAT)},
        "xgb_warmstart_perfold": bool(PERFOLD_WARM),
        "n_base_trees": int(n_base),
        "n_base_refits": int(corpus.get("n_fits", 0)),
        "ridge_w": [float(w[0]), float(w[1])],
        "blends": list(oof_of.keys()),
        "oof_band_halfwidths": qof,
        "median_fold_epochs": med_ep,
        "final_graph_best_epoch": int(final_ep),
        # RECORDED FROM. The training budget was absent from every
        # earlier manifest, which is why a cap-truncated refit could not be
        # spotted from the provenance alone.
        "graph_epoch_cap": int(EPOCH_CAP),
        "graph_es_patience": int(ES_PATIENCE),
        "final_refit_cap_truncated": bool(_capped),
        "fold_epochs": [int(e) for e in fold_eps],
        "graph_trained_on_fraction": 0.88,
        "graph_refit_option": "(a) ported gat_train, early-stopped on its own "
                              "12% carve: the same estimator as the reported "
                              "arm, trained on about 88% of the master. NOT a "
                              "full-data model.",
        "n_master": len(master),
        "n_extra_features": n_extra,
        "n_active_of_44": act,
    })
    print("")
    print("  NOTE: no accuracy number is reported on the master. By design.")
    print("  NOTE: the graph branch trained on about 88% of the master, not "
          "all of it.")
    print("        This is option (a); see the comment above the final refit.")


if __name__ == "__main__":
    sys.exit(main())
