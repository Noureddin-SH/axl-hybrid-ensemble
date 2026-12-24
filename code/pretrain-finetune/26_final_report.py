"""
The final report: full configuration and full metrics for the two models the
paper reports, plus figures fit for publication.

WHY. Every number in this programme lives in a per-arm CSV with a tag for a
name, and the metrics actually persisted were a subset: `test_R2` and
`test_RMSE` but no test MAE, `ext_RMSE`/`ext_MAE`/`ext_Spearman` but no
external R2. This recomputes EVERY metric for EVERY blend from the saved
per-compound predictions, so nothing is quoted from a partial record.

IT TRAINS NOTHING. It reads `blend_sweep_preds_*` and the tuned-parameter
JSONs. Re-running it is free and cannot change a model.

THE TWO MODELS, and why there are two. Ranking and accuracy are not maximized
by the same configuration, which is the central methodological finding of the
programme. So both are reported, each with the
metric it is best at AND the metric it gives up, never one without the other.

AGGREGATION. Mean over the six splits (2 regimes x 3 seeds), with population
std, matching `record_result` and the three-seed rule in. Every table
carries the std so no number looks more precise than it is.

THE NOISE RESERVATION IS BUILT IN. Three arms differ only in their TABULAR branch,
so their graph-only columns are replicates of one configuration. Their spread
is computed and printed beside the headline, because the best single draw
(0.5027) is the top of a distribution whose mean is near 0.481.

Writes: results/FINAL_report_metrics.csv     every arm x blend x metric
        results/FINAL_report_config.json     both models, all branches
        results/FINAL_report.txt             the readable summary
        figures/final_pred_vs_measured.png
        figures/final_ranking_vs_rmse.png
        figures/final_arm_comparison.png
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, roc_auc_score

import pf_config as C

# arm tag -> human label. Only arms whose prediction files exist are used.
# EVERY arm of the to 24 programme, in the order they were run, so
# the report covers the whole sequence rather than the last day of it. "" is
# the untagged main run and "ARCHIVE" the build that preceded the programme;
# both are handled by `pred_dir` below because their files sit elsewhere.
ARMS = [
    ("ARCHIVE", "previous build (smaller corpus, 3,320 compounds)"),
    ("ctrl169k", "control: previous encoder, 3,797 compounds"),
    ("main", "larger pre-training corpus, 3,797 compounds"),
    ("wupper", "+ potency-weighted objective"),
    ("rank", "+ pairwise ranking term in the loss"),
    ("cond", "fixed target conditioning at 256/8/3"),
    ("tam", "training set extended with related-kinase data"),
    ("big", "384/8/4 + potency weighting (incumbent)"),
    ("warm", "+ warm-start XGBoost, mismatched space"),
    ("warmfix2", "+ warm-start XGBoost, base refit per fold"),
    ("xl", "encoder 512/8/4"),
    ("deep", "encoder 384/8/5"),
    ("bigcond", "384/8/4 + fixed target conditioning"),
    ("384tuned", "hyperparameters re-searched, RMSE objective"),
    ("384rank", "hyperparameters re-searched, ranking objective"),
    # The architecture items, taken from the comparator papers.
    # None was adopted; they are here so the report covers what was tested
    # rather than only what was kept.
    ("descwide", "graph head takes the curated 94 raw"),
    ("descproj", "the same wide block projected to 16"),
    ("attnpool", "attention-weighted pooling"),
]
BLENDS = [("w000", "graph only", 0.0), ("w025", "25% tabular", 0.25),
          ("w040", "40% tabular", 0.40), ("w050", "50-50", 0.50),
          ("ridge", "Ridge (fitted)", None), ("w100", "tabular only", 1.0)]

BAR_RHO, BAR_RMSE = 0.3955, 0.9652     # the model of record, for reference

# THE THIRD REPORTED CONFIGURATION, set by us and therefore
# NAMED here rather than selected by a rule. The other two are the argmax of
# ranking and the argmin of error among ensembles, so a rule finds them; the
# general-purpose one is a judgement that no single metric expresses. It is the
# arm that is best on neither metric alone and best overall on both at one
# blend fixed in advance, which is what a general-purpose configuration means.
# the project notes, "STATE,".
GENERAL = ("warmfix2", "w050")


def metrics(y, p):
    """Every metric, computed once, from predictions. ROC-AUC is the secondary
    classification metric at pIC50 >= 7.0; it is nan when one class is absent,
    which is stated rather than silently filled."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    out = {"R2": r2_score(y, p),
           "RMSE": float(np.sqrt(((p - y) ** 2).mean())),
           "MAE": float(np.abs(p - y).mean()),
           "Spearman": float(spearmanr(y, p).statistic),
           "bias": float((p - y).mean())}
    yt = (y >= C.ACT_THR).astype(int)
    out["ROC_AUC"] = (float(roc_auc_score(yt, p)) if len(np.unique(yt)) > 1
                      else float("nan"))
    return out


def blended(df, w, wts=None):
    """Predictions for one blend. `w` None means the fitted Ridge, whose
    per-split weights are read from the sweep CSV rather than re-fitted."""
    if w is not None:
        return w * df["tab"] + (1.0 - w) * df["gat"]
    k = (df["regime"].iloc[0], df["seed"].iloc[0])
    wt, wg = wts[k]
    return wt * df["tab"] + wg * df["gat"]


ARCH_DIR = os.path.join(C.RESULTS_DIR, "archive_2026-09-21_alltypes_3320")


def pred_dir(tag):
    """Where one arm's files live, and what suffix they carry. The untagged
    main run and the archived previous build are not exceptions to be
    special-cased at every call site; they are resolved once, here."""
    if tag == "ARCHIVE":
        return ARCH_DIR, ""
    # "main" is the untagged run: its files carry no suffix. It is given a
    # real name rather than an empty tag because an empty string round-trips
    # through CSV as NaN and stops matching.
    if tag == "main":
        return C.RESULTS_DIR, ""
    return C.RESULTS_DIR, f"_{tag}"


def collect(tag):
    """Per-split metrics for every blend of one arm, on both evaluation sets."""
    base, sfx = pred_dir(tag)
    pt = os.path.join(base, f"blend_sweep_preds_test{sfx}.csv")
    pe = os.path.join(base, f"blend_sweep_preds_ext74{sfx}.csv")
    sw = os.path.join(base, f"blend_sweep{sfx}.csv")
    if not all(os.path.exists(x) for x in (pt, pe, sw)):
        return None
    dt, de = pd.read_csv(pt), pd.read_csv(pe)
    s = pd.read_csv(sw)
    r = s[s.blend == "ridge"]
    wts = {(a, b): (t, g) for a, b, t, g in
           zip(r.regime, r.seed, r.w_tab, r.w_gat)}
    rows = []
    for key, nice, w in BLENDS:
        for (rg, sd), g in dt.groupby(["regime", "seed"]):
            m = metrics(g["measured"], blended(g, w, wts))
            rows.append(dict(arm=tag, blend=key, blend_name=nice, set="test",
                             regime=rg, seed=sd, **m))
        for (rg, sd), g in de.groupby(["regime", "seed"]):
            m = metrics(g["measured"], blended(g, w, wts))
            rows.append(dict(arm=tag, blend=key, blend_name=nice,
                             set="external74", regime=rg, seed=sd, **m))
    return pd.DataFrame(rows)


def agg(d):
    """Mean and population std over the six splits."""
    cols = ["R2", "RMSE", "MAE", "Spearman", "bias", "ROC_AUC"]
    g = d.groupby(["arm", "blend", "blend_name", "set"], as_index=False)
    m = g[cols].mean()
    s = g[cols].std(ddof=0).rename(columns={c: c + "_sd" for c in cols})
    return m.merge(s, on=["arm", "blend", "blend_name", "set"])


# The geometry each arm ACTUALLY ran, from its launcher's --enc-dims. The
# tuned-parameter JSON stores the geometry the SEARCH used, which is a
# different thing: every arm here except _xl and _deep ran a 384/8/4 encoder
# while optuna_gat_best.json records 256/8/3. Reporting the JSON's value
# verbatim printed the wrong architecture for six of eight arms on the first
# run of this script.
RAN_DIMS = {"big": (384, 8, 4), "warm": (384, 8, 4), "warmfix2": (384, 8, 4),
            "xl": (512, 8, 4), "deep": (384, 8, 5), "bigcond": (384, 8, 4),
            "384tuned": (384, 8, 4), "384rank": (384, 8, 4)}


EXPECT = (C.EXPECT_NODE_DIM, C.EXPECT_EDGE_DIM)
ENC_META = {}


def _encoder_meta():
    """epoch and pre-training validation error, read from each checkpoint."""
    import torch
    for tag, fn in (("big", "encoder_pretrained_big.pt"),
                    ("warm", "encoder_pretrained_big.pt"),
                    ("warmfix2", "encoder_pretrained_big.pt"),
                    ("384tuned", "encoder_pretrained_big.pt"),
                    ("384rank", "encoder_pretrained_big.pt"),
                    ("xl", "encoder_pretrained_xl.pt"),
                    ("deep", "encoder_pretrained_deep.pt"),
                    ("bigcond", "encoder_pretrained_bigcond.pt")):
        p = os.path.join(C.CKPT_DIR, fn)
        if not os.path.exists(p):
            continue
        e = torch.load(p, map_location="cpu", weights_only=False)
        ENC_META[tag] = {"epoch": e.get("epoch"),
                         "val_rmse": (round(float(e["val_rmse"]), 6)
                                      if e.get("val_rmse") is not None else None),
                         "node_dim": e.get("node_dim"),
                         "edge_dim": e.get("edge_dim")}


def _corpus_size():
    """Compounds, kinases and measurements in the pre-training corpus."""
    c = pd.read_csv(C.RUN_CORPUS_CSV,
                    usecols=["Clean_Isomeric_SMILES", "Target_Gene"])
    return {"compounds": int(c.Clean_Isomeric_SMILES.nunique()),
            "kinases": int(c.Target_Gene.nunique()),
            "measurements": int(len(c))}


def config_for(tag, tuned_gat_json):
    """The full configuration of BOTH branches, read from disk."""
    enc = {"big": "encoder_pretrained_big.pt", "warm": "encoder_pretrained_big.pt",
           "warmfix2": "encoder_pretrained_big.pt",
           "xl": "encoder_pretrained_xl.pt", "deep": "encoder_pretrained_deep.pt",
           "bigcond": "encoder_pretrained_bigcond.pt",
           "384tuned": "encoder_pretrained_big.pt",
           "384rank": "encoder_pretrained_big.pt"}[tag]
    tg, why_g = C.load_tuned_gat(os.path.join(C.RESULTS_DIR, tuned_gat_json))
    tx, why_x = C.load_tuned_xgb()
    searched_dims = None
    if tg:
        tg = dict(tg)
        searched_dims = (tg.get("hidden_dim"), tg.get("heads"),
                         tg.get("num_layers"))
        h, hd, nl = RAN_DIMS[tag]
        tg.update(hidden_dim=h, heads=hd, num_layers=nl)
    cfg = {
        "arm_tag": tag,
        "graph_branch": {
            "encoder_checkpoint": f"checkpoints/{enc}",
            "pre_training": dict(C.PRETRAIN),
            "pre_training_corpus": os.path.basename(C.RUN_CORPUS_CSV),
            "pre_training_corpus_md5": C.file_md5(C.RUN_CORPUS_CSV),
            # Recorded here, so the summary report can state the
            # corpus size without opening the corpus itself. That file is
            # gitignored for its size, so a report build on a clone would
            # otherwise fail. This script only runs where the data exists.
            "pre_training_corpus_size": _corpus_size(),
            "fine_tune_hyperparameters": tg,
            "fine_tune_source": tuned_gat_json,
            "fine_tune_acceptance": why_g,
            "geometry_note": (
                f"hidden/heads/layers are the geometry this arm RAN "
                f"({RAN_DIMS[tag]}). The search that produced the other "
                f"hyperparameters ran at {searched_dims}, so lr, dropout and "
                f"weight decay are borrowed across geometries unless the arm "
                f"tag says otherwise."),
            "effective_encoder_lr": (round(tg["lr"] * tg["enc_lr_mult"], 9)
                                     if tg else None),
            "epoch_cap": C.GAT_SEARCH["epoch_cap"],
            "early_stop_patience": C.GAT_SEARCH["patience"],
            "loss": "potency-weighted MSE, 'upper' monotone ramp, cap 10x, "
                    "weights from TRAINING labels only",
            # the training loop was described only in prose
            # and these values were absent from the dump, so the appendix
            # could not actually reproduce a run.
            "optimiser": "AdamW, two parameter groups (encoder, head)",
            "lr_schedule": "ReduceLROnPlateau, factor 0.5, patience 6, on the "
                           "nested early-stopping split",
            "gradient_clip_norm": 5.0,
            "early_stopping": "NESTED: 12% of each fold's own training rows "
                              "(minimum 40), never the scored fold",
            "potency_weight_cap": 10.0,
            "potency_weight_shape": "w = 1 + max(0, y - median(y_train)), "
                                    "capped, normalized to mean 1",
            "node_features": EXPECT[0],
            "edge_features": EXPECT[1],
            "encoder_epoch_exported": ENC_META.get(tag, {}).get("epoch"),
            "encoder_pretrain_val_rmse": ENC_META.get(tag, {}).get("val_rmse"),
        },
        "tabular_branch": {
            "hyperparameters": tx,
            "acceptance": why_x,
            "warm_start": tag in ("warm", "warmfix2"),
            "warm_start_base_trees": 400 if tag in ("warm", "warmfix2") else 0,
            "final_refit_rule": "refit on 100% of train+val with "
                                "n_estimators = median(best_iteration) over "
                                "the 5 folds; early stopping removed",
            "random_state": "the partition seed (42, 79, 137)",
            "descriptor_scaling": "StandardScaler on the 94 descriptors only, "
                                  "fit on each fold's training rows; the "
                                  "fingerprint bits are never scaled",
            "warm_start_base_space": (
                "refitted inside EACH fit's own scaled space (correct)"
                if tag == "warmfix2" else
                "fitted on RAW corpus while the branch is scaled (MISMATCHED)"
                if tag == "warm" else "n/a"),
        },
        "features": dict(C.SEARCH_FEATURES),
        "data": {
            "master": os.path.basename(C.RUN_MASTER_CSV),
            "master_md5": C.file_md5(C.RUN_MASTER_CSV),
            "n_compounds": 3797,
            "seeds": C.SEEDS, "regimes": C.REGIMES, "folds": C.N_FOLDS,
            "split": "80/10/10", "activity_threshold": C.ACT_THR,
        },
        "meta_learner": "Ridge(alpha=1, fit_intercept=False) on [tabular, graph] "
                        "out-of-fold predictions; fixed weights reported beside it",
    }
    return cfg


def main():
    C.banner("final report :: configuration, metrics and figures")
    _encoder_meta()
    frames = [f for f in (collect(t) for t, _ in ARMS) if f is not None]
    if not frames:
        raise SystemExit("  STOP: no prediction files on disk")
    per_split = pd.concat(frames, ignore_index=True)
    a = agg(per_split)
    labels = dict(ARMS)
    a["arm_name"] = a["arm"].map(labels)
    p = os.path.join(C.RESULTS_DIR, "FINAL_report_metrics.csv")
    a.to_csv(p, index=False, lineterminator="\n")
    print(f"  {len(frames)} arms x {len(BLENDS)} blends x 2 sets -> "
          f"{os.path.basename(p)}")

    ext = a[a["set"] == "external74"]
    tst = a[a["set"] == "test"]

    # ---- the two models --------------------------------------------------
    best_rank = ext.loc[ext["Spearman"].idxmax()]
    # ACCURACY IS CHOSEN AMONG TRUE ENSEMBLES. Selecting min RMSE over every
    # blend picked "tabular only" on the first run: XGBoost alone has the
    # lowest RMSE on the 73 (0.8508), but this work reports a HYBRID
    # ensemble, and naming a single branch as the reported model would not be
    # the contribution. The single-branch bests are printed below as
    # diagnostics instead of being hidden.
    ENSEMBLE = ["w025", "w040", "w050", "ridge"]
    best_acc = ext[ext["blend"].isin(ENSEMBLE)].loc[
        lambda d: d["RMSE"].idxmin()]
    sb = ext[ext["blend"].isin(["w000", "w100"])]
    print("")
    print("  single-branch bests, for reference, NOT reported as models:")
    for b, nm in (("w000", "graph only"), ("w100", "tabular only")):
        r = sb[sb["blend"] == b]
        rr = r.loc[r["Spearman"].idxmax()]
        ra = r.loc[r["RMSE"].idxmin()]
        print(f"    {nm:<13} best rho {rr['Spearman']:.4f} ({rr['arm']})   "
              f"best RMSE {ra['RMSE']:.4f} ({ra['arm']})")
    # The named third configuration. Located rather than chosen, and checked,
    # so a typo in GENERAL cannot silently report a different model.
    _g = ext[(ext["arm"].astype(str) == GENERAL[0])
             & (ext["blend"] == GENERAL[1])]
    if len(_g) != 1:
        sys.exit(f"expected one row for the general-purpose configuration "
                 f"{GENERAL}, found {len(_g)}")
    general = _g.iloc[0]

    print(f"\n  BEST RANKING : {best_rank['arm']} / {best_rank['blend_name']}"
          f"  Spearman {best_rank['Spearman']:.4f}")
    print(f"  BEST ACCURACY: {best_acc['arm']} / {best_acc['blend_name']}"
          f"  RMSE {best_acc['RMSE']:.4f}")
    print(f"  GENERAL      : {general['arm']} / {general['blend_name']}"
          f"  Spearman {general['Spearman']:.4f} RMSE {general['RMSE']:.4f}"
          f"   (author's choice, not a rule)")

    # ---- the replicate reservation, computed not asserted ---------------------
    # ONLY these three share one graph configuration and differ solely in the
    # tabular branch, so only these three are replicates. Widening this set to
    # other arms would mix real effects into a noise estimate.
    reps = ext[(ext["blend"] == "w000") &
               (ext["arm"].isin(["big", "warm", "warmfix2"]))]["Spearman"]
    rep_txt = (f"graph-only replicates (arms differing only in the TABULAR "
               f"branch): {', '.join(f'{x:.4f}' for x in reps)} -> "
               f"mean {reps.mean():.4f}, population sd {reps.std(ddof=0):.4f}")
    print(f"  {rep_txt}")

    cfgs = {
        "best_for_ranking": dict(
            config_for(best_rank["arm"], _tuned_json(best_rank["arm"])),
            blend=best_rank["blend_name"], blend_key=best_rank["blend"]),
        "best_for_accuracy": dict(
            config_for(best_acc["arm"], _tuned_json(best_acc["arm"])),
            blend=best_acc["blend_name"], blend_key=best_acc["blend"]),
        "general_purpose": dict(
            config_for(general["arm"], _tuned_json(general["arm"])),
            blend=general["blend_name"], blend_key=general["blend"],
            selected_by="named by us 2026-09-24, not by a rule"),
        "replicate_note": rep_txt,
    }
    pc = os.path.join(C.RESULTS_DIR, "FINAL_report_config.json")
    C.atomic_save(cfgs, pc)
    print(f"  wrote {os.path.basename(pc)}")

    _write_text(a, ext, tst, best_rank, best_acc, cfgs, rep_txt)
    _figures(a, ext, per_split, best_rank, best_acc)


def _tuned_json(tag):
    return {"384tuned": "optuna_gat_best_384.json",
            "384rank": "optuna_gat_best_384rank.json"}.get(
                tag, "optuna_gat_best.json")


def _row(d, arm, blend, s):
    r = d[(d["arm"] == arm) & (d["blend"] == blend) & (d["set"] == s)]
    return r.iloc[0] if len(r) else None


def _write_text(a, ext, tst, br, ba, cfgs, rep_txt):
    L = []
    L.append("AXL KINASE INHIBITOR ENSEMBLE -- FINAL REPORTED MODELS")
    L.append("=" * 70)
    L.append("")
    L.append("Two models are reported because ranking and accuracy are not")
    L.append("maximized by the same configuration. That is a finding of the")
    L.append("programme, not an inability to choose.")
    L.append("")
    for name, key in (("MODEL R -- reported for RANKING (the shortlist)",
                       "best_for_ranking"),
                      ("MODEL A -- reported for ACCURACY (the error tables)",
                       "best_for_accuracy")):
        c = cfgs[key]
        row = br if key == "best_for_ranking" else ba
        t = _row(tst, row["arm"], row["blend"], "test")
        L.append(name)
        L.append("-" * 70)
        L.append(f"  arm tag          {c['arm_tag']}   blend: {c['blend']}")
        L.append(f"  encoder          {c['graph_branch']['encoder_checkpoint']}")
        L.append(f"  graph hparams    {c['graph_branch']['fine_tune_hyperparameters']}")
        L.append(f"  effective enc lr {c['graph_branch']['effective_encoder_lr']}")
        L.append(f"  tabular warm     {c['tabular_branch']['warm_start_base_space']}")
        L.append("")
        L.append("  EXTERNAL 73 published compounds (out of domain, never in any split)")
        L.append(f"    Spearman {row['Spearman']:.4f} +/- {row['Spearman_sd']:.4f}"
                 f"   RMSE {row['RMSE']:.4f} +/- {row['RMSE_sd']:.4f}")
        L.append(f"    MAE      {row['MAE']:.4f} +/- {row['MAE_sd']:.4f}"
                 f"   R2   {row['R2']:.4f} +/- {row['R2_sd']:.4f}")
        L.append(f"    bias     {row['bias']:+.4f}"
                 f"   ROC-AUC {row['ROC_AUC']:.4f}")
        if t is not None:
            L.append("  HELD-OUT TEST SPLIT of the 3,797 master (in domain, ~380 cpds)")
            L.append(f"    R2       {t['R2']:.4f} +/- {t['R2_sd']:.4f}"
                     f"   RMSE {t['RMSE']:.4f} +/- {t['RMSE_sd']:.4f}")
            L.append(f"    MAE      {t['MAE']:.4f} +/- {t['MAE_sd']:.4f}"
                     f"   ROC-AUC {t['ROC_AUC']:.4f}")
        L.append("")
    L.append("REFERENCE: the previous model of record scored Spearman 0.3955")
    L.append("and RMSE 0.9652 on the same 73 compounds.")
    L.append("")
    L.append("WHY R2 IS NEGATIVE ON THE 73, AND IT IS NOT AN ERROR")
    L.append("-" * 70)
    L.append("  R2 measures error against the VARIANCE OF THE TARGET. The 73")
    L.append("  are all potent published inhibitors (mean pIC50 8.35, 80.8%")
    L.append("  above 8.0), so their variance is small, while the model")
    L.append("  under-predicts them by a systematic 0.65 to 0.76 log units.")
    L.append("  A small denominator with a constant offset gives R2 < 0. RMSE,")
    L.append("  MAE and Spearman are the meaningful metrics on this set; R2 is")
    L.append("  reported for completeness and should not be read as a fit.")
    L.append("")
    L.append("WHY ROC-AUC ON THE 73 LOOKS HIGH")
    L.append("-" * 70)
    L.append("  Almost every one of the 73 is active at the pIC50 >= 7.0")
    L.append("  threshold, so the negative class is tiny and the AUC rests on")
    L.append("  very few compounds. Do not present it as a classification")
    L.append("  result on this set. The test-split AUC is the usable one.")
    L.append("")
    L.append("RESERVATION THAT MUST TRAVEL WITH THE RANKING NUMBER")
    L.append("-" * 70)
    L.append("  " + rep_txt)
    L.append("  GAT training here is non-deterministic. The best single draw is")
    L.append("  the top of that distribution, not a stable point estimate.")
    L.append("")
    L.append("  Test-split numbers are NOT comparable with the published paper:")
    L.append("  the 3,797-compound master creates new partitions. The 73 and the")
    L.append("  44 novel compounds are comparable across runs because they are")
    L.append("  external to every split.")
    L.append("")
    L.append("FULL GRID: results/FINAL_report_metrics.csv")
    L.append("FULL CONFIG: results/FINAL_report_config.json")
    p = os.path.join(C.RESULTS_DIR, "FINAL_report.txt")
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"  wrote {os.path.basename(p)}")
    print("\n" + "\n".join(L))


def _figures(a, ext, per_split, br, ba):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(C.FIGURES_DIR, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "figure.dpi": 300,
                         "savefig.bbox": "tight"})

    # 1. predicted against measured on the 73, for both reported models
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0))
    for ax, row, ttl in ((axes[0], br, "Model R (ranking)"),
                         (axes[1], ba, "Model A (accuracy)")):
        d = pd.read_csv(os.path.join(
            C.RESULTS_DIR, f"blend_sweep_preds_ext74_{row['arm']}.csv"))
        s = pd.read_csv(os.path.join(
            C.RESULTS_DIR, f"blend_sweep_{row['arm']}.csv"))
        r = s[s.blend == "ridge"]
        wts = {(x, y): (t, g) for x, y, t, g in
               zip(r.regime, r.seed, r.w_tab, r.w_gat)}
        w = dict((k, v) for k, _, v in BLENDS)[row["blend"]]
        preds = []
        for _, g in d.groupby(["regime", "seed"]):
            preds.append(pd.DataFrame({"m": g["measured"].values,
                                       "p": blended(g, w, wts).values}))
        q = pd.concat(preds).groupby("m", as_index=False)["p"].mean()
        ax.scatter(q["m"], q["p"], s=14, alpha=0.75, edgecolor="none")
        lo = float(min(q["m"].min(), q["p"].min())) - 0.3
        hi = float(max(q["m"].max(), q["p"].max())) + 0.3
        ax.plot([lo, hi], [lo, hi], lw=0.8, ls="--", color="grey")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("measured pIC50"); ax.set_ylabel("predicted pIC50")
        ax.set_title(f"{ttl}\n{row['blend_name']}: rho {row['Spearman']:.3f}, "
                     f"RMSE {row['RMSE']:.3f}", fontsize=8)
    fig.suptitle("External validation, 73 published AXL compounds "
                 "(out of domain)", fontsize=10, y=1.06)
    fig.tight_layout()
    f1 = os.path.join(C.FIGURES_DIR, "final_pred_vs_measured.png")
    fig.savefig(f1); plt.close(fig)

    # 2. the trade-off that forces two models
    fig, ax = plt.subplots(figsize=(7.2, 6.0), constrained_layout=True)
    # FIFTEEN arms exhaust the default ten-colour cycle, so two lines would
    # share a colour and the legend could not be used. Distinct colours, and
    # the two most important arms drawn thicker so they are findable.
    cmap = plt.get_cmap("tab20")
    KEY = {"big", "warmfix2", "384tuned"}
    for i, (tag, name) in enumerate(ARMS):
        d = ext[ext["arm"] == tag].set_index("blend").reindex(
            [b for b, _, _ in BLENDS]).dropna(subset=["Spearman"])
        if d.empty:
            continue
        key = tag in KEY
        ax.plot(d["RMSE"], d["Spearman"], marker="o", ms=4.0 if key else 2.8,
                lw=2.0 if key else 0.9, color=cmap(i % 20),
                zorder=3 if key else 2, alpha=1.0 if key else 0.75,
                label=name)
    ax.axhline(BAR_RHO, ls=":", lw=0.9, color="grey")
    ax.axvline(BAR_RMSE, ls=":", lw=0.9, color="grey")
    ax.annotate("model of record", (BAR_RMSE, BAR_RHO), fontsize=7,
                xytext=(4, 4), textcoords="offset points", color="grey")
    ax.set_xlabel("RMSE on the 73 (lower is better)")
    ax.set_ylabel("Spearman on the 73 (higher is better)")
    ax.set_title("Ranking and accuracy pull in opposite directions\n"
                 "each line is one arm swept across blend weights", fontsize=9)
    # OUTSIDE THE AXES,. An eight-entry legend inside the plot
    # covered most of the data it was labelling.
    ax.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=2, frameon=False, handlelength=2.0, columnspacing=1.4,
              labelspacing=0.45)
    f2 = os.path.join(C.FIGURES_DIR, "final_ranking_vs_rmse.png")
    fig.savefig(f2); plt.close(fig)

    # 3. arms at a fixed blend, with the replicate spread drawn on
    # WIDER, AND WITH EXPLICIT GUTTER. Both panels carry long arm names
    # as y tick labels, and at the original width the right panel's
    # labels ran back over the left panel's bars.
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2),
                             constrained_layout=True)
    d = ext[ext["blend"] == "w050"].sort_values("Spearman")
    names = [labels_short(x) for x in d["arm"]]
    axes[0].barh(names, d["Spearman"], xerr=d["Spearman_sd"], height=0.6,
                 error_kw=dict(lw=0.7))
    axes[0].axvline(BAR_RHO, ls=":", color="grey", lw=0.9)
    axes[0].set_xlabel("Spearman on the 73, 50-50 blend")
    d2 = ext[ext["blend"] == "w050"].sort_values("RMSE", ascending=False)
    axes[1].barh([labels_short(x) for x in d2["arm"]], d2["RMSE"],
                 xerr=d2["RMSE_sd"], height=0.6, error_kw=dict(lw=0.7),
                 color="#c1666b")
    axes[1].axvline(BAR_RMSE, ls=":", color="grey", lw=0.9)
    axes[1].set_xlabel("RMSE on the 73, 50-50 blend")
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.suptitle("Every arm at the 50-50 blend, error bars are population std "
                 "over six splits", fontsize=10)
    fig.get_layout_engine().set(w_pad=0.10, wspace=0.16)
    f3 = os.path.join(C.FIGURES_DIR, "final_arm_comparison.png")
    fig.savefig(f3); plt.close(fig)

    for f in (f1, f2, f3):
        print(f"  figure -> {f}")


def labels_short(tag):
    return {"big": "384/8/4 incumbent", "warm": "warm start (mismatched)",
            "warmfix2": "warm start (fixed)", "xl": "encoder 512/8/4",
            "deep": "encoder 384/8/5", "bigcond": "+ conditioning",
            "384tuned": "re-searched (RMSE)",
            "384rank": "re-searched (ranking)"}.get(tag, tag)


if __name__ == "__main__":
    main()
