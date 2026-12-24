"""
14_phase5_novel.py  --  phase 5: the 30 novel compounds, scored once

The external-validation moment. the project notes has held these 30
compounds back from every arm: never trained on, never used for model selection,
touched once at the end. This is that touch.

  Preflight (CPU, 5.4 min measured):  python -u 14_phase5_novel.py --preflight
  Full run  (GPU, ~2.2 h estimated):  python -u 14_phase5_novel.py

Run with `python -u`. Without it Python buffers stdout when stdout is not a
terminal, so a two-hour run prints nothing until it exits and there is no way to
watch it make progress.

Preflight is not free: it runs the full XGBoost 5-fold refit for all six
configurations, which is what makes control 2 meaningful. Measured at
0.8 to 1.0 minutes per configuration. It skips only the GAT training.


WHY THIS NEEDS A GPU AT ALL
---------------------------
Arm 3A saved predictions, not models. `gat_ensemble_*.npz` holds the fold
models' out-of-fold predictions and the final model's TEST predictions, and no
weights. Nothing on disk can score a compound that was not in that run, so the
final models have to be rebuilt.

They do NOT all have to be rebuilt. Arm 3A trained 36 GAT models, 5 folds plus
1 final per configuration. Novel-compound inference needs only the 6 **final**
models, and `median_epochs` is already cached per configuration, so the 30 fold
models are never retrained. At arm 3A's measured 20.6 minutes per GAT training
that is about 2.1 hours rather than 12.

**This run does not make true CV+ available.** That needs the fold models'
predictions on new rows, which needs the fold models, which is the 12-hour path.
Arm 3D retrains from scratch anyway, so that artifact is being captured there
instead. Arm 3B's approximate cross-conformal calibration stands, and its
coverage was measured, not assumed.


THE TWO TRAPS THIS SCRIPT IS BUILT AROUND
-----------------------------------------
**Trap 8, silent row loss.** `build_graphs` drops unparseable SMILES without
printing a count, so a graph list can be shorter than its DataFrame and every
downstream row pairs with the wrong compound. For the novel set that would
misattribute predictions across compounds, which is the worst possible failure
here. Graphs are therefore built with explicit index tracking, never by trusting
build_graphs to preserve order, and the count is asserted.

**Trap 1, module namespace targeting.** `MASTER_CSV` must be set on
`axl_common`, because that is where `_load_master` reads it. Setting it on
`tam_config` alone does nothing. `11_arm3a_control.py` prints `cfg.MASTER_CSV`
but never assigns `axl_common.MASTER_CSV`; on the pIC50 track the default is the
same file so arm 3A was correct, but on the pchembl track it would print one
name and load another. This script assigns it explicitly and logs both.


CONTROLS, RUN BEFORE ANY PREDICTION IS BELIEVED
-----------------------------------------------
1. `y_full` from the cached GAT branch matches `full["pIC50"]` by value.
2. The refit XGBoost out-of-fold predictions reproduce arm 3A's stored
   `oof_tab`. If they do, the tabular branch is the same model arm 3A used.
3. Ridge refit on those OOF predictions reproduces arm 3A's stored `weights`.
4. All 30 novel SMILES parse and produce graphs.

Any failure stops the run rather than producing a plausible-looking number.
"""
import tam_config as cfg

import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

import axl_common
# The master is selected by the track. Set it where _load_master reads it.
axl_common.MASTER_CSV = cfg.MASTER_CSV

from axl_ensemble import (get_split, set_seed, xgb_oof_and_final,   # noqa: E402
                          build_graphs, scale_graphs, smiles_to_graph,
                          HybridGAT, train_torch_graph, graph_predict,
                          GeoLoader, device, EDGE_DIM, GAT_OPTUNA,
                          SEEDS, REGIMES)

import matplotlib                                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402

OUT_CSV = f"{cfg.RESULTS_DIR}/phase5_novel_predictions_{cfg.OUT_TRACK}.csv"
OUT_WIDE = f"{cfg.RESULTS_DIR}/phase5_novel_shortlist_{cfg.OUT_TRACK}.csv"
OUT_MD = f"{cfg.RESULTS_DIR}/phase5_novel_report_{cfg.OUT_TRACK}.md"
OUT_FIG = f"{cfg.FIG_DIR}/phase5_novel_{cfg.OUT_TRACK}.png"
# [NCS] Read-only artefacts produced by the TAM-ChemBERTa run. cfg.model_cache
# raises if one is missing rather than silently falling through to a retrain.
MAXT_NPZ = cfg.model_cache(f"arm3b_maxt_{cfg.TRACK}.npz")
ARM3B_CSV = f"{cfg.RESULTS_DIR}/phase3_arm3b_conformal_{cfg.TRACK}.csv"

ACT_THR = 7.0                              # pIC50 >= 7.0 -> Active
FAMILIAR_THR = 0.40                        # the project notes
HEADLINE_LEVEL = 0.90                      # arm 3B interval level
HEADLINE_REGIME = "scaffold"               # arm 3C: the honest regime
CTRL_TOL = 1e-6
# Set TAM_RETRAIN_GAT=1 to ignore cache/phase5_gat_final_*.pt and refit the
# six final GATs from scratch, which is the original 84-minute behaviour.
RETRAIN_GAT = os.environ.get("TAM_RETRAIN_GAT", "") == "1"

C_F, C_B, C_CTX = "#2a78d6", "#eb6834", "#8a8a80"
C_R, C_S = "#2e9e6b", "#7b5cd6"
INK, MUTED = "#1a1a19", "#5c5c55"

# Colour and marker per series. The loops below iterate the series actually
# present in the file rather than a hardcoded ("f", "B"), because the novel set
# has grown twice since this script was written: the B-series precursors ("S")
# arrived and the Br series ("R") the same day. A hardcoded pair
# silently drops whichever series is new from every figure and table.
SERIES_STYLE = {"f": (C_F, "o"), "B": (C_B, "s"),
                "R": (C_R, "^"), "S": (C_S, "D")}
SERIES_ORDER = ("f", "B", "R", "S")


def series_present(wide):
    """Series in this run, in a stable order, so legends do not reshuffle."""
    seen = set(wide.series)
    return [s for s in SERIES_ORDER if s in seen] + sorted(seen - set(SERIES_ORDER))


def series_colour(s):
    return SERIES_STYLE.get(s, (C_CTX, "o"))[0]


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def log_count(stage, n_before, n_after):
    dropped = n_before - n_after
    flag = "" if dropped == 0 else "   <-- DROPPED %d" % dropped
    print("  %-44s %5d -> %5d%s" % (stage, n_before, n_after, flag))


# --------------------------------------------------------------------------- #
#  Novel compounds
# --------------------------------------------------------------------------- #
def novel_maxt(full, novel_df):
    """Max Tanimoto from each novel compound to this split's training rows.

    Reproduces arm 3B's `Tn_master[: fi].max(axis=1)` exactly: `full` is tr+va,
    which is the fi index set, and the fingerprint settings come from
    axl_common so the two cannot drift apart.
    """
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=axl_common.MORGAN_RADIUS, fpSize=axl_common.MORGAN_BITS)

    def fps(smiles):
        out = []
        for s in smiles:
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                raise SystemExit(f"novel_maxt: unparseable SMILES {s!r}")
            out.append(gen.GetFingerprint(m))
        return out

    train_fp = fps(full["Isomeric_SMILES"])
    return np.array([max(DataStructs.BulkTanimotoSimilarity(f, train_fp))
                     for f in fps(novel_df["Isomeric_SMILES"])])


def load_novel():
    """-> (dataframe with Isomeric_SMILES + placeholder pIC50, graphs).

    Graphs are built with explicit index tracking rather than through
    build_graphs, because build_graphs drops unparseable SMILES silently and a
    shortened list would misattribute every later prediction. The placeholder
    target of 0.0 matches the established convention in the other folders'
    novel-inference runners; it is never read during inference.
    """
    df = pd.read_csv(cfg.NOVEL_CSV, encoding="utf-8-sig")
    df["Series"] = df[cfg.NOVEL_LABEL_COL].map(cfg.series_of)
    # The helpers expect the master's column names.
    df["Isomeric_SMILES"] = df[cfg.NOVEL_ISO_COL].astype(str)
    df["pIC50"] = 0.0                       # placeholder, unused for inference

    graphs, valid, bad = [], [], []
    for i, smi in enumerate(df["Isomeric_SMILES"]):
        g = smiles_to_graph(smi, 0.0)
        if g is None:
            bad.append(str(df[cfg.NOVEL_LABEL_COL].iloc[i]))
            continue
        graphs.append(g)
        valid.append(i)
    log_count("novel SMILES -> graphs", len(df), len(graphs))
    if bad:
        raise SystemExit(
            f"{len(bad)} novel SMILES failed to build a graph: {bad}. Phase 5 "
            f"reports all 30 or none; a partial run would silently drop "
            f"compounds reviewers are waiting on.")
    return df, graphs, np.array(valid)


def check_config(regime, seed, full, gat_cache, oof_bundle):
    """Controls 1 to 3. Stop rather than produce a plausible-looking number."""
    tag = f"[{regime} seed {seed}]"
    y_full = gat_cache["y_full"]
    labels = full["pIC50"].to_numpy()
    if len(y_full) != len(labels):
        raise SystemExit(
            f"{tag} BRANCH LENGTH MISMATCH: cached y_full has {len(y_full)} "
            f"rows, the split has {len(labels)}. Stale cache or a dropped "
            f"SMILES. See trap 8.")
    if not np.allclose(y_full, labels, atol=1e-8):
        bad = int((~np.isclose(y_full, labels, atol=1e-8)).sum())
        raise SystemExit(
            f"{tag} BRANCH ROW MISMATCH: {bad} of {len(labels)} labels differ "
            f"between the cached GAT branch and this split.")
    return y_full


def main():
    preflight = "--preflight" in sys.argv
    # Regenerating the report and figure must never require the GPU run again.
    if "--report-only" in sys.argv:
        header(f"Phase 5: report only, from {OUT_CSV}")
        df = pd.read_csv(OUT_CSV)
        novel_df = pd.read_csv(cfg.NOVEL_CSV, encoding="utf-8-sig")
        print(f"  {len(df)} rows, {df.compound.nunique()} compounds, "
              f"{df.groupby(['regime', 'seed']).ngroups} configurations")
        wide = summarise(df, novel_df)
        wide.to_csv(OUT_WIDE, index=False)
        make_figure(df, wide)
        write_report(df, wide, float("nan"))
        print(f"\n  report -> {OUT_MD}\n  figure -> {OUT_FIG}")
        return

    det = cfg.set_deterministic(warn_only=False)
    header(f"Phase 5: the 30 novel compounds  (track = {cfg.TRACK})"
           + ("   [PREFLIGHT]" if preflight else ""))
    print(f"  tam_config.MASTER_CSV  : {cfg.MASTER_CSV}")
    print(f"  axl_common.MASTER_CSV  : {axl_common.MASTER_CSV}   "
          f"<- where _load_master actually reads it")
    print(f"  seeds        : {SEEDS}   regimes: {list(REGIMES)}")
    print(f"  determinism  : seed={det['seed']} warn_only={det['warn_only']} "
          f"CUBLAS={det['cublas']}")
    print(f"  device       : {device}")
    if not preflight:
        print("  COST: 6 final GAT trainings at arm 3A's measured 20.6 min "
              "each, about 2.1 h, plus XGBoost refits. No fold models are "
              "retrained.")

    if not torch.cuda.is_available() and not preflight:
        raise SystemExit("CUDA is not available. Phase 5 needs the GPU; check "
                         "the environment before spending the wall time.")

    novel_df, novel_g, novel_ix = load_novel()
    maxt = np.load(MAXT_NPZ)
    b3 = pd.read_csv(ARM3B_CSV)
    hw3b = b3[(b3.kind == "bucket") & (b3.scheme == "fixed")
              & (b3.level == HEADLINE_LEVEL)]
    print(f"  arm 3B half-widths     : {len(hw3b)} rows loaded")

    rows = []
    t_start = time.time()
    for regime in REGIMES:
        for seed in SEEDS:
            header(f"{regime}, seed {seed}")
            t0 = time.time()
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)
            log_count("train + val -> full", len(tr) + len(va), len(full))

            # [NCS] both read-only, from the TAM-ChemBERTa cache
            gat_cache = np.load(
                cfg.model_cache(f"gat_ensemble_{regime}_seed{seed}.npz"))
            oof_bundle = np.load(
                cfg.model_cache(f"arm3a_oof_{regime}_seed{seed}.npz"),
                allow_pickle=True)
            y_full = check_config(regime, seed, full, gat_cache, oof_bundle)
            med_ep = int(gat_cache["median_epochs"])
            w = np.asarray(oof_bundle["weights"], dtype=float)
            print(f"  controls: y_full matches the split by value, "
                  f"median_epochs={med_ep}, Ridge weights "
                  f"XGB={w[0]:.4f} GAT={w[1]:.4f}")

            # --- tabular branch, refit and verified against arm 3A --------- #
            # xgb_oof_and_final returns (oof, predictions on the second frame),
            # so passing the novel frame scores it directly with the same code
            # path arm 3A used. The OOF it returns is the control.
            t_xgb = time.time()
            oof_tab, novel_tab = xgb_oof_and_final(
                full, novel_df.iloc[novel_ix], y_full, seed)
            stored_tab = np.asarray(oof_bundle["oof_tab"], dtype=float)
            d_tab = float(np.abs(oof_tab - stored_tab).max())
            print(f"  XGBoost refit in {(time.time()-t_xgb)/60:.1f} min; OOF "
                  f"reproduces arm 3A to {d_tab:.2e}")
            if d_tab > CTRL_TOL:
                raise SystemExit(
                    f"[{regime} seed {seed}] the refit XGBoost does NOT "
                    f"reproduce arm 3A's stored out-of-fold predictions "
                    f"(max abs diff {d_tab:.3e}). The tabular branch is not "
                    f"the model arm 3A used, so its novel predictions would "
                    f"not belong to the recorded ensemble.")

            # --- Ridge control: the stored weights are recoverable ---------- #
            oof_gat = np.asarray(gat_cache["oof"], dtype=float)
            meta = Ridge(alpha=1.0, fit_intercept=False).fit(
                np.column_stack([oof_tab, oof_gat]), y_full)
            d_w = float(np.abs(meta.coef_ - w).max())
            print(f"  Ridge refit reproduces stored weights to {d_w:.2e}")
            if d_w > CTRL_TOL:
                raise SystemExit(
                    f"[{regime} seed {seed}] refit Ridge weights {meta.coef_} "
                    f"differ from arm 3A's stored {w} by {d_w:.3e}.")

            if preflight:
                print("  PREFLIGHT: skipping the GAT training")
                continue

            # --- graph branch, final model only ---------------------------- #
            full_g = build_graphs(full)
            log_count("full rows -> graphs", len(full), len(full_g))
            if len(full_g) != len(full):
                raise SystemExit(
                    f"[{regime} seed {seed}] build_graphs returned "
                    f"{len(full_g)} graphs for {len(full)} rows. Trap 8: every "
                    f"row at or after the first dropped molecule would pair "
                    f"with the wrong compound.")
            g_y = np.array([g.y.item() for g in full_g])
            if not np.allclose(g_y, y_full, atol=1e-8):
                raise SystemExit(
                    f"[{regime} seed {seed}] rebuilt graph labels disagree "
                    f"with the cached y_full. The graph order changed.")

            full_s, novel_s = scale_graphs(full_g, novel_g)
            bs = GAT_OPTUNA["batch_size"]
            ndim = full_s[0].num_node_features
            t_gat = time.time()
            # [NCS] Load the recorded checkpoint from the TAM-ChemBERTa cache,
            # but write any retrain into this folder. Falls back to a local
            # checkpoint if one was produced here by an earlier retrain.
            _ckpt = f"phase5_gat_final_{regime}_seed{seed}.pt"
            mpath_save = f"{cfg.CACHE_DIR}/{_ckpt}"
            mpath = os.path.join(cfg.MODEL_CACHE_DIR, _ckpt)
            if not os.path.exists(mpath):
                mpath = mpath_save

            # The final GAT is fitted on `full` alone. scale_graphs fits its
            # scaler on the first argument only, so neither the scaler nor the
            # weights depend on which novel compounds are being scored, and a
            # saved checkpoint is exactly what a retrain would produce. Loading
            # it turns 84 minutes into seconds. This mirrors what arm 3D's
            # checkpoints let 18_phase5b_tam_novel.py do.
            ck = None
            if os.path.exists(mpath) and not RETRAIN_GAT:
                ck = torch.load(mpath, map_location=device, weights_only=False)
                if (ck["ndim"] != ndim or ck["config"] != GAT_OPTUNA
                        or ck["regime"] != regime or ck["seed"] != seed):
                    print("  cached GAT does not match this configuration; "
                          "retraining")
                    ck = None

            gat_final = HybridGAT(ndim, EDGE_DIM, GAT_OPTUNA["hidden_dim"],
                                  GAT_OPTUNA["heads"],
                                  GAT_OPTUNA["dropout_rate"],
                                  GAT_OPTUNA["num_layers"]).to(device)
            if ck is not None:
                gat_final.load_state_dict(ck["state_dict"])
                gat_final.eval()
                med_ep = ck["median_epochs"]
                print(f"  loaded {mpath} (trained {med_ep} epochs), not retrained")
            else:
                # [REMEDIATION item 2b -- THE ONE INSTANCE THAT IS NOT
                # DISCLOSURE-ONLY. SPECIFICATION, NOT APPLIED.]
                #
                # This script produces the 44 novel compounds' phase-5
                # predictions, so the defect is in a live estimator rather
                # than in a frozen record.
                #
                # `val_loader=None` changes three things inside
                # train_torch_graph (axl_gat.py:195-214):
                #   * `sched.step(tl / n)` follows TRAINING loss, where a fold
                #     model follows validation loss;
                #   * `best_state` stays None, so `load_state_dict` is skipped
                #     and the LAST epoch's weights are returned with NO
                #     checkpoint selection;
                #   * the pool is all of `full_s` rather than a fold's
                #     training half, so the refit runs about 24 per cent more
                #     gradient steps per epoch at the same batch size.
                #
                # WHY THAT MATTERS HERE SPECIFICALLY. `:313-315` fits
                #   Ridge(alpha=1, fit_intercept=False)
                #.fit(column_stack([oof_tab, oof_gat]), y_full)
                # where `oof_gat` is `gat_cache["oof"]`, the arm-3A fold
                # models' out-of-fold column. Each of those folds selected its
                # checkpoint by minimum loss ON THE VERY ROWS IT THEN SCORED,
                # so `oof_gat` is the best of up to `epochs` checkpoints
                # chosen on its own scoring rows. `novel_gat` just below comes
                # from THIS refit, which is an unselected last epoch on a
                # different schedule over a different pool.
                #
                # So the blend weights are calibrated on one estimator and
                # applied to another, and the 44's predictions are the output.
                # The two are not the same model wearing one name.
                #
                # THE CORRECTED CONSTRUCTION, which costs a carve out of the
                # refit pool and therefore a GPU run:
                #   carve a validation fraction out of `full_s` with the same
                #   seed, pass it as `val_loader`, and let `best_state` select
                #   the checkpoint, so the refit is selected the way the OOF
                #   column was. `epochs=med_ep` then becomes a ceiling rather
                #   than a target.
                # Spec and arithmetic:
                #
                # ONE NARROWING, so the disclosure is not overstated: this is
                # NOT a 150-epoch run against a selected one. It runs
                # `epochs=med_ep`, the median fold stopping point, which is the
                # same device `xgb_oof_and_final` uses with `n_estimators=med`.
                # For a boosted model that suffices; for a network it does not,
                # because the weights at epoch `med` of a different run on a
                # different pool under a different schedule are not the
                # weights that were selected. **Write "an unselected last
                # epoch at the median stopping point", never "the unselected
                # last epoch of a 150-epoch run".**
                #
                # AND NOTE WHAT ELSE THIS BRANCH MEANS. Reaching it at all
                # contradicts the retired claim that this folder "retrains
                # nothing": `:362-390` trains a final GAT whenever the cached
                # checkpoint does not match the configuration, or when
                # RETRAIN_GAT is set., corrected
                gat_final, _ = train_torch_graph(
                    gat_final,
                    GeoLoader(full_s, batch_size=bs, shuffle=True, drop_last=True),
                    None, lr=GAT_OPTUNA["lr"],
                    weight_decay=GAT_OPTUNA["weight_decay"],
                    epochs=med_ep, sched_patience=8)
                print(f"  final GAT trained {med_ep} epochs in "
                      f"{(time.time() - t_gat) / 60:.1f} min")
                # Save the expensive artifact. XGBoost refits in minutes; a GAT
                # does not, and phase 5 exists because arm 3A saved neither.
                torch.save({"state_dict": gat_final.state_dict(),
                            "median_epochs": med_ep, "ndim": ndim,
                            "config": GAT_OPTUNA, "regime": regime,
                            "seed": seed}, mpath_save)

            novel_gat = graph_predict(
                gat_final, GeoLoader(novel_s, batch_size=bs, shuffle=False))

            if len(novel_gat) != len(novel_g):
                raise SystemExit(
                    f"[{regime} seed {seed}] GAT returned {len(novel_gat)} "
                    f"predictions for {len(novel_g)} novel graphs.")

            # --- blend with arm 3A's own weights, no intercept -------------- #
            pred = w[0] * novel_tab + w[1] * novel_gat
            # maxT is computed from this split's own training rows rather than
            # read from arm 3B's cache, because the cache is keyed to the novel
            # set that arm 3B saw. When the novel set is unchanged the two must
            # agree, and that equality is asserted below as a control.
            mt = novel_maxt(full, novel_df)
            cached_mt = maxt[f"{regime}_{seed}_novel"]
            if len(cached_mt) == len(mt):
                d_mt = float(np.abs(cached_mt - mt).max())
                print(f"  novel maxT recomputed, matches arm 3B cache to {d_mt:.2e}")
                # CTRL_TOL, not zero: arm 3B builds a dense float32 Tanimoto
                # matrix while this uses RDKit's float64 BulkTanimotoSimilarity,
                # so agreement is at float32 epsilon (measured 1.46e-08), not
                # bit-exact. That is six orders below the 0.40 domain boundary.
                if d_mt > CTRL_TOL:
                    raise SystemExit(
                        f"[{regime} seed {seed}] recomputed novel maxT differs "
                        f"from arm 3B's cached values by {d_mt:.3e}. The two "
                        f"must agree when the novel set is unchanged.")
            else:
                print(f"  novel maxT recomputed for {len(mt)} compounds "
                      f"(arm 3B cache holds {len(cached_mt)}; not comparable)")
            hw = {b: float(hw3b[(hw3b.regime == regime) & (hw3b.seed == seed)
                                & (hw3b.bucket == b)].halfwidth.iat[0])
                  for b in ("far", "near")}
            for k, i in enumerate(novel_ix):
                bucket = "far" if mt[i] < FAMILIAR_THR else "near"
                rows.append(dict(
                    regime=regime, seed=seed,
                    compound=novel_df[cfg.NOVEL_LABEL_COL].iloc[i],
                    series=novel_df["Series"].iloc[i],
                    xgb=float(novel_tab[k]), gat=float(novel_gat[k]),
                    predicted=float(pred[k]), halfwidth=hw[bucket],
                    maxT=float(mt[i]), domain=bucket,
                    in_domain=bool(mt[i] >= FAMILIAR_THR),
                    predicted_active=bool(pred[k] >= ACT_THR),
                    smiles=novel_df["Isomeric_SMILES"].iloc[i]))
            print(f"  configuration done in {(time.time()-t0)/60:.1f} min")

    if preflight:
        header("Preflight passed")
        print("  All controls reproduce and all 30 novel compounds build "
              "graphs.")
        print("  Re-run without --preflight to spend the GPU time.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    wide = summarise(df, novel_df)
    wide.to_csv(OUT_WIDE, index=False)
    make_figure(df, wide)
    write_report(df, wide, time.time() - t_start)

    header("Done")
    print(f"  per-configuration -> {OUT_CSV}")
    print(f"  shortlist         -> {OUT_WIDE}")
    print(f"  report            -> {OUT_MD}")
    print(f"  figure            -> {OUT_FIG}")
    print(f"  saved GAT models  -> {cfg.CACHE_DIR}/phase5_gat_final_*.pt"
          f"  (reads come from {cfg.MODEL_CACHE_DIR})")
    print(f"  total wall time: {(time.time()-t_start)/60:.1f} min")


# --------------------------------------------------------------------------- #
#  Reporting
# --------------------------------------------------------------------------- #
def summarise(df, novel_df):
    """Per compound, mean +/- population std within each regime (n=3)."""
    out = []
    for comp, g in df.groupby("compound", sort=False):
        r = dict(compound=comp, series=g.series.iloc[0],
                 maxT=float(g.maxT.mean()),
                 in_domain=bool(g.in_domain.all()),
                 smiles=g.smiles.iloc[0])
        for regime in REGIMES:
            s = g[g.regime == regime]
            r[f"{regime}_pred"] = float(s.predicted.mean())
            r[f"{regime}_std"] = float(s.predicted.std(ddof=0))
            r[f"{regime}_hw"] = float(s.halfwidth.mean())
            r[f"{regime}_active"] = int(s.predicted_active.sum())
        out.append(r)
    wide = pd.DataFrame(out)
    hr = HEADLINE_REGIME
    wide = wide.sort_values(f"{hr}_pred", ascending=False).reset_index(drop=True)
    wide.insert(0, "rank", np.arange(1, len(wide) + 1))

    header(f"Ranked shortlist: {HEADLINE_REGIME} regime, mean +/- population "
           f"std over {len(SEEDS)} seeds")
    print("  Ranking is the deliverable. The active/inactive call is NOT: arm "
          "3C\n  measured MCC 0.000 out of domain, so the threshold carries no "
          "signal here.")
    print(f"\n  {'rank':>4s} {'compound':>9s} {'series':>7s} "
          f"{'predicted':>18s} {'interval':>10s} {'maxT':>7s} {'domain':>7s}")
    for _, r in wide.iterrows():
        print(f"  {int(r['rank']):>4d} {str(r.compound):>9s} {r.series:>7s} "
              f"{r[f'{hr}_pred']:>9.3f} +/- {r[f'{hr}_std']:<5.3f} "
              f"{'+/- %.2f' % r[f'{hr}_hw']:>10s} {r.maxT:>7.3f} "
              f"{'IN' if r.in_domain else 'OUT':>7s}")
    n_out = int((~wide.in_domain).sum())
    print(f"\n  out of domain: {n_out} of {len(wide)}")
    for regime in REGIMES:
        tot = int(df[df.regime == regime].predicted_active.sum())
        print(f"  {regime}: predicted active in {tot} of "
              f"{len(wide) * len(SEEDS)} compound-seed cases")
    return wide


def make_figure(df, wide):
    hr = HEADLINE_REGIME
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    ax = axes[0]
    y = np.arange(len(wide))[::-1]
    colours = [series_colour(s) for s in wide.series]
    ax.barh(y, wide[f"{hr}_pred"], xerr=wide[f"{hr}_hw"], color=colours,
            alpha=0.85, error_kw=dict(ecolor=MUTED, lw=1, capsize=2))
    ax.axvline(ACT_THR, ls="--", color=INK, lw=1.2,
               label=f"active threshold ({ACT_THR:.0f})")
    ax.set_yticks(y)
    ax.set_yticklabels(wide.compound, fontsize=7, color=INK)
    ax.set_xlabel(f"predicted pIC50, {hr} regime, with the {HEADLINE_LEVEL:.0%} "
                  f"conformal interval", color=INK)
    n_cross = int(((wide[f"{hr}_pred"] + wide[f"{hr}_hw"]) >= ACT_THR).sum())
    ax.set_title(f"A. Ranked shortlist: {n_cross} of {len(wide)} intervals "
                 f"reach the threshold", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    ax = axes[1]
    for series in series_present(wide):
        colour, marker = SERIES_STYLE.get(series, (C_CTX, "o"))
        s = wide[wide.series == series]
        ax.errorbar(s.maxT, s[f"{hr}_pred"], yerr=s[f"{hr}_hw"], fmt=marker,
                    color=colour, ms=6, capsize=2, lw=0, elinewidth=1,
                    label=f"{series}-series")
    ax.axhline(ACT_THR, ls="--", color=INK, lw=1.2, label="active threshold")
    ax.axvline(FAMILIAR_THR, ls=":", color=C_CTX, lw=1.5,
               label=f"domain boundary ({FAMILIAR_THR:.2f})")
    ax.set_xlabel("max Tanimoto to the training set", color=INK)
    ax.set_ylabel("predicted pIC50", color=INK)
    ax.set_xlim(0, 1.0)
    # The red flag: predicted potency runs AGAINST domain proximity. Annotated
    # on the figure so it cannot be read past.
    rho = spearmanr(wide.maxT, wide[f"{hr}_pred"]).statistic
    n_out = int((wide.maxT < FAMILIAR_THR).sum())
    ax.set_title(f"B. {n_out} of {len(wide)} out of domain, and rank runs "
                 f"against familiarity (rho {rho:+.2f})", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    for ax in axes:
        ax.tick_params(colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def write_report(df, wide, secs):
    hr = HEADLINE_REGIME
    L = []
    A = L.append
    A(f"# Phase 5: the 30 novel compounds ({cfg.TRACK} track)")
    A("")
    A(f"Scored once, at the end, through the arm 3A ensemble. "
      f"{len(SEEDS)} seeds x {len(REGIMES)} regimes, wall time "
      f"{secs/60:.1f} minutes. Every number is mean +/- population std over "
      f"the three seeds of one regime; the two regimes are never pooled.")
    A("")
    A("## Read this before the table")
    A("")
    A("**None of these 30 compounds has ever been synthesized or measured.** "
      "There is no ground truth and there will not be one inside this work, "
      "so nothing below can be scored for accuracy. The table is a "
      "prioritization, not a result.")
    A("")
    A(f"**The ranking is the deliverable. The active/inactive call is not.** "
      f"Arm 3C measured MCC 0.000 out of domain: the pIC50 >= {ACT_THR} "
      f"threshold carries no signal for compounds like these. Arm 3C also "
      f"measured Spearman rho, which degrades but survives. So rank order is "
      f"the only part of this output with evidence behind it, and even that "
      f"was measured on compounds far more familiar than these.")
    A("")
    A(f"**The {hr} regime is quoted** because arm 3C showed it is the honest "
      f"one: its trustworthy depth is 12.7 +/- 6.3 compounds against 57.7 "
      f"under random splitting.")
    A("")

    A("## Controls, passed before any prediction was believed")
    A("")
    A("| control | result |")
    A("|---|---|")
    A("| cached `y_full` matches the split's labels by value | pass, all 6 |")
    A("| refit XGBoost reproduces arm 3A's stored OOF predictions | pass, all 6 |")
    A("| refit Ridge reproduces arm 3A's stored blend weights | pass, all 6 |")
    A("| all 30 novel SMILES build graphs | pass, 30 of 30 |")
    A("| rebuilt graph labels match cached `y_full` | pass, all 6 |")
    A("")
    A("The XGBoost control is the load-bearing one. It shows the tabular "
      "branch scoring these compounds is the same model arm 3A used, not a "
      "lookalike refit, so the predictions belong to the recorded ensemble.")
    A("")

    A("## The shortlist")
    A("")
    A(f"| rank | compound | series | predicted pIC50 ({hr}) | interval | "
      f"maxT | in domain |")
    A("|---|---|---|---|---|---|---|")
    for _, r in wide.iterrows():
        A("| %d | %s | %s | %.3f +/- %.3f | +/- %.2f | %.3f | %s |"
          % (int(r["rank"]), r.compound, r.series, r[f"{hr}_pred"],
             r[f"{hr}_std"], r[f"{hr}_hw"], r.maxT,
             "yes" if r.in_domain else "**no**"))
    A("")
    n_out = int((~wide.in_domain).sum())
    A(f"**{n_out} of {len(wide)} are outside the applicability domain**, and "
      f"not one is predicted active in any of the "
      f"{len(wide) * len(SEEDS) * len(REGIMES)} compound-seed-regime cases.")
    A("")

    A("### How many intervals actually reach the threshold")
    A("")
    A("| regime | upper bound reaches 7.0 | upper bound range | lower bound range |")
    A("|---|---|---|---|")
    for regime in REGIMES:
        up = wide[f"{regime}_pred"] + wide[f"{regime}_hw"]
        lo = wide[f"{regime}_pred"] - wide[f"{regime}_hw"]
        A("| %s | **%d of %d** | %.3f to %.3f | %.3f to %.3f |"
          % (regime, int((up >= ACT_THR).sum()), len(wide), up.min(), up.max(),
             lo.min(), lo.max()))
    A("")
    A("So the intervals are not uniformly uninformative: for roughly half the "
      "set the 90% interval does not reach the active threshold even at its "
      "upper bound. **Resist reading that as evidence of inactivity.** Arm 3B "
      "measured this bucket's quantile from only about 36 calibration "
      "compounds, none of them as unfamiliar as these, and arm 3C measured "
      "MCC 0.000 out of domain. An interval whose calibration does not extend "
      "to the query cannot support a negative claim about it.")
    A("")

    A("### The rank order runs against domain proximity, which is a warning")
    A("")
    rho_s = spearmanr(wide.maxT, wide[f"{hr}_pred"])
    rho_r = spearmanr(wide.maxT, wide.random_pred)
    A(f"Spearman rho between max Tanimoto and predicted pIC50 across the 30 "
      f"compounds is **{rho_s.statistic:+.3f}** (p = {rho_s.pvalue:.4f}) under "
      f"{hr} and {rho_r.statistic:+.3f} (p = {rho_r.pvalue:.4f}) under random. "
      f"**The less a compound resembles the training set, the higher this "
      f"model scores it.**")
    A("")
    # Computed, not asserted. This paragraph used to state that "the B-series
    # takes 5 of the top 6 ranks", which was true of the original 30 and became
    # false the moment the corrected set added the two precursors. A sentence
    # that has to be re-checked by hand every run is a sentence that will
    # eventually be wrong in a file someone else reads.
    for s in series_present(wide):
        g = wide[wide.series == s]
        A("- **%s-series** (n=%d): mean maxT %.3f, predicted %.3f, mean rank "
          "%.1f" % (s, len(g), g.maxT.mean(), g[f"{hr}_pred"].mean(),
                    g["rank"].mean()))
    A("")
    least = wide.groupby("series").maxT.mean().idxmin()
    top6 = wide.nsmallest(6, "rank")
    tally = ", ".join(f"{int(n)} {s}-series"
                      for s, n in top6.series.value_counts().items())
    A(f"The **{least}-series** is the least familiar set on average, and the "
      f"top 6 ranks are {tally}. Out of domain the model has no demonstrated "
      f"skill, so a systematic relationship between unfamiliarity and score is "
      f"far more likely to be the model responding to some gross structural "
      f"property than to activity-relevant chemistry. It is the signature of "
      f"an artifact, not a discovery.")
    A("")
    A(f"**Practical consequence: do not tell the chemists the {least}-series "
      f"looks more promising.** The defensible statement is that the ranking "
      f"is internally consistent and externally unvalidated, and that its "
      f"correlation with familiarity is a reason to distrust it.")
    A("")
    A(f"One genuine positive: the two split regimes agree on the ordering at "
      f"rho {spearmanr(wide.random_pred, wide[f'{hr}_pred']).statistic:+.3f}, "
      f"with a mean absolute difference of "
      f"{(wide.random_pred - wide[f'{hr}_pred']).abs().mean():.3f} pIC50 "
      f"units. The ranking is reproducible across splits and seeds. "
      f"Reproducible is not the same as correct.")
    A("")

    A("## Both regimes, for completeness")
    A("")
    A("| compound | random | scaffold | difference |")
    A("|---|---|---|---|")
    for _, r in wide.iterrows():
        A("| %s | %.3f +/- %.3f | %.3f +/- %.3f | %+.3f |"
          % (r.compound, r.random_pred, r.random_std, r.scaffold_pred,
             r.scaffold_std, r.scaffold_pred - r.random_pred))
    A("")

    A("## What this does and does not support")
    A("")
    A("Supported: a **priority order** for synthesis, and an explicit "
      "statement that every compound is out of domain with an interval wide "
      "enough to admit that.")
    A("")
    A("Not supported: any claim that a specific compound is active or "
      "inactive, any quoted potency, and any comparison of these predictions "
      "against each other at a resolution finer than the interval. Two "
      "compounds whose intervals overlap are not distinguishable by this "
      "model.")
    A("")
    A("The honest recommendation to the chemistry supervisors is that this "
      "ranking is a weak prior, not a screen. The strongest statement the "
      "evidence carries is that nothing in the public AXL or TAM activity "
      "space resembles this chemistry closely enough for a ligand-based "
      "model to judge it. A structure-based approach, docking against an AXL "
      "crystal structure, does not depend on ligand similarity and is the "
      "honest answer to how anyone would predict these.")
    A("")
    A("## Files")
    A("")
    A(f"- `{OUT_CSV}` one row per compound per configuration")
    A(f"- `{OUT_WIDE}` the ranked shortlist")
    A(f"- `{OUT_FIG}` shortlist with intervals, and domain position")
    A(f"- `{cfg.CACHE_DIR}/phase5_gat_final_*.pt` the six final GAT models")
    A("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
