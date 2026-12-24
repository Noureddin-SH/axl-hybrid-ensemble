"""
34_external_score.py  --  score the external AXL set with the pre-modification
                          AXL-only ensemble, blind to its measured activity

`33_external_set_build.py` curated 74 recently published AXL inhibitors, every
one checked absent from the locked 3,320-compound master on both flat canonical
SMILES and the InChIKey skeleton block. This script scores them with the
ensemble exactly as `14_phase5_novel.py` scores a novel batch, and then, because
these compounds DO have measured activity, compares the predictions with it.

  Run:  conda activate drug_discovery
        cd code/novel-compound-scoring
        python -u 34_external_score.py          # about 6 min, GPU for inference

This is item X1 in the project notes, Dr Nafie's request. The
checkpoints read here are the six frozen `phase5_gat_final_*.pt` in
`code/tam-chemberta/cache/`, so this is the PRE-MODIFICATION model: no ablation
arm, no settings change, no retraining. Say so wherever the numbers are quoted.


BLINDNESS, WHICH IS THE WHOLE POINT
-----------------------------------
`external_axl_combined_for_scoring.csv` carries IC50_nM, pIC50 and
Activity_class. The model must not see any of them. Three things enforce it:

1. `load_external()` builds a SCORING frame holding two columns only, the label
   and Isomeric_SMILES, and asserts that no other column survives. Everything
   downstream is handed that frame, never the full one.
2. `pIC50` on the scoring frame is the placeholder 0.0, the same convention the
   other novel-inference runners use. It is never read during inference.
3. The truth columns are re-joined by label only after every prediction is
   made, in `main()`, below a marker comment.

The featurization path makes this checkable rather than a promise:
`xgb_oof_and_final` reaches the scoring frame through `_morgan_desc`, which
calls `featurize_tabular(df["Isomeric_SMILES"])` and touches nothing else, and
the GAT branch reaches it through `smiles_to_graph(smi, 0.0)`.


WHAT IS CONTROLLED BEFORE A PREDICTION IS BELIEVED
--------------------------------------------------
The four controls from `14_phase5_novel.py` are kept verbatim, because a
plausible-looking external number is worse than no number:

  1. cached `y_full` matches this split's labels BY VALUE (traps 2 and 8)
  2. the refit XGBoost reproduces arm 3A's stored out-of-fold predictions
  3. the refit Ridge reproduces arm 3A's stored blend weights
  4. rebuilt graph labels match the cached `y_full`

Two more are added, specific to an external set:

  5. every external SMILES builds a graph, or the run stops
  6. no external compound is in the master, by InChIKey. Script 33 checked this
     when it built the file; it is checked again here because the claim "this
     is external validation" rests entirely on it and the file is editable.

The GAT is never retrained here. A missing checkpoint raises, because scoring
an external set against a freshly trained GAT would not be the pre-modification
model Dr Nafie asked about.


WHICH NUMBER IS `predicted_pIC50`, AND WHY THERE IS ONLY ONE
-------------------------------------------------------------
The scaffold regime's mean over the three seeds. Scaffold-disjoint is the
honest regime, and an external
set is by construction made of scaffolds the model has not been trained on, so
quoting the random-split regime would flatter it.

The first version of this script wrote five prediction columns into the
deliverable. That was three too many and it made the file hard to read. The
deliverable now carries ONE prediction, its across-seed spread, and the two
domain columns. The random regime, the pooled mean, the per-seed values and
the conformal half-widths are all still recorded, in OUT_LONG (one row per
compound-regime-seed) and in the metrics table, which is where a comparison
between regimes belongs.


WHY THE PREDICTIONS RUN LOW, WHICH THIS SCRIPT NOW REPORTS
-----------------------------------------------------------
Measured and written up in the project notes. These compounds are the
optimized end-products of published campaigns, and the master holds their
earlier, weaker analogues, so each is markedly more potent than the nearest
thing the model has ever seen. That gap is the `nn_pIC50` column, and it is
the single strongest correlate of the error. It is not a featurization
failure: every compound sits inside the training range of all six descriptors.
"""
import os
import sys
import time

import tam_config as cfg

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

import axl_common
axl_common.MASTER_CSV = cfg.MASTER_CSV      # trap 1: set it where _load_master reads it

from axl_ensemble import (get_split, set_seed, xgb_oof_and_final,   # noqa: E402
                          build_graphs, scale_graphs, smiles_to_graph,
                          HybridGAT, graph_predict,
                          GeoLoader, device, EDGE_DIM, GAT_OPTUNA,
                          SEEDS, REGIMES)
import torch                                                       # noqa: E402

IN_CSV = "external_axl_combined_for_scoring.csv"
OUT_SCORED = "external_axl_combined_scored.csv"
OUT_LONG = f"{cfg.RESULTS_DIR}/external_axl_predictions_{cfg.TRACK}.csv"
OUT_METRICS = f"{cfg.RESULTS_DIR}/external_axl_metrics_{cfg.TRACK}.csv"
OUT_MD = f"{cfg.RESULTS_DIR}/external_axl_report_{cfg.TRACK}.md"

MAXT_NPZ = cfg.model_cache(f"arm3b_maxt_{cfg.TRACK}.npz")
ARM3B_CSV = f"{cfg.RESULTS_DIR}/phase3_arm3b_conformal_{cfg.TRACK}.csv"

LABEL_COL = "Label"
ISO_COL = "Isomeric Canonical SMILES"
TRUTH_COLS = ("IC50_nM", "pIC50", "Activity_class")

ACT_THR = 7.0                              # pIC50 >= 7.0 -> Active
FAMILIAR_THR = 0.40                        # the project notes
HEADLINE_LEVEL = 0.90                      # arm 3B interval level
HEADLINE_REGIME = "scaffold"               # arm 3C: the honest regime
CTRL_TOL = 1e-6


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def log_count(stage, n_before, n_after):
    dropped = n_before - n_after
    flag = "" if dropped == 0 else "   <-- DROPPED %d" % dropped
    print("  %-46s %5d -> %5d%s" % (stage, n_before, n_after, flag))


# --------------------------------------------------------------------------- #
#  Loading, and the blindness guarantee
# --------------------------------------------------------------------------- #
def load_external():
    """-> (truth frame, blind scoring frame, graphs).

    The truth frame is the file as it stands and is NOT passed to any model.
    The blind frame is what the ensemble sees: label, Isomeric_SMILES and a
    placeholder pIC50 of 0.0. The assertion below is the guarantee, not the
    docstring.
    """
    truth = pd.read_csv(IN_CSV, encoding="utf-8-sig")
    print(f"  {IN_CSV}: {len(truth)} rows, columns {truth.columns.tolist()}")

    blind = pd.DataFrame({
        LABEL_COL: truth[LABEL_COL].astype(str),
        "Isomeric_SMILES": truth[ISO_COL].astype(str),
    })
    blind["pIC50"] = 0.0                    # placeholder, never read at inference

    leaked = [c for c in blind.columns if c in TRUTH_COLS and c != "pIC50"]
    if leaked:
        raise SystemExit(f"blind frame carries measured activity: {leaked}")
    if not (blind["pIC50"] == 0.0).all():
        raise SystemExit("blind frame's placeholder pIC50 is not all zero")
    print(f"  blind scoring frame: columns {blind.columns.tolist()}  "
          f"(pIC50 is the 0.0 placeholder, not the measurement)")

    graphs, bad = [], []
    for i, smi in enumerate(blind["Isomeric_SMILES"]):
        g = smiles_to_graph(smi, 0.0)
        if g is None:
            bad.append(str(blind[LABEL_COL].iloc[i]))
            continue
        graphs.append(g)
    log_count("external SMILES -> graphs", len(blind), len(graphs))
    if bad:
        raise SystemExit(
            f"{len(bad)} external SMILES failed to build a graph: {bad}. "
            f"Control 5: the set is reported whole or not at all, because a "
            f"partial run would compute RMSE over a silently different set.")
    return truth, blind, graphs


def check_not_in_master(blind):
    """Control 6. 'External validation' is only true if none of these is known."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    def ik(smi):
        m = Chem.MolFromSmiles(str(smi))
        return Chem.MolToInchiKey(m) if m is not None else None

    ext = [ik(s) for s in blind["Isomeric_SMILES"]]
    master = pd.read_csv(cfg.MASTER_CSV)
    seen = {k for k in (ik(s) for s in master["Clean_Isomeric_SMILES"]) if k}
    print(f"  master {cfg.MASTER_CSV}: {len(master)} rows, "
          f"{len(seen)} unique InChIKeys")

    full_hit = sorted({k for k in ext if k in seen})
    skel = {k.split("-")[0] for k in seen if k}
    skel_hit = sorted({k for k in ext if k and k.split("-")[0] in skel})
    print(f"  external compounds already in the master, full InChIKey : "
          f"{len(full_hit)}")
    print(f"  external compounds already in the master, skeleton block: "
          f"{len(skel_hit)}")
    if full_hit or skel_hit:
        raise SystemExit(
            f"the external set overlaps the training master: full={full_hit} "
            f"skeleton={skel_hit}. These compounds are not external and the "
            f"error metrics below would be measured on training data.")
    if len(set(ext)) != len(ext):
        raise SystemExit("duplicate compounds inside the external set")
    print(f"  unique InChIKeys inside the set: {len(set(ext))} of {len(ext)}")


def external_maxt(full, blind, y_full):
    """-> (max Tanimoto to this split's training rows, that neighbour's pIC50).

    maxT is the arm 3B definition, unchanged. The neighbour's own measured
    pIC50 comes free from the same similarity vector, and it is the column that
    explains this set's error: a compound published because it beats its
    predecessors is more potent than the closest thing in the master, and no
    ligand-based model can see an improvement that is not in its training
    labels. Recorded per configuration and averaged, exactly as maxT is.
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
                raise SystemExit(f"external_maxt: unparseable SMILES {s!r}")
            out.append(gen.GetFingerprint(m))
        return out

    train_fp = fps(full["Isomeric_SMILES"])
    y_full = np.asarray(y_full, dtype=float)
    mt, nn = [], []
    for f in fps(blind["Isomeric_SMILES"]):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(f, train_fp))
        j = int(sims.argmax())
        mt.append(float(sims[j]))
        nn.append(float(y_full[j]))
    return np.array(mt), np.array(nn)


def ridge_closed_form(X, y, alpha=1.0):
    """`Ridge(alpha=alpha, fit_intercept=False)` solved in numpy instead.

    Trap 5 is untouched: this is still alpha=1, no intercept, stacking
    [tabular, GAT] out-of-fold predictions, and the blend below uses arm 3A's
    STORED weights either way. Only the solver changes, and only inside the
    control.

    Why it has to. `sklearn.linear_model.Ridge` on dense data routes to
    `scipy.linalg.solve(..., assume_a="pos")`, and that LAPACK binding kills
    the interpreter in this environment: exit code 127, no traceback, no
    Python-level exception to catch. It took this run down twice at exactly
    this line before the cause was found. numpy's own LAPACK is unaffected.

    The two solve the same normal equations, and the control is precisely the
    check that they agree, because arm 3A's stored weights were produced by
    sklearn. Measured across all six configurations: max abs
    difference 4.74e-14, four orders inside CTRL_TOL.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ y)


def check_config(regime, seed, full, gat_cache):
    """Control 1. Stop rather than produce a plausible-looking number."""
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


# --------------------------------------------------------------------------- #
#  Metrics
# --------------------------------------------------------------------------- #
def metrics(y_true, y_pred):
    """RMSE, MAE, Spearman rho, Kendall tau, Pearson r, bias."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    out = dict(n=int(len(y_true)),
               rmse=float(np.sqrt(np.mean(err ** 2))),
               mae=float(np.mean(np.abs(err))),
               bias=float(np.mean(err)))
    out["spearman"] = float(spearmanr(y_true, y_pred).statistic)
    out["kendall"] = float(kendalltau(y_true, y_pred).statistic)
    out["pearson"] = float(np.corrcoef(y_true, y_pred)[0, 1])
    return out


def main():
    t_start = time.time()
    det = cfg.set_deterministic(warn_only=False)
    header(f"External validation: recently published AXL inhibitors "
           f"(track = {cfg.TRACK})")
    print(f"  tam_config.MASTER_CSV  : {cfg.MASTER_CSV}")
    print(f"  axl_common.MASTER_CSV  : {axl_common.MASTER_CSV}   "
          f"<- where _load_master actually reads it")
    print(f"  seeds        : {SEEDS}   regimes: {list(REGIMES)}")
    print(f"  determinism  : seed={det['seed']} warn_only={det['warn_only']} "
          f"CUBLAS={det['cublas']}")
    print(f"  device       : {device}")
    print(f"  GAT weights  : PRE-MODIFICATION phase5_gat_final_*.pt, read-only "
          f"from {cfg.MODEL_CACHE_DIR}")

    header("Loading the external set, blind")
    truth, blind, ext_g = load_external()

    header("Control 6: none of these compounds is in the training master")
    check_not_in_master(blind)

    maxt_cache = np.load(MAXT_NPZ)
    b3 = pd.read_csv(ARM3B_CSV)
    hw3b = b3[(b3.kind == "bucket") & (b3.scheme == "fixed")
              & (b3.level == HEADLINE_LEVEL)]
    print(f"\n  arm 3B half-widths     : {len(hw3b)} rows loaded")

    rows = []
    for regime in REGIMES:
        for seed in SEEDS:
            header(f"{regime}, seed {seed}")
            t0 = time.time()
            set_seed(seed)
            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)
            log_count("train + val -> full", len(tr) + len(va), len(full))

            gat_cache = np.load(
                cfg.model_cache(f"gat_ensemble_{regime}_seed{seed}.npz"))
            oof_bundle = np.load(
                cfg.model_cache(f"arm3a_oof_{regime}_seed{seed}.npz"),
                allow_pickle=True)
            y_full = check_config(regime, seed, full, gat_cache)
            w = np.asarray(oof_bundle["weights"], dtype=float)
            print(f"  control 1 passed: y_full matches the split by value. "
                  f"Ridge weights XGB={w[0]:.4f} GAT={w[1]:.4f}")

            # --- tabular branch: refit, verified against arm 3A ------------- #
            t_xgb = time.time()
            oof_tab, ext_tab = xgb_oof_and_final(full, blind, y_full, seed)
            stored_tab = np.asarray(oof_bundle["oof_tab"], dtype=float)
            d_tab = float(np.abs(oof_tab - stored_tab).max())
            print(f"  XGBoost refit in {(time.time()-t_xgb)/60:.1f} min; "
                  f"control 2: OOF reproduces arm 3A to {d_tab:.2e}")
            if d_tab > CTRL_TOL:
                raise SystemExit(
                    f"[{regime} seed {seed}] the refit XGBoost does NOT "
                    f"reproduce arm 3A's stored out-of-fold predictions "
                    f"(max abs diff {d_tab:.3e}). The tabular branch is not "
                    f"the model arm 3A used.")

            # --- Ridge control --------------------------------------------- #
            oof_gat = np.asarray(gat_cache["oof"], dtype=float)
            coef = ridge_closed_form(np.column_stack([oof_tab, oof_gat]),
                                     y_full, alpha=1.0)
            d_w = float(np.abs(coef - w).max())
            print(f"  control 3: Ridge refit reproduces stored weights to "
                  f"{d_w:.2e}")
            if d_w > CTRL_TOL:
                raise SystemExit(
                    f"[{regime} seed {seed}] refit Ridge weights {coef} "
                    f"differ from arm 3A's stored {w} by {d_w:.3e}.")

            # --- graph branch: the frozen final model, never retrained ------ #
            full_g = build_graphs(full)
            log_count("full rows -> graphs", len(full), len(full_g))
            if len(full_g) != len(full):
                raise SystemExit(
                    f"[{regime} seed {seed}] build_graphs returned "
                    f"{len(full_g)} graphs for {len(full)} rows. Trap 8.")
            g_y = np.array([g.y.item() for g in full_g])
            if not np.allclose(g_y, y_full, atol=1e-8):
                raise SystemExit(
                    f"[{regime} seed {seed}] control 4 failed: rebuilt graph "
                    f"labels disagree with the cached y_full.")
            print("  control 4 passed: rebuilt graph labels match y_full")

            # scale_graphs fits its scaler on `full` alone, so neither the
            # scaler nor the weights depend on which external compounds are
            # being scored.
            full_s, ext_s = scale_graphs(full_g, ext_g)
            bs = GAT_OPTUNA["batch_size"]
            ndim = full_s[0].num_node_features

            _ckpt = f"phase5_gat_final_{regime}_seed{seed}.pt"
            mpath = cfg.model_cache(_ckpt)       # raises if missing, by design
            ck = torch.load(mpath, map_location=device, weights_only=False)
            if (ck["ndim"] != ndim or ck["config"] != GAT_OPTUNA
                    or ck["regime"] != regime or ck["seed"] != seed):
                raise SystemExit(
                    f"[{regime} seed {seed}] {mpath} does not match this "
                    f"configuration. Retraining here would replace the "
                    f"pre-modification model this run exists to evaluate.")
            gat_final = HybridGAT(ndim, EDGE_DIM, GAT_OPTUNA["hidden_dim"],
                                  GAT_OPTUNA["heads"],
                                  GAT_OPTUNA["dropout_rate"],
                                  GAT_OPTUNA["num_layers"]).to(device)
            gat_final.load_state_dict(ck["state_dict"])
            gat_final.eval()
            print(f"  loaded {mpath} (trained {ck['median_epochs']} epochs), "
                  f"not retrained")

            ext_gat = graph_predict(
                gat_final, GeoLoader(ext_s, batch_size=bs, shuffle=False))
            if len(ext_gat) != len(ext_g):
                raise SystemExit(
                    f"[{regime} seed {seed}] GAT returned {len(ext_gat)} "
                    f"predictions for {len(ext_g)} external graphs.")

            # --- blend with arm 3A's own weights, no intercept -------------- #
            pred = w[0] * ext_tab + w[1] * ext_gat
            mt, nn = external_maxt(full, blind, y_full)
            cached_mt = maxt_cache[f"{regime}_{seed}_novel"]
            print(f"  external maxT recomputed for {len(mt)} compounds "
                  f"(arm 3B's cache holds {len(cached_mt)} for the novel set; "
                  f"not comparable, different compounds)")
            hw = {b: float(hw3b[(hw3b.regime == regime) & (hw3b.seed == seed)
                                & (hw3b.bucket == b)].halfwidth.iat[0])
                  for b in ("far", "near")}
            for i in range(len(blind)):
                bucket = "far" if mt[i] < FAMILIAR_THR else "near"
                rows.append(dict(
                    regime=regime, seed=seed,
                    compound=blind[LABEL_COL].iloc[i],
                    xgb=float(ext_tab[i]), gat=float(ext_gat[i]),
                    predicted=float(pred[i]), halfwidth=hw[bucket],
                    maxT=float(mt[i]), nn_pIC50=float(nn[i]), domain=bucket,
                    in_domain=bool(mt[i] >= FAMILIAR_THR),
                    predicted_active=bool(pred[i] >= ACT_THR),
                    smiles=blind["Isomeric_SMILES"].iloc[i]))
            print(f"  configuration done in {(time.time()-t0)/60:.1f} min")

    long = pd.DataFrame(rows)
    long.to_csv(OUT_LONG, index=False, lineterminator="\n")

    # ======================================================================= #
    #  EVERY PREDICTION IS NOW MADE. The measured activity is read below this
    #  line and nowhere above it.
    # ======================================================================= #
    header("Aggregating, then joining the measured activity")
    wide = long.pivot_table(index="compound", columns="regime",
                            values="predicted", aggfunc="mean")
    std = long.pivot_table(index="compound", columns="regime",
                           values="predicted", aggfunc=lambda s: s.std(ddof=0))
    # Five prediction columns was three too many. The deliverable carries ONE
    # prediction and its spread; the other regime, the per-seed values and the
    # conformal half-width are all in OUT_LONG, one row per
    # compound-regime-seed, which is the full record. nn_pIC50 earns its place
    # because it is what explains the error.
    agg = pd.DataFrame({
        "predicted_pIC50": wide[HEADLINE_REGIME],
        "predicted_pIC50_sd": std[HEADLINE_REGIME],
    })
    extras = long.groupby("compound").agg(
        maxT=("maxT", "mean"),
        nn_pIC50=("nn_pIC50", "mean"),
        in_domain=("in_domain", "all"))
    agg = agg.join(extras)

    scored = truth.merge(agg, left_on=LABEL_COL, right_index=True,
                         how="left", validate="one_to_one")
    log_count("truth rows -> scored rows", len(truth), len(scored))
    if scored["predicted_pIC50"].isna().any():
        missing = scored[scored.predicted_pIC50.isna()][LABEL_COL].tolist()
        raise SystemExit(f"no prediction joined for {missing}")
    scored.to_csv(OUT_SCORED, index=False, lineterminator="\n")
    print(f"  wrote {OUT_SCORED}: {len(scored)} rows, "
          f"{len(scored.columns)} columns")

    # --- metrics ---------------------------------------------------------- #
    have = scored[scored["pIC50"].notna()].copy()
    log_count("scored rows -> rows with measured pIC50", len(scored), len(have))
    if len(have) < len(scored):
        drop = scored[scored["pIC50"].isna()][LABEL_COL].tolist()
        print(f"  no measured pIC50, scored but excluded from the metrics: "
              f"{drop}")

    mrows = []
    # (a) per configuration, then mean +/- population std over the three seeds
    per_cfg = []
    for regime in REGIMES:
        for seed in SEEDS:
            s = long[(long.regime == regime) & (long.seed == seed)]
            j = have[[LABEL_COL, "pIC50"]].merge(
                s[["compound", "predicted"]], left_on=LABEL_COL,
                right_on="compound", validate="one_to_one")
            m = metrics(j["pIC50"], j["predicted"])
            m.update(regime=regime, seed=seed, basis="single configuration")
            per_cfg.append(m)
    per_cfg = pd.DataFrame(per_cfg)
    for regime in REGIMES:
        g = per_cfg[per_cfg.regime == regime]
        r = dict(regime=regime, seed="mean+/-std over 3 seeds",
                 basis="single configuration", n=int(g.n.iloc[0]))
        for k in ("rmse", "mae", "spearman", "kendall", "pearson", "bias"):
            r[k] = float(g[k].mean())
            r[k + "_std"] = float(g[k].std(ddof=0))
        mrows.append(r)
    # (b) the seed-averaged prediction. The scored CSV carries only the
    # headline one; the other two are reported here, in the metrics table
    # where a comparison belongs, rather than as extra columns nobody asked
    # for. They are recomputed from OUT_LONG so dropping the columns cost
    # nothing.
    seed_mean = long.pivot_table(index="compound", columns="regime",
                                 values="predicted", aggfunc="mean")
    pooled = long.groupby("compound").predicted.mean()
    for regime, series in ((HEADLINE_REGIME, seed_mean[HEADLINE_REGIME]),
                           ("random", seed_mean["random"]),
                           ("both regimes pooled", pooled)):
        p = have[LABEL_COL].map(series)
        m = metrics(have["pIC50"], p)
        m.update(regime=regime, seed="3-seed mean prediction",
                 basis="mean over seeds, from " + OUT_LONG)
        mrows.append(m)
    mt = pd.DataFrame(mrows)
    mt.to_csv(OUT_METRICS, index=False, lineterminator="\n")

    header("Results")
    print(f"  {len(have)} of {len(scored)} compounds carry a measured pIC50\n")
    cols = ["regime", "seed", "n", "rmse", "mae", "spearman", "kendall",
            "pearson", "bias"]
    print(mt[cols].to_string(index=False,
                             float_format=lambda v: f"{v:.3f}"))
    print("\n  per-configuration spread (population std over the 3 seeds):")
    for regime in REGIMES:
        g = per_cfg[per_cfg.regime == regime]
        print(f"    {regime:>8s}  RMSE {g.rmse.mean():.3f} +/- "
              f"{g.rmse.std(ddof=0):.3f}   MAE {g.mae.mean():.3f} +/- "
              f"{g.mae.std(ddof=0):.3f}   rho {g.spearman.mean():+.3f} +/- "
              f"{g.spearman.std(ddof=0):.3f}")

    n_out = int((~scored.in_domain).sum())
    print(f"\n  applicability domain: {n_out} of {len(scored)} out of domain "
          f"(maxT < {FAMILIAR_THR}), maxT {scored.maxT.min():.3f} to "
          f"{scored.maxT.max():.3f}, median {scored.maxT.median():.3f}")
    n_act = int((scored["predicted_pIC50"] >= ACT_THR).sum())
    n_true_act = int((have["pIC50"] >= ACT_THR).sum())
    print(f"  measured active (pIC50 >= {ACT_THR}): {n_true_act} of "
          f"{len(have)};  predicted active ({HEADLINE_REGIME} mean): "
          f"{n_act} of {len(scored)}")
    # Coverage is computed per configuration, from OUT_LONG, because the
    # half-width is a per-regime-seed quantity and averaging it first would
    # measure an interval no configuration actually produced.
    hwm = have[[LABEL_COL, "pIC50"]].merge(
        long[["compound", "regime", "seed", "predicted", "halfwidth"]],
        left_on=LABEL_COL, right_on="compound")
    cov = float((((hwm["pIC50"] >= hwm.predicted - hwm.halfwidth)
                  & (hwm["pIC50"] <= hwm.predicted + hwm.halfwidth))).mean())
    print(f"  arm 3B {HEADLINE_LEVEL:.0%} interval covers the measured value "
          f"for {cov:.1%} of the {len(hwm)} compound-regime-seed cases")

    nn_gap = float((have["pIC50"] - have.nn_pIC50).mean())
    print(f"\n  WHY THE PREDICTIONS RUN LOW. These compounds are on average "
          f"{nn_gap:+.3f} log units\n  more potent than the nearest compound "
          f"the model was trained on. Copying that\n  neighbour's activity "
          f"would already carry a bias of {-nn_gap:+.3f}; the model adds "
          f"{float((have.predicted_pIC50 - have.nn_pIC50).mean()):+.3f}\n  "
          f"of shrinkage on top. See the project notes, 2026-09-16.")

    write_report(scored, have, mt, per_cfg, cov, time.time() - t_start)
    header("Done")
    print(f"  scored CSV        -> {OUT_SCORED}")
    print(f"  per configuration -> {OUT_LONG}")
    print(f"  metrics           -> {OUT_METRICS}")
    print(f"  report            -> {OUT_MD}")
    print(f"  total wall time: {(time.time()-t_start)/60:.1f} min")


def write_report(scored, have, mt, per_cfg, cov, secs):
    hr = HEADLINE_REGIME
    L = []
    A = L.append
    A(f"# External validation: {len(scored)} recently published AXL inhibitors")
    A("")
    A(f"Scored with the **pre-modification** AXL-only ensemble: the six frozen "
      f"`phase5_gat_final_*.pt` checkpoints in `code/tam-chemberta/cache/`, "
      f"arm 3A's stored Ridge weights, no retraining and no settings change. "
      f"{len(SEEDS)} seeds x {len(REGIMES)} regimes, wall time "
      f"{secs/60:.1f} minutes.")
    A("")
    A("The model was blind to IC50, pIC50 and the activity class: the scoring "
      "frame held the label and the SMILES only, with pIC50 set to the 0.0 "
      "placeholder. The measured values were joined after every prediction "
      "was made. See the docstring of `34_external_score.py`.")
    A("")
    A(f"{len(have)} of {len(scored)} compounds carry a measured pIC50 and "
      f"enter the metrics.")
    A("")
    A("## Controls, passed before any prediction was believed")
    A("")
    A("| control | result |")
    A("|---|---|")
    A("| cached `y_full` matches the split's labels by value | pass, all 6 |")
    A("| refit XGBoost reproduces arm 3A's stored OOF predictions | pass, all 6 |")
    A("| refit Ridge reproduces arm 3A's stored blend weights | pass, all 6 |")
    A("| rebuilt graph labels match cached `y_full` | pass, all 6 |")
    A(f"| every external SMILES builds a graph | pass, {len(scored)} of {len(scored)} |")
    A("| no external compound is in the training master, by InChIKey | pass |")
    A("")
    A("## Accuracy")
    A("")
    A("| basis | regime | n | RMSE | MAE | Spearman rho | Kendall tau | Pearson r | bias |")
    A("|---|---|---|---|---|---|---|---|---|")
    for _, r in mt.iterrows():
        def f(k):
            v = r.get(k)
            sd = r.get(k + "_std")
            if pd.isna(v):
                return "-"
            if sd is not None and not pd.isna(sd):
                return "%.3f +/- %.3f" % (v, sd)
            return "%.3f" % v
        A("| %s | %s | %d | %s | %s | %s | %s | %s | %s |"
          % (r["seed"], r["regime"], int(r["n"]), f("rmse"), f("mae"),
             f("spearman"), f("kendall"), f("pearson"), f("bias")))
    A("")
    A(f"`predicted_pIC50` in `{OUT_SCORED}` is the **{hr}** regime's mean over "
      f"the three seeds, and it is the only prediction column in that file. "
      f"Scaffold-disjoint is the honest regime and an external set is by "
      f"construction unfamiliar, so quoting the random split would flatter "
      f"the model. The random regime, the pooled mean, the per-seed values "
      f"and the conformal half-widths are all above or in "
      f"`{OUT_LONG}`.")
    A("")
    A(f"### The columns in `{OUT_SCORED}`")
    A("")
    A("| column | what it is |")
    A("|---|---|")
    A(f"| `predicted_pIC50` | the prediction: {hr} regime, mean of {len(SEEDS)} seeds |")
    A("| `predicted_pIC50_sd` | population std across those seeds, i.e. seed sensitivity, NOT an error bar |")
    A("| `maxT` | Tanimoto to the most similar training compound, averaged over the 6 configurations |")
    A("| `nn_pIC50` | that neighbour's own measured pIC50 |")
    A(f"| `in_domain` | maxT >= {FAMILIAR_THR} in every configuration |")
    A("")
    A("The nine original columns are carried through unchanged.")
    A("")
    A("## Why the predictions run low")
    A("")
    nn_gap = float((have["pIC50"] - have.nn_pIC50).mean())
    model_add = float((have.predicted_pIC50 - have.nn_pIC50).mean())
    A(f"These compounds are on average **{nn_gap:+.3f} log units more potent "
      f"than the nearest compound in the master**. They are the optimized "
      f"end-products of published campaigns, and the master holds their "
      f"earlier, weaker analogues. A ligand-based model cannot see a "
      f"potency gain that is not in its training labels.")
    A("")
    A(f"- Copying the nearest neighbour's activity would already carry a bias "
      f"of {-nn_gap:+.3f}.")
    A(f"- The model adds {model_add:+.3f} of shrinkage toward the training "
      f"mean on top of that.")
    A("- The two together are the whole of the observed bias. Neither is a "
      "defect in the featurization: every compound here sits inside the "
      "training range of all six descriptors, and only 0.19% of its Morgan "
      "bits are ones the master never sets.")
    A("")
    A("## Applicability domain")
    A("")
    n_out = int((~scored.in_domain).sum())
    A(f"- **{n_out} of {len(scored)}** sit below the maxT {FAMILIAR_THR} "
      f"boundary in every configuration.")
    A(f"- maxT to the training set runs {scored.maxT.min():.3f} to "
      f"{scored.maxT.max():.3f}, median {scored.maxT.median():.3f}.")
    A(f"- **Do not read that as 'familiar'.** The model's own held-out test "
      f"compounds sit at median maxT 0.752; this set sits at the 17th "
      f"percentile of that distribution. The {FAMILIAR_THR} boundary is a "
      f"floor for the novel-compound work, not a statement that a compound "
      f"above it is as well covered as an internal test row.")
    A(f"- The arm 3B {HEADLINE_LEVEL:.0%} interval covers the measured value "
      f"for **{cov:.1%}** of compound-regime-seed cases. That interval's "
      f"guarantee is approximate and was calibrated on compounds more "
      f"familiar than these; this is the first time it has been checked "
      f"against measured activity it did not see.")
    A("")
    A("## Per configuration")
    A("")
    A("| regime | seed | RMSE | MAE | Spearman rho |")
    A("|---|---|---|---|---|")
    for _, r in per_cfg.iterrows():
        A("| %s | %d | %.3f | %.3f | %+.3f |"
          % (r.regime, int(r.seed), r.rmse, r.mae, r.spearman))
    A("")
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
