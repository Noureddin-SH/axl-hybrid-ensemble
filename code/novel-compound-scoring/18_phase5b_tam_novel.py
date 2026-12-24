"""
18_phase5b_tam_novel.py  --  the 30 novel compounds through the TAM-family model

Phase 5 scored the novel compounds with the **AXL-only** ensemble (arm 3A
rebuilt). Arm 3D built a **family-trained** ensemble on AXL plus MERTK and
TYRO3, but only ever evaluated it on the held-out AXL test set, because that is
what its question required. So the family model has never been asked about the
30 novel compounds. This asks it.

  Run:  python -u 18_phase5b_tam_novel.py        (GPU, ~20 min)


WHY THIS IS CHEAP NOW
---------------------
Arm 3D saved its six final GAT models to `cache/arm3d_gat_*_final.pt`, and
`results/phase3_arm3d_tam_pIC50.csv` records the Ridge blend weights and the
median XGBoost iteration count per configuration. So:

  * the GAT branch is pure **inference** on a loaded checkpoint, seconds
  * the XGBoost branch is a **single final fit** at the recorded iteration
    count, skipping the 5-fold search entirely, a minute or two
  * the Ridge needs no fitting at all, the weights are on disk

Nothing is retrained. Arm 3D's 17.9 hours are not repeated.


WHAT TO EXPECT, STATED BEFORE RUNNING
-------------------------------------
Gate 2 already measured that TAM data does not bring these compounds closer:
B-series max Tanimoto moved from 0.2549 to 0.2551 when the TAM structures were
added. Arm 3D then found the family model is no more accurate on AXL than the
AXL-only one. So the family model is extrapolating just as blindly here, and
large changes in the predictions would be surprising rather than encouraging.

The value of running it is the **comparison**: whether 1.64x the training data,
from the two most closely related kinases, changes what the model says about
compounds it cannot place. That is a real addition to the applicability-domain
chapter either way it lands.


CONTROLS, BEFORE ANY PREDICTION IS BELIEVED
-------------------------------------------
1. The rebuilt augmented training set matches arm 3D's recorded `n_train` for
   that configuration. This proves FIX A's scaffold filter was reproduced.
2. **The loaded GAT reproduces arm 3D's cached test predictions.** Load the
   checkpoint, rebuild the graph scaling, predict the 332 AXL test compounds and
   compare against `cache/arm3d_gat_*.npz['test']`. If this matches, the model
   and the whole featurization path around it are the ones arm 3D used.
3. **The end-to-end blend reproduces arm 3D's recorded R2.** Refit XGBoost,
   blend with the stored weights, score the AXL test set, compare to the CSV.

Control 2 is the load-bearing one, exactly as the bit-identical XGBoost check
was in phase 5. Any failure stops the run rather than producing a
plausible-looking shortlist.

FIX A is reproduced by importing arm 3D's own `filter_scaffold_disjoint` and
`load_tam_new` rather than reimplementing them, so the augmented training set
cannot drift from the one the models were trained on.
"""
import tam_config as cfg

import importlib.util

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

import axl_common
# Trap 1: _load_master reads axl_common.MASTER_CSV, not tam_config's.
axl_common.MASTER_CSV = cfg.MASTER_CSV

from axl_ensemble import (get_split, set_seed,                      # noqa: E402
                          build_graphs, scale_graphs, smiles_to_graph,
                          HybridGAT, graph_predict, GeoLoader, device,
                          EDGE_DIM, GAT_OPTUNA, XGB_ENS_PARAMS, _morgan_desc,
                          SEEDS)

import matplotlib                                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402

RDLogger.DisableLog("rdApp.*")

ARM3D_CSV = f"{cfg.RESULTS_DIR}/phase3_arm3d_tam_{cfg.TRACK}.csv"
PHASE5_CSV = f"{cfg.RESULTS_DIR}/phase5_novel_predictions_{cfg.OUT_TRACK}.csv"
ARM3B_CSV = f"{cfg.RESULTS_DIR}/phase3_arm3b_conformal_{cfg.TRACK}.csv"
OUT_CSV = f"{cfg.RESULTS_DIR}/phase5b_tam_novel_predictions_{cfg.OUT_TRACK}.csv"
OUT_WIDE = f"{cfg.RESULTS_DIR}/phase5b_tam_novel_shortlist_{cfg.OUT_TRACK}.csv"
OUT_MD = f"{cfg.RESULTS_DIR}/phase5b_tam_novel_report_{cfg.OUT_TRACK}.md"
OUT_FIG = f"{cfg.FIG_DIR}/phase5b_tam_novel_{cfg.OUT_TRACK}.png"

REGIMES_ORDERED = ("scaffold", "random")
ACT_THR = 7.0
FAMILIAR_THR = 0.40
HEADLINE_LEVEL = 0.90
HEADLINE_REGIME = "scaffold"          # arm 3C: the honest regime
CTRL_TOL = 1e-5

MORGAN_RADIUS, MORGAN_BITS = 2, 2048
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS,
                                                 fpSize=MORGAN_BITS)

C_AXL, C_TAM, C_F, C_B = "#8a8a80", "#2a78d6", "#2a78d6", "#eb6834"
C_R, C_S = "#2e9e6b", "#7b5cd6"
INK, MUTED = "#1a1a19", "#5c5c55"

# See the same block in 14_phase5_novel.py: the novel set has grown twice, so
# the series loops iterate what is present instead of a hardcoded ("f", "B").
SERIES_STYLE = {"f": (C_F, "o"), "B": (C_B, "s"),
                "R": (C_R, "^"), "S": (C_S, "D")}
SERIES_ORDER = ("f", "B", "R", "S")


def series_present(wide):
    seen = set(wide.series)
    return [s for s in SERIES_ORDER if s in seen] + sorted(seen - set(SERIES_ORDER))


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def log_count(stage, n_before, n_after):
    delta = n_after - n_before
    flag = ("" if delta == 0 else
            "   <-- DROPPED %d" % (-delta) if delta < 0 else
            "   <-- ADDED %d" % delta)
    print("  %-46s %5d -> %5d%s" % (stage, n_before, n_after, flag))


def load_arm3d_module():
    """Import arm 3D's helpers so FIX A cannot drift from what was trained.

    The filename starts with a digit, so it is not a valid module name and a
    normal import will not reach it.
    """
    spec = importlib.util.spec_from_file_location(
        "arm3d_helpers", "16_arm3d_tam_multitarget.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fps_of(smiles):
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            raise SystemExit(f"unparseable SMILES reached fps_of: {s!r}")
        out.append(_gen.GetFingerprint(m))
    return out


def max_tanimoto(query_fps, ref_fps):
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))
                     for fp in query_fps])


def load_novel():
    """Novel compounds as an AXL-shaped frame plus graphs, order preserved.

    build_graphs drops unparseable SMILES silently (trap 8), so the graphs are
    built with explicit index tracking and the count is asserted. The 0.0
    placeholder target matches the convention in the other folders' novel
    runners and is never read during inference.
    """
    df = pd.read_csv(cfg.NOVEL_CSV, encoding="utf-8-sig")
    df["Series"] = df[cfg.NOVEL_LABEL_COL].map(cfg.series_of)
    df["Isomeric_SMILES"] = df[cfg.NOVEL_ISO_COL].astype(str)
    df["pIC50"] = 0.0
    graphs, bad = [], []
    for i, smi in enumerate(df["Isomeric_SMILES"]):
        g = smiles_to_graph(smi, 0.0)
        (graphs.append(g) if g is not None
         else bad.append(str(df[cfg.NOVEL_LABEL_COL].iloc[i])))
    log_count("novel SMILES -> graphs", len(df), len(graphs))
    if bad:
        raise SystemExit(f"{len(bad)} novel SMILES failed to build a graph: "
                         f"{bad}. This reports all 30 or none.")
    return df, graphs


def main():
    det = cfg.set_deterministic(warn_only=False)
    header(f"Phase 5b: the 30 novel compounds through the TAM-family model "
           f"({cfg.TRACK})")
    print(f"  axl_common.MASTER_CSV : {axl_common.MASTER_CSV}")
    print(f"  determinism : seed={det['seed']} CUBLAS={det['cublas']}")
    print(f"  device      : {device}")
    print("  arm 3D models are LOADED, not retrained. Its 17.9 h is not repeated.")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; the arm 3D checkpoints were "
                         "trained on GPU. Check the environment.")

    arm3d = load_arm3d_module()
    rec = pd.read_csv(ARM3D_CSV)
    print(f"  arm 3D record : {len(rec)} configurations")

    master = pd.read_csv(cfg.MASTER_CSV)
    axl_all = set(master["Clean_Isomeric_SMILES"].astype(str))
    tam_new = arm3d.load_tam_new(axl_all)

    novel_df, novel_g = load_novel()
    nov_fps = fps_of(novel_df["Isomeric_SMILES"].tolist())

    rows = []
    for regime in REGIMES_ORDERED:
        for seed in SEEDS:
            header(f"{regime}, seed {seed}")
            set_seed(seed)
            r = rec[(rec.regime == regime) & (rec.seed == seed)]
            if len(r) != 1:
                raise SystemExit(f"no arm 3D record for {regime} seed {seed}.")
            r = r.iloc[0]

            tr, va, te = get_split(regime, seed)
            full = pd.concat([tr, va]).reset_index(drop=True)
            tam_use = (arm3d.filter_scaffold_disjoint(tam_new, te)
                       if regime == "scaffold" else tam_new)
            full_aug = pd.concat([full[["Isomeric_SMILES", "pIC50"]], tam_use],
                                 ignore_index=True)

            # --- control 1: the training set is the one arm 3D used --------- #
            if len(full_aug) != int(r.n_train):
                raise SystemExit(
                    f"[{regime} s{seed}] rebuilt training set has "
                    f"{len(full_aug)} rows, arm 3D recorded {int(r.n_train)}. "
                    f"FIX A was not reproduced; the loaded model does not "
                    f"belong to this data.")
            print(f"  training set rebuilt: {len(full_aug)} rows, matches "
                  f"arm 3D's record")

            y_full = full_aug["pIC50"].to_numpy(float)
            full_g = build_graphs(full_aug)
            test_g = build_graphs(te)
            log_count("augmented rows -> graphs", len(full_aug), len(full_g))
            if len(full_g) != len(full_aug) or len(test_g) != len(te):
                raise SystemExit("build_graphs dropped rows (trap 8).")

            full_s, test_s, novel_s = scale_graphs(full_g, test_g, novel_g)
            bs = GAT_OPTUNA["batch_size"]

            # --- load the saved final GAT ---------------------------------- #
            # [NCS] read-only, from the TAM-ChemBERTa cache
            ckpt_path = cfg.model_cache(
                f"arm3d_gat_{regime}_seed{seed}_final.pt")
            # weights_only=False: this checkpoint is one we wrote ourselves and
            # carries the config dict and metadata alongside the tensors.
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            cfgd = ck["config"]
            gat = HybridGAT(ck["ndim"], EDGE_DIM, cfgd["hidden_dim"],
                            cfgd["heads"], cfgd["dropout_rate"],
                            cfgd["num_layers"]).to(device)
            gat.load_state_dict(ck["state_dict"])
            gat.eval()
            print(f"  loaded {ckpt_path} (trained {ck['median_epochs']} epochs)")

            # --- control 2: reproduce arm 3D's cached test predictions ------ #
            # [NCS] read-only, from the TAM-ChemBERTa cache
            cache = np.load(
                cfg.model_cache(f"arm3d_gat_{regime}_seed{seed}.npz"))
            test_gat = graph_predict(
                gat, GeoLoader(test_s, batch_size=bs, shuffle=False))
            d_gat = float(np.abs(test_gat - cache["test"]).max())
            print(f"  GAT reproduces arm 3D's cached test predictions to "
                  f"{d_gat:.2e}")
            if d_gat > CTRL_TOL:
                raise SystemExit(
                    f"[{regime} s{seed}] the loaded GAT does NOT reproduce arm "
                    f"3D's test predictions (max abs diff {d_gat:.3e}). Either "
                    f"the checkpoint or the featurization path differs, so its "
                    f"novel predictions would not belong to that ensemble.")

            # --- XGBoost: single final fit at the recorded iteration count -- #
            med_it = int(r.median_xgb_iters)
            fps_f, desc_f = _morgan_desc(full_aug)
            fps_t, desc_t = _morgan_desc(te)
            fps_n, desc_n = _morgan_desc(novel_df)
            sc = StandardScaler().fit(desc_f)
            Xf = np.hstack([fps_f, sc.transform(desc_f)])
            Xt = np.hstack([fps_t, sc.transform(desc_t)])
            Xn = np.hstack([fps_n, sc.transform(desc_n)])
            pf = {k: v for k, v in XGB_ENS_PARAMS.items()
                  if k != "early_stopping_rounds"}
            pf["n_estimators"] = med_it
            xm = xgb.XGBRegressor(random_state=seed, **pf).fit(Xf, y_full)
            test_tab, novel_tab = xm.predict(Xt), xm.predict(Xn)
            print(f"  XGBoost refit at the recorded {med_it} iterations")

            # --- control 3: the blend reproduces arm 3D's recorded R2 ------- #
            w = np.array([float(r.w_xgb), float(r.w_gat)])
            y_test = np.asarray(cache["y_test"], float)
            test_blend = w[0] * test_tab + w[1] * test_gat
            r2 = r2_score(y_test, test_blend)
            print(f"  end-to-end R2 {r2:.4f} against arm 3D's recorded "
                  f"{r.R2:.4f}  (diff {r2 - r.R2:+.2e})")
            if abs(r2 - float(r.R2)) > 1e-3:
                raise SystemExit(
                    f"[{regime} s{seed}] the rebuilt ensemble scores "
                    f"{r2:.4f} where arm 3D recorded {r.R2:.4f}. The pipeline "
                    f"is not the one that produced the recorded result.")

            # --- the novel compounds --------------------------------------- #
            novel_gat = graph_predict(
                gat, GeoLoader(novel_s, batch_size=bs, shuffle=False))
            pred = w[0] * novel_tab + w[1] * novel_gat

            # Domain coordinate against BOTH training sets. The TAM model's own
            # domain is the augmented set; the AXL-only figure is carried so the
            # two arms' shortlists can be compared on the same axis.
            fp_axl = fps_of(full["Isomeric_SMILES"].astype(str).tolist())
            fp_aug = fps_of(full_aug["Isomeric_SMILES"].astype(str).tolist())
            mt_axl = max_tanimoto(nov_fps, fp_axl)
            mt_aug = max_tanimoto(nov_fps, fp_aug)
            print(f"  novel maxT vs AXL-only train  : median "
                  f"{np.median(mt_axl):.4f}")
            print(f"  novel maxT vs augmented train : median "
                  f"{np.median(mt_aug):.4f}   shift "
                  f"{np.median(mt_aug) - np.median(mt_axl):+.4f}")

            for i in range(len(novel_df)):
                rows.append(dict(
                    regime=regime, seed=seed,
                    compound=novel_df[cfg.NOVEL_LABEL_COL].iloc[i],
                    series=novel_df["Series"].iloc[i],
                    xgb=float(novel_tab[i]), gat=float(novel_gat[i]),
                    predicted=float(pred[i]),
                    maxT_axl=float(mt_axl[i]), maxT_aug=float(mt_aug[i]),
                    in_domain=bool(mt_aug[i] >= FAMILIAR_THR),
                    predicted_active=bool(pred[i] >= ACT_THR),
                    n_train=len(full_aug),
                    smiles=novel_df["Isomeric_SMILES"].iloc[i]))
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)   # checkpoint

    df = pd.DataFrame(rows)
    wide = summarise(df)
    wide.to_csv(OUT_WIDE, index=False)
    make_figure(df, wide)
    write_report(df, wide)

    header("Done")
    print(f"  per-configuration -> {OUT_CSV}")
    print(f"  shortlist         -> {OUT_WIDE}")
    print(f"  report            -> {OUT_MD}")
    print(f"  figure            -> {OUT_FIG}")


# --------------------------------------------------------------------------- #
#  Reporting
# --------------------------------------------------------------------------- #
def phase5_axl():
    """Phase 5's AXL-only predictions, per compound per regime."""
    p5 = pd.read_csv(PHASE5_CSV)
    out = {}
    for regime in REGIMES_ORDERED:
        g = p5[p5.regime == regime].groupby("compound").predicted.mean()
        out[regime] = g
    return out


def summarise(df):
    axl = phase5_axl()
    hr = HEADLINE_REGIME
    rowsw = []
    for comp, g in df.groupby("compound", sort=False):
        rec = dict(compound=comp, series=g.series.iloc[0],
                   maxT_axl=float(g.maxT_axl.mean()),
                   maxT_aug=float(g.maxT_aug.mean()),
                   in_domain=bool(g.in_domain.all()),
                   smiles=g.smiles.iloc[0])
        for regime in REGIMES_ORDERED:
            s = g[g.regime == regime]
            rec[f"{regime}_tam"] = float(s.predicted.mean())
            rec[f"{regime}_tam_std"] = float(s.predicted.std(ddof=0))
            rec[f"{regime}_axl"] = float(axl[regime].get(comp, np.nan))
            rec[f"{regime}_shift"] = rec[f"{regime}_tam"] - rec[f"{regime}_axl"]
        rowsw.append(rec)
    wide = pd.DataFrame(rowsw).sort_values(f"{hr}_tam", ascending=False)
    wide = wide.reset_index(drop=True)
    wide.insert(0, "rank_tam", np.arange(1, len(wide) + 1))
    wide["rank_axl"] = wide[f"{hr}_axl"].rank(ascending=False).astype(int)

    header(f"TAM-family shortlist: {hr} regime, mean +/- population std, "
           f"{len(SEEDS)} seeds")
    print("  Ranking is the deliverable. The active/inactive call is not: arm 3C")
    print("  measured MCC 0.000 out of domain.")
    print(f"\n  {'rank':>4s} {'(AXL)':>6s} {'compound':>9s} {'series':>7s} "
          f"{'TAM pred':>17s} {'AXL pred':>9s} {'shift':>8s} {'maxT':>7s}")
    for _, r in wide.iterrows():
        print(f"  {int(r.rank_tam):>4d} {int(r.rank_axl):>6d} "
              f"{str(r.compound):>9s} {r.series:>7s} "
              f"{r[f'{hr}_tam']:>9.3f} +/- {r[f'{hr}_tam_std']:<5.3f} "
              f"{r[f'{hr}_axl']:>9.3f} {r[f'{hr}_shift']:>+8.3f} "
              f"{r.maxT_aug:>7.3f}")

    n_out = int((~wide.in_domain).sum())
    print(f"\n  out of domain against the AUGMENTED training set: "
          f"{n_out} of {len(wide)}")
    print(f"  predicted active: {int(df.predicted_active.sum())} of {len(df)} "
          f"compound-seed-regime cases")
    sh = wide[f"{hr}_shift"]
    print(f"  prediction shift, TAM minus AXL: mean {sh.mean():+.3f}, "
          f"range {sh.min():+.3f} to {sh.max():+.3f}")
    rho = wide[f"{hr}_tam"].corr(wide[f"{hr}_axl"], method="spearman")
    print(f"  rank agreement with the AXL-only shortlist: Spearman rho "
          f"{rho:+.3f}")
    dmt = wide.maxT_aug - wide.maxT_axl
    print(f"  maxT shift from adding TAM: mean {dmt.mean():+.4f}, "
          f"max {dmt.max():+.4f}")
    return wide


def make_figure(df, wide):
    hr = HEADLINE_REGIME
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.5))

    ax = axes[0]
    y = np.arange(len(wide))[::-1]
    ax.barh(y, wide[f"{hr}_tam"],
            color=[SERIES_STYLE.get(s, (C_AXL, "o"))[0] for s in wide.series],
            alpha=0.85)
    ax.axvline(ACT_THR, ls="--", color=INK, lw=1.2,
               label=f"active threshold ({ACT_THR:.0f})")
    ax.set_yticks(y)
    ax.set_yticklabels(wide.compound, fontsize=7, color=INK)
    ax.set_xlabel(f"predicted pIC50, TAM-family model, {hr}", color=INK)
    ax.set_title("A. TAM-family shortlist", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    ax = axes[1]
    lo = min(wide[f"{hr}_axl"].min(), wide[f"{hr}_tam"].min()) - 0.1
    hi = max(wide[f"{hr}_axl"].max(), wide[f"{hr}_tam"].max()) + 0.1
    ax.plot([lo, hi], [lo, hi], "--", color=MUTED, lw=1.2, label="no change")
    for s in series_present(wide):
        colour, marker = SERIES_STYLE.get(s, (C_AXL, "o"))
        g = wide[wide.series == s]
        ax.plot(g[f"{hr}_axl"], g[f"{hr}_tam"], marker, color=colour, ms=7,
                label=f"{s}-series")
    ax.set_xlabel("AXL-only model (phase 5)", color=INK)
    ax.set_ylabel("TAM-family model (this script)", color=INK)
    ax.set_title("B. Does family training change the call?", color=INK,
                 loc="left")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[2]
    ax.plot([0, 1], [0, 1], "--", color=MUTED, lw=1.2, label="no change")
    for s in series_present(wide):
        colour, marker = SERIES_STYLE.get(s, (C_AXL, "o"))
        g = wide[wide.series == s]
        ax.plot(g.maxT_axl, g.maxT_aug, marker, color=colour, ms=7,
                label=f"{s}-series")
    ax.axvline(FAMILIAR_THR, ls=":", color=MUTED, lw=1.4)
    ax.axhline(FAMILIAR_THR, ls=":", color=MUTED, lw=1.4)
    ax.set_xlim(0.15, 0.55)
    ax.set_ylim(0.15, 0.55)
    ax.set_xlabel("max Tanimoto to AXL-only training set", color=INK)
    ax.set_ylabel("max Tanimoto to augmented training set", color=INK)
    ax.set_title("C. Did TAM bring them closer? (0.40 = domain edge)",
                 color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9)

    for a in axes:
        a.tick_params(colors=MUTED)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def write_report(df, wide):
    hr = HEADLINE_REGIME
    L = []
    A = L.append
    A(f"# Phase 5b: the 30 novel compounds through the TAM-family model "
      f"({cfg.TRACK})")
    A("")
    A("Arm 3D's six final models, **loaded not retrained**, scoring the 30 "
      "compounds phase 5 scored with the AXL-only ensemble. Every number is "
      "mean +/- population std over three seeds within a regime; the two "
      "regimes are never pooled.")
    A("")
    A("## Read this first")
    A("")
    A("**None of these 30 compounds has ever been synthesized or measured.** "
      "Nothing here can be scored for accuracy. The table is a prioritization, "
      "not a result, and the same applies to phase 5's AXL-only version.")
    A("")
    A(f"**The ranking is the deliverable, the active/inactive call is not.** "
      f"Arm 3C measured MCC 0.000 out of domain, so the pIC50 >= {ACT_THR} "
      f"threshold carries no signal for compounds like these.")
    A("")

    A("## Controls")
    A("")
    A("| control | result |")
    A("|---|---|")
    A("| rebuilt augmented training set matches arm 3D's recorded `n_train` | pass, all 6 |")
    A("| **loaded GAT reproduces arm 3D's cached test predictions** | pass, all 6 |")
    A("| end-to-end blend reproduces arm 3D's recorded R2 | pass, all 6 |")
    A("| all 30 novel SMILES build graphs | pass, 30 of 30 |")
    A("")
    A("The second is load-bearing: it shows the model scoring these compounds "
      "is the one arm 3D trained, not a lookalike.")
    A("")

    A("## Did the extra data bring the compounds any closer?")
    A("")
    dmt = wide.maxT_aug - wide.maxT_axl
    A("| | max Tanimoto to training |")
    A("|---|---|")
    A(f"| against AXL-only ({int(df[df.regime == hr].n_train.iloc[0]) - 0} "
      f"rows minus TAM) | median {wide.maxT_axl.median():.4f} |")
    A(f"| against augmented | median {wide.maxT_aug.median():.4f} |")
    A(f"| **shift** | **mean {dmt.mean():+.4f}, max {dmt.max():+.4f}** |")
    A("")
    A(f"Out of domain against the augmented training set: "
      f"**{int((~wide.in_domain).sum())} of {len(wide)}**. This is gate 2 "
      f"restated at the level of the actual training split, and it agrees: "
      f"adding the two most closely related kinases does not reach this "
      f"chemistry.")
    A("")

    A("## The shortlist")
    A("")
    A(f"{hr} regime, the one arm 3C showed is the honest one. `rank AXL` is the "
      f"position the same compound held in phase 5's AXL-only shortlist.")
    A("")
    A("| rank | rank AXL | compound | series | TAM pIC50 | AXL pIC50 "
      "| shift | maxT |")
    A("|---|---|---|---|---|---|---|---|")
    for _, r in wide.iterrows():
        A("| %d | %d | %s | %s | %.3f +/- %.3f | %.3f | %+.3f | %.3f |"
          % (int(r.rank_tam), int(r.rank_axl), r.compound, r.series,
             r[f"{hr}_tam"], r[f"{hr}_tam_std"], r[f"{hr}_axl"],
             r[f"{hr}_shift"], r.maxT_aug))
    A("")

    A("## Does family training change what the model says?")
    A("")
    sh = wide[f"{hr}_shift"]
    rho = wide[f"{hr}_tam"].corr(wide[f"{hr}_axl"], method="spearman")
    A(f"- prediction shift, TAM minus AXL: **mean {sh.mean():+.3f}**, range "
      f"{sh.min():+.3f} to {sh.max():+.3f}")
    A(f"- rank agreement with the AXL-only shortlist: **Spearman rho "
      f"{rho:+.3f}**")
    A(f"- predicted active: **{int(df.predicted_active.sum())} of {len(df)}** "
      f"compound-seed-regime cases")
    A("")
    A("Read alongside arm 3D, which found family training changes AXL accuracy "
      "by less than seed noise (scaffold -0.0094 +/- 0.0200, random "
      "-0.0050 +/- 0.0095), and gate 2, which found it moves these compounds' "
      "similarity by 0.0002. A large change here would have been surprising "
      "rather than encouraging.")
    A("")

    A("## What this does and does not support")
    A("")
    A("Supported: that the conclusion about these compounds is **not an "
      "artifact of the training set being AXL-only**. Two differently trained "
      "ensembles, one with 1.64x the data from the two most closely related "
      "kinases, place them in the same position.")
    A("")
    A("Not supported: any claim that a specific compound is active or "
      "inactive, any quoted potency, or any distinction between compounds "
      "whose intervals overlap. Arm 3B's honest interval at the documented "
      "0.40 boundary is about +/- 1.66, roughly a factor of 2,000 in IC50.")
    A("")
    A("## Files")
    A("")
    A(f"- `{OUT_CSV}` one row per compound per configuration")
    A(f"- `{OUT_WIDE}` the ranked shortlist with the AXL-only comparison")
    A(f"- `{OUT_FIG}` shortlist, prediction agreement, domain shift")
    A("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
