"""
05_e1_shap_provenance.py  --  explainability arm E1: establish the SHAP
                              baseline's provenance, reproduce it, and decode it

E1 in the project notes,
and the prerequisite the other arms are measured against.

WHY E1 IS A PREREQUISITE, NOT HOUSEKEEPING
------------------------------------------
The paper will restate the paper's finding that global descriptors dominate
the SHAP ranking. That finding is load-bearing twice over: it is the reason
ablation arm 6 exists, and it is half of the argument that the model's dominant
signal is molecular bulk. A load-bearing finding whose configuration nobody can
name is not usable.

WHAT THIS SCRIPT SETTLES
------------------------
1. PROVENANCE. Two SHAP artefact sets exist in the repo and they disagree:

     code/SHAP/                  MolWt 0.2274, Bit 1342 0.1658
                                 `shap.TreeExplainer`, 8,768-byte script
     code/training/figures/      MolWt 0.2250, Bit 1342 0.1633
                                 native `pred_contribs`, 11,064-byte script

   The submitted paper quotes 0.225 and 0.163 (`main_short_2.tex`, the
   "Chemical Explainability (SHAP) Extraction" subsection), so the published
   figure is the `code/training/` one. We confirmed that
   `code/SHAP.zip` is the April paper-proposal version and is not in the
   conference paper. This script asserts the match rather than asserting the
   conclusion: every number the paper quotes is checked against the recorded
   CSV, and a mismatch stops the run.

   Configuration, read from the script that produced it: hero ensemble, RANDOM
   split, SEED 42, SHAP on the XGBoost branch over the TEST split, GAT column
   read from `code/training/cache/gat_ensemble_random_seed42.npz`, no GAT
   training. Valid because the Ridge meta-model is linear with no intercept, so
   the ensemble's attribution through the fingerprint/descriptor pathway is the
   XGBoost-branch attribution scaled by the XGBoost meta-weight.

2. REPRODUCTION. The recipe is re-run here, in this folder, from the same
   locked master and the same cached GAT column, and the reproduced mean|SHAP|
   is compared against the recorded CSV feature by feature.

   `code/training/` IS FROZEN AND IS NOT RUN. Running its own script there
   would overwrite the published `figures/shap_*.png` and `shap_top_features.csv`,
   which is exactly the correspondence between code and results that
   the project notes protects. Everything here is written to this folder.

3. DECODING. The ranking is joined to the bit-to-substructure table from plan
   item 1.4, so the top features read as chemistry rather than bit indices,
   each with the dominance share that says how far the name can be trusted.
   This is plan item 3.1.

  Run:  cd code/important-improvements && python -u 05_e1_shap_provenance.py
        (CPU, a few minutes; no torch, no GPU, no GAT training)

Outputs (results/ and figures/):
  e1_shap_provenance_pIC50.md        the provenance note, the audit, the verdict
  e1_shap_reproduced_pIC50.csv       the reproduced 2,054-feature ranking
  e1_shap_recorded_vs_repro_pIC50.csv  per-feature comparison against the paper
  e1_shap_top_decoded_pIC50.csv/.md  the top features as named substructures
  figures/e1_shap_global.png, e1_shap_bar.png
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

import tam_config as C
import axl_common
from axl_common import (get_split, featurize_tabular, compute_metrics, set_seed,
                        MORGAN_BITS, DESC_NAMES)

# Trap 1: MASTER_CSV must be set ON THE MODULE, not as a local name here.
axl_common.MASTER_CSV = C.MASTER_CSV

REGIME, SEED, N_SPLITS = "random", 42, 5

# COPIED VERBATIM from `code/training/run_shap_ensemble.py`, which copied it
# verbatim from `axl_ensemble.XGB_ENS_PARAMS`. Inlined there to avoid importing
# torch; inlined here so this reproduction is pinned to what the paper ran
# rather than to whatever this folder's axl_ensemble says today.
XGB_ENS_PARAMS = dict(
    n_estimators=2000, learning_rate=0.016, max_depth=10,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
    reg_alpha=8.65e-07, reg_lambda=5.7894430850925405, gamma=0.025,
    tree_method="hist", eval_metric="mae", early_stopping_rounds=20,
    n_jobs=-1, verbosity=0,
)

# Every number the paper's SHAP subsection states, with the tolerance implied by
# the decimals it prints. Checked against the RECORDED csv, not against this
# run: the question is which artefact the paper used, and that is answered by
# the file on disk, not by a reproduction.
PAPER_CLAIMS = [
    # (feature, quoted mean|SHAP|, quoted corr_value_vs_shap)
    ("MolWt",    0.225, 0.85),
    ("Bit 1342", 0.163, 0.97),
    ("TPSA",     0.060, None),
    ("LogP",     0.047, None),
    ("Bit 1833", None, -0.99),
    ("Bit 865",  None, -0.98),
    ("Bit 1852", None, -0.95),
    ("Bit 2004", None, -0.97),
]

RECORDED_CSV = os.path.join("..", "training", "figures", "shap_top_features.csv")
SUPERSEDED_CSV = os.path.join("..", "SHAP", "shap_top_features.csv")
DECODE_CSV = os.path.join(C.RESULTS_DIR, C.tracked("morgan_bit_decode.csv"))

OUT_MD = os.path.join(C.RESULTS_DIR, C.tracked("e1_shap_provenance.md"))
OUT_REPRO = os.path.join(C.RESULTS_DIR, C.tracked("e1_shap_reproduced.csv"))
OUT_CMP = os.path.join(C.RESULTS_DIR, C.tracked("e1_shap_recorded_vs_repro.csv"))
OUT_TOP = os.path.join(C.RESULTS_DIR, C.tracked("e1_shap_top_decoded.csv"))
OUT_TOP_MD = os.path.join(C.RESULTS_DIR, C.tracked("e1_shap_top_decoded.md"))
TOP_N = 30


def morgan_desc(df):
    """SMILES -> (Morgan bits [n, 2048], raw descriptors [n, 6])."""
    X, _ = featurize_tabular(df["Isomeric_SMILES"])
    return X[:, :MORGAN_BITS], X[:, MORGAN_BITS:]


def audit_provenance():
    """Check the paper's quoted numbers against both candidate artefacts."""
    print("\n--- 1. PROVENANCE AUDIT " + "-" * 53)
    rec = pd.read_csv(RECORDED_CSV).set_index("feature")
    print(f"  candidate A  {RECORDED_CSV}  ({len(rec)} features)")
    sup = None
    if os.path.exists(SUPERSEDED_CSV):
        sup = pd.read_csv(SUPERSEDED_CSV).set_index("feature")
        print(f"  candidate B  {SUPERSEDED_CSV}  ({len(sup)} features)")
    else:
        print(f"  candidate B  {SUPERSEDED_CSV}  not present, skipped")

    lines = []
    ok_rec = ok_sup = 0
    for feat, mshap, rshap in PAPER_CLAIMS:
        row = {"feature": feat, "paper_mean_abs_shap": mshap,
               "paper_corr_value_vs_shap": rshap}
        for tag, src in (("recorded", rec), ("superseded", sup)):
            if src is None or feat not in src.index:
                row[f"{tag}_mean_abs_shap"] = np.nan
                row[f"{tag}_match"] = False
                continue
            m = float(src.loc[feat, "mean_abs_shap"])
            r = float(src.loc[feat, "corr_value_vs_shap"])
            row[f"{tag}_mean_abs_shap"] = m
            row[f"{tag}_corr_value_vs_shap"] = r
            # The paper prints 3 decimals for mean|SHAP| and 2 for r, and says
            # "r approx -0.95 to -0.99" for the penalized bits, so the tolerance
            # is half a unit in the last printed place.
            hit = True
            if mshap is not None:
                hit &= abs(m - mshap) <= 0.0005
            if rshap is not None:
                hit &= abs(r - rshap) <= 0.005
            row[f"{tag}_match"] = bool(hit)
        ok_rec += bool(row.get("recorded_match"))
        ok_sup += bool(row.get("superseded_match"))
        lines.append(row)
        print(f"    {feat:10s} paper "
              f"{'--' if mshap is None else f'{mshap:.3f}':>6s} "
              f"{'--' if rshap is None else f'{rshap:+.2f}':>6s}"
              f"   recorded {'MATCH  ' if row.get('recorded_match') else 'differs'}"
              f"   superseded "
              f"{'MATCH' if row.get('superseded_match') else 'differs'}")

    n = len(PAPER_CLAIMS)
    print(f"\n  paper claims matched:  recorded {ok_rec}/{n}   "
          f"superseded {ok_sup}/{n}")
    assert ok_rec == n, (
        f"only {ok_rec} of {n} numbers the paper quotes match {RECORDED_CSV}. "
        f"The provenance of the published SHAP figure is NOT established; stop "
        f"and resolve it before any arm reports a delta against it.")
    assert ok_sup < n, (
        f"{SUPERSEDED_CSV} ALSO matches every paper claim, so the two artefacts "
        f"cannot be told apart by the paper's numbers. Resolve by another route "
        f"before concluding which produced the figure.")
    print(f"  VERDICT: the published figure is {RECORDED_CSV}.")
    return rec, pd.DataFrame(lines)


def reproduce():
    """Re-run the published recipe here, reading the published GAT cache."""
    print("\n--- 2. REPRODUCTION " + "-" * 57)
    set_seed(SEED)
    tr, va, te = get_split(REGIME, SEED)
    full = pd.concat([tr, va]).reset_index(drop=True)
    C.log_count(f"[{REGIME} s{SEED}] train+val pool", len(tr) + len(va), len(full))
    y_full = full["pIC50"].values.astype(float)
    y_test = te["pIC50"].values.astype(float)

    cache = C.published_cache(f"gat_ensemble_{REGIME}_seed{SEED}.npz")
    d = np.load(cache)
    oof_gat, test_gat = d["oof"], d["test"]
    print(f"  GAT branch read from {cache} (read-only, nothing retrained)")

    # The label check from trap 8, and the reason this reproduction is a
    # reproduction: if the cached GAT column describes other compounds, the
    # reconstructed blend is not the published one. Lengths first, because
    # np.allclose on mismatched shapes raises a broadcast error instead.
    assert len(d["y_full"]) == len(y_full) and len(d["y_test"]) == len(y_test), (
        f"cached GAT column has {len(d['y_full'])}/{len(d['y_test'])} rows "
        f"against this partition's {len(y_full)}/{len(y_test)}")
    assert np.allclose(d["y_full"], y_full, atol=1e-4), (
        f"cached GAT train+val labels do not match this partition; "
        f"'{cache}' was built from different data")
    assert np.allclose(d["y_test"], y_test, atol=1e-4), (
        f"cached GAT test labels do not match this partition")
    print("  label check: cached GAT predictions align with this partition")

    fps_f, desc_f = morgan_desc(full)
    fps_t, desc_t = morgan_desc(te)

    oof_xgb, best_iters = np.zeros(len(y_full)), []
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for k, (tri, vli) in enumerate(kf.split(np.arange(len(y_full))), 1):
        sc = StandardScaler().fit(desc_f[tri])          # per-fold, train rows only
        Xtr = np.hstack([fps_f[tri], sc.transform(desc_f[tri])])
        Xvl = np.hstack([fps_f[vli], sc.transform(desc_f[vli])])
        m = xgb.XGBRegressor(random_state=SEED, **XGB_ENS_PARAMS)
        m.fit(Xtr, y_full[tri], eval_set=[(Xvl, y_full[vli])], verbose=False)
        oof_xgb[vli] = m.predict(Xvl)
        best_iters.append(m.best_iteration)
        print(f"    [XGB OOF] fold {k}/{N_SPLITS} best_iter={m.best_iteration}")

    med = int(np.median(best_iters))
    sc_full = StandardScaler().fit(desc_f)
    Xf = np.hstack([fps_f, sc_full.transform(desc_f)])
    Xt = np.hstack([fps_t, sc_full.transform(desc_t)])
    pf = {k: v for k, v in XGB_ENS_PARAMS.items() if k != "early_stopping_rounds"}
    pf["n_estimators"] = med
    final_xgb = xgb.XGBRegressor(random_state=SEED, **pf).fit(Xf, y_full)
    test_xgb = final_xgb.predict(Xt)

    meta = Ridge(alpha=1.0, fit_intercept=False).fit(
        np.column_stack([oof_xgb, oof_gat]), y_full)
    w_xgb, w_gat = float(meta.coef_[0]), float(meta.coef_[1])
    ens = compute_metrics(y_test, meta.predict(np.column_stack([test_xgb, test_gat])))
    xm = compute_metrics(y_test, test_xgb)
    print(f"\n  meta weights : XGBoost={w_xgb:.3f}  GAT={w_gat:.3f}")
    print(f"  ENSEMBLE     : R2={ens['R2']:.4f}  RMSE={ens['RMSE']:.4f}  "
          f"AUC={ens['ROC_AUC']:.3f}  ClassAcc={ens['Class_Acc']:.1f}%")
    print(f"  XGB branch   : R2={xm['R2']:.4f}  AUC={xm['ROC_AUC']:.3f}")

    # Exact TreeSHAP via XGBoost's native pred_contribs, the same route the
    # published script took. The last column is the bias term.
    print("\n  exact TreeSHAP on the XGBoost branch (native pred_contribs)...")
    contribs = final_xgb.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)
    sv = np.asarray(contribs)[:, :-1]

    names = [f"Bit {i}" for i in range(MORGAN_BITS)] + list(DESC_NAMES)
    mean_abs = np.abs(sv).mean(axis=0)
    rows = []
    for j in np.argsort(mean_abs)[::-1]:
        fval = Xt[:, j]
        r_pred = pearsonr(fval, test_xgb)[0] if np.std(fval) > 0 else np.nan
        r_shap = (pearsonr(fval, sv[:, j])[0]
                  if np.std(fval) > 0 and np.std(sv[:, j]) > 0 else np.nan)
        rows.append(dict(feature=names[j],
                         mean_abs_shap=round(float(mean_abs[j]), 4),
                         corr_value_vs_pred=round(float(r_pred), 3),
                         corr_value_vs_shap=round(float(r_shap), 3)))
    repro = pd.DataFrame(rows)
    repro.to_csv(OUT_REPRO, index=False)
    print(f"  wrote {OUT_REPRO}  ({len(repro)} features)")
    return repro, sv, Xt, names, dict(w_xgb=w_xgb, w_gat=w_gat, ens=ens, xm=xm,
                                      median_best_iter=med)


def compare(recorded, repro):
    """Per-feature comparison of the reproduction against the published file."""
    print("\n--- 3. REPRODUCTION vs PUBLISHED " + "-" * 44)
    a = recorded.reset_index()[["feature", "mean_abs_shap", "corr_value_vs_shap"]]
    a = a.rename(columns={"mean_abs_shap": "recorded_mean_abs_shap",
                          "corr_value_vs_shap": "recorded_corr"})
    b = repro.rename(columns={"mean_abs_shap": "repro_mean_abs_shap",
                              "corr_value_vs_shap": "repro_corr"})
    m = a.merge(b[["feature", "repro_mean_abs_shap", "repro_corr"]],
                on="feature", how="outer")
    n_before = len(m)
    m = m.dropna(subset=["recorded_mean_abs_shap", "repro_mean_abs_shap"])
    C.log_count("features present in both files", n_before, len(m))
    m["abs_diff"] = (m["repro_mean_abs_shap"] - m["recorded_mean_abs_shap"]).abs()
    m = m.sort_values("recorded_mean_abs_shap", ascending=False)
    m.to_csv(OUT_CMP, index=False)

    top = m.head(50)
    rho = spearmanr(top["recorded_mean_abs_shap"], top["repro_mean_abs_shap"])[0]
    stats = dict(
        n_features=len(m),
        max_abs_diff=float(m["abs_diff"].max()),
        median_abs_diff=float(m["abs_diff"].median()),
        top50_max_abs_diff=float(top["abs_diff"].max()),
        top50_spearman=float(rho),
        top10_same_order=bool(list(top["feature"][:10])
                              == list(repro["feature"][:10])),
    )
    print(f"  features compared            {stats['n_features']}")
    print(f"  max |difference| overall     {stats['max_abs_diff']:.5f}")
    print(f"  median |difference|          {stats['median_abs_diff']:.5f}")
    print(f"  max |difference| in top 50   {stats['top50_max_abs_diff']:.5f}")
    print(f"  Spearman rho on the top 50   {stats['top50_spearman']:.4f}")
    print(f"  top 10 in the same order     {stats['top10_same_order']}")
    print(f"  wrote {OUT_CMP}")
    return m, stats


def decode(repro):
    """Name the top features, with the dominance share that qualifies the name."""
    print("\n--- 4. DECODED TOP FEATURES " + "-" * 49)
    dec = pd.read_csv(DECODE_CSV).set_index("bit")
    out = []
    for _, r in repro.head(TOP_N).iterrows():
        feat = r["feature"]
        if feat.startswith("Bit "):
            bit = int(feat.split()[1])
            d = dec.loc[bit]
            out.append(dict(
                rank=len(out) + 1, feature=feat, kind="morgan_bit",
                mean_abs_shap=r["mean_abs_shap"],
                corr_value_vs_shap=r["corr_value_vs_shap"],
                substructure=d["top_env_smiles"], radius=int(d["top_env_radius"]),
                dominance=float(d["top_env_share"]),
                n_distinct_envs=int(d["n_distinct_envs"]),
                pct_of_master=float(d["pct_molecules"]),
                nameable=("yes" if d["top_env_share"] >= 0.90 else
                          ("with share" if d["top_env_share"] >= 0.75 else
                           ("dominant only" if d["top_env_share"] >= 0.50
                            else "NO")))))
        else:
            out.append(dict(
                rank=len(out) + 1, feature=feat, kind="descriptor",
                mean_abs_shap=r["mean_abs_shap"],
                corr_value_vs_shap=r["corr_value_vs_shap"],
                substructure="", radius=-1, dominance=np.nan,
                n_distinct_envs=0, pct_of_master=np.nan, nameable="n/a"))
    t = pd.DataFrame(out)
    t.to_csv(OUT_TOP, index=False)
    for _, r in t.iterrows():
        if r["kind"] == "descriptor":
            print(f"  {r['rank']:2d}. {r['feature']:10s} {r['mean_abs_shap']:.4f}"
                  f"   (physicochemical descriptor)")
        else:
            print(f"  {r['rank']:2d}. {r['feature']:10s} {r['mean_abs_shap']:.4f}"
                  f"   {r['substructure']:22s} r={r['radius']} "
                  f"dom={r['dominance']:.2f} ({r['nameable']})")

    n_desc = int((t["kind"] == "descriptor").sum())
    bits = t[t["kind"] == "morgan_bit"]
    n_named = int((bits["dominance"] >= 0.90).sum())
    n_unnameable = int((bits["dominance"] < 0.50).sum())
    print(f"\n  of the top {TOP_N}: {n_desc} descriptors, {len(bits)} Morgan bits")
    print(f"  bits nameable unambiguously (dominance >= 0.90): "
          f"{n_named}/{len(bits)}")
    print(f"  bits that must NOT be given a single name (< 0.50): "
          f"{n_unnameable}/{len(bits)}")
    print(f"  wrote {OUT_TOP}")
    return t, dict(n_desc=n_desc, n_bits=len(bits), n_named=n_named,
                   n_unnameable=n_unnameable)


def figures(sv, Xt, names, repro):
    """Reproduce the two published figures, into THIS folder's figures/."""
    print("\n--- 5. FIGURES " + "-" * 62)
    import shap
    disp = list(names)
    plt.figure()
    shap.summary_plot(sv, Xt, feature_names=disp, max_display=15, show=False)
    plt.title("SHAP, XGBoost branch (random split, seed 42), reproduced",
              fontsize=11)
    plt.tight_layout()
    p = os.path.join(C.FIG_DIR, "e1_shap_global.png")
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  wrote {p}")

    plt.figure()
    shap.summary_plot(sv, Xt, feature_names=disp, plot_type="bar",
                      max_display=15, show=False)
    plt.tight_layout()
    p = os.path.join(C.FIG_DIR, "e1_shap_bar.png")
    plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  wrote {p}")


def write_note(audit, stats, top, dstats, meta):
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# E1: the SHAP baseline, its provenance and its reproduction\n\n")
        f.write("## Provenance\n\n")
        f.write("**The published SHAP figure is "
                "`code/training/figures/shap_global.png`, from "
                "`code/training/run_shap_ensemble.py`.** Established by "
                "checking every number the conference paper's SHAP subsection "
                "quotes against both candidate artefacts:\n\n")
        f.write("| feature | paper | `training/figures/` | `code/SHAP/` |\n")
        f.write("|---|---|---|---|\n")
        for _, r in audit.iterrows():
            q = ("--" if pd.isna(r["paper_mean_abs_shap"])
                 else f"{r['paper_mean_abs_shap']:.3f}")
            rec = ("--" if pd.isna(r.get("recorded_mean_abs_shap"))
                   else f"{r['recorded_mean_abs_shap']:.4f}")
            sup = ("--" if pd.isna(r.get("superseded_mean_abs_shap"))
                   else f"{r['superseded_mean_abs_shap']:.4f}")
            f.write(f"| {r['feature']} | {q} | {rec}"
                    f"{' **match**' if r.get('recorded_match') else ''} | {sup}"
                    f"{' **match**' if r.get('superseded_match') else ''} |\n")
        f.write("\n`code/SHAP/` is the April paper-proposal version, confirmed "
                "by us 2026-09-14. It is superseded, not deleted; do "
                "not cite it and do not compare an arm against it.\n\n")
        f.write("**Configuration of the published run**, read from the script "
                "that produced it:\n\n")
        f.write("| | |\n|---|---|\n")
        f.write("| model | hero, parallel GAT + XGBoost, 5-fold stacked |\n")
        f.write(f"| regime | {REGIME} |\n| seed | {SEED} |\n")
        f.write("| split SHAP is computed on | the 10% test split |\n")
        f.write("| branch | XGBoost only |\n")
        f.write("| GAT column | `code/training/cache/"
                f"gat_ensemble_{REGIME}_seed{SEED}.npz`, read, never retrained |\n")
        f.write("| SHAP method | exact TreeSHAP, XGBoost native "
                "`pred_contribs` |\n")
        f.write("| features | 2,048 Morgan bits + 6 descriptors |\n\n")
        f.write("Attributing only the XGBoost branch is valid because the Ridge "
                "meta-model is linear with no intercept, so the ensemble's "
                "attribution through the fingerprint/descriptor pathway is the "
                "XGBoost-branch attribution scaled by the XGBoost meta-weight. "
                f"That weight reproduces here as {meta['w_xgb']:.3f} against "
                f"{meta['w_gat']:.3f} for the GAT.\n\n")

        f.write("## Reproduction\n\n")
        f.write("Re-run in `code/important-improvements/`, from the same locked "
                "master and the same cached GAT column. **`code/training/` was "
                "not run**: running its own script there would overwrite the "
                "published figures and CSV.\n\n")
        f.write("| | |\n|---|---|\n")
        f.write(f"| features compared | {stats['n_features']} |\n")
        f.write(f"| max abs difference, all features | "
                f"{stats['max_abs_diff']:.5f} |\n")
        f.write(f"| median abs difference | {stats['median_abs_diff']:.5f} |\n")
        f.write(f"| max abs difference, top 50 | "
                f"{stats['top50_max_abs_diff']:.5f} |\n")
        f.write(f"| Spearman rho, top 50 | {stats['top50_spearman']:.4f} |\n")
        f.write(f"| top 10 in the same order | "
                f"{stats['top10_same_order']} |\n")
        f.write(f"| reconstructed ensemble R2 | {meta['ens']['R2']:.4f} |\n")
        f.write(f"| reconstructed ensemble ROC-AUC | "
                f"{meta['ens']['ROC_AUC']:.3f} |\n\n")

        f.write("## The ranking, decoded\n\n")
        f.write(f"Top {TOP_N} features with their substructures from plan item "
                "1.4. `dominance` is the share of that bit's occurrences "
                "belonging to the named environment; below 0.50 the bit must "
                "not be given a single name "
                "(the project notes, \"Morgan bits are not "
                "one-to-one with substructures\").\n\n")
        f.write("| rank | feature | mean abs SHAP | r(value, SHAP) | "
                "substructure | dominance | nameable |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for _, r in top.iterrows():
            sub = (f"`{r['substructure']}` (r={r['radius']})"
                   if r["kind"] == "morgan_bit" else "_physicochemical_")
            dom = ("--" if pd.isna(r["dominance"]) else f"{r['dominance']:.2f}")
            f.write(f"| {r['rank']} | {r['feature']} | "
                    f"{r['mean_abs_shap']:.4f} | "
                    f"{r['corr_value_vs_shap']:+.3f} | {sub} | {dom} | "
                    f"{r['nameable']} |\n")
        f.write(f"\nOf the top {TOP_N}: {dstats['n_desc']} descriptors and "
                f"{dstats['n_bits']} Morgan bits. "
                f"{dstats['n_named']} of the bits are nameable without "
                f"limit; {dstats['n_unnameable']} must be reported by "
                f"index and environment list rather than by a name.\n")
    print(f"\n  wrote {OUT_MD}")


def main():
    print("=" * 78)
    print("  E1: SHAP provenance, reproduction and decoding")
    print("=" * 78)
    C.assert_same_master()
    recorded, audit = audit_provenance()
    repro, sv, Xt, names, meta = reproduce()
    _, stats = compare(recorded, repro)
    top, dstats = decode(repro)
    figures(sv, Xt, names, repro)
    write_note(audit, stats, top, dstats, meta)
    print("\nDone. `code/training/` was read, never written to; no GAT was "
          "trained.")


if __name__ == "__main__":
    main()
