"""
33_xai_prediction_models.py  --  explainability for the F1 PREDICTION MODELS.

  Run:  cd code/pretrain-finetune
        conda activate drug_discovery
        python -u 33_xai_prediction_models.py

WHICH MODELS, AND WHY THIS IS A THIRD BODY OF WORK. The project now has three
sets of explainability results and the standing rule is that a figure must say
which model it explains:

  E1 to E7                  the PAPER-era models
  xai_* (scripts 30 to 32)  replicates of the `_384tuned` SPLIT models
  xai_pred_* (this script)  the F1 PREDICTION models, one per configuration,
                            trained on the 3,797 master by 04_prediction_model.py

These are not interchangeable. The prediction models are the ones whose
per-compound numbers are printed in the paper, so they are the ones a reader
will ask about; but they are trained on more data than the split models and
they report no accuracy of their own, by design.

STABILITY, AND WHY IT IS MEASURED DIFFERENTLY HERE. Every existing attribution
figure is licensed by CROSS-SEED agreement over three replicates. A prediction
model has exactly one final model per configuration, so that statistic does not
exist. Its analogue is agreement across the FIVE FOLD MODELS that 04 persists,
which differ in their training rows in the same way replicate seeds do. Both
are reported. Cross-CONFIGURATION agreement is reported too, but it answers a
different question - whether the three configurations attribute alike - and is
never presented as a stability measure for one of them.

THE RULE THIS SCRIPT OBEYS: NO PER-ATOM CLAIMS. Per-atom attribution on this
model family is the least stable thing the project has measured (integrated
gradients agreed at +0.036 to +0.138 across seeds). Substructure-level
aggregation is stable (+0.736) and is the level everything here works at. No
atom-coloured molecule figures are produced, deliberately.

WHAT IT REUSES RATHER THAN COPIES. The substructure vocabulary, the occlusion
mechanics and the plotting come from scripts 30 and 31 by import. Copying them
is how `03_finetune.py`'s fit_tabular diverged and cost 0.0160 R2, and a second
copy of the vocabulary would eventually disagree with the first about what a
fragment is.

WHICH SETS. The 73 published compounds and the 44 novel ones, plus a sample of
the master for the in-domain comparison. There is no held-out test set: this
model's test set is inside its training set, which is the whole point of the
two-model protocol.

OUTPUTS, and nothing is overwritten; the script refuses to start if any exists.
  figures/xai_pred_shap_beeswarm_<set><tag>.png
  figures/xai_pred_shap_bar_<set><tag>.png
  figures/xai_pred_occlusion_<set><tag>.png
  results/xai_pred_shap_agreement.csv        cross-fold and cross-config
  results/xai_pred_occlusion.csv             every delta
  results/xai_pred_substructure_summary.csv
  results/xai_pred_agreement.csv
"""
import os
import sys
from importlib import import_module
from itertools import combinations

os.environ.setdefault("ABL_ARM", "pretrained")

import numpy as np
import pandas as pd

import pf_config as C

CONFIGS = [("_384tuned", "accuracy", "w025"),
           ("_big", "ranking", "w000"),
           ("_warmfix2", "general purpose", "w050")]

N_FOLDS = C.N_FOLDS
MASTER_SAMPLE = 600      # in-domain rows for the SHAP comparison
DPI = 300

FIG_DIR = os.path.join(C.HERE, "figures")
RES_DIR = C.RESULTS_DIR

sys.path.insert(0, C.HERE)
_s30 = import_module("30_xai_shap_beeswarm")
_s31 = import_module("31_xai_gat_substructures")


def available():
    """The configurations whose 04 outputs are actually on disk."""
    out = []
    for tag, role, blend in CONFIGS:
        gx = os.path.join(C.CKPT_DIR, f"pred_final_gat{tag}.pt")
        xx = os.path.join(C.CKPT_DIR, f"pred_final_xgb{tag}.json")
        if os.path.exists(gx) and os.path.exists(xx):
            out.append((tag, role, blend))
    return out


def targets(tags):
    out = []
    for tag in tags:
        for s in ("master", "ext73", "novel44"):
            out += [os.path.join(FIG_DIR, f"xai_pred_shap_beeswarm_{s}{tag}.png"),
                    os.path.join(FIG_DIR, f"xai_pred_shap_bar_{s}{tag}.png")]
        for s in ("ext73", "novel44"):
            out.append(os.path.join(FIG_DIR, f"xai_pred_occlusion_{s}{tag}.png"))
    out += [os.path.join(RES_DIR, "xai_pred_shap_agreement.csv"),
            os.path.join(RES_DIR, "xai_pred_occlusion.csv"),
            os.path.join(RES_DIR, "xai_pred_substructure_summary.csv"),
            os.path.join(RES_DIR, "xai_pred_agreement.csv")]
    return out


def spearman(a, b):
    from scipy.stats import spearmanr
    if len(a) < 3:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def main():
    tags = [t for t, _, _ in available()]
    if not tags:
        sys.exit("STOP: no prediction models on disk. Run run_queue_f1.sh "
                 "first; this script explains what 04_prediction_model.py "
                 "produced and has nothing to do until then.")
    clash = [p for p in targets(tags) if os.path.exists(p)]
    if clash:
        sys.exit("STOP: these outputs already exist and this script never "
                 "overwrites. Move them aside.\n  "
                 + "\n  ".join(os.path.basename(p) for p in clash))
    os.makedirs(FIG_DIR, exist_ok=True)

    C.banner("explainability :: the F1 prediction models")
    print(f"  configurations on disk: {', '.join(tags)}")
    for t, role, blend in available():
        print(f"    {t:11s} {role:16s} headline blend {blend}")

    import ablation_config as A
    A.set_arm("pretrained")
    A.FEATURES["pretrained"] = dict(C.SEARCH_FEATURES)

    import torch
    import xgboost as xgb
    from sklearn.preprocessing import StandardScaler
    from torch_geometric.loader import DataLoader as GeoLoader

    import axl_common
    axl_common.MASTER_CSV = C.RUN_MASTER_CSV
    from axl_common import featurize_tabular, n_morgan
    from axl_gat import build_graphs, scale_graphs, HybridGAT, edge_dim

    ft = import_module("03_finetune")
    extra_tbl, extra_names = ft.load_extra_features()
    n_extra = len(extra_names)
    nb = n_morgan()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    master = axl_common._load_master()
    novel = pd.read_csv(C.NOVEL_44_CSV)
    ext = pd.read_csv(C.EXTERNAL_74_CSV)
    ext73 = ext[ext["pIC50"].notna()].reset_index(drop=True)
    print(f"\n  master {len(master)} | novel {len(novel)} | "
          f"external with a measured value {len(ext73)} of {len(ext)}")

    def tab(smiles):
        b, _ = featurize_tabular(smiles)
        if n_extra:
            e, miss = ft.extra_for(smiles, extra_tbl, n_extra)
            if miss:
                sys.exit(f"{miss} compounds lack pre-training features")
        else:
            e = np.zeros((len(smiles), 0), dtype=np.float32)
        return np.hstack([b, e]).astype(np.float32)

    X_master = tab(master["Isomeric_SMILES"])
    # THE SCALER IS THE MODEL'S OWN. 04 fits it on the whole master
    # (`scale(X,...)`), so anything scaled differently here would be fed to
    # the booster in a feature space it was not fitted in.
    sc = StandardScaler().fit(X_master[:, nb:])

    def scale(A_):
        return np.hstack([A_[:, :nb], sc.transform(A_[:, nb:])])

    rng = np.random.RandomState(42)
    msamp = np.sort(rng.choice(len(master),
                               min(MASTER_SAMPLE, len(master)), replace=False))
    SETS = {
        "master": (master["Isomeric_SMILES"].to_numpy()[msamp],
                   scale(X_master[msamp])),
        "ext73": (ext73[C.ISO_COL].to_numpy(), scale(tab(ext73[C.ISO_COL]))),
        "novel44": (novel[C.ISO_COL].to_numpy(), scale(tab(novel[C.ISO_COL]))),
    }

    # FEATURE NAMES, built exactly as 30's nested `display_names` builds them.
    # `bit_labels` returns a DICT keyed by bit index, not a list, and it
    # deliberately labels only the bits one environment dominates: a Morgan bit
    # is not one-to-one with a substructure, so an unlabelled bit must stay
    # unlabelled rather than borrow a name it does not mean.
    import descriptor_blocks as DB
    _blab = _s30.bit_labels(nb, master["Isomeric_SMILES"])
    _desc = list(DB.curated_names())
    names = [_blab.get(i, f"bit {i} (unused)") for i in range(nb)] + _desc
    if len(names) != X_master.shape[1]:
        sys.exit(f"STOP: {len(names)} feature names for "
                 f"{X_master.shape[1]} columns. A mislabelled SHAP figure "
                 f"names the wrong chemistry, so this stops rather than "
                 f"padding.")
    print(f"  feature space: {nb} Morgan bits + {len(_desc)} descriptors "
          f"= {len(names)}")

    # ======================================================================
    # 1. SHAP on the tabular branch
    # ======================================================================
    # EXACT TreeSHAP FROM XGBOOST ITSELF, not the `shap` package's explainer.
    # shap 0.49.1 cannot parse xgboost 3.2.0's `base_score` (a JSON array now,
    # not a scalar) and raises ValueError. `pred_contribs=True` is the same
    # algorithm inside XGBoost, which is what shap wraps for tree models, so
    # the values are identical. 30_xai_shap_beeswarm.py hit this first and
    # solved it the same way; the two must not diverge.
    def tree_shap(booster, Xs):
        contrib = booster.predict(xgb.DMatrix(Xs), pred_contribs=True)
        return contrib[:, :-1]

    shap_rows, per_cfg_mean = [], {}
    for tag, role, blend in available():
        print(f"\n  --- SHAP, {tag} ({role}) ---")
        mdl = xgb.XGBRegressor()
        mdl.load_model(os.path.join(C.CKPT_DIR, f"pred_final_xgb{tag}.json"))
        booster = mdl.get_booster()
        for sname, (smi, Xs) in SETS.items():
            sv = tree_shap(booster, Xs)
            ma = np.abs(sv).mean(axis=0)
            if sname == "master":
                per_cfg_mean[tag] = ma
            _s30.beeswarm(sv, Xs, names,
                          os.path.join(FIG_DIR,
                                       f"xai_pred_shap_beeswarm_{sname}{tag}.png"),
                          f"SHAP, tabular branch of the {tag.lstrip('_')} "
                          f"PREDICTION model ({role}), {sname}",
                          dpi=DPI)
            _s30.bar_plot(ma, names,
                          os.path.join(FIG_DIR,
                                       f"xai_pred_shap_bar_{sname}{tag}.png"),
                          f"mean |SHAP|, {tag.lstrip('_')} prediction model, "
                          f"{sname}", dpi=DPI)
            print(f"    {sname:8s} {len(smi):5d} compounds, "
                  f"top feature {names[int(np.argmax(ma))]}")

        # cross-fold stability, the analogue of cross-seed
        fold_ma = []
        for k in range(N_FOLDS):
            fp = os.path.join(C.CKPT_DIR, f"pred_fold{k}_xgb{tag}.json")
            if not os.path.exists(fp):
                continue
            fm = xgb.XGBRegressor()
            fm.load_model(fp)
            fv = tree_shap(fm.get_booster(), SETS["master"][1])
            fold_ma.append(np.abs(fv).mean(axis=0))
        if len(fold_ma) >= 2:
            rs = [spearman(a, b) for a, b in combinations(fold_ma, 2)]
            print(f"    cross-fold agreement over {len(fold_ma)} folds: "
                  f"Spearman mean {np.mean(rs):+.3f} "
                  f"(min {np.min(rs):+.3f}, max {np.max(rs):+.3f})")
            shap_rows.append({"config": tag, "kind": "cross_fold",
                              "n": len(fold_ma), "spearman_mean": np.mean(rs),
                              "spearman_min": np.min(rs),
                              "spearman_max": np.max(rs)})
        # in domain against out of domain, the comparison repeated
        svm = np.abs(tree_shap(booster, SETS["master"][1])).mean(axis=0)
        sve = np.abs(tree_shap(booster, SETS["ext73"][1])).mean(axis=0)
        r = spearman(svm, sve)
        print(f"    in domain against out of domain: Spearman {r:+.3f}")
        shap_rows.append({"config": tag, "kind": "master_vs_ext73", "n": 2,
                          "spearman_mean": r, "spearman_min": r,
                          "spearman_max": r})

    for a, b in combinations(list(per_cfg_mean), 2):
        r = spearman(per_cfg_mean[a], per_cfg_mean[b])
        print(f"  cross-config {a} vs {b}: Spearman {r:+.3f}")
        shap_rows.append({"config": f"{a}|{b}", "kind": "cross_config", "n": 2,
                          "spearman_mean": r, "spearman_min": r,
                          "spearman_max": r})
    pd.DataFrame(shap_rows).to_csv(
        os.path.join(RES_DIR, "xai_pred_shap_agreement.csv"), index=False)
    print("  wrote xai_pred_shap_agreement.csv")

    # ======================================================================
    # 2. Fragment occlusion on the graph branch
    # ======================================================================
    # THREE THINGS ABOUT 31's HELPERS THAT THE FIRST DRAFT OF THIS SCRIPT GOT
    # WRONG, recorded because they are easy to get wrong again:
    #   `build_vocabulary` returns {name: {compound index: [atom index lists]}}
    #     and those indices are LOCAL to the list it was given, so a vocabulary
    #     built over two sets at once cannot be indexed by either
    #   `occluded_smiles(smi, atom_idx)` wants ATOM INDICES, not a SMARTS
    #   `draw()` writes the fixed `xai_gat_substructures_*.png` names and keys
    #     its sign agreement on a `seed` column, so reusing it here would
    #     overwrite the split models' figures with prediction-model content
    # The vocabulary and the occlusion mechanics are still reused; only the
    # plotting is local, because its filenames are the thing that must differ.
    print("\n  --- fragment occlusion, graph branch ---")

    # THE GRAPH SCALER IS THE MODEL'S OWN, and it is reproducible: 04 carves
    # its early-stopping rows with RandomState(42) over the master and
    # scale_graphs fits on what is left. Fitting it ONCE matters: calling
    # scale_graphs(g_inner,...) per fragment would rebuild 3,341 Data objects
    # every time, which is a hundredfold cost for an identical result.
    g_master = build_graphs(master)
    _perm = np.random.RandomState(42).permutation(len(g_master))
    _n_es = max(int(0.12 * len(g_master)), 40)
    g_inner = [g_master[i] for i in _perm[_n_es:]]
    _gsc = StandardScaler().fit(
        np.array([g.raw_global.numpy() for g in g_inner]))
    print(f"  graph scaler fitted on {len(g_inner)} of {len(g_master)} master "
          f"graphs (the model's own 88% carve)")

    from torch_geometric.data import Data as GeoData

    def apply_gsc(gs):
        sv = _gsc.transform(np.array([g.raw_global.numpy() for g in gs]))
        return [GeoData(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr,
                        y=g.y,
                        global_features=torch.tensor(
                            sv[i], dtype=torch.float).unsqueeze(0))
                for i, g in enumerate(gs)]

    def load_gat(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        m = HybridGAT(int(ck["node_dim"]), int(ck["edge_dim"]),
                      cfg["hidden_dim"], cfg["heads"], cfg["dropout"],
                      cfg["num_layers"]).to(dev)
        m.load_state_dict(ck["model"])
        m.eval()
        return m

    def predict(m, smiles):
        d = pd.DataFrame({"Isomeric_SMILES": [str(x) for x in smiles]})
        d["pIC50"] = 0.0
        gs = build_graphs(d)
        if len(gs) != len(d):
            return None
        gs = apply_gsc(gs)
        with torch.no_grad():
            return np.concatenate([m(bb.to(dev)).cpu().numpy()
                                   for bb in GeoLoader(gs, batch_size=256)])

    SET_SMILES = {"ext73": [str(x) for x in ext73[C.ISO_COL]],
                  "novel44": [str(x) for x in novel[C.ISO_COL]]}
    VOCAB = {}
    for sname, smis in SET_SMILES.items():
        print(f"  vocabulary for {sname}:")
        VOCAB[sname] = _s31.build_vocabulary(smis)

    occ_rows = []
    for tag, role, blend in available():
        m = load_gat(os.path.join(C.CKPT_DIR, f"pred_final_gat{tag}.pt"))
        for sname, smis in SET_SMILES.items():
            base = predict(m, smis)
            if base is None:
                print(f"    {tag} {sname}: a SMILES failed to parse, skipped")
                continue
            n_frag, n_skip = 0, 0
            for frag, permol in VOCAB[sname].items():
                occ_smi, keep = [], []
                for ci, atomsets in permol.items():
                    # one occlusion per compound: the first match, so a
                    # compound with two copies of a group contributes one row
                    o = _s31.occluded_smiles(smis[ci], atomsets[0])
                    if o is None:
                        n_skip += 1
                        continue
                    occ_smi.append(o)
                    keep.append(ci)
                if len(keep) < _s31.MIN_SCORED:
                    continue
                po = predict(m, occ_smi)
                if po is None:
                    continue
                n_frag += 1
                for j, ci in enumerate(keep):
                    occ_rows.append({"config": tag, "set": sname,
                                     "substructure": frag,
                                     "compound": smis[ci],
                                     "delta": float(base[ci] - po[j])})
            print(f"    {tag:11s} {sname:8s} {len(smis):3d} compounds, "
                  f"{n_frag} substructures scored, {n_skip} occlusions "
                  f"unusable")

    occ = pd.DataFrame(occ_rows)
    if occ.empty:
        print("  no occlusion rows; the vocabulary matched nothing scoreable")
        return 0
    occ.to_csv(os.path.join(RES_DIR, "xai_pred_occlusion.csv"), index=False)
    print(f"  wrote xai_pred_occlusion.csv, {len(occ)} rows")

    summ = (occ.groupby(["config", "set", "substructure"])["delta"]
            .agg(["mean", "std", "count"]).reset_index())
    summ.to_csv(os.path.join(RES_DIR, "xai_pred_substructure_summary.csv"),
                index=False)
    print("  wrote xai_pred_substructure_summary.csv")

    rows = []
    for sname in occ["set"].unique():
        piv = (occ[occ["set"] == sname]
               .groupby(["config", "substructure"])["delta"].mean().unstack(0))
        for a, b in combinations(list(piv.columns), 2):
            both = piv[[a, b]].dropna()
            r = spearman(both[a].to_numpy(), both[b].to_numpy())
            rows.append({"set": sname, "kind": "cross_config",
                         "pair": f"{a}|{b}", "n_substructures": len(both),
                         "spearman": r})
            print(f"    {sname}: {a} vs {b} Spearman {r:+.3f} over "
                  f"{len(both)} substructures")
    pd.DataFrame(rows).to_csv(
        os.path.join(RES_DIR, "xai_pred_agreement.csv"), index=False)
    print("  wrote xai_pred_agreement.csv")

    # ---- the figures, local because the filenames must not collide ---------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def draw_occlusion(sub, path, title):
        order = (sub.groupby("substructure")["delta"].mean()
                 .abs().sort_values(ascending=False).index[:18])[::-1]
        fig, ax = plt.subplots(figsize=(9, max(3.0, 0.42 * len(order))))
        for row, frag in enumerate(order):
            d = sub.loc[sub["substructure"] == frag, "delta"].to_numpy()
            jit = (np.random.RandomState(0).rand(len(d)) - 0.5) * 0.32
            ax.scatter(d, np.full(len(d), row) + jit, s=13, alpha=0.55,
                       edgecolors="none")
            ax.scatter([d.mean()], [row], marker="|", s=340, linewidths=2.2,
                       color="black", zorder=3)
        ax.axvline(0.0, color="0.45", lw=1.0, ls="--")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([f[:44] for f in order], fontsize=11)
        ax.set_xlabel("change in predicted pIC50 when the substructure is "
                      "occluded", fontsize=12)
        ax.set_title(title, fontsize=12)
        ax.tick_params(axis="x", labelsize=11)
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(path, dpi=DPI)
        plt.close(fig)

    for tag, role, blend in available():
        for sname in ("ext73", "novel44"):
            sub = occ[(occ["config"] == tag) & (occ["set"] == sname)]
            if sub.empty:
                continue
            path = os.path.join(FIG_DIR,
                                f"xai_pred_occlusion_{sname}{tag}.png")
            draw_occlusion(sub, path,
                           f"Fragment occlusion, graph branch of the "
                           f"{tag.lstrip('_')} PREDICTION model "
                           f"({role}), {sname}")
            print(f"    drew {os.path.basename(path)}")

    print("\n  DONE. Every figure here explains a PREDICTION model, not a "
          "split model.")
    print("  Say so in the caption; the three bodies of explainability work "
          "are not")
    print("  interchangeable.")
    print("  NO per-atom claims are available from any of them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
