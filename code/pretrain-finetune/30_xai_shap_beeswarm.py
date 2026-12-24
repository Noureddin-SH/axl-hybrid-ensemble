"""
30_xai_shap_beeswarm.py  --  SHAP beeswarm for the TABULAR branch of the
reported model.

  Run:  cd code/pretrain-finetune
        conda activate drug_discovery
        python -u 30_xai_shap_beeswarm.py

WHAT THIS IS. Our first priority deliverable for the explainability
chapter: a SHAP beeswarm on the gradient-boosted branch of the configuration
the paper reports, not the paper-era model E1 explained.

WHICH MODEL. The three scaffold-regime models saved by
`15_blend_sweep.py --tag _384tuned_xai --only-regime scaffold --save-weights`,
i.e. `checkpoints/xai_xgb_384tuned_xai_scaffold_{42,79,137}.json`. Each is the
FINAL model of its split, refitted on all of train+val, which is the model whose
predictions become the reported numbers.

**IT IS A REPLICATE, NOT THE ORIGINAL FIT.** `15_blend_sweep.py` is not
deterministic and the run that produced Spearman 0.3818 / RMSE 0.8651 discarded
its weights. These models re-fit the same configuration. Say "a replicate of
the `_384tuned` configuration" in any caption, never "the reported model".

WHY SCAFFOLD ONLY. 20.5% of held-out compounds in the random regime have a
stereo twin in training, so a random-
regime attribution figure is contaminated in a way the scaffold one is not, and
the standing rule is to lead with scaffold.

WHY THREE SEEDS. A single beeswarm cannot be told apart from a seed artefact,
and the project's invariant forbids presenting a single-seed number as a result.
The cross-seed agreement printed at the end is what licenses the figure.

FEATURE NAMING, AND THE DOMINANCE RULE. Morgan bits are NOT one-to-one with
substructures. A bit is named only where one environment dominates it;
otherwise the label carries the bit index and its dominance share, so no figure
claims a substructure the bit does not actually mean.

OUTPUTS, and nothing is overwritten. The script refuses to start if any target
exists.
  figures/xai_shap_beeswarm_test_seed<seed>.png    held-out test split
  figures/xai_shap_beeswarm_ext73_seed<seed>.png   the 73 published compounds
  figures/xai_shap_bar_test_seed<seed>.png         mean |SHAP|, the ranking
  results/xai_shap_values_test.csv                 mean |SHAP| per feature per seed
  results/xai_shap_agreement.csv                   cross-seed rank agreement
"""
import os
import sys

import numpy as np
import pandas as pd

import pf_config as C

TAG = "_384tuned_xai"
REGIME = "scaffold"
SEEDS = [42, 79, 137]
TOP_N = 20              # rows in the beeswarm
DPI = 300
# Font sizes, raised on the the first
# pass was legible on screen and small on a printed page.
FS_TICK, FS_LABEL, FS_TITLE, FS_LEG = 12, 13, 13, 11

FIG_DIR = os.path.join(C.HERE, "figures")
RES_DIR = C.RESULTS_DIR


def targets():
    out = []
    for s in SEEDS:
        out += [os.path.join(FIG_DIR, f"xai_shap_beeswarm_test_seed{s}.png"),
                os.path.join(FIG_DIR, f"xai_shap_beeswarm_ext73_seed{s}.png"),
                os.path.join(FIG_DIR, f"xai_shap_bar_test_seed{s}.png")]
    out += [os.path.join(RES_DIR, "xai_shap_values_test.csv"),
            os.path.join(RES_DIR, "xai_shap_agreement.csv"),
            os.path.join(RES_DIR, "xai_shap_test_vs_ext73.csv")]
    return out


def bit_labels(n_bits, master_smiles):
    """One label per Morgan bit, honouring the dominance rule.

    A bit maps to many environments. `04_morgan_bit_decode.py` measured that
    only 539 of 1,968 used bits reach 0.90 dominance, so a bare substructure
    name is wrong for most of them. Here each label is either
    'bit <i> <SMILES> (<share>)' when one environment dominates, or
    'bit <i> (mixed, top <share>)' when none does.
    """
    from collections import Counter, defaultdict
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=n_bits, includeChirality=True)
    envs = defaultdict(Counter)
    for smi in master_smiles:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        ao = rdFingerprintGenerator.AdditionalOutput()
        ao.AllocateBitInfoMap()
        gen.GetFingerprint(m, additionalOutput=ao)
        for bit, hits in ao.GetBitInfoMap().items():
            for atom, rad in hits:
                env = Chem.FindAtomEnvironmentOfRadiusN(m, rad, atom) if rad else None
                if env:
                    amap = {}
                    sub = Chem.PathToSubmol(m, env, atomMap=amap)
                    frag = Chem.MolToSmiles(sub) if sub.GetNumAtoms() else ""
                else:
                    frag = m.GetAtomWithIdx(atom).GetSymbol()
                if frag:
                    envs[bit][frag] += 1

    labels = {}
    for bit, cnt in envs.items():
        tot = sum(cnt.values())
        frag, n = cnt.most_common(1)[0]
        share = n / tot
        labels[bit] = (f"bit {bit} {frag} ({share:.2f})" if share >= 0.90
                       else f"bit {bit} (mixed, top {share:.2f})")
    return labels


def beeswarm(sv, X, names, path, title, top_n=None, dpi=None):
    """A SHAP beeswarm: one row per feature, one point per compound, x the SHAP
    value, colour the feature's own value (low blue, high red).

    Drawn here rather than by `shap.summary_plot` because shap 0.49.1 cannot
    load an xgboost 3.2 model (see the call site). The y offsets are a uniform
    jitter, not shap's density-packed layout, so a dense row looks like a band
    rather than a violin. The VALUES are exact TreeSHAP either way; only the
    arrangement within a row differs, and nothing is read off the y axis.
    """
    import matplotlib.pyplot as plt
    top_n = TOP_N if top_n is None else top_n
    dpi = DPI if dpi is None else dpi

    order = np.argsort(np.abs(sv).mean(axis=0))[::-1][:top_n][::-1]
    fig, ax = plt.subplots(figsize=(11.5, 0.52 * len(order) + 3.0))
    rng = np.random.RandomState(0)
    for yi, fi in enumerate(order):
        v = X[:, fi].astype(float)
        lo, hi = np.nanpercentile(v, 1), np.nanpercentile(v, 99)
        cv = np.zeros_like(v) if hi <= lo else np.clip((v - lo) / (hi - lo), 0, 1)
        ax.scatter(sv[:, fi], yi + rng.uniform(-0.17, 0.17, len(v)),
                   c=cv, cmap="coolwarm", s=9, alpha=0.7, linewidths=0,
                   vmin=0, vmax=1)
    ax.axvline(0, c="#888", lw=0.8, zorder=0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[i][:52] for i in order], fontsize=FS_TICK)
    ax.tick_params(axis="x", labelsize=FS_TICK)
    ax.set_xlabel("SHAP value: contribution to the predicted pIC50",
                  fontsize=FS_LABEL)
    ax.set_title(title, fontsize=FS_TITLE)
    ax.grid(axis="x", ls=":", lw=0.5, alpha=0.6)
    sm = plt.cm.ScalarMappable(cmap="coolwarm",
                               norm=plt.Normalize(vmin=0, vmax=1))
    cb = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.03)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["low", "high"])
    cb.ax.tick_params(labelsize=FS_TICK)
    cb.set_label("feature value", fontsize=FS_LABEL)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def bar_plot(mean_abs, names, path, title, top_n=None, dpi=None):
    """Mean |SHAP| per feature, the ranking behind the beeswarm."""
    import matplotlib.pyplot as plt
    top_n = TOP_N if top_n is None else top_n
    dpi = DPI if dpi is None else dpi

    order = np.argsort(mean_abs)[::-1][:top_n][::-1]
    fig, ax = plt.subplots(figsize=(11.5, 0.48 * len(order) + 2.8))
    ax.barh(range(len(order)), mean_abs[order], color="#3b6ea5")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[i][:52] for i in order], fontsize=FS_TICK)
    ax.tick_params(axis="x", labelsize=FS_TICK)
    ax.set_xlabel("mean |SHAP| over the compounds shown", fontsize=FS_LABEL)
    ax.set_title(title, fontsize=FS_TITLE)
    ax.grid(axis="x", ls=":", lw=0.5, alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def main():
    clash = [p for p in targets() if os.path.exists(p)]
    if clash:
        sys.exit("STOP: these outputs already exist and this script never "
                 "overwrites. Move them aside or change TAG.\n  "
                 + "\n  ".join(os.path.basename(p) for p in clash))
    os.makedirs(FIG_DIR, exist_ok=True)

    C.banner("explainability :: SHAP beeswarm, tabular branch")
    import ablation_config as A
    A.set_arm("optuna_search")
    A.FEATURES["optuna_search"] = dict(C.SEARCH_FEATURES)
    A.features_banner()

    import matplotlib
    matplotlib.use("Agg")                    # SHOW_FIGURES stays False
    import matplotlib.pyplot as plt
    import xgboost as xgb
    from sklearn.preprocessing import StandardScaler

    import axl_common
    axl_common.MASTER_CSV = C.RUN_MASTER_CSV
    from axl_common import get_split, featurize_tabular, n_morgan
    import descriptor_blocks as DB

    nb = n_morgan()
    desc_names = DB.curated_names()
    print(f"  feature space: {nb} Morgan bits + {len(desc_names)} descriptors "
          f"= {nb + len(desc_names)}")

    ext = pd.read_csv(C.EXTERNAL_74_CSV)
    print(f"  external set: {len(ext)} rows")

    # Bit labels come from the master's own bit occupancy, computed once.
    master = axl_common._load_master()
    print("  decoding Morgan bit environments for labelling (dominance rule)...")
    blab = bit_labels(nb, master["Isomeric_SMILES"])
    print(f"    {len(blab)} bits occupied; "
          f"{sum(1 for v in blab.values() if 'mixed' not in v)} reach 0.90 "
          f"dominance and may be named")

    def display_names():
        out = []
        for i in range(nb):
            out.append(blab.get(i, f"bit {i} (unused)"))
        return out + list(desc_names)

    disp = display_names()
    per_seed = {}
    per_set = {}          # {set: {seed: mean|SHAP| vector}}

    for seed in SEEDS:
        mp = os.path.join(C.CKPT_DIR, f"xai_xgb{TAG}_{REGIME}_{seed}.json")
        if not os.path.exists(mp):
            sys.exit(f"STOP: {mp} is missing. Run 15_blend_sweep.py with "
                     f"--save-weights --only-regime {REGIME} --tag {TAG} first.")
        print(f"\n  seed {seed}: {os.path.basename(mp)}")

        axl_common.set_seed(seed)
        tr, va, te = get_split(REGIME, seed)
        full = pd.concat([tr, va], ignore_index=True)
        X, _ = featurize_tabular(full["Isomeric_SMILES"])
        Xt, _ = featurize_tabular(te["Isomeric_SMILES"])
        Xe, _ = featurize_tabular(ext[C.ISO_COL])

        # Descriptors scaled on the training rows only, Morgan bits raw. This
        # mirrors scale_tab in 15_blend_sweep.py; scaling the binary bits moves
        # R2 by about 0.016, so it must not be done here either.
        sc = StandardScaler().fit(X[:, nb:])

        def scale(A_):
            return np.hstack([A_[:, :nb], sc.transform(A_[:, nb:])])

        Xt_s, Xe_s = scale(Xt), scale(Xe)

        model = xgb.XGBRegressor()
        model.load_model(mp)
        booster = model.get_booster()

        for which, Xs, n in (("test", Xt_s, len(te)), ("ext73", Xe_s, len(ext))):
            # XGBoost's OWN exact TreeSHAP. The `shap` package is installed but
            # shap 0.49.1's XGBTreeModelLoader cannot parse xgboost 3.2.0's
            # `base_score`, which is now a JSON array ('[7.2535734E0]') rather
            # than a scalar, and it raises ValueError. `pred_contribs=True` is
            # the same TreeSHAP algorithm implemented inside XGBoost, which is
            # what shap wraps for tree models, so the VALUES are exact and
            # unchanged. Only the drawing is ours. This avoids changing a
            # documented environment to satisfy a plotting convenience.
            dm = xgb.DMatrix(Xs)
            contrib = booster.predict(dm, pred_contribs=True)
            sv, bias = contrib[:, :-1], contrib[:, -1]
            print(f"    {which}: exact TreeSHAP over {n} compounds, "
                  f"{sv.shape[1]} features, base value {bias[0]:.4f}")

            fp = os.path.join(FIG_DIR,
                              f"xai_shap_beeswarm_{which}_seed{seed}.png")
            beeswarm(sv, Xs, disp, fp,
                     title=f"Tabular branch, {which}, scaffold seed {seed}\n"
                           f"exact TreeSHAP; replicate of the _384tuned "
                           f"configuration")
            print(f"      -> {os.path.basename(fp)}")

            per_set.setdefault(which, {})[seed] = np.abs(sv).mean(axis=0)
            if which == "test":
                per_seed[seed] = np.abs(sv).mean(axis=0)
                fp = os.path.join(FIG_DIR, f"xai_shap_bar_test_seed{seed}.png")
                bar_plot(np.abs(sv).mean(axis=0), disp, fp,
                         title=f"Mean |SHAP|, test split, scaffold seed {seed}")
                print(f"      -> {os.path.basename(fp)}")

    # ---- the stability check that licenses the figure ---------------------
    tab = pd.DataFrame({f"mean_abs_shap_seed{s}": per_seed[s] for s in SEEDS})
    tab.insert(0, "feature", disp)
    tab["mean_abs_shap_mean"] = tab[[f"mean_abs_shap_seed{s}"
                                     for s in SEEDS]].mean(axis=1)
    tab = tab.sort_values("mean_abs_shap_mean", ascending=False)
    fp = os.path.join(RES_DIR, "xai_shap_values_test.csv")
    tab.to_csv(fp, index=False)
    print(f"\n    -> {os.path.basename(fp)}")

    from itertools import combinations
    from scipy.stats import spearmanr
    rows = []
    for a, b in combinations(SEEDS, 2):
        rho = spearmanr(per_seed[a], per_seed[b]).statistic
        # Top-N overlap is recomputed per pair on that pair's own rankings, not
        # against the pooled ranking, so it measures agreement between the two
        # seeds rather than agreement with their own average.
        ra = pd.Series(per_seed[a], index=disp).nlargest(TOP_N).index
        rb = pd.Series(per_seed[b], index=disp).nlargest(TOP_N).index
        rows.append(dict(pair=f"{a} vs {b}", spearman_all_features=round(rho, 4),
                         top20_overlap=len(set(ra) & set(rb)),
                         top20_overlap_frac=round(len(set(ra) & set(rb)) / TOP_N, 3)))
    agree = pd.DataFrame(rows)
    fp = os.path.join(RES_DIR, "xai_shap_agreement.csv")
    agree.to_csv(fp, index=False)
    print(f"    -> {os.path.basename(fp)}")
    print("\n  CROSS-SEED AGREEMENT, which is what licenses the figure:")
    for r in rows:
        print(f"    {r['pair']}: Spearman {r['spearman_all_features']:+.4f} over "
              f"all features, top-{TOP_N} overlap "
              f"{r['top20_overlap']}/{TOP_N}")
    print("\n  Comparators already measured on this project: E2 attention seed "
          "agreement 0.44 to 0.68,\n  E7 0.140, and the attention-pooling gate "
          "0.045 to 0.066 (the least stable).\n  Read the numbers above against "
          "those before claiming a feature matters.")
    # ---- does the model lean on DIFFERENT features out of domain? ---------
    # The test split is in domain; the 73 are the external set. If the
    # attribution ranking moves between them, that is a MECHANISM for the
    # accuracy drop rather than a restatement of it. Compared against the
    # cross-seed gap above, which is the noise floor for this comparison.
    mt = np.mean([per_set["test"][s] for s in SEEDS], axis=0)
    me = np.mean([per_set["ext73"][s] for s in SEEDS], axis=0)
    rho_te = float(spearmanr(mt, me).statistic)
    tt = set(pd.Series(mt, index=disp).nlargest(TOP_N).index)
    ee_rank = pd.Series(me, index=disp).nlargest(TOP_N).index
    ee = set(ee_rank)
    pd.DataFrame([dict(comparison="test vs ext73, mean over seeds",
                       spearman_all_features=round(rho_te, 4),
                       top20_overlap=len(tt & ee),
                       top20_overlap_frac=round(len(tt & ee) / TOP_N, 3))]
                 ).to_csv(os.path.join(RES_DIR, "xai_shap_test_vs_ext73.csv"),
                          index=False)
    print("\n  IN DOMAIN AGAINST OUT OF DOMAIN, the same models' attributions:")
    print(f"    Spearman over all features  {rho_te:+.4f}")
    print(f"    top-{TOP_N} overlap            {len(tt & ee)}/{TOP_N}")
    print("    If this gap is WIDER than the seed-to-seed gap above, the model")
    print("    is attending to different chemistry out of domain.")
    only_e = [d for d in ee_rank if d not in tt]
    if only_e:
        print("    in the ext73 top-20 but NOT the test top-20:")
        for d in only_e[:8]:
            print(f"      {d[:62]}")
    print("    -> xai_shap_test_vs_ext73.csv")

    print("\n  TOP 15 BY MEAN |SHAP| ACROSS SEEDS")
    for _, r in tab.head(15).iterrows():
        print(f"    {r['feature'][:58]:58s} {r['mean_abs_shap_mean']:.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
