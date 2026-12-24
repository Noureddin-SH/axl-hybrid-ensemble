"""
22_br_domain_analysis.py  --  where the Br series sits relative to every dataset

The Br series (12 compounds, `Book1-Br Series-MSN.csv`, supplied) is
the third novel chemotype after the 22 f-series quinolinones and the 8 B-series
triazole-thiones. This answers the first question asked of it: how similar is it
to what the models were trained on, and does the chemotype have any prior reason
to work.

  Run:  python -u 22_br_domain_analysis.py       (CPU, about 1 minute)

Writes `results/br_series_domain_{TRACK}.{csv,md}` and
`figures/br_series_domain_{TRACK}.png`. Reads everything else read-only.


WHAT maxT MEANS HERE, AND HOW IT DIFFERS FROM PHASE 5
-----------------------------------------------------
Phase 5 computes max Tanimoto against **one split's training rows** (tr+va),
because the domain bucket that selects a conformal half-width has to be defined
relative to the model that is predicting. This script computes it against the
**whole master**, because the question asked was similarity to the datasets, not
to a particular split. Whole-master maxT is therefore an upper bound on the
per-split number: it can only fall when 20% of the rows are held out. Both are
reported so the two are never confused.

Fingerprint settings are imported from `axl_common` rather than restated, so
this cannot drift from the featurization the models actually use.


THE CHEMOTYPE QUESTION IS ANSWERED WITH THE TRAINING DATA, NOT WITH LITERATURE
------------------------------------------------------------------------------
"Should this chemotype be more effective in theory" invites an argument from
published SAR. This script does not make one. It asks instead what the project's
own 3,320 (or 4,525) measured compounds say about the substructures the Br
series is built from: how many carry them, and how potent those compounds are.
That is evidence the paper already owns and can defend, and it is the only kind
this file is entitled to produce.
"""
import tam_config as cfg

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

import axl_common
axl_common.MASTER_CSV = cfg.MASTER_CSV

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402

RDLogger.DisableLog("rdApp.*")

BR_CSV = "Novel_compounds_br.csv"                 # written by 21_br_prepare.py
NOVEL_CORRECTED = "Novel_compounds_corrected.csv"  # the 32 already scored
AXL_PIC50 = "axl_master_isomeric_clean.csv"
AXL_PCHEMBL = "axl_master_pchembl_clean.csv"
TAM_UNION = f"tam_master_mertk_tyro3_clean_{cfg.TRACK}.csv"

OUT_CSV = f"{cfg.RESULTS_DIR}/br_series_domain_{cfg.TRACK}.csv"
OUT_MD = f"{cfg.RESULTS_DIR}/br_series_domain_{cfg.TRACK}.md"
OUT_FIG = f"{cfg.FIG_DIR}/br_series_domain_{cfg.TRACK}.png"

FAMILIAR_THR = 0.40        # the project notes
ACT_THR = 7.0

C_F, C_B, C_R, C_S = "#2a78d6", "#eb6834", "#2e9e6b", "#8a8a80"
INK, MUTED = "#1a1a19", "#5c5c55"

_gen = rdFingerprintGenerator.GetMorganGenerator(
    radius=axl_common.MORGAN_RADIUS, fpSize=axl_common.MORGAN_BITS)

# Substructures the Br series is assembled from, plus the two the earlier novel
# sets are built on, so the comparison is like for like.
SUBSTRUCTS = [
    ("isatin (indoline-2,3-dione)", "O=C1Nc2ccccc2C1=O"),
    ("oxindole / indolin-2-one core", "O=C1[#7]c2ccccc2[#6]1"),
    ("acylhydrazone C(=O)N-N=C", "[CX3](=O)[NX3][NX2]=[CX3]"),
    ("1,2,3-triazole", "c1cnnn1"),
    ("isonicotinamide (pyridin-4-yl C=O N)", "[#8]=[#6]([#7])c1ccncc1"),
    ("aryl bromide", "[Br][c]"),
    ("terminal alkyne", "[CX2]#[CX2H1]"),
    ("1,2,4-triazole-3-thione (B-series)", "[#16]=[#6]1[#7][#7]=[#6][#7]1"),
    ("4-quinolinone / quinoline (f-series)", "c1ccc2ncccc2c1"),
]


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def log_count(stage, n_before, n_after):
    dropped = n_before - n_after
    flag = "" if dropped == 0 else "   <-- DROPPED %d" % dropped
    print("  %-46s %5d -> %5d%s" % (stage, n_before, n_after, flag))


def fps_of(smiles, what):
    """Fingerprints, with the drop count printed. Trap 4: never drop silently."""
    out, keep = [], []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            continue
        out.append(_gen.GetFingerprint(m))
        keep.append(i)
    log_count(f"{what}: SMILES -> fingerprints", len(smiles), len(out))
    return out, np.array(keep)


def maxt_against(query_fps, ref_fps):
    """-> (max similarity, argmax index, mean of the 5 nearest) per query."""
    mx, am, top5 = [], [], []
    for f in query_fps:
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(f, ref_fps))
        mx.append(float(sims.max()))
        am.append(int(sims.argmax()))
        top5.append(float(np.sort(sims)[-5:].mean()))
    return np.array(mx), np.array(am), np.array(top5)


def load_novel(path, label_col=None, iso_col=None):
    d = pd.read_csv(path, encoding="utf-8-sig")
    label_col = label_col or cfg.NOVEL_LABEL_COL
    iso_col = iso_col or cfg.NOVEL_ISO_COL
    return pd.DataFrame({"label": d[label_col].astype(str),
                         "smiles": d[iso_col].astype(str)})


def main():
    header("Datasets")
    axl = pd.read_csv(AXL_PIC50)
    axl_p = pd.read_csv(AXL_PCHEMBL)
    tam = pd.read_csv(TAM_UNION)
    print(f"  {AXL_PIC50:<44s} {len(axl):5d} rows (IC50 track)")
    print(f"  {AXL_PCHEMBL:<44s} {len(axl_p):5d} rows (pooled track)")
    print(f"  {TAM_UNION:<44s} {len(tam):5d} rows (MERTK + TYRO3 additions)")

    br = load_novel(BR_CSV)
    old = load_novel(NOVEL_CORRECTED)
    old["series"] = old.label.map(cfg.series_of)
    br["series"] = br.label.map(cfg.series_of)
    print(f"  {BR_CSV:<44s} {len(br):5d} rows (the new set)")
    print(f"  {NOVEL_CORRECTED:<44s} {len(old):5d} rows (already scored)")

    header("Fingerprints")
    axl_fp, axl_keep = fps_of(axl["Clean_Isomeric_SMILES"], "AXL master (IC50)")
    axlp_fp, axlp_keep = fps_of(axl_p["Clean_Isomeric_SMILES"], "AXL master (pchembl)")
    tam_fp, tam_keep = fps_of(tam["Clean_Isomeric_SMILES"], "TAM additions")
    union_fp = axl_fp + tam_fp
    br_fp, br_keep = fps_of(br.smiles, "Br series")
    old_fp, old_keep = fps_of(old.smiles, "f + B + precursors")
    if len(br_keep) != len(br):
        raise SystemExit("a Br SMILES failed to fingerprint; fix the input first")

    axl_y = axl["pIC50"].to_numpy()[axl_keep]
    axl_smi = axl["Clean_Isomeric_SMILES"].to_numpy()[axl_keep]

    header("Max Tanimoto, whole master (not a split)")
    mt_axl, nn_axl, t5_axl = maxt_against(br_fp, axl_fp)
    mt_p, nn_p, _ = maxt_against(br_fp, axlp_fp)
    mt_u, nn_u, _ = maxt_against(br_fp, union_fp)
    mt_old, _, _ = maxt_against(old_fp, axl_fp)

    heavy, mw = [], []
    for s in br.smiles:
        m = Chem.MolFromSmiles(s)
        heavy.append(m.GetNumHeavyAtoms())
        mw.append(Descriptors.MolWt(m))

    out = pd.DataFrame({
        "compound": br.label, "smiles": br.smiles,
        "heavy_atoms": heavy, "MolWt": np.round(mw, 1),
        "maxT_axl_pIC50": mt_axl, "top5_axl_pIC50": t5_axl,
        "maxT_axl_pchembl": mt_p, "maxT_tam_union": mt_u,
        "in_domain_0.40": mt_axl >= FAMILIAR_THR,
        "nearest_axl_pIC50": np.round(axl_y[nn_axl], 3),
        "nearest_axl_smiles": axl_smi[nn_axl],
    })
    print(out[["compound", "heavy_atoms", "MolWt", "maxT_axl_pIC50",
               "top5_axl_pIC50", "maxT_axl_pchembl", "maxT_tam_union",
               "nearest_axl_pIC50"]].to_string(index=False))
    out.to_csv(OUT_CSV, index=False)
    print(f"\n  wrote {OUT_CSV}")

    header("Series comparison, same metric, same master")
    old["maxT"] = mt_old
    rows = []
    for name, sub in (("Br (new)", pd.DataFrame({"maxT": mt_axl})),
                      ("f", old[old.series == "f"][["maxT"]]),
                      ("B", old[old.series == "B"][["maxT"]]),
                      ("S (B precursors)", old[old.series == "S"][["maxT"]])):
        rows.append(dict(series=name, n=len(sub), min=sub.maxT.min(),
                         median=sub.maxT.median(), max=sub.maxT.max(),
                         n_in_domain=int((sub.maxT >= FAMILIAR_THR).sum())))
    ser = pd.DataFrame(rows)
    print(ser.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    header("Internal reference: how familiar the training set is to itself")
    # Leave-one-out max Tanimoto within the master, so the novel numbers have a
    # scale. Computed here rather than quoted from docs.
    rng = np.random.default_rng(cfg.SEED)
    idx = rng.choice(len(axl_fp), size=min(1000, len(axl_fp)), replace=False)
    loo = []
    for i in idx:
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(axl_fp[i], axl_fp))
        sims[i] = -1.0
        loo.append(float(sims.max()))
    loo = np.array(loo)
    print(f"  leave-one-out maxT over {len(idx)} sampled master compounds: "
          f"median {np.median(loo):.3f}, 10th pct {np.percentile(loo, 10):.3f}")
    print(f"  fraction of the master below the 0.40 domain line: "
          f"{float((loo < FAMILIAR_THR).mean()):.3%}")

    header("Substructure evidence from the measured data")
    sub_rows = []
    for name, smarts in SUBSTRUCTS:
        q = Chem.MolFromSmarts(smarts)
        if q is None:
            raise SystemExit(f"bad SMARTS for {name}: {smarts}")
        hit_master = np.array([
            Chem.MolFromSmiles(s).HasSubstructMatch(q) for s in axl_smi])
        hit_br = np.array([
            Chem.MolFromSmiles(s).HasSubstructMatch(q) for s in br.smiles])
        n = int(hit_master.sum())
        y = axl_y[hit_master]
        # The question a precedent count cannot answer on its own: are the Br
        # compounds actually NEAR the compounds that establish the precedent?
        # Sharing a ring system is not the same as sharing a neighbourhood.
        if n:
            ref = [axl_fp[i] for i in np.flatnonzero(hit_master)]
            mt_sub, _, _ = maxt_against(br_fp, ref)
            best_sub = float(mt_sub.max())
        else:
            best_sub = np.nan
        sub_rows.append(dict(
            substructure=name, n_master=n,
            pct_master=100.0 * n / len(axl_smi),
            median_pIC50=float(np.median(y)) if n else np.nan,
            pct_active=100.0 * float((y >= ACT_THR).mean()) if n else np.nan,
            max_pIC50=float(y.max()) if n else np.nan,
            n_br=int(hit_br.sum()),
            best_maxT_br_to_subset=best_sub))
    subs = pd.DataFrame(sub_rows)
    base_med = float(np.median(axl_y))
    base_act = 100.0 * float((axl_y >= ACT_THR).mean())
    print(f"  master baseline: median pIC50 {base_med:.3f}, "
          f"{base_act:.1f}% active at >= {ACT_THR}")
    print(subs.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    header("Murcko scaffolds")
    br_scaf = [MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s))
               for s in br.smiles]
    master_scaf = set()
    for s in axl_smi:
        master_scaf.add(MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)))
    n_shared = sum(1 for s in br_scaf if s in master_scaf)
    print(f"  distinct Br scaffolds: {len(set(br_scaf))}")
    print(f"  master distinct scaffolds: {len(master_scaf)}")
    print(f"  Br scaffolds also present in the master: {n_shared} of {len(br_scaf)}")

    # ---------------------------------------------------------------- figure #
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
    ax = axes[0]
    data = [mt_axl, old[old.series == "f"].maxT.to_numpy(),
            old[old.series == "B"].maxT.to_numpy(), loo]
    names = ["Br\n(n=%d)" % len(mt_axl), "f\n(n=22)", "B\n(n=8)",
             "training\nself (n=%d)" % len(loo)]
    cols = [C_R, C_F, C_B, C_S]
    for i, (d, c) in enumerate(zip(data, cols)):
        ax.scatter(np.full(len(d), i) + rng.normal(0, 0.06, len(d)), d,
                   s=14, color=c, alpha=0.7, edgecolor="none")
        ax.hlines(np.median(d), i - 0.28, i + 0.28, color=INK, lw=1.6)
    ax.axhline(FAMILIAR_THR, color=MUTED, ls="--", lw=1)
    ax.text(3.45, FAMILIAR_THR + 0.01, "domain line 0.40", color=MUTED,
            fontsize=8, ha="right")
    ax.set_xticks(range(4))
    ax.set_xticklabels(names, fontsize=8, color=INK)
    ax.set_ylabel("max Tanimoto to the AXL master", color=INK)
    ax.set_title("Chemical familiarity by series", color=INK, fontsize=10)
    ax.set_ylim(0, 1.02)

    ax = axes[1]
    ax.scatter(out.heavy_atoms, out.maxT_axl_pIC50, s=26, color=C_R)
    for _, r in out.iterrows():
        ax.annotate(r.compound, (r.heavy_atoms, r.maxT_axl_pIC50),
                    fontsize=6.5, color=MUTED,
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(FAMILIAR_THR, color=MUTED, ls="--", lw=1)
    ax.set_xlabel("heavy atoms", color=INK)
    ax.set_ylabel("max Tanimoto to the AXL master", color=INK)
    ax.set_title("Br series: size against familiarity", color=INK, fontsize=10)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)
    print(f"\n  wrote {OUT_FIG}")

    # ------------------------------------------------------------- markdown  #
    L = []
    A = L.append
    A(f"# Br series: chemical domain analysis ({cfg.TRACK} track)")
    A("")
    A("Generated by `22_br_domain_analysis.py`. Max Tanimoto here is against "
      "the **whole master**, not against one split's training rows, so it is "
      "an upper bound on the per-split maxT that phase 5 reports.")
    A("")
    A("## Per compound")
    A("")
    A("| compound | heavy atoms | MolWt | maxT AXL | top-5 mean | maxT pchembl "
      "| maxT AXL+TAM | in domain | nearest neighbour pIC50 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for _, r in out.iterrows():
        A("| %s | %d | %.1f | %.3f | %.3f | %.3f | %.3f | %s | %.2f |"
          % (r.compound, r.heavy_atoms, r.MolWt, r["maxT_axl_pIC50"],
             r["top5_axl_pIC50"], r["maxT_axl_pchembl"], r["maxT_tam_union"],
             "yes" if r["in_domain_0.40"] else "**no**", r["nearest_axl_pIC50"]))
    A("")
    A("## Against the earlier novel sets")
    A("")
    A("| series | n | min | median | max | in domain at 0.40 |")
    A("|---|---|---|---|---|---|")
    for _, r in ser.iterrows():
        A("| %s | %d | %.3f | %.3f | %.3f | %d |"
          % (r.series, r.n, r["min"], r["median"], r["max"], r.n_in_domain))
    A("")
    A(f"Reference: sampling {len(loo)} master compounds and asking how close "
      f"each sits to the rest of the master gives a median of "
      f"**{np.median(loo):.3f}**, with {float((loo < FAMILIAR_THR).mean()):.1%} "
      f"of them below the 0.40 line.")
    A("")
    A("## What the measured data says about these substructures")
    A("")
    A(f"Master baseline: median pIC50 **{base_med:.3f}**, **{base_act:.1f}%** "
      f"active at pIC50 >= {ACT_THR}, n = {len(axl_smi)}.")
    A("")
    A("| substructure | in master | % of master | median pIC50 | % active | "
      "max pIC50 | in Br set | best maxT from Br to that subset |")
    A("|---|---|---|---|---|---|---|---|")
    for _, r in subs.iterrows():
        A("| %s | %d | %.1f%% | %s | %s | %s | %d | %s |"
          % (r.substructure, r.n_master, r.pct_master,
             "n/a" if np.isnan(r.median_pIC50) else "%.3f" % r.median_pIC50,
             "n/a" if np.isnan(r.pct_active) else "%.1f%%" % r.pct_active,
             "n/a" if np.isnan(r.max_pIC50) else "%.2f" % r.max_pIC50,
             r.n_br,
             "n/a" if np.isnan(r.best_maxT_br_to_subset)
             else "%.3f" % r.best_maxT_br_to_subset))
    A("")
    A("A substructure being present in potent compounds is **not** evidence "
      "that the Br series will be potent. These counts describe the training "
      "data, and the Tanimoto numbers above say the Br compounds are not near "
      "those training rows. The table is here to answer whether the chemotype "
      "has any measured precedent at all, which is a different and weaker "
      "question than whether these molecules work.")
    A("")
    A("The last column is the one that settles it. Where a precedent exists, "
      "the closest any Br compound gets to the compounds that establish it is "
      "reported there. A high precedent count next to a low similarity means "
      "the Br series shares a ring system with active compounds without "
      "sharing their neighbourhood, and a fingerprint model has no way to "
      "transfer the precedent across that distance.")
    A("")
    A("## Scaffolds")
    A("")
    A(f"- distinct Murcko scaffolds in the Br set: **{len(set(br_scaf))}**")
    A(f"- distinct Murcko scaffolds in the master: {len(master_scaf)}")
    A(f"- Br scaffolds that also occur in the master: **{n_shared} of "
      f"{len(br_scaf)}**")
    A("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"  wrote {OUT_MD}")


if __name__ == "__main__":
    main()
