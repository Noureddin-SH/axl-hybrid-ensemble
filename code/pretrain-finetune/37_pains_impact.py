"""
What do the 60 unfiltered PAINS compounds in the 3,797 master cost the reported
numbers?  READ-ONLY, CPU, about a minute.

BACKGROUND. The code audit (finding H2, the project notes)
found that `data-expansion/09_axl_expansion.py` kept the standardized SMILES
from `03_curate.standardise()` and discarded its PAINS flag, so compounds the
original curation had removed were re-admitted into the expanded master that
all three reported configurations train on. This script is the audit's
"option 1": the part that can be measured from files already on disk.

WHAT IT MEASURES
  1 the flag        re-derives the PAINS flag for all 3,797 compounds with the
                    RDKit catalog `03_curate.py` uses. Expected, from the
                    audit: 60 flagged, every one among the 477 additions and
                    none among the locked 3,320. Printed as a check on this
                    script, not taken on trust.
  2 the test side   how many flagged compounds fall in each held-out test
                    split, and each reported configuration's held-out metrics
                    recomputed with them dropped. Per regime, mean and
                    population std over the three seeds, which is the
                    project's reporting rule.
  3 the neighbours  whether a flagged compound is the nearest master compound
                    to any of the 73 or the 44, and how many of those have one
                    within the paper's Tanimoto 0.50, on the fingerprint the
                    model uses (pf_config.SEARCH_FEATURES: Morgan radius 2,
                    2,048 bits, chirality on).

WHAT IT CANNOT MEASURE. How much the 60 shaped the fitted models. Dropping them
from a metric removes their contribution to the SCORE; only retraining without
them removes their contribution to the WEIGHTS. That retrain is the sensitivity
analysis recorded in the project notes, "STATE,", and this measurement is its
"before".

HOW A TEST ROW IS IDENTIFIED. `results/blend_sweep_preds_test_*.csv` carries
regime, seed, measured, tab and gat, with no compound column. The sweep wrote
those rows in `zip(y_te,...)` order straight from `get_split(regime, seed)`
(15_blend_sweep.py:829 and :1008), and `get_split` is deterministic given the
master, so row i is row i of that split. The alignment is PROVED per split
rather than assumed: the stored `measured` column is compared against the
split's own pIC50, after a length check, which is the label guard trap 8
prescribes. A mismatch stops the script.

THE THREE CONFIGURATIONS and the blend each is reported at:
  ranking   _big        w000, graph only
  accuracy  _384tuned   w025, 25% tabular
  balanced  _warmfix2   w050, 50-50
A run tag never appears in the paper; the names do.

OUTPUTS, none of which any other script reads
  results/pains_impact_test_metrics.csv   per configuration, regime and blend:
                                          all rows against PAINS-free
  results/pains_impact_compounds.csv      the flagged compounds, with the
                                          splits they land in
  results/pains_impact_neighbours.csv     per evaluation compound: nearest
                                          master compound, and nearest flagged
  results/pains_impact.md                 the summary

Run:  cd code/pretrain-finetune
      conda activate drug_discovery
      python -u 37_pains_impact.py
"""
import importlib.util
import os
import sys

os.environ.setdefault("ABL_ARM", "pretrained")

import numpy as np
import pandas as pd

import pf_config as C

ARM = "pretrained"
# tag -> (paper name, headline blend). The tag is how the files on disk are
# named; the name is what the paper calls it.
CONFIGS = [("big", "ranking", "w000"),
           ("384tuned", "accuracy", "w025"),
           ("warmfix2", "balanced", "w050")]
BLENDS = [0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0]
TANIMOTO_CUT = 0.50            # the single threshold the paper uses
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def blend_name(w):
    return f"w{int(round(w * 100)):03d}"


def pains_catalog():
    """The catalog `data-expansion/03_curate.py` builds, constructed here the
    same way rather than imported across folders."""
    from rdkit.Chem import FilterCatalog
    p = FilterCatalog.FilterCatalogParams()
    p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(p)


def main():
    C.banner("PAINS impact on the reported numbers (read-only)")
    from rdkit import Chem, RDLogger, DataStructs
    RDLogger.DisableLog("rdApp.*")

    import ablation_config as A
    A.set_arm(ARM)
    A.FEATURES[ARM] = dict(C.SEARCH_FEATURES)
    A.features_banner()

    import axl_common
    # Trap 1: MASTER_CSV must be set on axl_common, which is where
    # _load_master reads it, and before the first get_split call, which caches.
    axl_common.MASTER_CSV = C.RUN_MASTER_CSV
    from axl_common import compute_metrics, get_split, morgan_gen
    from scipy.stats import spearmanr

    say("# PAINS impact, measured")
    say("")
    say("Computed by `code/pretrain-finetune/37_pains_impact.py`, read-only, "
        "from predictions already on disk. Nothing was trained.")
    say("")
    say(f"- master: `{os.path.basename(C.RUN_MASTER_CSV)}`")
    say(f"- fingerprint: Morgan radius {C.SEARCH_FEATURES['morgan_radius']}, "
        f"{C.SEARCH_FEATURES['morgan_bits']} bits, chirality "
        f"{'on' if C.SEARCH_FEATURES['morgan_chirality'] else 'off'}")
    say("")

    # ---- 1. the flag -------------------------------------------------------
    master = pd.read_csv(C.RUN_MASTER_CSV)
    cat = pains_catalog()
    smi = master["Clean_Isomeric_SMILES"].astype(str)
    mols = [Chem.MolFromSmiles(s) for s in smi]
    n_bad = sum(m is None for m in mols)
    flag = np.array([bool(cat.HasMatch(m)) if m is not None else False
                     for m in mols])
    locked_n = 3320
    n_locked = int(flag[:locked_n].sum())
    n_added = int(flag[locked_n:].sum())
    say("## 1. The flag, re-derived")
    say("")
    say(f"- master compounds: {len(master):,}"
        + (f" ({n_bad} unparseable, treated as unflagged)" if n_bad else ""))
    say(f"- PAINS-flagged in the locked first {locked_n:,}: **{n_locked}**")
    say(f"- PAINS-flagged among the {len(master) - locked_n} additions: "
        f"**{n_added}**")
    say(f"- total flagged: **{int(flag.sum())}** "
        f"({100 * flag.mean():.2f}% of the master)")
    say("")
    if (n_locked, n_added) == (0, 60):
        say("This reproduces the audit exactly (0 and 60), so the flag used "
            "below is the audit's flag.")
    else:
        say(f"**NOTE: the audit recorded 0 and 60; this run gives "
            f"{n_locked} and {n_added}.** The difference must be explained "
            f"before the numbers below are quoted.")
    say("")
    act = master["pIC50"].to_numpy(float) >= C.ACT_THR
    say(f"Of the {int(flag.sum())} flagged compounds, "
        f"{int((flag & act).sum())} are labelled active (pIC50 >= "
        f"{C.ACT_THR}) and {int((flag & ~act).sum())} inactive; their pIC50 "
        f"runs {master['pIC50'][flag].min():.2f} to "
        f"{master['pIC50'][flag].max():.2f} (median "
        f"{master['pIC50'][flag].median():.2f}, master median "
        f"{master['pIC50'].median():.2f}).")
    say("")

    flagged_smi = set(smi[flag])

    # ---- 2. the test side --------------------------------------------------
    say("## 2. The held-out test splits")
    say("")
    rows_m, rows_c, split_counts = [], [], []
    for regime in C.REGIMES:
        for seed in C.SEEDS:
            _, _, te = get_split(regime, seed)
            te_smi = te["Isomeric_SMILES"].astype(str).to_numpy()
            te_y = te["pIC50"].to_numpy(float)
            is_p = np.array([s in flagged_smi for s in te_smi])
            split_counts.append(dict(regime=regime, seed=seed, n_test=len(te),
                                     n_pains=int(is_p.sum())))
            for s in te_smi[is_p]:
                rows_c.append(dict(smiles=s, regime=regime, seed=seed))

            for tag, name, _hl in CONFIGS:
                p = os.path.join(C.RESULTS_DIR,
                                 f"blend_sweep_preds_test_{tag}.csv")
                if not os.path.exists(p):
                    sys.exit(f"  STOP: missing {os.path.basename(p)}")
                d = pd.read_csv(p)
                d = d[(d["regime"] == regime) & (d["seed"] == seed)]
                # THE LABEL GUARD. Length first: np.allclose on mismatched
                # shapes raises a broadcast error instead of the message that
                # is wanted here.
                if len(d) != len(te):
                    sys.exit(f"  STOP: {tag} {regime}/{seed} has {len(d)} "
                             f"prediction rows against {len(te)} test rows. "
                             f"The predictions were not made on this split.")
                if not np.allclose(d["measured"].to_numpy(float), te_y,
                                   atol=1e-8):
                    sys.exit(f"  STOP: {tag} {regime}/{seed} measured values "
                             f"do not match this split's labels. Row i is not "
                             f"compound i and nothing below would be valid.")
                tab = d["tab"].to_numpy(float)
                gat = d["gat"].to_numpy(float)
                for w in BLENDS:
                    pr = w * tab + (1.0 - w) * gat
                    for subset, keep in (("all", np.ones(len(te), bool)),
                                         ("pains_free", ~is_p)):
                        mm = compute_metrics(te_y[keep], pr[keep])
                        rho = float(spearmanr(te_y[keep], pr[keep]).statistic)
                        rows_m.append(dict(
                            config=name, tag=tag, regime=regime, seed=seed,
                            blend=blend_name(w), subset=subset,
                            n=int(keep.sum()), R2=mm["R2"], RMSE=mm["RMSE"],
                            MAE=mm["MAE"], Spearman=rho))

    sc = pd.DataFrame(split_counts)
    met = pd.DataFrame(rows_m)
    say("Flagged compounds per test split:")
    say("")
    say("| regime | seed | test compounds | flagged | share |")
    say("|---|---|---|---|---|")
    for r in sc.itertuples(index=False):
        say(f"| {r.regime} | {r.seed} | {r.n_test:,} | {r.n_pains} | "
            f"{100 * r.n_pains / max(r.n_test, 1):.2f}% |")
    say("")

    # Mean and population std over the three seeds, per the project's rule.
    agg = (met.groupby(["config", "regime", "blend", "subset"])
           [["R2", "RMSE", "MAE", "Spearman"]]
           .agg(["mean", lambda x: float(np.std(x, ddof=0))]))
    agg.columns = [f"{a}_{'mean' if b == 'mean' else 'sd'}"
                   for a, b in agg.columns]
    agg = agg.reset_index()

    say("Each configuration at its reported blend. Mean +/- population std "
        "over seeds 42, 79 and 137. The scaffold regime leads, per the "
        "standing rule; the two regimes are never averaged together.")
    say("")
    for regime in ("scaffold", "random"):
        say(f"**{regime} regime**")
        say("")
        say("| configuration | n | R2 all | R2 PAINS-free | delta | "
            "RMSE all | RMSE PAINS-free | delta |")
        say("|---|---|---|---|---|---|---|---|")
        for tag, name, hl in CONFIGS:
            a = agg[(agg.config == name) & (agg.regime == regime)
                    & (agg.blend == hl)]
            al = a[a.subset == "all"].iloc[0]
            pf = a[a.subset == "pains_free"].iloc[0]
            nn = int(met[(met.config == name) & (met.regime == regime)
                         & (met.blend == hl)
                         & (met.subset == "pains_free")]["n"].mean())
            say(f"| {name} ({hl}) | {nn} | "
                f"{al.R2_mean:.4f} +/- {al.R2_sd:.4f} | "
                f"{pf.R2_mean:.4f} +/- {pf.R2_sd:.4f} | "
                f"{pf.R2_mean - al.R2_mean:+.4f} | "
                f"{al.RMSE_mean:.4f} +/- {al.RMSE_sd:.4f} | "
                f"{pf.RMSE_mean:.4f} +/- {pf.RMSE_sd:.4f} | "
                f"{pf.RMSE_mean - al.RMSE_mean:+.4f} |")
        say("")

    # The largest move anywhere in the grid, so the verdict is not read off
    # the headline blends alone.
    piv = agg.pivot_table(index=["config", "regime", "blend"],
                          columns="subset",
                          values=["R2_mean", "RMSE_mean", "Spearman_mean"])
    d_r2 = (piv[("R2_mean", "pains_free")] - piv[("R2_mean", "all")])
    d_rm = (piv[("RMSE_mean", "pains_free")] - piv[("RMSE_mean", "all")])
    d_rho = (piv[("Spearman_mean", "pains_free")]
             - piv[("Spearman_mean", "all")])
    say("Largest movement anywhere in the grid of three configurations x two "
        "regimes x seven blends:")
    say("")
    for lbl, s in (("R2", d_r2), ("RMSE", d_rm), ("Spearman", d_rho)):
        i = s.abs().idxmax()
        say(f"- {lbl}: **{s.loc[i]:+.4f}** at {i[0]}, {i[1]}, {i[2]}")
    say("")
    say(f"The project's stated noise threshold is 0.02, and three replicates "
        f"of one configuration's ranking spread 0.019. Every movement above "
        f"is to be read against that.")
    say("")

    # ---- 3. the neighbours -------------------------------------------------
    say("## 3. Are the flagged compounds near the evaluation sets?")
    say("")
    gen = morgan_gen()

    def fps(smiles):
        out, keep = [], []
        for s in smiles:
            m = Chem.MolFromSmiles(str(s))
            if m is not None:
                out.append(gen.GetFingerprint(m))
                keep.append(str(s))
        return out, keep

    m_fp, m_smi = fps(smi)
    m_isp = np.array([s in flagged_smi for s in m_smi])
    rows_n = []
    for setname, path, col, labcol in (
            # All 74 rows, one of which has no measured pIC50. Named for what
            # it is: the audit (L105) found 'ext73' used elsewhere for 74 rows.
            ("external_74", C.EXTERNAL_74_CSV, C.ISO_COL, "Label"),
            ("novel_44", C.NOVEL_44_CSV, C.ISO_COL,
             "Graph label in document")):
        d = pd.read_csv(path)
        labels = (d[labcol].astype(str) if labcol in d.columns
                  else pd.Series([f"{setname}_{i}" for i in range(len(d))]))
        for lab, s in zip(labels, d[col].astype(str)):
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            sims = np.array(DataStructs.BulkTanimotoSimilarity(
                gen.GetFingerprint(m), m_fp))
            j = int(sims.argmax())
            jp = int(np.where(m_isp, sims, -1).argmax())
            rows_n.append(dict(
                set=setname, label=lab,
                max_tanimoto=float(sims[j]),
                nearest_is_pains=bool(m_isp[j]),
                max_tanimoto_pains=float(sims[jp]) if m_isp.any() else np.nan,
                pains_within_cut=bool(m_isp.any()
                                      and sims[jp] >= TANIMOTO_CUT)))
    nb = pd.DataFrame(rows_n)
    say("| set | compounds | nearest master compound is flagged | a flagged "
        f"compound within {TANIMOTO_CUT:.2f} | highest Tanimoto to a flagged "
        "compound |")
    say("|---|---|---|---|---|")
    for setname in nb["set"].unique():
        s = nb[nb["set"] == setname]
        say(f"| {setname} | {len(s)} | {int(s.nearest_is_pains.sum())} | "
            f"{int(s.pains_within_cut.sum())} | "
            f"{s.max_tanimoto_pains.max():.3f} |")
    say("")
    say("A flagged compound inside the similarity cut of an evaluation "
        "compound is the case where its presence in training could have "
        "shaped that compound's prediction directly.")
    say("")

    # ---- write -------------------------------------------------------------
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    met.to_csv(os.path.join(C.RESULTS_DIR,
                            "pains_impact_test_metrics.csv"), index=False)
    cdf = pd.DataFrame(rows_c)
    if len(cdf):
        cdf = (cdf.groupby("smiles")
               .agg(splits=("regime", lambda g: len(g)),
                    where=("regime", lambda g: ""))
               .reset_index())
        w = (pd.DataFrame(rows_c)
             .assign(k=lambda d: d.regime + ":" + d.seed.astype(str))
             .groupby("smiles")["k"].agg(lambda g: " ".join(sorted(g))))
        cdf["where"] = cdf["smiles"].map(w)
    else:
        cdf = pd.DataFrame(columns=["smiles", "splits", "where"])
    pains_tbl = master.loc[flag, ["Clean_Isomeric_SMILES", "IC50_nM",
                                  "pIC50", "Source"]].copy()
    pains_tbl = pains_tbl.merge(cdf, left_on="Clean_Isomeric_SMILES",
                                right_on="smiles", how="left").drop(
        columns=["smiles"])
    pains_tbl["splits"] = pains_tbl["splits"].fillna(0).astype(int)
    pains_tbl.to_csv(os.path.join(C.RESULTS_DIR,
                                  "pains_impact_compounds.csv"), index=False)
    nb.to_csv(os.path.join(C.RESULTS_DIR,
                           "pains_impact_neighbours.csv"), index=False)
    say(f"Of the {int(flag.sum())} flagged compounds, "
        f"{int((pains_tbl['splits'] > 0).sum())} appear in at least one of "
        f"the six test splits; the rest were in training or validation "
        f"throughout.")
    with open(os.path.join(C.RESULTS_DIR, "pains_impact.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n  -> results/pains_impact.md, pains_impact_test_metrics.csv, "
          "pains_impact_compounds.csv, pains_impact_neighbours.csv")


if __name__ == "__main__":
    sys.exit(main())
