"""
15_domain_rank_check.py  --  is the phase 5 anti-correlation a problem?

Phase 5 found Spearman rho between max Tanimoto and predicted pIC50 of -0.619
across the 30 novel compounds: the less familiar a compound, the higher the
model scored it. That looked alarming, and it was reported as "the signature of
an artifact", which overstated what the evidence supported.

**The alarm rests on a conflation that this script exists to resolve.** Two
different correlations were being compared as if they were the same quantity:

  rho(true, predicted)   ranking SKILL. The size experiment measured 0.513 on
                         75 labelled out-of-domain compounds. This is the only
                         direct evidence that ranking survives out of domain.
  rho(maxT, predicted)   how prediction varies with FAMILIARITY. Phase 5
                         measured -0.619. It involves no true values at all and
                         therefore says nothing about skill.

Phase 5 could not have measured ranking ability, because none of the 30 novel
compounds has ever been synthesized. So it neither confirms nor refutes the
0.513, and nothing about the size experiment changed.

  Run:  python -u 15_domain_rank_check.py     (CPU, seconds)


THE QUESTION THIS ACTUALLY ANSWERS
----------------------------------
On compounds that DO have labels, do the two correlations coexist? If a negative
rho(maxT, predicted) shows up on labelled compounds while rho(true, predicted)
stays positive, then the phase 5 pattern is benign and is not evidence against
the ranking. If instead rho(true, predicted) collapses wherever
rho(maxT, predicted) goes negative, the worry was justified.

Three tests, all on data already on disk:

1. **Labelled slices by domain band.** Per band, both correlations side by side,
   plus R2 and MCC. Bands below MIN_QUOTE_N compounds are pooled across
   configurations rather than quoted per seed, and the pooling is labelled,
   because pooling predictions from six different models is a weaker estimate
   than a within-model one.
2. **Within-series novel correlation.** The -0.619 may be a two-group effect
   rather than a trend: the B-series is both less familiar AND scored higher, so
   a between-series difference alone reproduces it. Computing rho inside each
   series separately separates the two explanations.
3. **Confounders.** Does prediction track a gross structural property, heavy
   atom count, molecular weight, or the number of set fingerprint bits, rather
   than chemistry? Run on both the novel compounds and the labelled test sets,
   because a confounder that appears in both is a property of the model, not of
   the novel set.

Nothing here retrains anything.
"""
import tam_config as cfg

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from scipy.stats import spearmanr
from sklearn.metrics import matthews_corrcoef, r2_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt            # noqa: E402

RDLogger.DisableLog("rdApp.*")

OUT_CSV = f"{cfg.RESULTS_DIR}/phase3_domain_rank_check_{cfg.TRACK}.csv"
OUT_MD = f"{cfg.RESULTS_DIR}/phase3_domain_rank_check_{cfg.TRACK}.md"
OUT_FIG = f"{cfg.FIG_DIR}/phase3_domain_rank_check_{cfg.TRACK}.png"
MAXT_NPZ = f"{cfg.CACHE_DIR}/arm3b_maxt_{cfg.TRACK}.npz"
PHASE5_CSV = f"{cfg.RESULTS_DIR}/phase5_novel_predictions_{cfg.TRACK}.csv"

SEEDS = [42, 79, 137]
REGIMES = ("random", "scaffold")
ACT_THR = 7.0
MIN_QUOTE_N = 20                           # below this, do not quote a rho
BANDS = [(0.0, 0.40), (0.40, 0.55), (0.55, 0.70), (0.70, 1.01)]
BAND_NAMES = ["<0.40", "0.40-0.55", "0.55-0.70", ">=0.70"]

# The recorded size-experiment result this script is testing against.
SIZE_EXP = dict(slice="novel (maxT<0.40)", n=75, rho=0.513, R2=-0.001, MCC=0.000)

MORGAN_RADIUS, MORGAN_BITS = 2, 2048
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS,
                                                 fpSize=MORGAN_BITS)

C_SKILL, C_FAM, C_CTX = "#2a78d6", "#eb6834", "#8a8a80"
INK, MUTED = "#1a1a19", "#5c5c55"


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def rho_or_none(a, b, n_min=MIN_QUOTE_N):
    """Spearman rho, or NaN when the sample is too small to mean anything."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < n_min or len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return np.nan
    return float(spearmanr(a, b).statistic)


def descriptors(smiles):
    """-> (heavy atoms, MolWt, number of set Morgan bits) per molecule."""
    ha, mw, bits = [], [], []
    for s in smiles:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            ha.append(np.nan); mw.append(np.nan); bits.append(np.nan)
            continue
        ha.append(m.GetNumHeavyAtoms())
        mw.append(Descriptors.MolWt(m))
        arr = np.zeros(MORGAN_BITS, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(_gen.GetFingerprint(m), arr)
        bits.append(int(arr.sum()))
    return np.array(ha, float), np.array(mw, float), np.array(bits, float)


def main():
    header(f"Does the phase 5 anti-correlation survive on LABELLED compounds? "
           f"({cfg.TRACK})")
    print("  rho(true, pred) is ranking SKILL.  rho(maxT, pred) is the phase 5")
    print("  pattern. The question is whether they coexist.")
    print(f"  size experiment, for reference: {SIZE_EXP['slice']} n={SIZE_EXP['n']}, "
          f"rho(true,pred)={SIZE_EXP['rho']}")

    maxt = np.load(MAXT_NPZ)
    rows, pooled = [], {n: dict(y=[], p=[], m=[]) for n in BAND_NAMES}

    # ---- test 1: labelled slices ------------------------------------------ #
    for regime in REGIMES:
        for seed in SEEDS:
            d = np.load(f"{cfg.CACHE_DIR}/arm3a_oof_{regime}_seed{seed}.npz",
                        allow_pickle=True)
            y = np.asarray(d["y_test"], float)
            p = np.asarray(d["test_blend"], float)
            mt = maxt[f"{regime}_{seed}_test"]
            if not (len(y) == len(p) == len(mt)):
                raise SystemExit(
                    f"[{regime} seed {seed}] length mismatch: y {len(y)}, "
                    f"pred {len(p)}, maxT {len(mt)}.")
            for (lo, hi), name in zip(BANDS, BAND_NAMES):
                m = (mt >= lo) & (mt < hi)
                pooled[name]["y"].extend(y[m])
                pooled[name]["p"].extend(p[m])
                pooled[name]["m"].extend(mt[m])
                rows.append(dict(
                    regime=regime, seed=seed, band=name, n=int(m.sum()),
                    rho_skill=rho_or_none(y[m], p[m]),
                    rho_familiarity=rho_or_none(mt[m], p[m]),
                    R2=(r2_score(y[m], p[m]) if m.sum() >= MIN_QUOTE_N
                        else np.nan)))

    df = pd.DataFrame(rows)
    header("Test 1: labelled test compounds, per domain band")
    print(f"  per regime, mean +/- population std over {len(SEEDS)} seeds; "
          f"bands under {MIN_QUOTE_N} compounds are not quoted")
    print(f"\n  {'regime':9s} {'band':11s} {'n':>6s} {'rho(true,pred)':>18s} "
          f"{'rho(maxT,pred)':>18s} {'R2':>16s}")
    for regime in REGIMES:
        for name in BAND_NAMES:
            s = df[(df.regime == regime) & (df.band == name)]
            n = s.n.mean()
            sk, fa, r2 = s.rho_skill, s.rho_familiarity, s.R2
            f = lambda v: ("not quoted" if np.all(np.isnan(v))
                           else f"{np.nanmean(v):+.3f} +/- {np.nanstd(v):.3f}")
            print(f"  {regime:9s} {name:11s} {n:6.1f} {f(sk):>18s} "
                  f"{f(fa):>18s} {f(r2):>16s}")

    header("Test 1b: the same bands, POOLED across all six configurations")
    print("  Pooling mixes six different models, so this is a weaker estimate")
    print("  than a within-model one. It exists because the <0.40 band holds")
    print("  only 2 to 9 compounds per configuration.")
    prows = []
    print(f"\n  {'band':11s} {'n':>5s} {'rho(true,pred)':>16s} "
          f"{'rho(maxT,pred)':>16s} {'R2':>9s} {'MCC':>9s}")
    for name in BAND_NAMES:
        y = np.array(pooled[name]["y"]); p = np.array(pooled[name]["p"])
        m = np.array(pooled[name]["m"])
        sk, fa = rho_or_none(y, p), rho_or_none(m, p)
        r2 = r2_score(y, p) if len(y) >= MIN_QUOTE_N else np.nan
        yt, yp = (y >= ACT_THR).astype(int), (p >= ACT_THR).astype(int)
        mcc = (matthews_corrcoef(yt, yp)
               if len(y) >= MIN_QUOTE_N and len(np.unique(yt)) > 1 else np.nan)
        prows.append(dict(band=name, n=len(y), rho_skill=sk,
                          rho_familiarity=fa, R2=r2, MCC=mcc))
        g = lambda v: "n/a" if np.isnan(v) else f"{v:+.3f}"
        print(f"  {name:11s} {len(y):5d} {g(sk):>16s} {g(fa):>16s} "
              f"{g(r2):>9s} {g(mcc):>9s}")
    dpool = pd.DataFrame(prows)

    # ---- test 2: within-series novel correlation -------------------------- #
    header("Test 2: is the novel -0.619 a trend, or a two-group difference?")
    n5 = pd.read_csv(PHASE5_CSV)
    w = n5.groupby(["compound", "series"]).agg(
        maxT=("maxT", "mean"), pred=("predicted", "mean")).reset_index()
    all_rho = rho_or_none(w.maxT, w.pred, n_min=10)
    print(f"  all 30 compounds        : rho(maxT,pred) = {all_rho:+.3f}")
    srows = [dict(subset="all 30", n=len(w), rho=all_rho)]
    for s in ("f", "B"):
        g = w[w.series == s]
        r = rho_or_none(g.maxT, g.pred, n_min=8)
        srows.append(dict(subset=f"{s}-series", n=len(g), rho=r))
        print(f"  {s}-series only ({len(g):2d} compounds) : "
              f"rho(maxT,pred) = {'n/a' if np.isnan(r) else f'{r:+.3f}'}")
    for s in ("f", "B"):
        g = w[w.series == s]
        print(f"    {s}: maxT {g.maxT.mean():.3f} [{g.maxT.min():.3f}, "
              f"{g.maxT.max():.3f}]   predicted {g.pred.mean():.3f}")
    gap = (w[w.series == "B"].pred.mean() - w[w.series == "f"].pred.mean())
    print(f"  between-series gap in prediction: {gap:+.3f} pIC50 units")
    dser = pd.DataFrame(srows)

    # ---- test 3: confounders ---------------------------------------------- #
    header("Test 3: does prediction track a gross structural property?")
    crows = []
    ha, mw, bits = descriptors(w.compound.map(
        dict(zip(n5.compound, n5.smiles))).tolist())
    for nm, v in (("heavy atoms", ha), ("MolWt", mw), ("set bits", bits)):
        r = rho_or_none(v, w.pred, n_min=10)
        crows.append(dict(subset="novel 30", feature=nm, rho=r))
        print(f"  novel 30      rho({nm:12s}, pred) = {r:+.3f}")
    # Against TRUE activity as well, not only against the prediction. If size
    # correlates with measured potency in this dataset, then a model that
    # tracks size is tracking real chemistry rather than inventing a bias.
    for regime in REGIMES:
        acc = {k: [] for k in ("heavy atoms", "MolWt", "set bits")}
        acc_true = {k: [] for k in acc}
        for seed in SEEDS:
            d = np.load(f"{cfg.CACHE_DIR}/arm3a_oof_{regime}_seed{seed}.npz",
                        allow_pickle=True)
            p = np.asarray(d["test_blend"], float)
            y = np.asarray(d["y_test"], float)
            h2, m2, b2 = descriptors([str(s) for s in d["test_smiles"]])
            for nm, v in (("heavy atoms", h2), ("MolWt", m2), ("set bits", b2)):
                acc[nm].append(rho_or_none(v, p))
                acc_true[nm].append(rho_or_none(v, y))
        for nm in acc:
            crows.append(dict(subset=f"test {regime}, vs prediction",
                              feature=nm, rho=float(np.nanmean(acc[nm]))))
            crows.append(dict(subset=f"test {regime}, vs TRUE",
                              feature=nm, rho=float(np.nanmean(acc_true[nm]))))
            print(f"  test {regime:8s} rho({nm:12s}, pred) = "
                  f"{np.nanmean(acc[nm]):+.3f} +/- {np.nanstd(acc[nm]):.3f}   "
                  f"| vs TRUE = {np.nanmean(acc_true[nm]):+.3f} +/- "
                  f"{np.nanstd(acc_true[nm]):.3f}")
    dconf = pd.DataFrame(crows)

    header("Test 3b: is the B-series simply bigger than the f-series?")
    smi_of = dict(zip(n5.compound, n5.smiles))
    for s in ("f", "B"):
        g = w[w.series == s]
        h3, m3, b3 = descriptors(g.compound.map(smi_of).tolist())
        print(f"  {s}-series (n={len(g):2d}): heavy atoms {np.nanmean(h3):5.1f}, "
              f"MolWt {np.nanmean(m3):6.1f}, set bits {np.nanmean(b3):5.1f}, "
              f"predicted {g.pred.mean():.3f}")
        crows.append(dict(subset=f"{s}-series mean", feature="heavy atoms",
                          rho=float(np.nanmean(h3))))
    dconf = pd.DataFrame(crows)

    pd.concat([
        df.assign(test="1 labelled slices"),
        dpool.assign(test="1b pooled"),
        dser.assign(test="2 within series"),
        dconf.assign(test="3 confounders"),
    ], ignore_index=True).to_csv(OUT_CSV, index=False)

    make_figure(dpool, w)
    write_report(df, dpool, dser, dconf, w, gap)
    header("Done")
    print(f"  table  -> {OUT_CSV}")
    print(f"  report -> {OUT_MD}")
    print(f"  figure -> {OUT_FIG}")


def make_figure(dpool, w):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    x = np.arange(len(dpool))
    ax.bar(x - 0.2, dpool.rho_skill, 0.38, color=C_SKILL,
           label="rho(true, pred): ranking skill")
    ax.bar(x + 0.2, dpool.rho_familiarity, 0.38, color=C_FAM,
           label="rho(maxT, pred): the phase 5 pattern")
    ax.axhline(0, color=INK, lw=0.9)
    ax.axhline(SIZE_EXP["rho"], ls="--", color=C_CTX, lw=1.2,
               label=f"size experiment, rho {SIZE_EXP['rho']}")
    ax.set_xticks(x)
    ax.set_xticklabels(dpool.band, color=INK)
    ax.set_xlabel("max Tanimoto band (pooled over 6 configurations)", color=INK)
    ax.set_ylabel("Spearman rho", color=INK)
    ax.set_title("A. Do skill and the pattern coexist?", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    for s, colour, marker in (("f", C_SKILL, "o"), ("B", C_FAM, "s")):
        g = w[w.series == s]
        ax.plot(g.maxT, g.pred, marker, color=colour, ms=7, label=f"{s}-series")
    ax.set_xlabel("max Tanimoto to the training set", color=INK)
    ax.set_ylabel("predicted pIC50", color=INK)
    ax.set_title("B. Two groups, or one trend?", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9)

    for ax in axes:
        ax.tick_params(colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def write_report(df, dpool, dser, dconf, w, gap):
    L = []
    A = L.append
    A(f"# Does the phase 5 anti-correlation undermine the ranking? ({cfg.TRACK})")
    A("")
    A("## The conflation this resolves")
    A("")
    A("Two different correlations were being compared as if they were one:")
    A("")
    A("| quantity | what it measures | where it came from |")
    A("|---|---|---|")
    A(f"| `rho(true, predicted)` | ranking **skill** | size experiment, "
      f"**{SIZE_EXP['rho']}** on {SIZE_EXP['n']} labelled out-of-domain compounds |")
    A("| `rho(maxT, predicted)` | how prediction varies with **familiarity** | "
      "phase 5, **-0.619**, on 30 compounds with no labels |")
    A("")
    A("Phase 5 involves no true values, so it could not have measured ranking "
      "ability and does not bear on the 0.513. Nothing about the size "
      "experiment changed.")
    A("")

    A("## Test 1: on labelled compounds, do the two coexist?")
    A("")
    A("Pooled across all six configurations, which mixes six models and is "
      "therefore a weaker estimate than a within-model one. It is used because "
      "the tightest band holds only 2 to 9 compounds per configuration.")
    A("")
    A("| band | n | rho(true, pred) | rho(maxT, pred) | R2 | MCC |")
    A("|---|---|---|---|---|---|")
    for _, r in dpool.iterrows():
        g = lambda v: "not quoted" if np.isnan(v) else f"{v:+.3f}"
        A("| %s | %d | %s | %s | %s | %s |"
          % (r.band, r.n, g(r.rho_skill), g(r.rho_familiarity), g(r.R2),
             g(r.MCC)))
    A("")
    A("Per regime, mean +/- population std over three seeds:")
    A("")
    A("| regime | band | n | rho(true, pred) | rho(maxT, pred) |")
    A("|---|---|---|---|---|")
    for regime in REGIMES:
        for name in BAND_NAMES:
            s = df[(df.regime == regime) & (df.band == name)]
            f = lambda v: ("not quoted" if np.all(np.isnan(v))
                           else f"{np.nanmean(v):+.3f} +/- {np.nanstd(v):.3f}")
            A("| %s | %s | %.1f | %s | %s |"
              % (regime, name, s.n.mean(), f(s.rho_skill),
                 f(s.rho_familiarity)))
    A("")

    A("## Test 2: trend, or two groups?")
    A("")
    A("| subset | n | rho(maxT, predicted) |")
    A("|---|---|---|")
    for _, r in dser.iterrows():
        A("| %s | %d | %s |" % (r.subset, r.n,
                                "not quoted" if np.isnan(r.rho)
                                else f"{r.rho:+.3f}"))
    A("")
    A(f"The two series differ by **{gap:+.3f} pIC50 units** in mean prediction. "
      f"If the within-series correlations are weak while the all-30 figure is "
      f"strong, the -0.619 is a between-group difference, not a trend: the "
      f"model scores triazole-thiones above quinolinones, and the "
      f"triazole-thiones happen to sit at slightly lower max Tanimoto.")
    A("")

    A("## Test 3: confounders")
    A("")
    A("| subset | feature | rho with prediction |")
    A("|---|---|---|")
    for _, r in dconf.iterrows():
        A("| %s | %s | %s |" % (r.subset, r.feature,
                                "not quoted" if np.isnan(r.rho)
                                else f"{r.rho:+.3f}"))
    A("")
    A("A confounder that appears on the labelled test sets as well as on the "
      "novel compounds is a property of the model, not something peculiar to "
      "the novel set. the project notes already records that size "
      "is not the domain failure axis; this extends that test to the "
      "predictions themselves.")
    A("")
    A("## Files")
    A("")
    A(f"- `{OUT_CSV}` every number above")
    A(f"- `{OUT_FIG}` skill against the pattern, and the two series")
    A("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
