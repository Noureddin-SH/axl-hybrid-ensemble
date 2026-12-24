"""
02_domain_comparison.py  --  phase 1, step 2, and GATE 1

Answers one question: is the applicability-domain boundary a property of the
DATA, or partly an artifact of the Morgan FINGERPRINT?

Method. Tanimoto and cosine live on different scales, so comparing 0.25
Tanimoto against 0.71 cosine says nothing. Instead each novel compound is
placed against the training set's OWN internal nearest-neighbour distribution
in the same space, and reported as a percentile of it. That makes the two
spaces directly comparable.

    Morgan space: maxT(novel -> train) vs distribution of maxT(train -> train)
    ChemBERTa space: maxCos(novel -> train) vs distribution of maxCos(train -> train)

GATE 1 is pre-registered below in gate_verdict(), stated before the numbers were
seen, so the threshold cannot drift to fit the result.

Control. The f-series max Tanimoto must reproduce the recorded 0.2619 / 0.2986 /
0.3818 and the training internal median must reproduce 0.853. If those fail,
the fingerprint code here does not match the existing pipeline and nothing else
in this report is trustworthy.

  Run:  python 02_domain_comparison.py   (after 01_embed_chemberta.py)
"""
import tam_config as cfg

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

import matplotlib
matplotlib.use("Agg")                      # headless; PNGs are always saved
import matplotlib.pyplot as plt            # noqa: E402

RDLogger.DisableLog("rdApp.*")

NPZ        = f"{cfg.CACHE_DIR}/chemberta_embeddings.npz"
OUT_CSV    = f"{cfg.RESULTS_DIR}/phase1_domain_comparison.csv"
OUT_MD     = f"{cfg.RESULTS_DIR}/phase1_domain_comparison.md"
OUT_FIG    = f"{cfg.FIG_DIR}/phase1_domain_comparison.png"

# Same generator axl_common.py uses: Morgan r=2, 2048 bits.
MORGAN_RADIUS, MORGAN_BITS = 2, 2048
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS,
                                                 fpSize=MORGAN_BITS)

# Recorded controls from the project notes
CTRL_F_MAXT = (0.2619, 0.2986, 0.3818)     # f-series min / median / max
CTRL_INTERNAL_MEDIAN = 0.853               # training internal median Tanimoto
CTRL_TOL = 5e-4

# dataviz: categorical slots 1 and 2, fixed order, plus a neutral for context.
# Marker shape also differs, so series identity is never carried by colour alone.
C_F, C_B, C_CTX = "#2a78d6", "#eb6834", "#8a8a80"
INK, MUTED = "#1a1a19", "#5c5c55"


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


# --------------------------------------------------------------------------- #
#  similarity
# --------------------------------------------------------------------------- #
def morgan_fps(smiles):
    fps, ok = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(str(s))
        ok.append(m is not None)
        if m is not None:
            fps.append(_gen.GetFingerprint(m))
    return fps, np.array(ok)


def internal_max_tanimoto(fps):
    """For each fp, the max Tanimoto to any OTHER fp in the same set."""
    out = np.empty(len(fps), dtype=np.float64)
    for i, fp in enumerate(fps):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, fps))
        sims[i] = -np.inf                                  # exclude self
        out[i] = sims.max()
    return out


def cross_max_tanimoto(query_fps, ref_fps):
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))
                     for fp in query_fps])


def l2norm(X):
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-9, None)


def internal_max_cosine(X):
    Xn = l2norm(X.astype(np.float64))
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)                           # exclude self
    return S.max(axis=1)


def cross_max_cosine(Q, R):
    return (l2norm(Q.astype(np.float64)) @ l2norm(R.astype(np.float64)).T).max(axis=1)


def pct_rank(values, reference):
    """Percentile of each value within the reference distribution, 0-100."""
    ref = np.sort(reference)
    return np.searchsorted(ref, values, side="right") / len(ref) * 100.0


# --------------------------------------------------------------------------- #
#  GATE 1, pre-registered
# --------------------------------------------------------------------------- #
def gate_verdict(b_pct_morgan, b_pct_cb):
    """Stated before the numbers were computed.

    PASS  the B-series median percentile rank rises by >= 10 points moving from
          Morgan space to ChemBERTa space. ChemBERTa sees these compounds as
          materially less alien, so representation is part of the problem and
          it becomes the primary lever in phase 3.

    FAIL  the rise is < 10 points. The boundary is a property of the data, not
          the fingerprint, and TAM curation in phase 2 carries the weight.

    Neither outcome stops the project. The gate only decides which arm leads.
    """
    delta = float(np.median(b_pct_cb) - np.median(b_pct_morgan))
    return ("PASS" if delta >= 10.0 else "FAIL"), delta


# --------------------------------------------------------------------------- #
#  figure
# --------------------------------------------------------------------------- #
def make_figure(tr_t, tr_c, df, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    for ax, ref, col, xlabel, title in (
            (axes[0], tr_t, "maxT_morgan", "max Tanimoto to training",
             "A. Morgan fingerprint space"),
            (axes[1], tr_c, "maxCos_chemberta", "max cosine to training",
             "B. ChemBERTa embedding space")):
        ax.hist(ref, bins=60, color=C_CTX, alpha=.55, linewidth=0,
                label="training internal NN (n=%d)" % len(ref))
        for series, colr, mark in (("f", C_F, "o"), ("B", C_B, "^")):
            sub = df[df.Series == series]
            ax.plot(sub[col], np.full(len(sub), -len(ref) * 0.012), mark,
                    color=colr, markersize=7, alpha=.9, clip_on=False,
                    label=f"{series}-series (n={len(sub)})")
        ax.axvline(np.median(ref), color=MUTED, lw=1.5, ls="--",
                   label="training median")
        ax.set_xlabel(xlabel, color=INK)
        ax.set_title(title, color=INK, loc="left", fontsize=11)
        ax.grid(axis="y", alpha=.18, lw=.7)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("training compounds", color=INK)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")

    # Panel C: the gate. Paired change in percentile rank, one line per compound.
    ax = axes[2]
    for series, colr, mark in (("f", C_F, "o"), ("B", C_B, "^")):
        sub = df[df.Series == series]
        for _, r in sub.iterrows():
            ax.plot([0, 1], [r.pct_morgan, r.pct_chemberta], "-",
                    color=colr, alpha=.45, lw=1.2)
        ax.plot(np.zeros(len(sub)), sub.pct_morgan, mark, color=colr,
                markersize=7, label=f"{series}-series")
        ax.plot(np.ones(len(sub)), sub.pct_chemberta, mark, color=colr,
                markersize=7)
    ax.set_xlim(-.25, 1.25)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Morgan", "ChemBERTa"], color=INK)
    ax.set_ylabel("percentile of training internal NN distribution", color=INK)
    ax.set_title("C. Does the novelty gap close?", color=INK, loc="left",
                 fontsize=11)
    ax.grid(axis="y", alpha=.18, lw=.7)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    fig.suptitle("Applicability domain of the 30 novel compounds, two "
                 "representation spaces", color=INK, fontsize=12.5, x=.005,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {path}")


# --------------------------------------------------------------------------- #
def main():
    header("Phase 1 step 2: domain comparison, Morgan vs ChemBERTa")

    d = np.load(NPZ, allow_pickle=True)
    m_smiles = d["master_smiles"]
    n_smiles = d["novel_smiles"]
    labels = d["novel_label"]
    series = d["novel_series"]
    print(f"  embeddings  : {NPZ}")
    print(f"  checkpoint  : {d['model_name']}")
    print(f"  master rows : {len(m_smiles)} | novel rows : {len(n_smiles)}")

    header("Morgan fingerprint space")
    m_fps, m_ok = morgan_fps(m_smiles)
    cfg.log_count("master fingerprints built", len(m_smiles), len(m_fps))
    n_fps, n_ok = morgan_fps(n_smiles)
    cfg.log_count("novel fingerprints built", len(n_smiles), len(n_fps))
    if not (m_ok.all() and n_ok.all()):
        raise SystemExit("unparseable SMILES present; row alignment would break")

    print("  computing training internal NN Tanimoto (this is the slow step)...")
    tr_t = internal_max_tanimoto(m_fps)
    nv_t = cross_max_tanimoto(n_fps, m_fps)
    print(f"    training internal median : {np.median(tr_t):.4f}")

    header("ChemBERTa embedding space")
    tr_c = internal_max_cosine(d["master_mean"])
    nv_c = cross_max_cosine(d["novel_mean"], d["master_mean"])
    nv_c_cls = cross_max_cosine(d["novel_cls"], d["master_cls"])
    print(f"    training internal median : {np.median(tr_c):.4f}")

    header("CONTROL: does this reproduce the recorded figures?")
    f_mask = series == "f"
    got = (nv_t[f_mask].min(), float(np.median(nv_t[f_mask])), nv_t[f_mask].max())
    ok_f = all(abs(g - c) < CTRL_TOL for g, c in zip(got, CTRL_F_MAXT))
    ok_i = abs(np.median(tr_t) - CTRL_INTERNAL_MEDIAN) < CTRL_TOL
    print("  f-series maxT  recorded %.4f / %.4f / %.4f" % CTRL_F_MAXT)
    print("                 computed %.4f / %.4f / %.4f   %s"
          % (got + ("PASS" if ok_f else "FAIL",)))
    print("  internal median recorded %.4f | computed %.4f   %s"
          % (CTRL_INTERNAL_MEDIAN, np.median(tr_t), "PASS" if ok_i else "FAIL"))
    controls_ok = ok_f and ok_i
    if not controls_ok:
        print("\n  CONTROLS FAILED. The fingerprint path here does not match the")
        print("  existing pipeline. Treat everything below as unverified.")

    df = pd.DataFrame({
        "Compound": labels, "Series": series,
        "maxT_morgan": nv_t, "maxCos_chemberta": nv_c,
        "maxCos_chemberta_cls": nv_c_cls,
        "pct_morgan": pct_rank(nv_t, tr_t),
        "pct_chemberta": pct_rank(nv_c, tr_c),
    })
    df["pct_shift"] = df.pct_chemberta - df.pct_morgan

    header("GATE 1")
    verdict, delta = gate_verdict(df.pct_morgan[df.Series == "B"],
                                  df.pct_chemberta[df.Series == "B"])
    for s in ("f", "B"):
        sub = df[df.Series == s]
        print(f"  {s}-series (n={len(sub)})")
        print(f"    Morgan    : maxT   median {sub.maxT_morgan.median():.4f} "
              f"| percentile {sub.pct_morgan.median():.2f}")
        print(f"    ChemBERTa : cosine median {sub.maxCos_chemberta.median():.4f} "
              f"| percentile {sub.pct_chemberta.median():.2f}")
        print(f"    shift     : {sub.pct_shift.median():+.2f} percentile points")
    print(f"\n  B-series median shift: {delta:+.2f} points "
          f"(threshold >= +10.00)   -> GATE 1 {verdict}")

    df.sort_values("pct_shift", ascending=False).to_csv(OUT_CSV, index=False)
    print(f"\n  table  -> {OUT_CSV}")
    make_figure(tr_t, tr_c, df, OUT_FIG)
    write_report(df, tr_t, tr_c, verdict, delta, controls_ok, got, ok_f, ok_i)
    print(f"  report -> {OUT_MD}")


def write_report(df, tr_t, tr_c, verdict, delta, controls_ok, got, ok_f, ok_i):
    L = []
    A = L.append
    A("# Phase 1: is the domain boundary the data or the fingerprint?")
    A("")
    A("Frozen `DeepChem/ChemBERTa-77M-MTR` embeddings against Morgan r=2, 2048 "
      "bits, on the locked IC50 master (n=%d) and the 30 novel compounds."
      % len(tr_t))
    A("")
    A("Tanimoto and cosine are not comparable on their raw scales, so each novel "
      "compound is expressed as a **percentile of the training set's own "
      "internal nearest-neighbour distribution** in the same space.")
    A("")
    A("## Control")
    A("")
    A("| quantity | recorded | computed | verdict |")
    A("|---|---|---|---|")
    A("| f-series maxT min / median / max | %.4f / %.4f / %.4f | %.4f / %.4f / %.4f | %s |"
      % (CTRL_F_MAXT + got + ("PASS" if ok_f else "FAIL",)))
    A("| training internal median Tanimoto | %.4f | %.4f | %s |"
      % (CTRL_INTERNAL_MEDIAN, np.median(tr_t), "PASS" if ok_i else "FAIL"))
    A("")
    A("Source of the recorded values: the project notes."
      + ("" if controls_ok else
         " **Controls failed, so the numbers below are not trustworthy.**"))
    A("")
    A("## Result")
    A("")
    A("| series | n | Morgan maxT median | Morgan pct | ChemBERTa cos median | ChemBERTa pct | shift |")
    A("|---|---|---|---|---|---|---|")
    for s in ("f", "B"):
        sub = df[df.Series == s]
        A("| %s | %d | %.4f | %.2f | %.4f | %.2f | %+.2f |"
          % (s, len(sub), sub.maxT_morgan.median(), sub.pct_morgan.median(),
             sub.maxCos_chemberta.median(), sub.pct_chemberta.median(),
             sub.pct_shift.median()))
    A("")
    A("Training internal median: Tanimoto %.4f, cosine %.4f."
      % (np.median(tr_t), np.median(tr_c)))
    A("")
    A("## Gate 1: %s" % verdict)
    A("")
    A("B-series median percentile shift **%+.2f points**, against a "
      "pre-registered threshold of +10.00." % delta)
    A("")
    if verdict == "PASS":
        A("ChemBERTa places these compounds materially closer to the training "
          "set than the fingerprint does, so part of the domain boundary is a "
          "representation artifact. Arm B (ChemBERTa as a third ensemble "
          "branch) becomes the primary lever in phase 3.")
    else:
        A("ChemBERTa does not place these compounds meaningfully closer. The "
          "boundary is a property of the training data, not of the Morgan "
          "fingerprint. Phase 2 (TAM-family expansion) carries the weight, and "
          "arm B should be treated as optional.")
    A("")
    A("## Per-compound")
    A("")
    A("| compound | series | maxT | pct | maxCos | pct | shift |")
    A("|---|---|---|---|---|---|---|")
    for _, r in df.sort_values("pct_shift", ascending=False).iterrows():
        A("| %s | %s | %.4f | %.2f | %.4f | %.2f | %+.2f |"
          % (r.Compound, r.Series, r.maxT_morgan, r.pct_morgan,
             r.maxCos_chemberta, r.pct_chemberta, r.pct_shift))
    A("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
