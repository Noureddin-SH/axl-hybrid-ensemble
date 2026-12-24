"""
03_anisotropy_check.py  --  phase 1, robustness check on GATE 1

Gate 1 failed on raw cosine. Before that is believed, one objection has to be
closed: transformer sentence embeddings are notoriously ANISOTROPIC. They
occupy a narrow cone, so almost every pair looks similar and raw cosine loses
discriminating power. Panel B of the phase-1 figure shows it plainly, with the
training internal nearest-neighbour cosine median at 0.9948.

If ChemBERTa really does separate these compounds but cosine cannot see it, the
gate verdict would be an artifact of the metric rather than a property of the
representation. This script tests that by re-running the gate under three
geometries:

    raw        cosine on the embeddings as they come out
    centred    subtract the TRAINING mean, then cosine (standard anisotropy fix)
    whitened   PCA-whiten on TRAINING statistics, then cosine (full decorrelation)

Centring and whitening are fit on training rows only and applied to the novel
compounds, mirroring the per-fold scaling rule the rest of the project uses.

The gate verdict stands only if it survives all three.

  Run:  python 03_anisotropy_check.py   (after 01 and 02)
"""
import tam_config as cfg

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt            # noqa: E402

NPZ     = f"{cfg.CACHE_DIR}/chemberta_embeddings.npz"
OUT_MD  = f"{cfg.RESULTS_DIR}/phase1_anisotropy_check.md"
OUT_CSV = f"{cfg.RESULTS_DIR}/phase1_anisotropy_check.csv"
OUT_FIG = f"{cfg.FIG_DIR}/phase1_anisotropy_check.png"

GATE_THRESHOLD = 10.0        # same pre-registered threshold as 02
C_F, C_B, C_CTX = "#2a78d6", "#eb6834", "#8a8a80"
INK = "#1a1a19"


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def l2norm(X):
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-9, None)


def geometry(train, novel, mode):
    """Return (train, novel) transformed. Statistics come from train only."""
    tr = train.astype(np.float64)
    nv = novel.astype(np.float64)
    if mode == "raw":
        return tr, nv
    mu = tr.mean(axis=0, keepdims=True)
    tr_c, nv_c = tr - mu, nv - mu
    if mode == "centred":
        return tr_c, nv_c
    if mode == "whitened":
        # PCA whitening on training covariance; eigenvalues floored for stability
        cov = np.cov(tr_c, rowvar=False)
        w, V = np.linalg.eigh(cov)
        W = V / np.sqrt(np.clip(w, 1e-8, None))
        return tr_c @ W, nv_c @ W
    raise ValueError(mode)


def internal_and_cross(tr, nv):
    trn, nvn = l2norm(tr), l2norm(nv)
    S = trn @ trn.T
    np.fill_diagonal(S, -np.inf)
    return S.max(axis=1), (nvn @ trn.T).max(axis=1)


def pct_rank(values, reference):
    ref = np.sort(reference)
    return np.searchsorted(ref, values, side="right") / len(ref) * 100.0


def mean_random_pair_cosine(X, n=200_000, seed=cfg.SEED):
    """Anisotropy magnitude: mean cosine between random distinct pairs."""
    rng = np.random.default_rng(seed)
    Xn = l2norm(X.astype(np.float64))
    i = rng.integers(0, len(Xn), n)
    j = rng.integers(0, len(Xn), n)
    keep = i != j
    return float((Xn[i[keep]] * Xn[j[keep]]).sum(axis=1).mean())


def main():
    header("Phase 1 robustness: is GATE 1 an anisotropy artifact?")

    d = np.load(NPZ, allow_pickle=True)
    tr_emb, nv_emb = d["master_mean"], d["novel_mean"]
    series = d["novel_series"]
    labels = d["novel_label"]
    b = series == "B"
    f = series == "f"

    # Morgan percentiles are geometry-independent; reuse them from step 2.
    prev = pd.read_csv(f"{cfg.RESULTS_DIR}/phase1_domain_comparison.csv")
    prev = prev.set_index("Compound").loc[list(labels)]
    pct_morgan = prev["pct_morgan"].values

    aniso = mean_random_pair_cosine(tr_emb)
    print(f"  mean cosine between random training pairs : {aniso:.4f}")
    print("  (near 1.0 means a narrow cone, i.e. severe anisotropy)")

    rows, summary = [], []
    for mode in ("raw", "centred", "whitened"):
        tr_g, nv_g = geometry(tr_emb, nv_emb, mode)
        tr_nn, nv_max = internal_and_cross(tr_g, nv_g)
        pct = pct_rank(nv_max, tr_nn)
        shift_b = float(np.median(pct[b]) - np.median(pct_morgan[b]))
        shift_f = float(np.median(pct[f]) - np.median(pct_morgan[f]))
        verdict = "PASS" if shift_b >= GATE_THRESHOLD else "FAIL"
        summary.append(dict(mode=mode,
                            train_internal_median=float(np.median(tr_nn)),
                            B_pct=float(np.median(pct[b])),
                            f_pct=float(np.median(pct[f])),
                            B_shift=shift_b, f_shift=shift_f,
                            verdict=verdict))
        for lab, s, p in zip(labels, series, pct):
            rows.append(dict(Compound=lab, Series=s, geometry=mode, pct=p))
        print(f"\n  {mode:9s} train internal median cosine {np.median(tr_nn):.4f}")
        print(f"            B-series percentile {np.median(pct[b]):6.2f} "
              f"| shift {shift_b:+6.2f}  -> {verdict}")
        print(f"            f-series percentile {np.median(pct[f]):6.2f} "
              f"| shift {shift_f:+6.2f}")

    sm = pd.DataFrame(summary)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    header("VERDICT")
    survived = (sm.verdict == "FAIL").all()
    if survived:
        print("  Gate 1 FAILS under all three geometries.")
        print("  The negative result is not an anisotropy artifact.")
    else:
        passing = sm[sm.verdict == "PASS"]["mode"].tolist()
        print(f"  Gate 1 PASSES under: {passing}")
        print("  The raw-cosine FAIL was a metric artifact. Re-open arm B.")

    make_figure(sm, pct_morgan, b, f, OUT_FIG)
    write_report(sm, aniso, survived)
    print(f"\n  table  -> {OUT_CSV}")
    print(f"  figure -> {OUT_FIG}")
    print(f"  report -> {OUT_MD}")


def make_figure(sm, pct_morgan, b, f, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = np.arange(len(sm) + 1)
    b_vals = [float(np.median(pct_morgan[b]))] + sm.B_pct.tolist()
    f_vals = [float(np.median(pct_morgan[f]))] + sm.f_pct.tolist()
    ax.plot(x, f_vals, "-o", color=C_F, markersize=8, lw=2, label="f-series")
    ax.plot(x, b_vals, "-^", color=C_B, markersize=8, lw=2, label="B-series")
    ax.axhline(float(np.median(pct_morgan[b])) + GATE_THRESHOLD, color=C_CTX,
               ls="--", lw=1.4, label=f"gate 1 threshold (+{GATE_THRESHOLD:.0f} pts)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Morgan"] + [m.capitalize() for m in sm["mode"]], color=INK)
    ax.set_ylabel("percentile of training internal NN distribution", color=INK)
    ax.set_title("Gate 1 under three embedding geometries", color=INK,
                 loc="left", fontsize=11.5)
    ax.grid(axis="y", alpha=.18, lw=.7)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(sm, aniso, survived):
    L = []
    A = L.append
    A("# Phase 1 robustness check: is Gate 1 an anisotropy artifact?")
    A("")
    A("Transformer embeddings occupy a narrow cone, so raw cosine can lose "
      "discriminating power. Mean cosine between random distinct training "
      f"pairs is **{aniso:.4f}**; the closer to 1.0, the more severe.")
    A("")
    A("Centring and whitening are fit on training rows only and applied to the "
      "novel compounds, mirroring the per-fold scaling rule used elsewhere in "
      "the project.")
    A("")
    A("| geometry | train internal median cosine | B-series pct | B shift | f shift | gate 1 |")
    A("|---|---|---|---|---|---|")
    for _, r in sm.iterrows():
        A("| %s | %.4f | %.2f | %+.2f | %+.2f | %s |"
          % (r["mode"], r.train_internal_median, r.B_pct, r.B_shift,
             r.f_shift, r.verdict))
    A("")
    A(f"Threshold: B-series median shift >= +{GATE_THRESHOLD:.2f} percentile points.")
    A("")
    A("## Verdict")
    A("")
    if survived:
        A("Gate 1 **fails under all three geometries**. The negative result is a "
          "property of the representation, not of the cosine metric. Whitening "
          "spreads the training distribution out substantially and the novel "
          "compounds still do not move into it.")
        A("")
        A("A frozen ChemBERTa encoder does not place the f-series or the "
          "B-series meaningfully closer to the AXL training set than Morgan "
          "fingerprints do. Arm B is demoted to optional and phase 2, the "
          "TAM-family expansion, carries the weight.")
    else:
        A("Gate 1 **passes under at least one geometry**, so the raw-cosine "
          "failure was a metric artifact. Arm B should be re-opened, using the "
          "passing geometry as the similarity definition.")
    A("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
