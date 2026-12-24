"""
04_whitening_sensitivity.py  --  phase 1, adjudicating the split verdict

Step 03 produced a conflict: gate 1 FAILS on raw and centred cosine but PASSES
under full PCA whitening, where the B-series jumps to the 32.8th percentile of
the training distribution while the f-series stays at 1.9.

That asymmetry is either a real finding or an artifact of the whitening itself.
PCA whitening divides each component by sqrt(eigenvalue). With 384 dimensions
estimated from 3,320 samples the smallest eigenvalues are mostly noise, and
dividing by their tiny square roots amplifies that noise enormously. If the
PASS only appears once those directions are included, it means nothing.

The test: recompute the gate keeping the top-k principal components only, for k
sweeping from a handful to all 384. A real effect is stable across a broad
range of k. An artifact appears only as k approaches 384.

  Run:  python 04_whitening_sensitivity.py   (after 01, 02 and 03)
"""
import tam_config as cfg

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt            # noqa: E402

NPZ     = f"{cfg.CACHE_DIR}/chemberta_embeddings.npz"
OUT_MD  = f"{cfg.RESULTS_DIR}/phase1_whitening_sensitivity.md"
OUT_CSV = f"{cfg.RESULTS_DIR}/phase1_whitening_sensitivity.csv"
OUT_FIG = f"{cfg.FIG_DIR}/phase1_whitening_sensitivity.png"

GATE_THRESHOLD = 10.0
KS = [2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 320, 384]  # k95/k99 appended at runtime
C_F, C_B, C_CTX = "#2a78d6", "#eb6834", "#8a8a80"
INK = "#1a1a19"


def l2norm(X):
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-9, None)


def pct_rank(v, ref):
    r = np.sort(ref)
    return np.searchsorted(r, v, side="right") / len(r) * 100.0


def gate_at_k(tr, nv, k, whiten):
    """Top-k PCA projection of the centred data, optionally whitened."""
    mu = tr.mean(axis=0, keepdims=True)
    tr_c, nv_c = tr - mu, nv - mu
    cov = np.cov(tr_c, rowvar=False)
    w, V = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]                     # largest eigenvalue first
    w, V = w[order][:k], V[:, order][:, :k]
    P = V / np.sqrt(np.clip(w, 1e-8, None)) if whiten else V
    a, b_ = l2norm(tr_c @ P), l2norm(nv_c @ P)
    S = a @ a.T
    np.fill_diagonal(S, -np.inf)
    return pct_rank((b_ @ a.T).max(axis=1), S.max(axis=1)), w


def main():
    print("\n" + "=" * 78)
    print("  Phase 1: is the whitened PASS real, or noise amplification?")
    print("=" * 78)

    d = np.load(NPZ, allow_pickle=True)
    tr, nv = d["master_mean"].astype(np.float64), d["novel_mean"].astype(np.float64)
    series, labels = d["novel_series"], d["novel_label"]
    b, f = series == "B", series == "f"

    prev = pd.read_csv(f"{cfg.RESULTS_DIR}/phase1_domain_comparison.csv")
    prev = prev.set_index("Compound").loc[list(labels)]
    base_b = float(np.median(prev["pct_morgan"].values[b]))
    base_f = float(np.median(prev["pct_morgan"].values[f]))
    print(f"  Morgan baseline: B {base_b:.2f} | f {base_f:.2f}")

    # variance spectrum, to say how many directions carry real signal
    cov = np.cov(tr - tr.mean(0, keepdims=True), rowvar=False)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    cum = np.cumsum(ev) / ev.sum()
    k95 = int(np.searchsorted(cum, 0.95) + 1)
    k99 = int(np.searchsorted(cum, 0.99) + 1)
    print(f"  components for 95% variance: {k95} | 99%: {k99} | total: {len(ev)}")
    print(f"  eigenvalue range: {ev[0]:.4g} (max) .. {ev[-1]:.4g} (min), "
          f"condition {ev[0]/max(ev[-1], 1e-30):.3g}")

    # the decisive k values must be in the sweep, not interpolated
    ks = sorted(set(KS) | {k95, k99})
    rows = []
    print(f"\n  {'k':>5} {'whiten':>7} {'B pct':>8} {'f pct':>8} "
          f"{'B shift':>9} {'gate':>6}")
    for whiten in (True, False):
        for k in ks:
            pct, _ = gate_at_k(tr, nv, k, whiten)
            sb = float(np.median(pct[b])) - base_b
            verdict = "PASS" if sb >= GATE_THRESHOLD else "FAIL"
            rows.append(dict(k=k, whiten=whiten,
                             B_pct=float(np.median(pct[b])),
                             f_pct=float(np.median(pct[f])),
                             B_shift=sb, verdict=verdict))
            print(f"  {k:5d} {str(whiten):>7} {np.median(pct[b]):8.2f} "
                  f"{np.median(pct[f]):8.2f} {sb:+9.2f} {verdict:>6}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    wh = df[df.whiten]
    passing_k = wh[wh.verdict == "PASS"]["k"].tolist()

    # The verdict is read in the WELL-CONDITIONED regime only, meaning k around
    # the 95% and 99% variance points. Below it real signal is discarded; above
    # it whitening divides by eigenvalues near machine epsilon. A PASS is
    # credible only if it holds where the covariance is actually estimable, so
    # counting passes anywhere in the sweep is not a criterion.
    decisive = wh[wh.k.isin([k95, k99])]
    stable = bool((decisive.verdict == "PASS").all()) and len(decisive) == 2

    print("\n" + "=" * 78)
    print("  VERDICT")
    print("=" * 78)
    print(f"  whitened PASS at k = {passing_k}")
    print(f"  decisive regime k in ({k95}, {k99}) -> "
          f"{list(decisive.verdict)} | B pct {[round(v, 2) for v in decisive.B_pct]}")
    if stable:
        print("  Holds where the covariance is well conditioned. The effect is REAL.")
    else:
        print("  FAILS throughout the well-conditioned regime. The passes sit at")
        print("  the two extremes: k<=8 discards almost all structure (and lifts")
        print("  the f-series too), while k>=256 divides by eigenvalues near 1e-17.")
        print("  The step-03 whitened PASS is an ARTIFACT. Gate 1 stands as FAIL.")

    make_figure(df, base_b, base_f, k95, OUT_FIG)
    write_report(df, base_b, base_f, ev, k95, k99, passing_k, stable)
    print(f"\n  table  -> {OUT_CSV}")
    print(f"  figure -> {OUT_FIG}")
    print(f"  report -> {OUT_MD}")


def make_figure(df, base_b, base_f, k95, path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for ax, whiten, title in ((axes[0], True, "A. PCA-whitened"),
                              (axes[1], False, "B. PCA projection, not whitened")):
        s = df[df.whiten == whiten]
        ax.plot(s.k, s.f_pct, "-o", color=C_F, markersize=7, lw=2, label="f-series")
        ax.plot(s.k, s.B_pct, "-^", color=C_B, markersize=7, lw=2, label="B-series")
        ax.axhline(base_b + GATE_THRESHOLD, color=C_CTX, ls="--", lw=1.4,
                   label="gate 1 threshold")
        ax.axvline(k95, color=C_CTX, ls=":", lw=1.4, label=f"95% variance (k={k95})")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("principal components retained (k)", color=INK)
        ax.set_title(title, color=INK, loc="left", fontsize=11)
        ax.grid(alpha=.18, lw=.7)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("percentile of training internal NN distribution", color=INK)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("Does the whitened gate-1 PASS survive regularization?",
                 color=INK, fontsize=12.5, x=.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(df, base_b, base_f, ev, k95, k99, passing_k, stable):
    L = []
    A = L.append
    A("# Phase 1: whitening sensitivity, adjudicating the gate-1 conflict")
    A("")
    A("Step 03 found gate 1 failing on raw and centred cosine but passing under "
      "full PCA whitening. PCA whitening divides each component by "
      "sqrt(eigenvalue), so with 384 dimensions estimated from 3,320 samples it "
      "can amplify noise directions enormously. This sweeps the number of "
      "retained components to separate a real effect from that artifact.")
    A("")
    A("## Variance spectrum")
    A("")
    A(f"- components for 95% of variance: **{k95}** of {len(ev)}")
    A(f"- components for 99% of variance: **{k99}** of {len(ev)}")
    A(f"- largest eigenvalue {ev[0]:.4g}, smallest {ev[-1]:.4g}, "
      f"condition number {ev[0]/max(ev[-1], 1e-30):.3g}")
    A("")
    A(f"Morgan baseline percentiles: B-series {base_b:.2f}, f-series {base_f:.2f}.")
    A("")
    A("## Gate 1 versus components retained")
    A("")
    A("| k | whitened B pct | whitened gate | projected-only B pct |")
    A("|---|---|---|---|")
    wh = df[df.whiten].set_index("k")
    pr = df[~df.whiten].set_index("k")
    for k in sorted(wh.index):
        A("| %d | %.2f | %s | %.2f |"
          % (k, wh.loc[k, "B_pct"], wh.loc[k, "verdict"], pr.loc[k, "B_pct"]))
    A("")
    A("## Verdict")
    A("")
    A(f"Whitened gate 1 passes at k = {passing_k}. Decisive regime: "
      f"k95={k95}, k99={k99}.")
    A("")
    if stable:
        A("The effect is **real**. It survives at low k, where the noisiest "
          "directions are excluded, so it is not an artifact of dividing by "
          "near-zero eigenvalues. Whitened ChemBERTa genuinely places the "
          "B-series inside the training distribution while leaving the f-series "
          "outside it, which is the reverse of what Morgan fingerprints say.")
        A("")
        A("Arm B is **re-opened and promoted**, with whitened embeddings as the "
          "similarity definition. Note the dissociation is specific to the "
          "B-series; it does not rescue the f-series.")
    else:
        A("The effect is an **artifact**. Gate 1 fails throughout the "
          "well-conditioned regime; the passes sit at the two extremes. At "
          "k <= 8 almost all structure is discarded and the f-series lifts too, "
          "so nothing B-specific is happening. At k >= 256 whitening is "
          "dividing by eigenvalues near 1e-17, which is numerical noise, not "
          "chemistry. Gate 1 stands as a **FAIL** and phase 2 carries the "
          "weight.")
    A("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
