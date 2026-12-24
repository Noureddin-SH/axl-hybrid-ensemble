"""
07_gate2_coverage.py  --  phase 2, step 3: GATE 2

Does adding MERTK and TYRO3 chemistry bring the novel compounds inside the
applicability domain? Asked before any model is trained, because if the answer
is no then arm C has nothing to work with and phase 3 should be re-planned.

GATE 2 is pre-registered below in gate_verdict(), and its threshold is not
arbitrary. the project notes splits the size-regime test set at
max Tanimoto 0.40 and reports:

    novel   (maxT < 0.40): rho 0.513, R2 -0.001, MCC 0.000
    familiar(maxT >= 0.40): rho 0.695, R2 +0.420, MCC 0.364

So 0.40 is the empirical boundary where this model stops being calibrated. The
gate asks whether TAM expansion carries the B-series across it.

Control, as always: max Tanimoto of the f-series against the AXL master alone
must reproduce the recorded 0.2619 / 0.2986 / 0.3818.

  Run:  python 07_gate2_coverage.py   (after 06_tam_curate.py)
"""
import tam_config as cfg

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt            # noqa: E402

RDLogger.DisableLog("rdApp.*")

TAM_CSV = cfg.tracked("tam_master_mertk_tyro3_clean.csv")
OUT_CSV = f"{cfg.RESULTS_DIR}/phase2_gate2_coverage_{cfg.TRACK}.csv"
OUT_MD = f"{cfg.RESULTS_DIR}/phase2_gate2_coverage_{cfg.TRACK}.md"
OUT_FIG = f"{cfg.FIG_DIR}/phase2_gate2_coverage_{cfg.TRACK}.png"

FAMILIAR_THR = 0.40          # from the project notes
MIN_SHIFT = 0.05             # "meaningful" movement in median maxT
CTRL_F_MAXT = (0.2619, 0.2986, 0.3818)
CTRL_TOL = 5e-4

_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
C_F, C_B, C_CTX = "#2a78d6", "#eb6834", "#8a8a80"
INK = "#1a1a19"


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def fps_of(smiles):
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(str(s))
        if m is not None:
            out.append(_gen.GetFingerprint(m))
    return out


def max_sim_and_arg(query_fps, ref_fps):
    """Max Tanimoto to the reference set, plus the index of the neighbour."""
    best, arg = [], []
    for fp in query_fps:
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))
        best.append(float(sims.max()))
        arg.append(int(sims.argmax()))
    return np.array(best), np.array(arg)


def gate_verdict(b_axl, b_union):
    """Pre-registered, stated before the numbers were computed.

    PASS     median B-series maxT against the union reaches FAMILIAR_THR (0.40),
             the empirical boundary where this model becomes calibrated. TAM
             expansion solves the problem for this series; arm C proceeds.

    PARTIAL  median rises by at least MIN_SHIFT (0.05) but stays below 0.40.
             Real but insufficient movement. Arm C is worth training, and the
             B-series still cannot be predicted reliably.

    FAIL     median rises by less than MIN_SHIFT. TAM chemistry contains nothing
             closer to this series than AXL already did. Arm C cannot help
             these compounds, and phase 3 should be re-planned around phase 4
             (honest interval reporting) instead.
    """
    m_axl, m_union = float(np.median(b_axl)), float(np.median(b_union))
    shift = m_union - m_axl
    if m_union >= FAMILIAR_THR:
        return "PASS", shift, m_axl, m_union
    if shift >= MIN_SHIFT:
        return "PARTIAL", shift, m_axl, m_union
    return "FAIL", shift, m_axl, m_union


def main():
    header("Phase 2 step 3: GATE 2, does TAM expansion extend the domain?")

    axl = pd.read_csv(cfg.MASTER_CSV)
    tam = pd.read_csv(TAM_CSV)
    novel = pd.read_csv(cfg.NOVEL_CSV, encoding="utf-8-sig")
    novel["Series"] = novel[cfg.NOVEL_LABEL_COL].map(cfg.series_of)

    axl_smi = axl["Clean_Isomeric_SMILES"].astype(str).tolist()
    tam_smi = tam["Clean_Isomeric_SMILES"].astype(str).tolist()
    tam_new_smi = [s for s in tam_smi if s not in set(axl_smi)]
    union_smi = axl_smi + tam_new_smi

    print(f"  AXL master        : {len(axl_smi)}")
    print(f"  TAM set           : {len(tam_smi)}")
    print(f"  TAM new only      : {len(tam_new_smi)}")
    print(f"  union             : {len(union_smi)}")

    header("Fingerprints")
    fp_axl, fp_tamnew, fp_union = fps_of(axl_smi), fps_of(tam_new_smi), fps_of(union_smi)
    cfg.log_count("AXL fingerprints", len(axl_smi), len(fp_axl))
    cfg.log_count("TAM-new fingerprints", len(tam_new_smi), len(fp_tamnew))
    cfg.log_count("union fingerprints", len(union_smi), len(fp_union))
    fp_novel = fps_of(novel[cfg.NOVEL_ISO_COL].astype(str))
    cfg.log_count("novel fingerprints", len(novel), len(fp_novel))

    header("Max Tanimoto against each reference set")
    t_axl, _ = max_sim_and_arg(fp_novel, fp_axl)
    t_tam, a_tam = max_sim_and_arg(fp_novel, fp_tamnew)
    t_uni, a_uni = max_sim_and_arg(fp_novel, fp_union)

    df = pd.DataFrame({
        "Compound": novel[cfg.NOVEL_LABEL_COL].astype(str),
        "Series": novel["Series"],
        "maxT_AXL": t_axl,
        "maxT_TAMnew": t_tam,
        "maxT_union": t_uni,
        "shift_maxT": t_uni - t_axl,
        "nearest_in_union": [union_smi[i] for i in a_uni],
        "nearest_is_TAM": [i >= len(axl_smi) for i in a_uni],
    })

    header("CONTROL")
    f = df.Series == "f"
    got = (df.maxT_AXL[f].min(), float(df.maxT_AXL[f].median()), df.maxT_AXL[f].max())
    ok = all(abs(g - c) < CTRL_TOL for g, c in zip(got, CTRL_F_MAXT))
    print("  f-series maxT vs AXL master")
    print("    recorded %.4f / %.4f / %.4f" % CTRL_F_MAXT)
    print("    computed %.4f / %.4f / %.4f   %s" % (got + ("PASS" if ok else "FAIL",)))
    if not ok:
        print("    CONTROL FAILED; everything below is unverified.")

    header("Result")
    for s in ("f", "B"):
        sub = df[df.Series == s]
        print(f"  {s}-series (n={len(sub)})")
        print(f"    maxT vs AXL   : {sub.maxT_AXL.median():.4f}")
        print(f"    maxT vs TAMnew: {sub.maxT_TAMnew.median():.4f}")
        med_shift = sub["shift_maxT"].median()
        print(f"    maxT vs union : {sub.maxT_union.median():.4f}  "
              f"(shift {med_shift:+.4f})")
        print(f"    above {FAMILIAR_THR}: {(sub.maxT_union >= FAMILIAR_THR).sum()}/{len(sub)}")
        print(f"    nearest neighbour is a TAM compound: "
              f"{int(sub.nearest_is_TAM.sum())}/{len(sub)}")

    b = df.Series == "B"
    verdict, shift, m_axl, m_uni = gate_verdict(df.maxT_AXL[b], df.maxT_union[b])
    header(f"GATE 2: {verdict}")
    print(f"  B-series median maxT {m_axl:.4f} -> {m_uni:.4f}  (shift {shift:+.4f})")
    print(f"  thresholds: PASS at >= {FAMILIAR_THR}, PARTIAL at shift >= {MIN_SHIFT}")

    df.sort_values("shift_maxT", ascending=False).to_csv(OUT_CSV, index=False)
    make_figure(df, OUT_FIG)
    write_report(df, verdict, shift, m_axl, m_uni, got, ok,
                 len(axl_smi), len(tam_new_smi), len(union_smi))
    print(f"\n  table  -> {OUT_CSV}")
    print(f"  figure -> {OUT_FIG}")
    print(f"  report -> {OUT_MD}")


def make_figure(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    for s, colr, mark in (("f", C_F, "o"), ("B", C_B, "^")):
        sub = df[df.Series == s]
        for _, r in sub.iterrows():
            ax.plot([0, 1], [r.maxT_AXL, r.maxT_union], "-", color=colr,
                    alpha=.45, lw=1.2)
        ax.plot(np.zeros(len(sub)), sub.maxT_AXL, mark, color=colr, markersize=7,
                label=f"{s}-series")
        ax.plot(np.ones(len(sub)), sub.maxT_union, mark, color=colr, markersize=7)
    ax.axhline(FAMILIAR_THR, color=C_CTX, ls="--", lw=1.5,
               label=f"familiar threshold ({FAMILIAR_THR})")
    ax.set_xlim(-.25, 1.25)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["AXL master\n(3,320)", "AXL + TAM\n(5,401)"], color=INK)
    ax.set_ylabel("max Tanimoto to training set", color=INK)
    ax.set_title("A. Does TAM expansion close the gap?", color=INK, loc="left",
                 fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    ax = axes[1]
    width = 0.38
    idx = np.arange(2)
    for i, (s, colr) in enumerate((("f", C_F), ("B", C_B))):
        sub = df[df.Series == s]
        ax.bar(idx + i * width, [sub.maxT_AXL.median(), sub.maxT_union.median()],
               width, color=colr, label=f"{s}-series median")
    ax.axhline(FAMILIAR_THR, color=C_CTX, ls="--", lw=1.5)
    ax.set_xticks(idx + width / 2)
    ax.set_xticklabels(["AXL only", "AXL + TAM"], color=INK)
    ax.set_ylabel("median max Tanimoto", color=INK)
    ax.set_title("B. Median shift", color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5)

    for a in axes:
        a.grid(axis="y", alpha=.18, lw=.7)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.suptitle("Gate 2: applicability domain after TAM-family expansion",
                 color=INK, fontsize=12.5, x=.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(df, verdict, shift, m_axl, m_uni, got, ok, n_axl, n_new, n_uni):
    L = []
    A = L.append
    A("# Phase 2, Gate 2: does TAM-family expansion extend the domain?")
    A("")
    A(f"AXL master {n_axl} structures, plus {n_new} genuinely new MERTK/TYRO3 "
      f"structures, union {n_uni}.")
    A("")
    A("## Control")
    A("")
    A("| quantity | recorded | computed | verdict |")
    A("|---|---|---|---|")
    A("| f-series maxT vs AXL, min / median / max | %.4f / %.4f / %.4f | "
      "%.4f / %.4f / %.4f | %s |" % (CTRL_F_MAXT + got + ("PASS" if ok else "FAIL",)))
    A("")
    A("## Result")
    A("")
    A("| series | n | maxT vs AXL | maxT vs TAM-new | maxT vs union | shift | above 0.40 |")
    A("|---|---|---|---|---|---|---|")
    for s in ("f", "B"):
        sub = df[df.Series == s]
        A("| %s | %d | %.4f | %.4f | %.4f | %+.4f | %d/%d |"
          % (s, len(sub), sub.maxT_AXL.median(), sub.maxT_TAMnew.median(),
             sub.maxT_union.median(), sub["shift_maxT"].median(),
             int((sub.maxT_union >= FAMILIAR_THR).sum()), len(sub)))
    A("")
    A("## Gate 2: %s" % verdict)
    A("")
    A("B-series median max Tanimoto **%.4f -> %.4f**, a shift of **%+.4f**. "
      "The threshold for PASS is reaching %.2f, the boundary at which "
      "the project notes records the model becoming calibrated "
      "(R2 +0.420 above it, -0.001 below)." % (m_axl, m_uni, shift, FAMILIAR_THR))
    A("")
    if verdict == "PASS":
        A("TAM expansion carries the B-series into the calibrated regime. Arm C "
          "proceeds as planned.")
    elif verdict == "PARTIAL":
        A("Real but insufficient movement. Arm C is still worth training on the "
          "union, but the B-series remains outside the regime where this model "
          "produces reliable values, so phase 4 interval reporting stays "
          "essential.")
    else:
        A("TAM chemistry contains nothing closer to this series than the AXL "
          "master already did. Adding MERTK and TYRO3 data cannot make these "
          "compounds predictable. Phase 3 arm C should be reconsidered, and the "
          "effort redirected to phase 4, honest interval reporting.")
    A("")
    A("## Per-compound")
    A("")
    A("| compound | series | maxT AXL | maxT union | shift | nearest is TAM |")
    A("|---|---|---|---|---|---|")
    for _, r in df.sort_values("shift_maxT", ascending=False).iterrows():
        A("| %s | %s | %.4f | %.4f | %+.4f | %s |"
          % (r.Compound, r.Series, r.maxT_AXL, r.maxT_union, r.shift_maxT,
             "yes" if r.nearest_is_TAM else "no"))
    A("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
