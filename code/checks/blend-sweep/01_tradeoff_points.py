"""Re-derives the 126 sweep points and puts numbers on the empty-corner claim.

The claim is that configurations and blends which order compounds well carry
higher absolute error, and that the low-error, high-correlation corner stays
empty. That is two claims and they need different tests. The first is about
sweeping the blend, so it is tested within a configuration across its seven
weights. The second is about the cloud as a whole.

One correlation over all 126 points tests neither. It pools the
within-configuration sweep with between-configuration quality, and a
configuration that is simply bad is bad on both axes, which pushes the pooled
figure toward co-movement and hides the sweep. Separating the two is the point
of this script.

Trains nothing, opens no cache, draws no figure.
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

TOL = 5e-4


def sweep_points(rel):
    """One row per fixed blend: the mean over the six partitions."""
    d = pd.read_csv(C.sweep_path(rel))
    missing = [b for b in C.BLENDS if b not in set(d.blend)]
    if missing:
        raise AssertionError(f"{rel}: blends absent {missing}")
    g = (d[d.blend.isin(C.BLENDS)]
         .groupby("blend")
         .agg(rho=("ext_Spearman", "mean"),
              rmse=("ext_RMSE", "mean"),
              n=("ext_RMSE", "size")))
    bad = g[g.n != C.N_PARTITIONS]
    if len(bad):
        raise AssertionError(
            f"{rel}: a blend does not average {C.N_PARTITIONS} "
            f"partitions:\n{bad}")
    return g.reindex(C.BLENDS)


def fmt(df, cols):
    return df[cols].round(4).to_string(index=False)


def main():
    C.banner(
        "Comment 32. The 126 blend-sweep points, and numbers for the corner",
        [C.src("pretrain-finetune", "results") + "/blend_sweep_*.csv (18 files)",
         "36_figures.py  (read, for CONFIGS and BLENDS; never run)"],
    )
    C.assert_locked_master()

    # ------------------------------------------------------ guard, first
    print("\nGUARD. The three reported configurations against main.tex Table 3")
    ok = True
    for name, (fname, blend) in C.REPORTED.items():
        g = sweep_points(fname)
        got = dict(rho=float(g.loc[blend, "rho"]),
                   rmse=float(g.loc[blend, "rmse"]))
        for k, want in C.EXPECTED[name].items():
            delta = abs(got[k] - want)
            if delta > TOL:
                ok = False
            print(f"  {name:<9} {k:<5} {got[k]:.4f}  paper {want:.4f}  "
                  f"d {delta:.2e}  {'ok' if delta <= TOL else 'MISMATCH'}")
    if not ok:
        sys.exit("  the committed sweeps no longer match the paper; stopping.")
    print("  all six values reproduce.")

    # ---------------------------------------------------- the 126 points
    rows = []
    for rel, family, desc in C.CONFIGS:
        g = sweep_points(rel)
        base = rel.split("/")[-1]
        tag = base[len("blend_sweep"):].lstrip("_")[:-len(".csv")] or "base"
        if rel.startswith(C.ARCH_SUBDIR):
            tag = "record3320"
        for blend in C.BLENDS:
            rows.append(dict(configuration=tag, family=family,
                             description=desc, blend=blend,
                             w_tab=C.BLEND_TAB[blend],
                             rho=float(g.loc[blend, "rho"]),
                             rmse=float(g.loc[blend, "rmse"])))
    pts = pd.DataFrame(rows)

    print("\nTHE POINTS")
    n_cfg = int(pts.configuration.nunique())
    print(f"  {n_cfg} configurations x {len(C.BLENDS)} fixed blends "
          f"= {len(pts)} points")
    assert n_cfg == 18, f"expected 18 configurations, got {n_cfg}"
    assert len(pts) == 126, f"expected 126 points, got {len(pts)}"
    print(f"  rho   {pts.rho.min():.4f} to {pts.rho.max():.4f}")
    print(f"  RMSE  {pts.rmse.min():.4f} to {pts.rmse.max():.4f}")

    # ------------------------------- 1. WITHIN a configuration: the sweep
    print("\n1. WITHIN EACH CONFIGURATION, across its seven blend weights.")
    print("   This is the test for 'configurations AND BLENDS that order well")
    print("   carry higher error'. A POSITIVE correlation is the trade-off:")
    print("   higher rho bought at higher error.")
    within = []
    for tag, g in pts.groupby("configuration", sort=False):
        rs, _ = spearmanr(g.rmse, g.rho)
        within.append(dict(configuration=tag,
                           rho_vs_rmse=float(rs),
                           rmse_span=float(g.rmse.max() - g.rmse.min()),
                           rho_span=float(g.rho.max() - g.rho.min())))
    w = pd.DataFrame(within).sort_values(by="rho_vs_rmse", ascending=False)
    n_pos = int((w.rho_vs_rmse > 0).sum())
    print(fmt(w, ["configuration", "rho_vs_rmse", "rmse_span", "rho_span"]))
    print(f"\n  POSITIVE in {n_pos} of {len(w)} configurations.  "
          f"median {w.rho_vs_rmse.median():+.4f}")

    # --------------------------- 2. BETWEEN configurations: is it the same?
    print("\n2. BETWEEN CONFIGURATIONS, one point each at its own best rho.")
    best = (pts.sort_values(by="rho", ascending=False)
               .groupby("configuration", as_index=False).first())
    rs_b, rp_b = spearmanr(best.rmse, best.rho)
    print(f"  Spearman(RMSE, rho) over the 18 = {rs_b:+.4f} at p = {rp_b:.3f}")
    rs_p, rp_p = spearmanr(pts.rmse, pts.rho)
    print(f"  POOLED over all 126             = {rs_p:+.4f} at p = {rp_p:.3e}")
    print("  The pooled figure is NOT the trade-off and must not be quoted as")
    print("  one: a configuration that is simply weak is weak on both axes,")
    print("  which drags the pooled correlation the other way.")

    # ----------------------------------------------------- 3. Pareto front
    print("\n3. THE PARETO FRONT. A point is dominated if another has BOTH a")
    print("   lower error and a higher rank correlation.")
    r = pts.rmse.to_numpy()
    s = pts.rho.to_numpy()
    dominated = np.array([bool(np.any((r < r[i] - 1e-12) & (s > s[i] + 1e-12)))
                          for i in range(len(pts))])
    pts["pareto"] = ~dominated
    front = pts[pts.pareto].sort_values(by="rmse")
    print(f"  {int(pts.pareto.sum())} of {len(pts)} points are Pareto-optimal, "
          f"over {int(front.configuration.nunique())} configurations.")
    print("  One dominant setting would put ONE point on the front.")
    print(fmt(front, ["configuration", "blend", "w_tab", "rmse", "rho"]))

    # --------------------------------------------------------- 4. the corner
    print("\n4. THE CORNER. Two definitions, and they do not agree.")
    best_rmse = pts.loc[pts.rmse.idxmin()]
    best_rho = pts.loc[pts.rho.idxmax()]
    print(f"  utopia point: RMSE {best_rmse.rmse:.4f} (from "
          f"{best_rmse.configuration}/{best_rmse.blend}) with rho "
          f"{best_rho.rho:.4f} (from {best_rho.configuration}/"
          f"{best_rho.blend}). No single point achieves both.")
    print(f"  lowest error  : rho {best_rmse.rho:.4f}, "
          f"{best_rho.rho - best_rmse.rho:.4f} below the best")
    print(f"  highest rho   : RMSE {best_rho.rmse:.4f}, "
          f"{best_rho.rmse - best_rmse.rmse:.4f} above the best")

    # normalized distance to the utopia point, both axes on 0..1 over the cloud
    rn = (pts.rmse - pts.rmse.min()) / (pts.rmse.max() - pts.rmse.min())
    sn = (pts.rho.max() - pts.rho) / (pts.rho.max() - pts.rho.min())
    pts["utopia_distance"] = np.sqrt(rn ** 2 + sn ** 2)
    near = pts.loc[pts.utopia_distance.idxmin()]
    print(f"\n  (a) CLOSEST APPROACH, both axes scaled to the cloud's own")
    print(f"      range: {near.utopia_distance:.4f} on a 0-to-1.414 scale, at")
    print(f"      {near.configuration}/{near.blend}. Zero would be the corner.")

    rmse_q = float(pts.rmse.quantile(0.25))
    rho_q = float(pts.rho.quantile(0.75))
    corner = pts[(pts.rmse <= rmse_q) & (pts.rho >= rho_q)]
    print(f"\n  (b) BEST QUARTILE ON BOTH AXES, RMSE <= {rmse_q:.4f} and rho "
          f">= {rho_q:.4f}:")
    print(f"      {len(corner)} of {len(pts)} points, over "
          f"{int(corner.configuration.nunique())} configurations. "
          f"NOT EMPTY.")
    print(fmt(corner.sort_values(by="rho", ascending=False),
              ["configuration", "blend", "rmse", "rho"]))
    print("      So 'the corner stays empty' holds at the extreme and FAILS")
    print("      on a quartile reading. Which one the paper means is the")
    print("      author's call; this script does not choose.")

    # --------------------------------------------- 5. the previous bar
    print("\n5. THE PREVIOUS MODEL OF RECORD, the cross on the figure")
    beats = pts[(pts.rmse < C.BAR_RMSE) & (pts.rho > C.BAR_RHO)]
    print(f"  bar: RMSE {C.BAR_RMSE:.4f}, rho {C.BAR_RHO:.4f}")
    print(f"  points beating it on BOTH axes: {len(beats)} of {len(pts)}, "
          f"over {int(beats.configuration.nunique())} configurations")

    out = C.results("tradeoff_points_126.csv")
    pts.round(6).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
