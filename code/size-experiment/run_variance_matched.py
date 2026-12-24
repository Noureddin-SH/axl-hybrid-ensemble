"""
================================================================================
run_variance_matched.py  --  is the rho gap real, or a label-spread artifact?
================================================================================
Needs axl_common.py, axl_size_split.py, axl_master_isomeric_clean.csv, and the
cached predictions from run_size_novelty_slice.py:
    results/size_preds_seed{42,79,137}.npz
No model is refit. No torch. Runs in well under a minute.

    python run_variance_matched.py

THE PROBLEM THIS SOLVES
    run_size_novelty_slice.py found rho = 0.513 on novel chemistry vs 0.695 on
    familiar (p=0.043). But the two slices do not have the same spread of true
    pIC50 values (1.26 vs 0.78), and spread mechanically affects rho -- a wider
    spread makes rho EASIER. So a sceptic can say the gap is an artifact.

    They would be wrong about the DIRECTION: the novel slice is the wide one, so
    the artifact favours it, meaning the true gap is even larger than observed.
    But "you're wrong about the direction" is not a measurement. This measures it.

WHY THREE ANALYSES INSTEAD OF ONE
    The obvious fix -- resample the familiar slice to match the novel slice's
    label distribution -- is IMPOSSIBLE here. The familiar slice's weakest
    compound is pIC50 4.40; the novel slice has 24 compounds below that (down to
    2.73). There is nothing to match them with. That is itself a finding: genuine
    novel chemistry contains a tail of near-inert compounds that "familiar" small
    compounds (deconstructions of known AXL chemotypes, which retain some
    binding) simply do not have.

    So:
      [1] COMMON SUPPORT   -- restrict BOTH slices to the label window they
                             share, then compare. In practice only the NOVEL
                             side shrinks (it loses its inert tail, 75 -> ~46);
                             the familiar side keeps all 256, since the shared
                             window is essentially the familiar range. So this
                             costs less power than it first appears.
      [2] MATCHED          -- inside that window, resample the familiar slice to
                             match the novel slice's label histogram exactly.
                             Same n, same label distribution; the only remaining
                             difference is chemical novelty.
      [3] BOOTSTRAP DIFF   -- on the FULL slices, bootstrap rho_novel-rho_familiar
                             directly and report its 95% CI. Keeps all 331
                             compounds and assumes nothing about normality,
                             unlike the Fisher z test. This is the power-
                             preserving complement to [1] and [2].

    Read [3] for whether the gap is real, and [1]/[2] for whether label spread
    explains it. They answer different questions; neither alone is enough.

HONESTY NOTE PRINTED AT THE END
    [1] and [2] run at n~51 per side. That is thin. If they come back "not
    significant", that is a POWER result, not evidence of no effect -- the
    script prints the smallest gap each analysis could actually have detected.
================================================================================
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, norm
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

import axl_common
import axl_size_split

NOVEL_T   = 0.4
N_BOOT    = 4000
RNG       = np.random.default_rng(0)
NOV_TABLE = os.path.join(axl_common.RESULTS_DIR, "size_novelty_table.csv")
OUT_CSV   = os.path.join(axl_common.RESULTS_DIR, "size_variance_matched.csv")
_gen = rdFingerprintGenerator.GetMorganGenerator(
    radius=axl_common.MORGAN_RADIUS, fpSize=axl_common.MORGAN_BITS)

axl_size_split.install(verbose=False)


# --------------------------------------------------------------------------- #
def novelty_table():
    """max-Tanimoto of each held-out small compound to the MolWt>410 pool. Cached."""
    if os.path.exists(NOV_TABLE):
        return pd.read_csv(NOV_TABLE)
    df = axl_common._load_master()
    mw = axl_size_split.master_mw()
    small = np.where(mw <= axl_size_split.MW_CUT)[0]
    big   = np.where(mw >  axl_size_split.MW_CUT)[0]
    fps = [_gen.GetFingerprint(Chem.MolFromSmiles(str(s))) for s in df["Isomeric_SMILES"]]
    big_fps = [fps[i] for i in big]
    out = df.iloc[small][["Isomeric_SMILES", "pIC50"]].reset_index(drop=True)
    out["maxT"] = [max(DataStructs.BulkTanimotoSimilarity(fps[i], big_fps)) for i in small]
    out.to_csv(NOV_TABLE, index=False)
    return out


def load_preds():
    """Mean prediction across the 3 seeds. The test set is identical across
    seeds (the size split is deterministic), so averaging is legitimate and
    removes training noise -- verified by the SMILES-order assert."""
    preds, ys, ref_smi = [], None, None
    for seed in axl_common.SEEDS:
        p = os.path.join(axl_common.RESULTS_DIR, f"size_preds_seed{seed}.npz")
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"{p} missing. Run run_size_novelty_slice.py first.")
        d = np.load(p)
        if ref_smi is None:
            ref_smi, ys = d["smiles"], d["y_test"]
        assert np.array_equal(d["smiles"], ref_smi), f"seed {seed} test order differs"
        assert np.allclose(d["y_test"], ys), f"seed {seed} labels differ"
        preds.append(d["pred"])
    return np.mean(preds, axis=0), ys, ref_smi, np.array(preds)


def rho(y, p):
    if len(y) < 4 or np.std(p) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(spearmanr(y, p).statistic)


def _z_se(r, n):
    return np.sqrt((1.0 + r ** 2 / 2.0) / (n - 3))


def fisher(r1, n1, r2, n2):
    if not (np.isfinite(r1) and np.isfinite(r2)) or min(n1, n2) < 5:
        return float("nan"), float("nan")
    z = (np.arctanh(r1) - np.arctanh(r2)) / np.sqrt(_z_se(r1, n1) ** 2 + _z_se(r2, n2) ** 2)
    return float(z), float(2 * norm.sf(abs(z)))


def min_detectable(r_ref, n1, n2):
    """Smallest rho on side 1 that would register as significantly below r_ref."""
    for r in np.arange(r_ref, -0.01, -0.005):
        z, p = fisher(r, n1, r_ref, n2)
        if np.isfinite(p) and p < 0.05:
            return float(r)
    return float("nan")


# --------------------------------------------------------------------------- #
axl_common.print_header("Variance-matched comparison: novel vs familiar")
nov = novelty_table()
pred, y, smi, per_seed = load_preds()
assert np.array_equal(smi, np.asarray(nov["Isomeric_SMILES"].values, dtype=str)), \
    "prediction cache and novelty table are out of order"

is_nov = (nov.maxT < NOVEL_T).values
yn, pn = y[is_nov], pred[is_nov]
yf, pf = y[~is_nov], pred[~is_nov]
r_nov_full, r_fam_full = rho(yn, pn), rho(yf, pf)
print(f"  novel   n={len(yn):3d}  pIC50 {yn.mean():.2f} +/- {yn.std():.2f}  "
      f"range {yn.min():.2f}-{yn.max():.2f}  rho={r_nov_full:+.3f}")
print(f"  familiar n={len(yf):3d}  pIC50 {yf.mean():.2f} +/- {yf.std():.2f}  "
      f"range {yf.min():.2f}-{yf.max():.2f}  rho={r_fam_full:+.3f}")
print(f"  (predictions averaged over seeds {axl_common.SEEDS}; per-seed rho spread "
      f"was ~0.02, so averaging changes little and removes training noise)")

rows = []

# ---------------- [1] COMMON SUPPORT ---------------- #
axl_common.print_header("[1] COMMON SUPPORT  -- restrict both to the shared label window")
lo, hi = max(yn.min(), yf.min()), min(yn.max(), yf.max())
kn, kf = (yn >= lo) & (yn <= hi), (yf >= lo) & (yf <= hi)
r1n, r1f = rho(yn[kn], pn[kn]), rho(yf[kf], pf[kf])
z1, p1 = fisher(r1n, int(kn.sum()), r1f, int(kf.sum()))
print(f"  shared window: pIC50 {lo:.2f} to {hi:.2f}")
print(f"  novel    {int(kn.sum()):3d}/{len(yn)} kept (dropped {len(yn)-int(kn.sum())} "
      f"below {lo:.2f} -- the inert tail familiar chemistry does not have)")
print(f"  familiar {int(kf.sum()):3d}/{len(yf)} kept")
print(f"  std now: novel {yn[kn].std():.2f}  vs familiar {yf[kf].std():.2f}")
print(f"  rho: novel {r1n:+.3f}  familiar {r1f:+.3f}   z={z1:+.2f}  p={p1:.3g}")
mdr1 = min_detectable(r1f, int(kn.sum()), int(kf.sum()))
print(f"  POWER: at these n, novel rho must fall to <= {mdr1:+.2f} to register (p<0.05)")
rows.append(dict(analysis="common_support", n_novel=int(kn.sum()), n_fam=int(kf.sum()),
                 rho_novel=round(r1n, 4), rho_fam=round(r1f, 4),
                 z=round(z1, 3), p=round(p1, 4), min_detectable=round(mdr1, 3)))

# ---------------- [2] HISTOGRAM-MATCHED ---------------- #
axl_common.print_header("[2] MATCHED  -- familiar resampled to the novel label histogram")
edges = np.quantile(yn[kn], np.linspace(0, 1, 6))
edges[0] -= 1e-9; edges[-1] += 1e-9
bn = np.digitize(yn[kn], edges[1:-1])
bf = np.digitize(yf[kf], edges[1:-1])
counts = np.bincount(bn, minlength=5)
pools = [np.where(bf == b)[0] for b in range(5)]
print("  bin        novel  familiar-pool")
for b in range(5):
    print(f"   {edges[b]:.2f}-{edges[b+1]:.2f}  {counts[b]:5d} {len(pools[b]):14d}"
          + ("   <- pool smaller than needed; drawn WITH replacement"
             if 0 < len(pools[b]) < counts[b] else
             "   <- EMPTY, bin skipped" if len(pools[b]) == 0 else ""))
yfk, pfk = yf[kf], pf[kf]
vals = []
for _ in range(N_BOOT):
    idx = []
    for b in range(5):
        if counts[b] == 0 or len(pools[b]) == 0:
            continue
        idx.append(RNG.choice(pools[b], counts[b], replace=len(pools[b]) < counts[b]))
    if not idx:
        continue
    idx = np.concatenate(idx)
    r = rho(yfk[idx], pfk[idx])
    if np.isfinite(r):
        vals.append(r)
vals = np.array(vals)
r2f_lo, r2f_hi = np.percentile(vals, [2.5, 97.5])
print(f"\n  familiar rho after matching : {vals.mean():+.3f}  "
      f"(95% CI {r2f_lo:+.3f} to {r2f_hi:+.3f}, over {len(vals)} resamples)")
print(f"  novel rho (same window)     : {r1n:+.3f}")
frac = float(np.mean(vals <= r1n))
print(f"  fraction of matched familiar resamples at or below the novel rho: {frac:.3f}")
print("  (this fraction is a bootstrap p-value: small = the novel slice really is worse)")
rows.append(dict(analysis="matched", n_novel=int(kn.sum()), n_fam=int(counts.sum()),
                 rho_novel=round(r1n, 4), rho_fam=round(float(vals.mean()), 4),
                 z=np.nan, p=round(frac, 4), min_detectable=np.nan))

# ---------------- [3] BOOTSTRAP DIFFERENCE (full slices) ---------------- #
axl_common.print_header("[3] BOOTSTRAP DIFFERENCE  -- full slices, no distributional assumption")
diffs = []
for _ in range(N_BOOT):
    i_n = RNG.integers(0, len(yn), len(yn))
    i_f = RNG.integers(0, len(yf), len(yf))
    a, b = rho(yn[i_n], pn[i_n]), rho(yf[i_f], pf[i_f])
    if np.isfinite(a) and np.isfinite(b):
        diffs.append(a - b)
diffs = np.array(diffs)
d_lo, d_hi = np.percentile(diffs, [2.5, 97.5])
p_boot = float(np.mean(diffs >= 0))
print(f"  observed rho_novel - rho_familiar = {r_nov_full - r_fam_full:+.3f}")
print(f"  95% CI of that difference         = {d_lo:+.3f} to {d_hi:+.3f}")
print(f"  fraction of resamples where novel >= familiar (bootstrap p) = {p_boot:.4f}")
print(f"  -> {'CI excludes zero: the gap is real' if d_hi < 0 else 'CI includes zero: not resolved'}")
rows.append(dict(analysis="bootstrap_diff_full", n_novel=len(yn), n_fam=len(yf),
                 rho_novel=round(r_nov_full, 4), rho_fam=round(r_fam_full, 4),
                 z=np.nan, p=round(p_boot, 4), min_detectable=np.nan))

pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

# ---------------- FIGURE ---------------- #
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
fig.suptitle("Is the novel-chemistry gap real, or a label-spread artifact?",
             fontsize=15, fontweight="bold")
a = ax[0]
a.hist(yf, bins=np.arange(2.5, 8.75, .25), alpha=.65, color="#55a868", label=f"familiar (n={len(yf)})")
a.hist(yn, bins=np.arange(2.5, 8.75, .25), alpha=.65, color="#c44e52", label=f"novel (n={len(yn)})")
a.axvline(lo, color="k", ls="--", lw=2, label=f"familiar floor ({lo:.2f})")
a.set_title("The confound: different label ranges", fontsize=12)
a.set_xlabel("True pIC50"); a.set_ylabel("Count"); a.legend(fontsize=9); a.grid(alpha=.3)
a = ax[1]
a.hist(vals, bins=40, color="#55a868", edgecolor="k", alpha=.85)
a.axvline(r1n, color="#c44e52", lw=3, label=f"novel rho = {r1n:+.3f}")
a.axvline(vals.mean(), color="k", ls="--", lw=2, label=f"matched familiar = {vals.mean():+.3f}")
a.set_title("[2] Familiar rho after label-matching", fontsize=12)
a.set_xlabel("Spearman rho"); a.set_ylabel("Resamples"); a.legend(fontsize=9); a.grid(alpha=.3)
a = ax[2]
a.hist(diffs, bins=40, color="#4c72b0", edgecolor="k", alpha=.85)
a.axvline(0, color="k", lw=2)
a.axvline(d_lo, color="r", ls="--", lw=2); a.axvline(d_hi, color="r", ls="--", lw=2)
a.set_title(f"[3] Bootstrap of rho_novel - rho_familiar\n95% CI [{d_lo:+.3f}, {d_hi:+.3f}]", fontsize=12)
a.set_xlabel("Difference in rho"); a.set_ylabel("Resamples"); a.grid(alpha=.3)
fig.tight_layout(rect=[0, 0, 1, .93])
path = os.path.join(axl_common.FIG_DIR, "fig_variance_matched.png")
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\n  figure saved -> {path}")
print(f"  table  saved -> {OUT_CSV}")

n_dropped = len(yn) - int(kn.sum())
print(f"""
  HOW TO READ ALL THIS
    [3] answers "is the gap real?" using every compound and no assumptions.
        Trust it most.
    [1] and [2] answer "does label spread explain the gap?" The novel side falls
        to n={int(kn.sum())} there, so they are the weaker tests: [1] could only detect a
        novel rho at or below {mdr1:+.2f}. If they come back non-significant that
        means NOT PROVEN, not disproven.
    The {n_dropped} novel compounds dropped in [1] are not noise -- they are near-inert
    compounds (pIC50 {yn.min():.2f}-{lo:.2f}) with no familiar counterpart at all. Removing
    them makes the test cleaner AND easier for the model, since its predictions
    span only ~{pn.std():.2f} pIC50 units and could never have reached them anyway.
""")
