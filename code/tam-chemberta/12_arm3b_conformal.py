"""
12_arm3b_conformal.py  --  phase 3, arm 3B: conformal intervals

Converts the hero ensemble's point predictions into intervals with a measured
coverage rate, so an out-of-domain compound receives an honestly wide interval
instead of a falsely confident number. Reads the six
`cache/arm3a_oof_{regime}_seed{seed}.npz` bundles arm 3A wrote. CPU only, no
training, no GPU, minutes not hours. Do NOT re-run arm 3A.

  Run:  python 12_arm3b_conformal.py          (after 11_arm3a_control.py)


WHAT IS ACTUALLY IMPLEMENTED, AND WHAT IS NOT
---------------------------------------------
the project notes specifies CV+ (Barber et al.). **CV+ is not
available from the saved artifacts and this script does not claim it.**

CV+ needs, for every test point, the prediction of each of the K fold models.
`axl_ensemble.gat_oof_and_final` caches `oof` (fold models, on training rows)
and `test` (the FINAL full-data model), and never the fold models applied to
the test set. Those predictions were not saved and cannot be recovered without
retraining.

What is implementable is **cross-conformal calibration**: treat the n
out-of-fold absolute residuals as the calibration scores, take the
finite-sample-corrected quantile, and apply it to the final model's
predictions. Each OOF residual comes from a model that never saw that compound,
which is what makes it a usable calibration point.

The guarantee is APPROXIMATE, not exact. The OOF residuals are exchangeable
with a test residual from a model trained on n(K-1)/K rows, while the final
model is trained on all n. The final model is therefore slightly the stronger
one, which biases the intervals WIDE rather than narrow. That is the safe
direction to err for a tool whose job is to say "outside domain", but it is a
plausibility argument and not a proof. Step 4 measures the coverage empirically,
which is the claim this script is willing to defend.


THE FIVE STEPS
--------------
1. Applicability-domain coordinate. Max Tanimoto to that split's own training
   corpus (the 2,988 train+val rows), Morgan r=2 / 2048 bits, matching every
   other similarity number in this project. Self-excluded for calibration
   compounds, since a compound is not its own neighbour.
2. Nonconformity quantile per bucket (Mondrian), with the finite-sample
   correction ceil((n+1)(1-alpha))/n. A bucket too small to certify a level
   returns an INFINITE half-width rather than a comfortable-looking number.
3. Intervals: test prediction +/- its bucket's half-width.
4. Coverage validation. Does a nominal 90% interval contain 90% of held-out
   values? Reported overall AND per domain slice, over four nominal levels and
   three seeds. This is the step that decides whether any of it is real.
5. The 30 novel compounds: bucket, half-width, and an explicit domain flag.

THREE BUCKET SCHEMES, because Mondrian needs a control
------------------------------------------------------
Without a non-conditioned baseline, "the far bucket gets wide intervals" is
unfalsifiable. All three are scored on the SAME reporting slices:

  global    one quantile for every compound. The control. If Mondrian matches
            it, conditioning bought nothing.
  tercile   buckets at terciles of the calibration maxT distribution. The
            plan's option 1: balanced by construction, so no bucket is thin.
  fixed     buckets at maxT 0.40, the boundary the project notes
            records as where R2 rises from -0.001 to +0.420. Tied to the
            documented number, but its far bucket may be nearly empty, which
            is the risk the plan flagged before this ran.

Coverage is always reported on the tercile slices, so the three schemes are
compared on identical subsets of test compounds.

DETERMINISM
-----------
`tam_config.set_deterministic()` is NOT called. It exists to pin CUDA kernel
selection; this script trains nothing and never imports torch. The only
randomness is the sample drawn for the fingerprint cross-check, which is seeded
and logged below.
"""
import tam_config as cfg

import math
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import KFold

import matplotlib
matplotlib.use("Agg")                      # headless; PNGs are always saved
import matplotlib.pyplot as plt            # noqa: E402

RDLogger.DisableLog("rdApp.*")

OUT_CSV = f"{cfg.RESULTS_DIR}/phase3_arm3b_conformal_{cfg.TRACK}.csv"
OUT_MD = f"{cfg.RESULTS_DIR}/phase3_arm3b_conformal_{cfg.TRACK}.md"
OUT_NOVEL = f"{cfg.RESULTS_DIR}/phase3_arm3b_novel_{cfg.TRACK}.csv"
OUT_FIG = f"{cfg.FIG_DIR}/phase3_arm3b_conformal_{cfg.TRACK}.png"
OUT_NPZ = f"{cfg.CACHE_DIR}/arm3b_maxt_{cfg.TRACK}.npz"

SEEDS = [42, 79, 137]                      # matches axl_common.SEEDS
REGIMES = ("random", "scaffold")           # matches axl_common.REGIMES
# Both branches fold with KFold(n_splits, shuffle=True, random_state=seed) over
# an arange of the training length (axl_ensemble.gat_oof_and_final and
# xgb_oof_and_final), so the fold assignment is reconstructible here. It is used
# only for the diagnostic in fold_restricted_maxt(), never for the headline
# numbers, so a drift in N_SPLITS would weaken that check and nothing else.
N_SPLITS = 5                               # matches axl_ensemble.N_SPLITS

# Same generator axl_common.py uses: Morgan r=2, 2048 bits.
MORGAN_RADIUS, MORGAN_BITS = 2, 2048
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS,
                                                 fpSize=MORGAN_BITS)

FAMILIAR_THR = 0.40                        # the project notes
LEVELS = (0.50, 0.80, 0.90, 0.95)          # nominal coverage; 0.90 is headline
HEADLINE = 0.90

# Recorded controls. maxT of the novel series against the WHOLE master, which
# is what the project notes quotes, not against a single split.
CTRL_F_MAXT = (0.2619, 0.2986, 0.3818)     # f-series min / median / max
CTRL_TOL = 5e-4
SAMPLE_SEED = cfg.SEED                     # for the RDKit cross-check only

# dataviz: categorical slots, fixed order; marker shape also differs so
# identity is never carried by colour alone.
C_GLOBAL, C_TERCILE, C_FIXED = "#8a8a80", "#2a78d6", "#eb6834"
C_F, C_B = "#2a78d6", "#eb6834"
INK, MUTED = "#1a1a19", "#5c5c55"
SCHEME_COLOR = {"global": C_GLOBAL, "tercile": C_TERCILE, "fixed": C_FIXED}


def header(t):
    print("\n" + "=" * 78)
    print(" ", t)
    print("=" * 78)


def log_count(stage, n_before, n_after):
    dropped = n_before - n_after
    flag = "" if dropped == 0 else "   <-- DROPPED %d" % dropped
    print("  %-44s %5d -> %5d%s" % (stage, n_before, n_after, flag))


# --------------------------------------------------------------------------- #
#  Fingerprints and similarity
# --------------------------------------------------------------------------- #
def bit_matrix(smiles):
    """SMILES -> (float32 [n, 2048] of 0/1, list of unparseable indices).

    Float32 rather than bits because the similarity below is a matmul. Every
    entry is 0 or 1 and every popcount is <= 2048, far inside float32's exact
    integer range of 2^24, so the counts are exact, not approximate.
    """
    X = np.zeros((len(smiles), MORGAN_BITS), dtype=np.float32)
    bad = []
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(s))
        if mol is None:
            bad.append(i)
            continue
        arr = np.zeros(MORGAN_BITS, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(_gen.GetFingerprint(mol), arr)
        X[i] = arr
    return X, bad


def tanimoto_matrix(A, B):
    """Dense Tanimoto [len(A), len(B)]. Verified against RDKit in main()."""
    inter = A @ B.T
    a, b = A.sum(1), B.sum(1)
    union = a[:, None] + b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        T = np.where(union > 0, inter / union, 0.0)
    return T.astype(np.float32)


def verify_tanimoto(smiles, T, n_pairs=300):
    """Cross-check the vectorized Tanimoto against RDKit on random pairs.

    The matmul formulation is the one piece of new numerics in this script, and
    a silent bug in it would corrupt every bucket assignment downstream. Call
    this BEFORE the diagonal is masked, or the i == j pairs disagree by design.
    """
    rng = np.random.default_rng(SAMPLE_SEED)
    n = len(smiles)
    ii = rng.integers(0, n, n_pairs)
    jj = rng.integers(0, n, n_pairs)
    fps, worst = {}, 0.0
    for i, j in zip(ii, jj):
        for k in (i, j):
            if k not in fps:
                fps[k] = _gen.GetFingerprint(Chem.MolFromSmiles(str(smiles[k])))
        ref = DataStructs.TanimotoSimilarity(fps[i], fps[j])
        worst = max(worst, abs(ref - float(T[i, j])))
    return worst


def fold_restricted_maxt(T, fi, seed):
    """maxT of each calibration compound to the rows ITS fold model was fitted on.

    A diagnostic, not the headline. The primary domain coordinate measures every
    compound against the whole 2,988-row training corpus, which is the reference
    set the test and novel compounds face. But the model that produced a given
    out-of-fold residual saw only 4/5 of those rows, so that compound's
    effective neighbourhood was slightly sparser than the number used to bucket
    it. This measures how much that matters instead of assuming it is small.
    """
    n = len(fi)
    out = np.zeros(n)
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for tri, vli in kf.split(np.arange(n)):
        out[vli] = T[np.ix_(fi[vli], fi[tri])].max(axis=1)
    return out


# --------------------------------------------------------------------------- #
#  Conformal machinery
# --------------------------------------------------------------------------- #
def conformal_halfwidth(scores, level):
    """Finite-sample-corrected quantile of |residual|. -> (halfwidth, n).

    The conformal correction takes the ceil((n+1) * level)-th smallest of n
    scores, not the plain empirical quantile. When that index exceeds n the
    bucket simply does not hold enough calibration points to certify the level,
    and the honest half-width is infinite. Returning the maximum score instead
    would manufacture a confident-looking interval out of nothing, which is the
    exact failure mode this arm exists to avoid.
    """
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        return float("inf"), 0
    k = math.ceil((n + 1) * level)
    if k > n:
        return float("inf"), n
    return float(s[k - 1]), n


def assign_buckets(scheme, maxt_cal, maxt_query):
    """-> (cal bucket ids, query bucket ids, labels, edges).

    Edges are always derived from the CALIBRATION distribution, never from the
    query set. Deriving them from the queries would let the test set choose its
    own bucket boundaries.

    Labels are ORDINAL and seed-independent ("T1", "far",...), and the edges
    come back separately. The tercile edges move by a thousandth between seeds,
    so writing them into the label would split one slice into three single-seed
    groups when the seeds are aggregated, and every "mean +/- population std"
    downstream would quietly become n=1. The edges are reported in their own
    right, as a mean +/- std like any other number here.
    """
    if scheme == "global":
        return (np.zeros(len(maxt_cal), int), np.zeros(len(maxt_query), int),
                ["all"], np.array([]))
    if scheme == "tercile":
        e = np.quantile(maxt_cal, [1 / 3, 2 / 3])
        labels = ["T1", "T2", "T3"]
    elif scheme == "fixed":
        e = np.array([FAMILIAR_THR])
        labels = ["far", "near"]
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    return np.digitize(maxt_cal, e), np.digitize(maxt_query, e), labels, e


# --------------------------------------------------------------------------- #
#  Integrity, per the trap-8 note in the project notes
# --------------------------------------------------------------------------- #
def check_bundle(d, regime, seed, master_ix, master_y):
    """Confirm the cached bundle describes THIS master, by label not by count.

    Row counts cannot detect a foreign or stale cache: the npz stores no
    indices, and lengths coincide across datasets. Comparing the stored labels
    against the master's own pIC50 for the same SMILES catches both trap 2
    (foreign cache) and trap 8 (a silently dropped SMILES shifting every later
    row) in one check.
    """
    full_smi = [str(s) for s in d["full_smiles"]]
    test_smi = [str(s) for s in d["test_smiles"]]
    tag = f"[{regime} seed {seed}]"

    missing = [s for s in full_smi + test_smi if s not in master_ix]
    if missing:
        raise SystemExit(
            f"{tag} {len(missing)} cached SMILES are absent from "
            f"{cfg.MASTER_CSV}. The bundle was written against a different "
            f"master. Example: {missing[0]!r}")

    n_union = len(set(full_smi) | set(test_smi))
    if n_union != len(master_ix):
        raise SystemExit(
            f"{tag} train+val+test covers {n_union} unique SMILES but the "
            f"master holds {len(master_ix)}. The split is not a partition of "
            f"the master; a SMILES was dropped or duplicated.")

    fi = np.array([master_ix[s] for s in full_smi])
    ti = np.array([master_ix[s] for s in test_smi])
    for name, ix, y in (("y_full", fi, d["y_full"]), ("y_test", ti, d["y_test"])):
        if len(ix) != len(y):
            raise SystemExit(f"{tag} {name} has {len(y)} rows against "
                             f"{len(ix)} SMILES.")
        if not np.allclose(master_y[ix], y, atol=1e-8):
            bad = int((~np.isclose(master_y[ix], y, atol=1e-8)).sum())
            raise SystemExit(
                f"{tag} {name}: {bad} of {len(y)} labels disagree with the "
                f"master for the same SMILES. The bundle's rows and its "
                f"SMILES describe different compounds.")
    return fi, ti


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main():
    header(f"Phase 3 arm 3B: conformal intervals  (track = {cfg.TRACK})")
    print(f"  master        : {cfg.MASTER_CSV}")
    print("  bundles       : cache/arm3a_oof_{regime}_seed{seed}.npz")
    print(f"  seeds         : {SEEDS}   regimes: {list(REGIMES)}")
    print(f"  nominal levels: {[f'{L:.0%}' for L in LEVELS]}")
    print(f"  sample seed   : {SAMPLE_SEED} (fingerprint cross-check only)")
    print("  no GPU, no training, nothing here re-runs arm 3A")

    # ---- master, once. Splits only re-partition it, so one fingerprint pass
    # ---- and one similarity matrix serve all six configurations.
    master = pd.read_csv(cfg.MASTER_CSV).rename(
        columns={"Clean_Isomeric_SMILES": "Isomeric_SMILES"})
    master_smi = master["Isomeric_SMILES"].astype(str).tolist()
    master_y = master["pIC50"].to_numpy(dtype=float)
    master_ix = {s: i for i, s in enumerate(master_smi)}
    log_count("master rows -> unique SMILES", len(master_smi), len(master_ix))
    if len(master_ix) != len(master_smi):
        raise SystemExit("The master contains duplicate SMILES. Deduplication "
                         "is supposed to happen once, before splitting.")

    header("Fingerprints and similarity")
    Xm, bad_m = bit_matrix(master_smi)
    log_count("master SMILES parsed", len(master_smi), len(master_smi) - len(bad_m))
    if bad_m:
        raise SystemExit(f"{len(bad_m)} master SMILES failed to parse. The "
                         f"master is assumed clean; see trap 8.")

    T = tanimoto_matrix(Xm, Xm)
    worst = verify_tanimoto(master_smi, T)          # before the diagonal is masked
    print(f"  vectorized Tanimoto vs RDKit, 300 random pairs: "
          f"max abs diff {worst:.2e}")
    if worst > 1e-6:
        raise SystemExit("The vectorized Tanimoto disagrees with RDKit. Every "
                         "bucket assignment below would be wrong.")
    np.fill_diagonal(T, -1.0)              # a compound is not its own neighbour

    # ---- novel compounds, and the standing control
    novel = pd.read_csv(cfg.NOVEL_CSV, encoding="utf-8-sig")
    novel["Series"] = novel[cfg.NOVEL_LABEL_COL].map(cfg.series_of)
    nov_smi = novel[cfg.NOVEL_ISO_COL].astype(str).tolist()
    Xn, bad_n = bit_matrix(nov_smi)
    log_count("novel SMILES parsed", len(nov_smi), len(nov_smi) - len(bad_n))
    if bad_n:
        raise SystemExit(f"{len(bad_n)} novel SMILES failed to parse.")

    Tn_master = tanimoto_matrix(Xn, Xm)    # novel x whole master, for the control
    nov_maxt_master = Tn_master.max(axis=1)
    f_mask = (novel["Series"] == "f").to_numpy()
    got = (float(nov_maxt_master[f_mask].min()),
           float(np.median(nov_maxt_master[f_mask])),
           float(nov_maxt_master[f_mask].max()))
    ok = all(abs(g - c) <= CTRL_TOL for g, c in zip(got, CTRL_F_MAXT))
    print(f"  control, f-series maxT vs master: "
          f"{got[0]:.4f} / {got[1]:.4f} / {got[2]:.4f}  "
          f"(recorded {CTRL_F_MAXT[0]:.4f} / {CTRL_F_MAXT[1]:.4f} / "
          f"{CTRL_F_MAXT[2]:.4f})  {'OK' if ok else 'MISMATCH'}")
    if not ok:
        raise SystemExit("The f-series control does not reproduce. The "
                         "fingerprint path changed; stop and find out why "
                         "before trusting anything below.")

    # ---- per configuration
    rows, novel_rows, diag_rows = [], [], []
    maxt_store = {}
    for regime in REGIMES:
        for seed in SEEDS:
            header(f"{regime}, seed {seed}")
            path = f"{cfg.CACHE_DIR}/arm3a_oof_{regime}_seed{seed}.npz"
            d = np.load(path, allow_pickle=True)
            fi, ti = check_bundle(d, regime, seed, master_ix, master_y)
            print(f"  bundle verified: {len(fi)} train+val, {len(ti)} test, "
                  f"labels match the master by value")

            # --- step 1: applicability-domain coordinate ------------------- #
            # Calibration compounds: nearest neighbour among the OTHER training
            # rows (the diagonal is already -1). Test and novel compounds:
            # nearest neighbour in the whole training corpus, which is what the
            # model that predicted them was fitted on.
            maxt_cal = T[np.ix_(fi, fi)].max(axis=1)
            maxt_test = T[np.ix_(ti, fi)].max(axis=1)
            maxt_novel = Tn_master[:, fi].max(axis=1)
            maxt_store[f"{regime}_{seed}_cal"] = maxt_cal
            maxt_store[f"{regime}_{seed}_test"] = maxt_test
            maxt_store[f"{regime}_{seed}_novel"] = maxt_novel

            scores = np.abs(np.asarray(d["oof_resid"], dtype=float))
            y_test = np.asarray(d["y_test"], dtype=float)
            pred_test = np.asarray(d["test_blend"], dtype=float)
            print(f"  calibration maxT   median {np.median(maxt_cal):.4f}   "
                  f"min {maxt_cal.min():.4f}   "
                  f"below {FAMILIAR_THR:.2f}: {int((maxt_cal < FAMILIAR_THR).sum())}"
                  f" of {len(maxt_cal)}")
            print(f"  |OOF residual|     median {np.median(scores):.4f}   "
                  f"mean {scores.mean():.4f}")

            # Diagnostic: does bucketing a calibration compound against the
            # whole corpus, rather than against the 4/5 its own fold model saw,
            # change which bucket it lands in?
            maxt_fold = fold_restricted_maxt(T, fi, seed)
            b_whole, _, _, terc_e = assign_buckets("tercile", maxt_cal, maxt_cal)
            _, b_fold, _, _ = assign_buckets("tercile", maxt_cal, maxt_fold)
            fold_agree = float((b_whole == b_fold).mean())
            fold_shift = float(np.median(maxt_cal - maxt_fold))
            print(f"  fold-restricted maxT: median drop {fold_shift:.4f}, "
                  f"same tercile for {fold_agree:.1%} of calibration rows")

            # The thin-bucket risk the plan flagged, measured rather than
            # assumed: how much calibration support exists down at the novel
            # compounds' similarity level?
            n_below_novel = int((maxt_cal <= maxt_novel.max()).sum())
            diag_rows.append(dict(
                regime=regime, seed=seed,
                cal_maxt_median=float(np.median(maxt_cal)),
                cal_maxt_min=float(maxt_cal.min()),
                cal_below_040=int((maxt_cal < FAMILIAR_THR).sum()),
                test_below_040=int((maxt_test < FAMILIAR_THR).sum()),
                novel_maxt_max=float(maxt_novel.max()),
                cal_below_novel_max=n_below_novel,
                fold_maxt_drop=fold_shift, fold_bucket_agree=fold_agree,
                tercile_e1=float(terc_e[0]), tercile_e2=float(terc_e[1]),
                cal_n=len(maxt_cal), test_n=len(maxt_test)))
            print(f"  calibration rows at or below the novel maximum "
                  f"({maxt_novel.max():.4f}): {n_below_novel} of {len(maxt_cal)}")

            # Reporting slices are ALWAYS the terciles, so the three quantile
            # schemes are scored on identical subsets of test compounds.
            _, slice_test, slice_labels, _ = assign_buckets("tercile",
                                                            maxt_cal, maxt_test)

            for scheme in ("global", "tercile", "fixed"):
                b_cal, b_test, labels, _ = assign_buckets(scheme, maxt_cal,
                                                          maxt_test)
                _, b_novel, _, _ = assign_buckets(scheme, maxt_cal, maxt_novel)

                # --- step 2: a quantile per bucket, per level -------------- #
                for level in LEVELS:
                    hw = {}
                    for b in range(len(labels)):
                        q, n = conformal_halfwidth(scores[b_cal == b], level)
                        hw[b] = q
                        rows.append(dict(
                            regime=regime, seed=seed, scheme=scheme,
                            level=level, kind="bucket", bucket=labels[b],
                            n_cal=n, halfwidth=q,
                            n_eval=int((b_test == b).sum()),
                            coverage=float("nan"), mean_halfwidth=float("nan")))

                    # --- step 3 + 4: intervals, then measured coverage ----- #
                    w_test = np.array([hw[b] for b in b_test])
                    hit = np.abs(y_test - pred_test) <= w_test
                    rows.append(dict(
                        regime=regime, seed=seed, scheme=scheme, level=level,
                        kind="coverage", bucket="overall", n_cal=len(scores),
                        halfwidth=float("nan"), n_eval=len(y_test),
                        coverage=float(hit.mean()),
                        mean_halfwidth=float(np.mean(w_test))))
                    for s in range(len(slice_labels)):
                        m = slice_test == s
                        if m.sum() == 0:
                            continue
                        rows.append(dict(
                            regime=regime, seed=seed, scheme=scheme,
                            level=level, kind="coverage",
                            bucket=slice_labels[s], n_cal=len(scores),
                            halfwidth=float("nan"), n_eval=int(m.sum()),
                            coverage=float(hit[m].mean()),
                            mean_halfwidth=float(np.mean(w_test[m]))))

                # --- step 5: the 30 novel compounds ----------------------- #
                # Half-width and bucket only. Arm 3A saved predictions, not
                # models, so no point estimate exists for these compounds and
                # none is invented here. See the note in the report.
                hw_h = {b: conformal_halfwidth(scores[b_cal == b], HEADLINE)[0]
                        for b in range(len(labels))}
                for i in range(len(novel)):
                    novel_rows.append(dict(
                        regime=regime, seed=seed, scheme=scheme,
                        compound=novel[cfg.NOVEL_LABEL_COL].iloc[i],
                        series=novel["Series"].iloc[i],
                        maxT_train=float(maxt_novel[i]),
                        bucket=labels[b_novel[i]],
                        halfwidth_90=hw_h[b_novel[i]],
                        cal_rows_below=int((maxt_cal <= maxt_novel[i]).sum()),
                        in_domain=bool(maxt_novel[i] >= FAMILIAR_THR)))

    df = pd.DataFrame(rows)
    dfn = pd.DataFrame(novel_rows)
    dfd = pd.DataFrame(diag_rows)
    df.to_csv(OUT_CSV, index=False)
    dfn.to_csv(OUT_NOVEL, index=False)
    np.savez_compressed(OUT_NPZ, **maxt_store)

    summarise(df, dfn, dfd)
    make_figure(df, dfn, dfd, maxt_store)
    write_report(df, dfn, dfd, novel)

    header("Done")
    print(f"  per-bucket table -> {OUT_CSV}")
    print(f"  novel compounds  -> {OUT_NOVEL}")
    print(f"  report           -> {OUT_MD}")
    print(f"  figure           -> {OUT_FIG}")
    print(f"  maxT for arm 3C  -> {OUT_NPZ}")


# --------------------------------------------------------------------------- #
#  Reporting
# --------------------------------------------------------------------------- #
def summarise(df, dfn, dfd):
    header("Coverage at the headline level, mean +/- population std over seeds")
    cov = df[(df.kind == "coverage") & (df.level == HEADLINE)]
    for regime in REGIMES:
        print(f"\n  {regime}")
        print(f"    {'scheme':9s} {'slice':22s} {'coverage':>16s} "
              f"{'mean +/- hw':>14s}")
        for scheme in ("global", "tercile", "fixed"):
            sub = cov[(cov.regime == regime) & (cov.scheme == scheme)]
            for bucket in ["overall"] + sorted(
                    b for b in sub.bucket.unique() if b != "overall"):
                s = sub[sub.bucket == bucket]
                if s.empty:
                    continue
                c, w = s.coverage.to_numpy(), s.mean_halfwidth.to_numpy()
                print(f"    {scheme:9s} {bucket:22s} "
                      f"{c.mean():.3f} +/- {c.std(ddof=0):.3f}   "
                      f"{w.mean():>8.3f} +/- {w.std(ddof=0):.3f}")

    header("The thin-bucket risk, measured")
    for _, r in dfd.iterrows():
        print(f"  {r.regime:9s} seed {int(r.seed):3d}: calibration maxT median "
              f"{r.cal_maxt_median:.4f}, {int(r.cal_below_040)} of "
              f"{int(r.cal_n)} below {FAMILIAR_THR:.2f}, "
              f"{int(r.cal_below_novel_max)} at or below the novel maximum "
              f"{r.novel_maxt_max:.4f}")
    print(f"\n  tercile edges: T1/T2 at {dfd.tercile_e1.mean():.4f} +/- "
          f"{dfd.tercile_e1.std(ddof=0):.4f}, T2/T3 at "
          f"{dfd.tercile_e2.mean():.4f} +/- {dfd.tercile_e2.std(ddof=0):.4f}")
    print(f"  fold-restricted bucketing agrees with whole-corpus bucketing "
          f"for {dfd.fold_bucket_agree.mean():.1%} of calibration rows "
          f"(median maxT drop {dfd.fold_maxt_drop.mean():.4f})")

    header("The 30 novel compounds at the 90% level (tercile scheme)")
    sub = dfn[dfn.scheme == "tercile"]
    per = sub.groupby(["compound", "series"]).agg(
        maxT=("maxT_train", "mean"), hw=("halfwidth_90", "mean"),
        below=("cal_rows_below", "mean")).reset_index()
    per = per.sort_values("maxT", ascending=False)
    print(f"    {'compound':10s} {'series':7s} {'maxT':>8s} {'+/- 90%':>9s} "
          f"{'cal rows below':>15s}")
    for _, r in per.iterrows():
        print(f"    {str(r.compound):10s} {r.series:7s} {r.maxT:8.4f} "
              f"{r.hw:9.3f} {r.below:15.1f}")
    print(f"\n  in domain (maxT >= {FAMILIAR_THR:.2f}): "
          f"{int(sub.in_domain.sum())} of {len(sub)} compound-configurations")


def make_figure(df, dfn, dfd, maxt_store):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # A: measured coverage against nominal, the step-4 check
    ax = axes[0]
    ax.plot([0.45, 1.0], [0.45, 1.0], "--", color=MUTED, lw=1, zorder=1,
            label="nominal")
    cov = df[(df.kind == "coverage") & (df.bucket == "overall")]
    for scheme, marker in (("global", "o"), ("tercile", "s"), ("fixed", "^")):
        s = cov[cov.scheme == scheme].groupby("level").coverage
        m, sd = s.mean(), s.std(ddof=0)
        ax.errorbar(m.index, m.values, yerr=sd.values, marker=marker,
                    color=SCHEME_COLOR[scheme], capsize=3, lw=1.6, ms=6,
                    label=scheme, zorder=3)
    ax.set_xlabel("nominal coverage", color=INK)
    ax.set_ylabel("measured coverage on held-out test", color=INK)
    ax.set_title("A. Does the guarantee hold?", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # B: half-width by domain slice at the headline level
    ax = axes[1]
    cov = df[(df.kind == "coverage") & (df.level == HEADLINE)
             & (df.bucket != "overall")]
    slices = sorted(cov.bucket.unique())
    x = np.arange(len(slices))
    for k, scheme in enumerate(("global", "tercile", "fixed")):
        m = [cov[(cov.scheme == scheme) & (cov.bucket == b)].mean_halfwidth.mean()
             for b in slices]
        sd = [cov[(cov.scheme == scheme) & (cov.bucket == b)].mean_halfwidth.std(ddof=0)
              for b in slices]
        ax.bar(x + (k - 1) * 0.27, m, 0.26, yerr=sd, capsize=3,
               color=SCHEME_COLOR[scheme], label=scheme)
    ax.set_xticks(x)
    ax.set_xticklabels(slices, color=INK)
    ax.set_xlabel("domain slice (tercile of calibration maxT)", color=INK)
    ax.set_ylabel(f"mean half-width at {HEADLINE:.0%}", color=INK)
    ax.set_title("B. Are far compounds given wider intervals?", color=INK,
                 loc="left")
    ax.legend(frameon=False, fontsize=9)

    # C: where the novel compounds sit relative to the calibration set. This is
    # the panel that matters: a bucket quantile is only meaningful where
    # calibration points exist.
    ax = axes[2]
    cal = np.concatenate([v for k, v in maxt_store.items() if k.endswith("_cal")])
    ax.hist(cal, bins=60, color=MUTED, alpha=0.55, label="calibration (OOF)")
    nov = dfn[dfn.scheme == "tercile"]
    for series, colour in (("f", C_F), ("B", C_B)):
        v = nov[nov.series == series].maxT_train.to_numpy()
        if len(v):
            ax.axvspan(v.min(), v.max(), color=colour, alpha=0.30,
                       label=f"{series}-series range")
    ax.axvline(FAMILIAR_THR, color=INK, ls="--", lw=1.2,
               label=f"documented {FAMILIAR_THR:.2f}")
    ax.set_xlabel("max Tanimoto to the training corpus", color=INK)
    ax.set_ylabel("calibration compounds", color=INK)
    ax.set_title("C. Is there calibration support out there?", color=INK,
                 loc="left")
    ax.legend(frameon=False, fontsize=9)

    for ax in axes:
        ax.tick_params(colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def write_report(df, dfn, dfd, novel):
    L = []
    A = L.append
    A(f"# Phase 3 arm 3B: conformal intervals ({cfg.TRACK} track)")
    A("")
    A(f"Built from the six `cache/arm3a_oof_*.npz` bundles. {len(SEEDS)} seeds "
      f"x {len(REGIMES)} regimes, CPU only, no retraining. Every figure below "
      f"is mean +/- population std over the three seeds.")
    A("")
    A("## What this is, and what it is not")
    A("")
    A("The plan specifies CV+. **CV+ is not available from the saved "
      "artifacts.** It needs each fold model's prediction on the test point, "
      "and `axl_ensemble.gat_oof_and_final` caches only the fold models' "
      "out-of-fold predictions plus the FINAL model's test predictions. The "
      "fold models were never applied to the test set.")
    A("")
    A("What is implemented is **cross-conformal calibration**: the "
      "out-of-fold absolute residuals are the calibration scores, and the "
      "finite-sample-corrected quantile is applied to the final model's "
      "predictions. Each residual comes from a model that never saw its own "
      "compound, which is what makes it usable.")
    A("")
    A("The guarantee is **approximate, not exact**. The residuals are "
      "exchangeable with a test residual from a model trained on 4/5 of the "
      "rows, while the final model saw all of them, so the intervals should "
      "err wide rather than narrow. That is an argument, not a proof, which "
      "is why the coverage below is measured.")
    A("")

    A("## Measured coverage at the headline level")
    A("")
    cov = df[(df.kind == "coverage") & (df.level == HEADLINE)]
    A(f"Nominal {HEADLINE:.0%}. Slices are terciles of the calibration max "
      f"Tanimoto, identical for all three schemes so they are directly "
      f"comparable. T1 is the least familiar third, T3 the most familiar. "
      f"Edges sit at maxT {dfd.tercile_e1.mean():.4f} +/- "
      f"{dfd.tercile_e1.std(ddof=0):.4f} (T1/T2) and "
      f"{dfd.tercile_e2.mean():.4f} +/- {dfd.tercile_e2.std(ddof=0):.4f} "
      f"(T2/T3). They shift slightly per seed, which is why the slice label is "
      f"ordinal and the edge is reported here instead: folding the edge into "
      f"the label would split one slice into single-seed groups and every "
      f"mean +/- std below would quietly become n=1.")
    A("")
    A("| regime | scheme | slice | n test | coverage | mean half-width |")
    A("|---|---|---|---|---|---|")
    for regime in REGIMES:
        for scheme in ("global", "tercile", "fixed"):
            sub = cov[(cov.regime == regime) & (cov.scheme == scheme)]
            order = ["overall"] + sorted(b for b in sub.bucket.unique()
                                         if b != "overall")
            for bucket in order:
                s = sub[sub.bucket == bucket]
                if s.empty:
                    continue
                c, w = s.coverage.to_numpy(), s.mean_halfwidth.to_numpy()
                A("| %s | %s | %s | %d | %.3f +/- %.3f | %.3f +/- %.3f |"
                  % (regime, scheme, bucket, int(s.n_eval.mean()),
                     c.mean(), c.std(ddof=0), w.mean(), w.std(ddof=0)))
    A("")

    A("## Coverage across nominal levels")
    A("")
    A("| regime | scheme | " + " | ".join(f"{L_:.0%}" for L_ in LEVELS) + " |")
    A("|---|---|" + "---|" * len(LEVELS))
    ov = df[(df.kind == "coverage") & (df.bucket == "overall")]
    for regime in REGIMES:
        for scheme in ("global", "tercile", "fixed"):
            cells = []
            for L_ in LEVELS:
                s = ov[(ov.regime == regime) & (ov.scheme == scheme)
                       & (ov.level == L_)].coverage.to_numpy()
                cells.append("%.3f +/- %.3f" % (s.mean(), s.std(ddof=0)))
            A(f"| {regime} | {scheme} | " + " | ".join(cells) + " |")
    A("")

    A("## Bucket populations and half-widths")
    A("")
    A("Every bucket's calibration population is reported beside its quantile, "
      "so a thin bucket is visible rather than hidden. An infinite half-width "
      "means the bucket holds too few calibration points to certify the level "
      "at all, which is the honest answer rather than a comfortable one.")
    A("")
    A(f"| regime | scheme | bucket | n calibration | half-width at "
      f"{HEADLINE:.0%} |")
    A("|---|---|---|---|---|")
    bk = df[(df.kind == "bucket") & (df.level == HEADLINE)]
    for regime in REGIMES:
        for scheme in ("global", "tercile", "fixed"):
            sub = bk[(bk.regime == regime) & (bk.scheme == scheme)]
            for bucket in sorted(sub.bucket.unique()):
                s = sub[sub.bucket == bucket]
                n, w = s.n_cal.to_numpy(), s.halfwidth.to_numpy()
                wtxt = ("inf" if not np.isfinite(w).all()
                        else "%.3f +/- %.3f" % (w.mean(), w.std(ddof=0)))
                A("| %s | %s | %s | %.0f +/- %.0f | %s |"
                  % (regime, scheme, bucket, n.mean(), n.std(ddof=0), wtxt))
    A("")

    A("## The thin-bucket risk, measured")
    A("")
    A("The plan flagged this before the run: the training set's internal "
      "median max Tanimoto is high, so a bucket defined below "
      f"{FAMILIAR_THR:.2f} may be nearly empty, and a quantile from a handful "
      "of residuals is not trustworthy.")
    A("")
    A(f"| regime | seed | calibration maxT median | below {FAMILIAR_THR:.2f} | "
      f"test below {FAMILIAR_THR:.2f} | novel max maxT | calibration rows at "
      f"or below it |")
    A("|---|---|---|---|---|---|---|")
    for _, r in dfd.iterrows():
        A("| %s | %d | %.4f | %d of %d | %d of %d | %.4f | %d |"
          % (r.regime, r.seed, r.cal_maxt_median, r.cal_below_040, r.cal_n,
             r.test_below_040, r.test_n, r.novel_maxt_max,
             r.cal_below_novel_max))
    A("")
    A("### Whole-corpus versus fold-restricted bucketing")
    A("")
    A("A calibration compound is bucketed by its similarity to the whole "
      "2,988-row training corpus, which is the reference set the test and "
      "novel compounds face. The model that produced its residual saw only "
      "4/5 of those rows. Measured rather than assumed: restricting each "
      "compound to its own fold's training rows lowers its max Tanimoto by a "
      f"median of {dfd.fold_maxt_drop.mean():.4f} and leaves "
      f"{dfd.fold_bucket_agree.mean():.1%} of calibration rows in the same "
      "tercile.")
    A("")

    A("## The 30 novel compounds")
    A("")
    A("**No point prediction is reported, because none exists.** Arm 3A saved "
      "predictions, not models, so nothing here can predict a compound the "
      "ensemble has not already seen. The centre of each interval requires a "
      "GPU run and belongs to phase 5. What arm 3B can supply now is the "
      "domain coordinate, the bucket, and the half-width each compound would "
      "receive, averaged over the six configurations.")
    A("")
    A("`cal rows below` is the number of calibration compounds whose own max "
      "Tanimoto is at or below that compound's. It is the amount of evidence "
      "standing behind the quoted half-width at that similarity level.")
    A("")
    A(f"| compound | series | maxT to training | bucket (tercile) | "
      f"half-width at {HEADLINE:.0%} | cal rows below | in domain |")
    A("|---|---|---|---|---|---|---|")
    sub = dfn[dfn.scheme == "tercile"]
    per = sub.groupby(["compound", "series"]).agg(
        maxT=("maxT_train", "mean"), hw=("halfwidth_90", "mean"),
        below=("cal_rows_below", "mean"), ind=("in_domain", "mean"),
        bucket=("bucket", lambda s: s.mode().iat[0])).reset_index()
    for _, r in per.sort_values("maxT", ascending=False).iterrows():
        A("| %s | %s | %.4f | %s | %.3f | %.0f | %s |"
          % (r.compound, r.series, r.maxT, r.bucket, r.hw, r.below,
             "yes" if r.ind >= 0.5 else "**no**"))
    A("")
    A(f"In domain at maxT >= {FAMILIAR_THR:.2f}: "
      f"{int(sub.in_domain.sum())} of {len(sub)} compound-configurations.")
    A("")
    A("## Files")
    A("")
    A(f"- `{OUT_CSV}` per regime / seed / scheme / level / bucket")
    A(f"- `{OUT_NOVEL}` the 30 compounds, one row per configuration")
    A(f"- `{OUT_FIG}` coverage, half-width by slice, calibration support")
    A(f"- `{OUT_NPZ}` max Tanimoto arrays, reused by arm 3C")
    A("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
