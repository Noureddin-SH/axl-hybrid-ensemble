"""
The clean-master prediction models against the reported ones, side by side.
READ-ONLY, CPU, seconds.

WHY. `run_queue_clean_20261012.sh` retrains the three prediction models on
`axl_master_expanded_clean.csv`, the expansion rebuilt without the 60 PAINS
compounds, the 33 tautomer re-spellings and with PubChem's blank-qualifier
rows restored. Nothing else
changes: same encoder, same tuned parameters, same carve, same cap,
determinism on. This script answers the only question that retrain was run to
answer: how much does the cleaning move, and is it more than noise?

IT COMPARES, for each configuration:
  the 73    RMSE, MAE, bias, R2 and Spearman at every blend, old and new, with
            a PAIRED BOOTSTRAP 95% interval on the difference at the headline
            blend. Paired, because both models score the same 73 compounds, so
            an unpaired interval would be far wider than the comparison needs
  the 73, ATP-restricted  the same with the five low-ATP Foley compounds
            (8 to 12) dropped, n = 68. The audit (M19) found the external set
            mixes low- and high-ATP IC50s, and the decision is to report
            the set as built AND with those five excluded
  the 44    per-compound differences, old-against-new Spearman, top-ten
            overlap, and the activity count at pIC50 7.0
  the band  the constant out-of-fold band half-width per blend. NOT CV+; real
            CV+ comes from 35_cvplus_intervals.py

THE THRESHOLD, fixed in the project notes BEFORE any clean number
existed, so that the verdict cannot be chosen after seeing the result. The
cleaning matters if, for any configuration: (a) Spearman or RMSE on the 73
moves by more than 0.02, the project's stated noise threshold, with a paired
bootstrap 95% interval excluding zero, or (b) any configuration's activity
count on the 44 changes, or the configuration that is best on RMSE or best on
Spearman changes. This script prints each clause's verdict separately; the
decision that follows from it is ours.

WHAT IT CANNOT SAY. Whether the six-partition held-out metrics move. Those come
from a different estimator and would need their own re-run.

OUTPUTS
  results/clean_vs_reported_ext73.csv    every blend x configuration x set
  results/clean_vs_reported_novel44.csv  per-compound, both models
  results/clean_vs_reported_band.csv     band half-widths
  results/clean_vs_reported.md           the summary and the verdict

Run:  cd code/pretrain-finetune
      conda activate drug_discovery
      python -u 38_clean_vs_reported.py
"""
import os
import sys

import numpy as np
import pandas as pd

import pf_config as C

# tag suffix -> (paper name, headline blend)
CONFIGS = [("384tuned", "accuracy", "w025"),
           ("big", "ranking", "w000"),
           ("warmfix2", "balanced", "w050")]
BLEND_ORDER = ["w000", "w025", "w040", "w050", "w060", "w075", "w100", "ridge"]
# The five Foley compounds whose IC50 was measured at low ATP (M19). Foley_12
# also has a high-ATP value, which 33_external_set_build.py passed over.
LOW_ATP = ["Foley_8", "Foley_9", "Foley_10", "Foley_11", "Foley_12"]
NOISE = 0.02          # the project's stated threshold
N_BOOT = 10000
BOOT_SEED = 42
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def metrics(y, p):
    from scipy.stats import spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    return dict(n=len(y),
                RMSE=float(np.sqrt(np.mean((p - y) ** 2))),
                MAE=float(np.mean(np.abs(p - y))),
                bias=float(np.mean(p - y)),
                R2=float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                Spearman=float(spearmanr(y, p).statistic))


def paired_boot(y, p_old, p_new, fn, n=N_BOOT, seed=BOOT_SEED):
    """95% percentile interval for fn(new) - fn(old), resampling COMPOUNDS."""
    rng = np.random.RandomState(seed)
    y, p_old, p_new = map(lambda a: np.asarray(a, float), (y, p_old, p_new))
    d = np.empty(n)
    for i in range(n):
        j = rng.randint(0, len(y), len(y))
        d[i] = fn(y[j], p_new[j]) - fn(y[j], p_old[j])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p, float)
                                  - np.asarray(y, float)) ** 2)))


def rho(y, p):
    from scipy.stats import spearmanr
    r = spearmanr(y, p).statistic
    return float(r) if np.isfinite(r) else 0.0


def load(kind, tag):
    p = os.path.join(C.RESULTS_DIR, f"prediction_{kind}_{tag}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def main():
    C.banner("clean master against the reported prediction models")
    say("# The clean-master prediction models against the reported ones")
    say("")
    say("Computed by `code/pretrain-finetune/38_clean_vs_reported.py`, "
        "read-only. Nothing was trained.")
    say("")
    say("The reported models train on `axl_master_expanded.csv` (3,797, which "
        "carries the 60 unfiltered PAINS compounds). The clean models train "
        "on `axl_master_expanded_clean.csv`. Everything else is identical: "
        "the same encoder, the same tuned parameters, the same 12% carve, the "
        "same epoch cap, determinism on. **This is a sensitivity analysis. "
        "The reported numbers are not replaced by it.**")
    say("")

    have = []
    for tag, name, hl in CONFIGS:
        o, n_ = load("external74", tag), load("external74", f"{tag}_clean")
        if o is None:
            say(f"- **{name}**: no reported file for `_{tag}`, skipped")
        elif n_ is None:
            say(f"- **{name}**: the clean run has not finished "
                f"(`prediction_external74_{tag}_clean.csv` absent), skipped")
        else:
            have.append((tag, name, hl))
    if not have:
        sys.exit("  STOP: no configuration has both a reported and a clean "
                 "run. Run run_queue_clean_20261012.sh first.")
    say("")

    # ---- the 73 ------------------------------------------------------------
    rows, boot_rows = [], []
    for tag, name, hl in have:
        old, new = load("external74", tag), load("external74", f"{tag}_clean")
        for d in (old, new):
            if "measured_pIC50" not in d.columns:
                sys.exit(f"  STOP: {tag}: no measured_pIC50 column")
        key = "label"
        m = old[[key, "measured_pIC50"]].merge(
            new[[key]], on=key, how="inner", validate="one_to_one")
        if len(m) != len(old):
            sys.exit(f"  STOP: {tag}: the two runs scored different "
                     f"compounds ({len(m)} shared of {len(old)})")
        old = old.set_index(key).loc[m[key]].reset_index()
        new = new.set_index(key).loc[m[key]].reset_index()
        ok = old["measured_pIC50"].notna().to_numpy()
        atp = ~old[key].isin(LOW_ATP).to_numpy()
        for subset, keep in (("all_73", ok), ("high_atp_68", ok & atp)):
            y = old.loc[keep, "measured_pIC50"].to_numpy(float)
            for b in BLEND_ORDER:
                col = f"pred_{b}"
                if col not in old.columns or col not in new.columns:
                    continue
                po = old.loc[keep, col].to_numpy(float)
                pn = new.loc[keep, col].to_numpy(float)
                mo, mn = metrics(y, po), metrics(y, pn)
                r = dict(config=name, tag=tag, blend=b, headline=(b == hl),
                         subset=subset)
                for k in ("n", "RMSE", "MAE", "bias", "R2", "Spearman"):
                    r[f"{k}_reported"] = mo[k]
                    r[f"{k}_clean"] = mn[k]
                    if k != "n":
                        r[f"{k}_delta"] = mn[k] - mo[k]
                rows.append(r)
                if b == hl:
                    for mname, fn in (("RMSE", rmse), ("Spearman", rho)):
                        lo, hi = paired_boot(y, po, pn, fn)
                        boot_rows.append(dict(
                            config=name, blend=b, subset=subset,
                            metric=mname,
                            delta=(mn[mname] - mo[mname]),
                            ci_lo=lo, ci_hi=hi,
                            excludes_zero=bool(lo > 0 or hi < 0)))
    ext = pd.DataFrame(rows)
    boot = pd.DataFrame(boot_rows)

    say("## The 73 published compounds, at each configuration's reported blend")
    say("")
    say("| configuration | blend | n | RMSE reported | RMSE clean | delta | "
        "Spearman reported | Spearman clean | delta |")
    say("|---|---|---|---|---|---|---|---|---|")
    for subset, lbl in (("all_73", "as built"),
                        ("high_atp_68", "low-ATP Foley 8 to 12 excluded")):
        say(f"| *{lbl}* | | | | | | | | |")
        for tag, name, hl in have:
            r = ext[(ext.config == name) & (ext.blend == hl)
                    & (ext.subset == subset)].iloc[0]
            say(f"| {name} | {hl} | {int(r.n_reported)} | "
                f"{r.RMSE_reported:.4f} | {r.RMSE_clean:.4f} | "
                f"{r.RMSE_delta:+.4f} | {r.Spearman_reported:.4f} | "
                f"{r.Spearman_clean:.4f} | {r.Spearman_delta:+.4f} |")
    say("")
    say("Paired bootstrap on the difference, 10,000 resamples of the "
        "compounds, 95% percentile interval:")
    say("")
    say("| configuration | set | metric | delta | 95% interval | excludes 0 |")
    say("|---|---|---|---|---|---|")
    for r in boot.itertuples(index=False):
        say(f"| {r.config} | {r.subset} | {r.metric} | {r.delta:+.4f} | "
            f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] | "
            f"{'YES' if r.excludes_zero else 'no'} |")
    say("")
    say("The largest movement at ANY blend, not just the reported one:")
    say("")
    for mname in ("RMSE", "Spearman"):
        s = ext[ext.subset == "all_73"].set_index(
            ["config", "blend"])[f"{mname}_delta"]
        i = s.abs().idxmax()
        say(f"- {mname}: **{s.loc[i]:+.4f}** at {i[0]}, blend {i[1]}")
    say("")

    # ---- the 44 ------------------------------------------------------------
    say("## The 44 novel compounds")
    say("")
    n44, counts = [], []
    for tag, name, hl in have:
        old, new = load("novel44", tag), load("novel44", f"{tag}_clean")
        if old is None or new is None:
            continue
        m = old[["label"]].merge(new[["label"]], on="label", how="inner",
                                 validate="one_to_one")
        if len(m) != len(old):
            sys.exit(f"  STOP: {tag}: the two runs scored different novel "
                     f"compounds")
        old = old.set_index("label").loc[m["label"]]
        new = new.set_index("label").loc[m["label"]]
        po = old[f"pred_{hl}"].to_numpy(float)
        pn = new[f"pred_{hl}"].to_numpy(float)
        for lab, a, b in zip(m["label"], po, pn):
            n44.append(dict(config=name, label=lab, reported=a, clean=b,
                            delta=b - a))
        ro = pd.Series(po).rank(ascending=False)
        rn = pd.Series(pn).rank(ascending=False)
        top_o = set(m["label"].to_numpy()[np.argsort(-po)[:10]])
        top_n = set(m["label"].to_numpy()[np.argsort(-pn)[:10]])
        counts.append(dict(
            config=name, blend=hl,
            n_active_reported=int((po >= C.ACT_THR).sum()),
            n_active_clean=int((pn >= C.ACT_THR).sum()),
            spearman_old_new=rho(po, pn),
            top10_overlap=len(top_o & top_n),
            median_abs_delta=float(np.median(np.abs(pn - po))),
            max_abs_delta=float(np.max(np.abs(pn - po))),
            max_pred_reported=float(po.max()), max_pred_clean=float(pn.max())))
    cnt = pd.DataFrame(counts)
    say("| configuration | blend | active reported | active clean | "
        "rank correlation | top-10 overlap | median abs delta | max abs delta |")
    say("|---|---|---|---|---|---|---|---|")
    for r in cnt.itertuples(index=False):
        say(f"| {r.config} | {r.blend} | {r.n_active_reported} | "
            f"{r.n_active_clean} | {r.spearman_old_new:.4f} | "
            f"{r.top10_overlap}/10 | {r.median_abs_delta:.3f} | "
            f"{r.max_abs_delta:.3f} |")
    say("")
    say("**Every count carries the standing disclaimer: all 44 are out of "
        "domain, where the classification verdict has MCC 0.000 and R2 "
        "-0.001. None of them is a hit or a lead.** The canonical passage is "
        "the project notes.")
    say("")

    # ---- the band ----------------------------------------------------------
    brows = []
    for tag, name, hl in have:
        for which, t in (("reported", tag), ("clean", f"{tag}_clean")):
            p = os.path.join(C.RESULTS_DIR, f"prediction_oof_band_{t}.csv")
            if not os.path.exists(p):
                continue
            d = pd.read_csv(p)
            for r in d.itertuples(index=False):
                brows.append(dict(config=name, which=which, blend=r.blend,
                                  halfwidth=float(r.oof_band_halfwidth)))
    band = pd.DataFrame(brows)
    if len(band):
        say("## The constant out-of-fold band, at the reported blend")
        say("")
        say("Not CV+ and carrying no finite-sample guarantee; real CV+ is "
            "`35_cvplus_intervals.py`, which must be re-run for the clean "
            "models before any coverage number is quoted.")
        say("")
        say("| configuration | blend | half-width reported | clean | delta |")
        say("|---|---|---|---|---|")
        for tag, name, hl in have:
            s = band[(band.config == name) & (band.blend == hl)]
            a = s[s.which == "reported"]["halfwidth"]
            b = s[s.which == "clean"]["halfwidth"]
            if len(a) and len(b):
                say(f"| {name} | {hl} | {a.iloc[0]:.4f} | {b.iloc[0]:.4f} | "
                    f"{b.iloc[0] - a.iloc[0]:+.4f} |")
        say("")

    # ---- the verdict against the pre-fixed threshold -----------------------
    say("## The verdict, against the threshold fixed before this ran")
    say("")
    e = ext[(ext.subset == "all_73") & ext.headline]
    a_big = e[(e.RMSE_delta.abs() > NOISE)
              | (e.Spearman_delta.abs() > NOISE)]
    a_ci = boot[(boot.subset == "all_73") & boot.excludes_zero]
    clause_a = []
    for r in a_big.itertuples(index=False):
        for mname in ("RMSE", "Spearman"):
            dv = getattr(r, f"{mname}_delta")
            if abs(dv) <= NOISE:
                continue
            ci = a_ci[(a_ci.config == r.config) & (a_ci.metric == mname)]
            clause_a.append(f"{r.config} {mname} {dv:+.4f}"
                            + (" with an interval excluding zero"
                               if len(ci) else
                               " but the interval includes zero"))
    say(f"**(a) a move greater than {NOISE} on the 73, with a paired "
        f"bootstrap interval excluding zero.** "
        + ("Not met: no configuration's reported blend moves by more than "
           f"{NOISE} on either metric." if not clause_a
           else "Met by: " + "; ".join(clause_a)))
    say("")
    ch_cnt = cnt[cnt.n_active_reported != cnt.n_active_clean]
    best_o_r = e.loc[e.RMSE_reported.idxmin(), "config"]
    best_n_r = e.loc[e.RMSE_clean.idxmin(), "config"]
    best_o_s = e.loc[e.Spearman_reported.idxmax(), "config"]
    best_n_s = e.loc[e.Spearman_clean.idxmax(), "config"]
    b2 = []
    if len(ch_cnt):
        b2 += [f"{r.config} {r.n_active_reported} -> {r.n_active_clean}"
               for r in ch_cnt.itertuples(index=False)]
    if best_o_r != best_n_r:
        b2.append(f"best on RMSE moves from {best_o_r} to {best_n_r}")
    if best_o_s != best_n_s:
        b2.append(f"best on Spearman moves from {best_o_s} to {best_n_s}")
    say("**(b) an activity count on the 44 changes, or the best "
        "configuration changes.** "
        + ("Not met: every count is unchanged, best on RMSE is still "
           f"{best_o_r} and best on Spearman is still {best_o_s}."
           if not b2 else "Met by: " + "; ".join(b2)))
    say("")
    if not clause_a and not b2:
        say("**Neither clause is met.** On the threshold fixed in advance, "
            "the cleaning does not change what the paper reports, and the "
            "six-partition re-run is not indicated. The defect is still "
            "real and must still be disclosed in chapter 3; what this says "
            "is that it did not move the results.")
    else:
        say("**At least one clause is met**, so the cleaning changes "
            "something the paper reports. The decision on the "
            "six-partition re-run (about 14 GPU-hours) is our.")
    say("")
    say("Either way: the held-out metrics in chapter 4 come from the "
        "six-partition models, which were trained on the pre-cleaning "
        "master. Without that re-run they stay as they are and the paper "
        "must say so.")

    ext.to_csv(os.path.join(C.RESULTS_DIR,
                            "clean_vs_reported_ext73.csv"), index=False)
    pd.DataFrame(n44).to_csv(os.path.join(
        C.RESULTS_DIR, "clean_vs_reported_novel44.csv"), index=False)
    if len(band):
        band.to_csv(os.path.join(C.RESULTS_DIR,
                                 "clean_vs_reported_band.csv"), index=False)
    boot.to_csv(os.path.join(C.RESULTS_DIR,
                             "clean_vs_reported_bootstrap.csv"), index=False)
    with open(os.path.join(C.RESULTS_DIR, "clean_vs_reported.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n  -> results/clean_vs_reported.md and three CSVs")


if __name__ == "__main__":
    sys.exit(main())
