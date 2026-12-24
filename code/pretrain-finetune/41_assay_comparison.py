"""
The nine model configurations against the measured single-dose assay.
READ-ONLY, CPU, seconds.   [code/pretrain-finetune/]

WHAT ARRIVED. `code/AXL-experimental-results.xlsx`, a **single-concentration
enzyme assay at 10 uM**, 30 minutes, three replicates per compound against a
shared control, reported as per cent inhibition. **It is not an IC50 and must
never be converted to one or compared with a pIC50 on the same axis.** The
IC50 series is expected later.

**ONLY 14 OF THE 44 WERE TESTED**: the 12 Br compounds plus 13f and 21f. Every
number below is therefore computed over those 14, never over the 44. A model's
rank here is its rank WITHIN the tested set.

**FOUR ARE ACTIVE** by us's call, and the data supports a clean cut:
Br-10 76.3%, Br-11 75.6%, Br-12 71.7% and 21f 71.1%, against Br-4 at 54.7% for
the next best. The gap between fourth and fifth is 16.4 points, far larger than
any gap inside either group, so the binary label is not a borderline judgement.

THE NINE CONFIGURATIONS. Three objectives (ranking, accuracy, balanced) by
three model sets:
  six-partition    the mean over 2 regimes x 3 seeds. The paper's metrics
                   come from these
  pre-correction   one deterministic model per objective, trained on the 3,797
                   master that carries the 60 PAINS compounds
  post-correction  the same, retrained on the re-cleaned 3,704 master

Docking is included as a tenth row, because the paper also asks whether
docking or the model is the better prioritizer, and that is now answerable.

WHAT IS and why each
  Spearman    predicted pIC50 against per cent inhibition over the 14. The
              assay is graded, so this uses all of the information and is the
              primary number
  AUC         4 actives against 10 inactives, 40 pairs, with an exact
              permutation p over all C(14,4) = 1,001 labellings. At this size
              an AUC below about 0.9 cannot reach p < 0.05, which is stated
              rather than discovered later
  top-4       how many of each model's own top four are truly active
  ranks       where the four actives sit in each model's ordering of the 14

**n = 14 WITH 4 ACTIVES IS A SMALL TEST.** Treat the ordering of the nine as
indicative; only differences of several rank positions mean anything.

OUTPUTS
  results/assay_vs_models.csv       one row per configuration
  results/assay_per_compound.csv    14 rows, every model's prediction and rank
  results/assay_comparison.md       the readable summary

Run:  cd code/pretrain-finetune
      conda activate drug_discovery
      python -u 41_assay_comparison.py
"""
import os
import sys
from itertools import combinations

os.environ.setdefault("ABL_ARM", "pretrained")

import numpy as np
import pandas as pd

import pf_config as C

XLSX = os.path.join(os.path.dirname(C.HERE), "AXL-experimental-results.xlsx")
DOCK = os.path.join(os.path.dirname(C.HERE), "docking", "results",
                    "docking_novel_44_by_compound.csv")
CONFIGS = [("big", "ranking", "w000"),
           ("384tuned", "accuracy", "w025"),
           ("warmfix2", "balanced", "w050")]
ACTIVE = ["Br-10", "Br-11", "Br-12", "21f"]
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def read_assay():
    """-> {label: per cent inhibition}. Parsed from the plate blocks: each has
    a header row naming the compounds and a '% of inhibition' row beneath."""
    import openpyxl
    ws = openpyxl.load_workbook(XLSX, data_only=True).worksheets[0]
    grid = [list(r) for r in ws.iter_rows(values_only=True)]
    out = {}
    for i, row in enumerate(grid):
        cells = ["" if c is None else str(c).strip() for c in row]
        if not any(c.startswith("% of inhibition") for c in cells):
            continue
        col0 = next(j for j, c in enumerate(cells)
                    if c.startswith("% of inhibition"))
        # the compound names sit in the block header, 7 rows above the
        # inhibition row in every plate; search upward for the row whose
        # cells to the right of col0 look like compound labels
        hdr = None
        for back in range(1, 10):
            cand = ["" if c is None else str(c).strip()
                    for c in grid[i - back]]
            if sum(bool(_norm(c)) for c in cand[col0 + 1:]) >= 2:
                hdr = cand
                break
        if hdr is None:
            continue
        for j in range(col0 + 1, len(row)):
            lab = _norm(hdr[j] if j < len(hdr) else "")
            val = row[j]
            if lab and isinstance(val, (int, float)):
                out[lab] = float(val)
    return out


def _norm(s):
    """'Br10'/'Br-10'/'21F' -> the label the prediction files use."""
    s = str(s).strip()
    if not s or s.lower() in ("cont.", "control", "mean", "sd"):
        return ""
    t = s.replace(" ", "")
    if t.lower().startswith("br"):
        n = t[2:].lstrip("-")
        return f"Br-{int(n)}" if n.isdigit() else ""
    if t[:-1].isdigit() and t[-1] in "fF":
        return f"{int(t[:-1])}f"
    return ""


def auc_perm_p(score, is_act):
    """AUC that a HIGHER score means active, and the exact permutation p over
    every way of choosing 4 of the 14 as active."""
    score = np.asarray(score, float)
    is_act = np.asarray(is_act, bool)

    def auc_of(mask):
        a, b = score[mask], score[~mask]
        wins = sum(1 for x in a for y in b if x > y)
        ties = sum(1 for x in a for y in b if x == y)
        return (wins + 0.5 * ties) / (len(a) * len(b))

    obs = auc_of(is_act)
    n, k = len(score), int(is_act.sum())
    ge = tot = 0
    for idx in combinations(range(n), k):
        m = np.zeros(n, bool)
        m[list(idx)] = True
        tot += 1
        if auc_of(m) >= obs - 1e-12:
            ge += 1
    return obs, ge / tot


def main():
    C.banner("the nine configurations against the measured assay")
    from scipy.stats import spearmanr
    if not os.path.exists(XLSX):
        sys.exit(f"  STOP: missing {XLSX}")

    assay = read_assay()
    say("# The nine configurations against the measured assay")
    say("")
    say("Computed by `code/pretrain-finetune/41_assay_comparison.py`, "
        "read-only. Nothing was trained.")
    say("")
    say("**The assay is a single concentration at 10 uM, reported as per cent "
        "inhibition. It is not an IC50**, so it is never placed on a pIC50 "
        "axis here; it is used only to ORDER the compounds and to split them "
        "into active and inactive.")
    say("")
    say(f"**{len(assay)} of the 44 were tested**: "
        + ", ".join(sorted(assay, key=lambda s: -assay[s])) + ".")
    say("")
    miss = [a for a in ACTIVE if a not in assay]
    if miss:
        sys.exit(f"  STOP: the actives {miss} are not in the parsed sheet")
    say("| compound | % inhibition | called |")
    say("|---|---|---|")
    for lab in sorted(assay, key=lambda s: -assay[s]):
        say(f"| {lab} | {assay[lab]:.2f} | "
            f"{'**ACTIVE**' if lab in ACTIVE else 'inactive'} |")
    say("")
    lo_act = min(assay[a] for a in ACTIVE)
    hi_in = max(v for k, v in assay.items() if k not in ACTIVE)
    say(f"The lowest active is {lo_act:.2f}% and the highest inactive "
        f"{hi_in:.2f}%, a gap of **{lo_act - hi_in:.1f} points**, so the "
        f"binary call is not borderline.")
    say("")

    labels = sorted(assay)
    pct = np.array([assay[l] for l in labels], float)
    is_act = np.array([l in ACTIVE for l in labels], bool)

    # ---- gather every configuration's predictions on the tested 14 --------
    preds = {}
    for tag, name, hl in CONFIGS:
        # six-partition: mean over the 6 splits
        p = os.path.join(C.RESULTS_DIR, f"blend_sweep_preds_novel44_{tag}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            w = {"w000": 0.0, "w025": 0.25, "w050": 0.50}[hl]
            d["pred"] = w * d["tab"] + (1 - w) * d["gat"]
            m = d.groupby("label")["pred"].mean()
            preds[(name, "six-partition")] = m
        for suffix, which in (("", "pre-correction"),
                              ("_clean", "post-correction")):
            p = os.path.join(C.RESULTS_DIR,
                             f"prediction_novel44_{tag}{suffix}.csv")
            if os.path.exists(p):
                d = pd.read_csv(p).set_index("label")
                preds[(name, which)] = d[f"pred_{hl}"]
    if os.path.exists(DOCK):
        dk = pd.read_csv(DOCK).set_index("label")["affinity_best"]
        preds[("docking", "affinity")] = -dk   # negate: higher = better

    rows, per = [], {}
    for (name, which), series in preds.items():
        s = series.reindex(labels)
        if s.isna().any():
            say(f"**{name} / {which}: missing {int(s.isna().sum())} of the "
                f"tested compounds; skipped.**")
            continue
        v = s.to_numpy(float)
        rho = float(spearmanr(v, pct).statistic)
        auc, pval = auc_perm_p(v, is_act)
        order = np.argsort(-v)
        rank = {labels[j]: r + 1 for r, j in enumerate(order)}
        top4 = sum(1 for j in order[:4] if is_act[j])
        rows.append(dict(
            configuration=name, models=which, spearman_vs_pct=round(rho, 4),
            AUC=round(auc, 4), perm_p=round(pval, 4), top4_hits=top4,
            mean_rank_of_actives=round(float(np.mean(
                [rank[a] for a in ACTIVE])), 2),
            worst_rank_of_an_active=max(rank[a] for a in ACTIVE),
            ranks=" ".join(f"{a}:{rank[a]}" for a in ACTIVE)))
        per[(name, which)] = (s, rank)
    res = pd.DataFrame(rows)

    # ---- the table -------------------------------------------------------
    say("## How each configuration ordered the 14")
    say("")
    say("Spearman is against per cent inhibition over all 14, so it uses the "
        "graded readout. AUC is the 4 actives against the 10 inactives, with "
        "an exact permutation p over all 1,001 labellings; **at this size an "
        "AUC below about 0.90 cannot reach p < 0.05**.")
    say("")
    say("| configuration | models | Spearman | AUC | p | top-4 hits | mean "
        "rank of the 4 | worst |")
    say("|---|---|---|---|---|---|---|---|")
    for r in res.sort_values(["configuration", "models"]).itertuples(
            index=False):
        say(f"| {r.configuration} | {r.models} | {r.spearman_vs_pct:+.3f} | "
            f"{r.AUC:.3f} | {r.perm_p:.3f} | {r.top4_hits}/4 | "
            f"{r.mean_rank_of_actives:.2f} | {r.worst_rank_of_an_active} |")
    say("")
    best = res.sort_values(["AUC", "spearman_vs_pct"], ascending=False)
    say("Ordered by AUC, then by Spearman:")
    say("")
    for i, r in enumerate(best.itertuples(index=False), 1):
        say(f"{i}. **{r.configuration} / {r.models}** AUC {r.AUC:.3f}, "
            f"Spearman {r.spearman_vs_pct:+.3f}, top-4 {r.top4_hits}/4, "
            f"ranks {r.ranks}")
    say("")

    # ---- per compound ----------------------------------------------------
    out = pd.DataFrame({"compound": labels, "pct_inhibition": pct,
                        "active": is_act})
    for (name, which), (s, rank) in per.items():
        key = f"{name}_{which}".replace("-", "_")
        out[f"pred_{key}"] = [round(float(s[l]), 3) for l in labels]
        out[f"rank_{key}"] = [rank[l] for l in labels]
    out = out.sort_values("pct_inhibition", ascending=False)
    out.to_csv(os.path.join(C.RESULTS_DIR, "assay_per_compound.csv"),
               index=False)
    res.to_csv(os.path.join(C.RESULTS_DIR, "assay_vs_models.csv"), index=False)

    say("## Where each model put the four actives")
    say("")
    say("Rank within the 14 tested, 1 being the highest prediction.")
    say("")
    hdr = "| configuration | models | " + " | ".join(ACTIVE) + " |"
    say(hdr)
    say("|---" * (2 + len(ACTIVE)) + "|")
    for (name, which), (s, rank) in sorted(per.items()):
        say(f"| {name} | {which} | "
            + " | ".join(str(rank[a]) for a in ACTIVE) + " |")
    say("")
    with open(os.path.join(C.RESULTS_DIR, "assay_comparison.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n  -> results/assay_comparison.md, assay_vs_models.csv, "
          "assay_per_compound.csv")


if __name__ == "__main__":
    sys.exit(main())
