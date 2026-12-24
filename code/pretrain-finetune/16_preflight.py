"""
16_preflight.py  --  refuse to start the pIC50 / 3,797 run if anything is wrong.

WHAT THIS RUN IS,. Pre-train the GATv2 encoder on
`merged4_ic50_from_alltypes_decontam3797.csv` (262,444 compounds, 406 kinases,
IC50 ONLY so the target is pIC50), then fine-tune on `axl_master_expanded.csv`
(3,797) at 2,048 Morgan bits plus the curated 94, with the accepted Optuna
parameters on both branches and a fixed 50-50 blend reported beside the Ridge.

WHY THIS EXISTS. The audit  found that the existing phase 1-to-3
scripts would silently run the OLD configuration: `01_build_graphs.py` and
`03_finetune.py` both select `ARM29_FEATURES` (8,192 bits), `03_finetune.py`
uses `XGB_ENS_PARAMS` and `GAT_OPTUNA` rather than the accepted tuned
parameters, its XGBoost early-stops on the fold it then scores (defect 11), and
`pf_config.FINETUNE` still carries the encoder learning-rate multiplier of 0.05
that made the pan-kinase run look negative.

None of those fail loudly. A run would complete, produce numbers, and be wrong.
This script fails loudly instead, and exits non-zero so a chain stops.

AN EIGHTH DEFECT, AND THE LESSON IT CARRIES. Seven audits passed
and the chain still died in `01_build_graphs.py` with a KeyError: it read
`Target_ChEMBL_ID` and `pIC50` while every four-source corpus names those
columns `Target_Gene` and `p_value`. This script could not see it because it
read the corpus with its OWN column list. A preflight that checks a file it
reads itself proves nothing about the file the next stage reads. Check A3 now
checks the names the next stage actually uses.

It CHECKS, it does not FIX. Each failure names the file and the change.

Run:  cd code/pretrain-finetune
      python -u 16_preflight.py
"""
import glob
import importlib.util
import os
import re
import sys

import pandas as pd

import pf_config as C

FAILS, WARNS = [], []


def check(name, ok, detail="", fatal=True):
    tag = "PASS" if ok else ("FAIL" if fatal else "WARN")
    print(f"  [{tag}] {name}")
    if detail:
        print(f"         {detail}")
    if not ok:
        (FAILS if fatal else WARNS).append(name)


def src(fn):
    p = os.path.join(C.HERE, fn)
    if not os.path.exists(p):
        return ""
    s = open(p, encoding="utf-8").read()
    # strip docstrings and comments: a WARNING about ARM29 in prose is not a use
    s = re.sub(r'""".*?"""', "", s, flags=re.S)
    return "\n".join(l for l in s.splitlines() if not l.lstrip().startswith("#"))


def main():
    C.banner("preflight :: is the pIC50 / 3,797 run safe to start?")
    print()

    # ---- A: the decontaminated pIC50 corpus exists and is the right one ----
    # Switched from the all-types corpus to the pure-pIC50 subset,
    # on the C.RUN_CORPUS_CSV is the single name every
    # stage reads, so no stage can be pointed at a different corpus than the
    # one checked here.
    p = C.RUN_CORPUS_CSV
    ok = os.path.exists(p)
    check("A1 the pIC50 run corpus exists", ok,
          f"{os.path.basename(p)}" if ok else
          "MISSING. Run:  cd code/data-expansion && python 11_ic50_only.py")
    corpus = None
    if ok:
        corpus = pd.read_csv(p, usecols=["Clean_Isomeric_SMILES"])
        n = corpus["Clean_Isomeric_SMILES"].nunique()
        check("A2 corpus size is in the expected range", 240_000 <= n <= 320_000,
              f"{n:,} unique compounds (expected about 262k)")

        # A3, THE CRASH THAT SEVEN AUDITS MISSED. 01_build_graphs.py read
        # `Target_ChEMBL_ID` and `pIC50`, the 169k ChEMBL corpus's names, while
        # every four-source corpus uses `Target_Gene` and `p_value`. The run
        # died with a KeyError AFTER this script had reported ready, because
        # this script read the corpus with its own column list and never saw
        # the mismatch. It now checks the names the next stage actually reads.
        cols = set(pd.read_csv(p, nrows=1).columns)
        need = {"Clean_Isomeric_SMILES", "Target_Gene", "p_value",
                "Activity_Type"}
        check("A3 the corpus carries the columns 01_build_graphs.py reads",
              need <= cols,
              f"missing {sorted(need - cols)}. Present: {sorted(cols)}")

        # A4, THE POINT OF THE CHANGE. `p_value` is pIC50 only when
        # every row is an IC50 measurement. In the all-types corpus the same
        # column holds pKi, pKd and pEC50, so an encoder trained on it is
        # supervised against a label whose definition changes per row.
        if "Activity_Type" in cols:
            at = sorted(pd.read_csv(p, usecols=["Activity_Type"])
                        ["Activity_Type"].astype(str).unique())
            check("A4 the corpus is pIC50 only, not a mixed p-scale",
                  at == ["IC50"],
                  f"activity types present: {at}. Our instruction of "
                  f"2026-09-22 is that this run trains on pIC50. Use "
                  f"merged4_ic50_from_alltypes_decontam3797.csv."
                  if at != ["IC50"] else
                  "every row is Activity_Type=IC50, so p_value IS pIC50")

        # A5. The broken IC50 track must not be what is wired in. ChEMBL's
        # values were NaN'd out of that merge: 5,320 pairs lost outright and
        # 35,153 shifted, with n_records still counting the dropped records.
        check("A5 the run corpus is NOT the broken IC50 track",
              "merged4_kinase_ic50" not in os.path.basename(p),
              f"{os.path.basename(p)} is the IC50 track whose ChEMBL values "
              f"were silently dropped. Use the subset built by "
              f"11_ic50_only.py from the verified-clean all-types file."
              if "merged4_kinase_ic50" in os.path.basename(p) else "")

    # ---- B: the expanded master, and the quarantine ------------------------
    mp = C.RUN_MASTER_CSV
    ok = os.path.exists(mp)
    check("B1 the expanded master exists", ok, os.path.basename(mp) if ok else
          "MISSING. Run 09_axl_expansion.py in code/data-expansion.")
    master = None
    if ok:
        master = pd.read_csv(mp)
        check("B2 expanded master is 3,797 rows", len(master) == 3797,
              f"{len(master):,} rows")
        # the locked master must be untouched
        lock = pd.read_csv(os.path.join(C.HERE, C.MASTER_CSV))
        check("B3 the LOCKED 3,320 master is unchanged", len(lock) == 3320,
              f"{len(lock):,} rows")

    # ---- C: THE LEAK. corpus disjoint from the fine-tuning master ----------
    if corpus is not None and master is not None:
        cs = set(corpus["Clean_Isomeric_SMILES"].astype(str))
        ms = set(master["Clean_Isomeric_SMILES"].astype(str))
        ov = len(cs & ms)
        check("C1 corpus disjoint from the 3,797 fine-tuning master", ov == 0,
              f"overlap {ov}. If non-zero the corpus was decontaminated "
              f"against the OLD 3,320 master: 384 of the 477 new AXL compounds "
              f"sit in it under other kinases. Re-run 05_decontaminate.py with "
              f"axl_master_expanded.csv.")
        ext = pd.read_csv(C.EXTERNAL_74_CSV)
        es = set(ext[C.ISO_COL].astype(str))
        check("C2 the 74 are absent from the fine-tuning master",
              len(ms & es) == 0, f"overlap {len(ms & es)} "
              f"(gilteritinib and SGI-7079 must stay quarantined)")
        nov = pd.read_csv(C.NOVEL_44_CSV)
        ns = set(nov[C.ISO_COL].astype(str))
        check("C3 the 44 are absent from the fine-tuning master",
              len(ms & ns) == 0, f"overlap {len(ms & ns)}")

    # ---- D: the tuned parameters load and are not vetoed -------------------
    tx, why_x = C.load_tuned_xgb()
    tg, why_g = C.load_tuned_gat()
    check("D1 tuned XGBoost loads and is accepted", tx is not None, why_x)
    check("D2 tuned GATv2 loads and is accepted", tg is not None, why_g)
    if tg:
        m = tg.get("enc_lr_mult")
        check("D3 enc_lr_mult is the SEARCHED value, not the hand-set 0.05",
              m is not None and m > 0.5,
              f"enc_lr_mult = {m}. 0.05 was borrowed from Liu2026FerrGAT and "
              f"froze the encoder; the search puts it near 0.85.")
        check("D4 the tuned graph arm is pre-trained",
              tg.get("init") == "pretrained", f"init = {tg.get('init')}")

    # ---- E: the runners select the RIGHT feature set -----------------------
    for fn in ("01_build_graphs.py", "03_finetune.py", "04_prediction_model.py"):
        s = src(fn)
        if not s:
            continue
        uses_arm29 = "C.ARM29_FEATURES" in s
        uses_search = "C.SEARCH_FEATURES" in s
        # graphs are identical under both (they differ only in morgan_bits,
        # which is tabular-only), so 01 is a warning and 03 is fatal.
        fatal = fn in ("03_finetune.py", "04_prediction_model.py")
        check(f"E  {fn} selects SEARCH_FEATURES (2,048 + curated 94)",
              uses_search and not uses_arm29,
              ("uses ARM29_FEATURES = 8,192 bits. The agreed configuration is "
               "2,048 + curated 94 (SEARCH_FEATURES)."
               + ("" if fatal else " Graph features are identical under both, "
                  "so this is cosmetic for graph building - but fix it so the "
                  "two stages cannot disagree."))
              if uses_arm29 else "", fatal=fatal)

    # ---- F: 03_finetune uses tuned params and nested early stopping --------
    s = src("03_finetune.py")
    if s:
        check("F1 03_finetune.py uses the TUNED parameters",
              "load_tuned_xgb" in s and "load_tuned_gat" in s,
              "uses XGB_ENS_PARAMS / GAT_OPTUNA, the incumbents. Replace with "
              "C.load_tuned_xgb() and C.load_tuned_gat(), which carry the "
              "held-out veto.")
        leaky = re.search(r"eval_set=\[\(Xvl[^\]]*\]\s*,?[^\n]*\n\s*oof\[vli\]",
                          s) is not None
        check("F2 03_finetune.py early-stops NESTED, not on the scored fold",
              not leaky,
              "defect 11: it fits with eval_set=[(Xvl, y[vli])] and then writes "
              "oof[vli] = predict(Xvl). Carve the stopping rows from each "
              "fold's own training set.")
        check("F3 03_finetune.py does not average fold models for the test "
              "prediction", "test_gat.mean(" not in s,
              "defect 10: both branches must refit on 100% of train+val.")
        # Defect 11 applies to BOTH branches and F2 only inspects the tabular
        # one. On the graph side the tell is passing the scored fold `gva` as
        # train_torch_graph's val_loader: it keeps the best-val checkpoint and
        # the caller then writes oof_gat[iva] = predict(gva).
        gat_leaky = re.search(
            r"train_torch_graph\(\s*\n?\s*model,\s*\n?[^)]*GeoLoader\(gva,",
            s) is not None
        check("F4 the GRAPH branch also early-stops nested, not on the scored "
              "fold", not gat_leaky,
              "defect 11, graph half: train_torch_graph receives `gva` as its "
              "val_loader and oof_gat[iva] is then predicted on gva. Carve a "
              "stopping set from the fold's own training rows, as "
              "08_optuna_gat.py's train_fold does.")

    # ---- H: the runners actually READ the new corpus and the new master ---
    # Added after the first preflight passed while 01_build_graphs.py was still
    # reading the 169k corpus and 03_finetune.py the 3,320 master. Selecting
    # the right feature dict is not the same as reading the right file.
    s = src("01_build_graphs.py")
    if s:
        check("H1 01_build_graphs.py reads the pIC50 run corpus",
              "RUN_CORPUS_CSV" in s,
              "does not read C.RUN_CORPUS_CSV, the pure-pIC50 corpus every "
              "stage of this run shares. A stage reading any other pointer "
              "trains on a different corpus than the one checked above.")
    s = src("03_finetune.py")
    if s:
        check("H2 03_finetune.py fine-tunes on the 3,797 expanded master",
              "RUN_MASTER_CSV" in s,
              "still sets axl_common.MASTER_CSV = C.MASTER_CSV, the locked "
              "3,320. Point it at C.RUN_MASTER_CSV.")
    # 02b_embed.py sits between pre-training and fine-tuning and was missed by
    # the first two passes of this script. It reads BOTH the corpus and the
    # master, and it asserts they do not overlap - so pointing it at the wrong
    # pair either makes that assertion meaningless or fails the run for the
    # wrong reason.
    s = src("02b_embed.py")
    if s:
        check("H3 02b_embed.py reads the run corpus AND the run master",
              "RUN_CORPUS_CSV" in s and "RUN_MASTER_CSV" in s,
              "it embeds every compound the fine-tune needs a feature row for, "
              "and asserts corpus/master disjointness. Both pointers must be "
              "the new ones.")
        check("H4 02b_embed.py reads the encoder manifest key defensively",
              'ck.get("features")' in s,
              'a plain ck["arm29_features"] KeyErrors on any checkpoint '
              'written after 2026-09-21, when 02_pretrain.py started writing '
              '"features" instead.')

    # ---- J: the graph cache cannot be silently reused across corpora ------
    # 01_build_graphs.py reuses any shard already on disk. The cache held nine
    # shards from the 169k corpus; reusing them on the 303k run would have
    # paired OLD graphs with NEW labels and trained on scrambled data without
    # an error. Two things must hold: the guard exists in the script, and the
    # cache on disk either matches the corpus or is absent.
    s = src("01_build_graphs.py")
    if s:
        check("J1 01_build_graphs.py fingerprints the corpus before reusing "
              "shards", "corpus_fingerprint" in s,
              "without it, a shard built from a different corpus is silently "
              "reused and row i of the index points at another compound.")
    shards = sorted(glob.glob(os.path.join(C.CACHE_DIR, "graphs_shard_*.pt")))
    fp_path = os.path.join(C.CACHE_DIR, "corpus_fingerprint.json")
    if shards:
        import json as _json
        ok_fp = os.path.exists(fp_path)
        detail = (f"{len(shards)} shard(s) cached and no fingerprint file: "
                  f"they were built before the guard existed and their corpus "
                  f"is unknown. 01_build_graphs.py cannot tell whether to "
                  f"reuse them. Delete cache/graphs_shard_*.pt, pairs.npz, "
                  f"target_vocab.json and compound_index.csv before running.")
        if ok_fp:
            with open(fp_path, encoding="utf-8") as fh:
                j = _json.load(fh)
            detail = (f"{len(shards)} shard(s), fingerprint "
                      f"{str(j.get('fingerprint'))[:8]} from "
                      f"{j.get('corpus')} ({j.get('n_compounds'):,} compounds)")
        check("J2 the cached graph shards have a known corpus", ok_fp, detail,
              fatal=False)
    else:
        check("J2 the cached graph shards have a known corpus", True,
              "no shards cached; 01_build_graphs.py will build from scratch",
              fatal=False)

    # ---- L: the OLD hand-set hyperparameters are not reachable ------------
    # `GAT_OPTUNA` and `XGB_ENS_PARAMS` are the pre-2026-09-21 incumbents.
    # `GAT_OPTUNA` is misleadingly named: its values were hand-set, and
    # the project notes records that the GATv2 search matching this
    # architecture was interrupted at trial 0. Nothing in the chain may read
    # them. src() strips docstrings and comments, so a mention in prose is
    # fine; a use is not.
    for fn in ("01_build_graphs.py", "02_pretrain.py", "02b_embed.py",
               "03_finetune.py", "04_prediction_model.py"):
        s = src(fn)
        if not s:
            continue
        hits = [k for k in ("GAT_OPTUNA", "XGB_ENS_PARAMS", "GAT_BASELINE",
                            "C.FINETUNE[")
                if k in s]
        check(f"L  {fn} does not use the old hand-set hyperparameters",
              not hits,
              f"uses {hits}. The accepted parameters come from "
              f"C.load_tuned_xgb() and C.load_tuned_gat(), which carry the "
              f"held-out veto; the encoder shape comes from ENC_DIMS."
              if hits else "")

    # ---- M: THE PREDICTION MODEL must match the validation model ----------
    #. 04_prediction_model.py was left on the pre-2026-09-21
    # configuration while 03_finetune.py moved forward, so the compounds
    # printed in the paper would have been scored by a DIFFERENT and worse
    # model than the one the reported metrics describe. Nothing failed; the
    # two simply disagreed. These checks make that state impossible.
    s = src("04_prediction_model.py")
    if s:
        check("M1 04_prediction_model.py trains on the 3,797 master",
              "RUN_MASTER_CSV" in s,
              "still sets axl_common.MASTER_CSV = C.MASTER_CSV, the locked "
              "3,320. The prediction model must use the same master as the "
              "validation model or the two describe different models.")
        check("M2 04_prediction_model.py uses the TUNED parameters",
              "load_tuned_xgb" in s and "load_tuned_gat" in s,
              "uses XGB_ENS_PARAMS / GAT_OPTUNA, the incumbents.")
        leaky = re.search(r"eval_set=\[\(Xvl[^\]]*\]", s) is not None
        check("M3 04 tabular early-stops NESTED, not on the scored fold",
              not leaky,
              "defect 11. Here the leak reaches the CV+ RESIDUALS, so the "
              "published prediction intervals would be too narrow.")
        g_leaky = re.search(r"GeoLoader\(gva,[^)]*\),\s*epochs=", s) is not None
        check("M4 04 graph branch early-stops NESTED, not on the scored fold",
              not g_leaky,
              "defect 11, graph half: train_torch_graph receives `gva` as its "
              "val_loader and oof_gat[iva] is then predicted on gva.")
        check("M5 04 reports the fixed 50-50 beside the Ridge",
              "pred_5050" in s and "q50" in s,
              "the agreed model is the fixed 50-50 with the Ridge reported "
              "alongside; each needs its OWN CV+ half-width.")

    # ---- K: no stale pre-training checkpoint can be resumed into ----------
    # `--resume` is the natural thing to type after a three-hour job dies.
    # pretrain_last.pt from the 169k run sat on disk at epoch 39 with
    # n_targets=452 while this corpus has 430; resuming would have loaded a
    # target-embedding table of the wrong size. 02_pretrain.py now refuses,
    # but the cleanest state is simply not to have the file.
    # This demanded the file be ABSENT, which was right
    # before the first run and wrong after it: a completed pre-training leaves
    # pretrain_last.pt behind legitimately, and the check then failed the
    # preflight for a healthy tree. What actually matters is whether the
    # checkpoint MATCHES this corpus, which is decidable: it stores n_targets.
    # Demanding absence would also have trained anyone reading the output to
    # ignore a red line, which is worse than not checking at all.
    last_p = os.path.join(C.CKPT_DIR, "pretrain_last.pt")
    if not os.path.exists(last_p):
        check("K1 no pretrain_last.pt that could be resumed into wrongly", True,
              "absent; a resume cannot pick up an older run")
    else:
        n_now = None
        if corpus is not None:
            try:
                n_now = int(pd.read_csv(p, usecols=["Target_Gene"])
                            ["Target_Gene"].nunique())
            except Exception:                                   # noqa: BLE001
                n_now = None
        try:
            import torch
            ck_n = torch.load(last_p, map_location="cpu",
                              weights_only=False).get("n_targets")
        except Exception:                                       # noqa: BLE001
            ck_n = None
        ok_k1 = ck_n is not None and n_now is not None and int(ck_n) == n_now
        check("K1 pretrain_last.pt matches THIS corpus, so a resume is safe",
              ok_k1,
              f"checkpoint n_targets={ck_n}, corpus has {n_now}. "
              + ("They match, so --resume continues this run rather than an "
                 "older one." if ok_k1 else
                 "MISMATCH: --resume would load a target-embedding table of "
                 "the wrong size, or worse, silently continue the old encoder "
                 "on new data if the counts happened to agree. Move it to "
                 "checkpoints/archive_169k/."))
    s = src("02_pretrain.py")
    if s:
        check("K2 02_pretrain.py refuses to resume across a corpus change",
              "refusing to resume" in s,
              "add an n_targets comparison before load_state_dict.")

    # ---- I: activity values are physically plausible ----------------------
    if corpus is not None:
        pv = pd.read_csv(p, usecols=["p_value"])["p_value"].astype(float)
        lo, hi = 2.0, 12.0
        bad = int(((pv < lo) | (pv > hi) | ~pv.notna()).sum())
        check("I  corpus activity values are inside p_value [2, 12]", bad == 0,
              f"range [{pv.min():.2f}, {pv.max():.2f}], {bad:,} rows outside. "
              f"A pIC50 of 17 is an IC50 of 1e-8 nM and is a database error, "
              f"not a measurement; it would contribute an outsized gradient. "
              f"Run 10_clip_implausible.py." if bad else
              f"range [{pv.min():.2f}, {pv.max():.2f}], no NaN")

    # ---- G: the encoder on disk, if any, matches the new corpus -----------
    enc_p = os.path.join(C.CKPT_DIR, "encoder_pretrained.pt")
    arch = os.path.join(C.CKPT_DIR, "archive_169k", "encoder_pretrained.pt")
    if os.path.exists(enc_p):
        import torch
        enc = torch.load(enc_p, map_location="cpu", weights_only=False)
        # The live encoder will be OVERWRITTEN by 02_pretrain.py. That is fine
        # only if the 169k one is archived, because the and
        # numbers were measured with it.
        check("G  the 169k encoder is archived before it gets overwritten",
              os.path.exists(arch),
              f"live encoder: epoch {enc.get('epoch')}, "
              f"val_rmse {enc.get('val_rmse')}. "
              + ("archived at checkpoints/archive_169k/"
                 if os.path.exists(arch) else
                 "NOT ARCHIVED. 02_pretrain.py will overwrite it and every "
                 "number measured on the 169k encoder becomes irreproducible. "
                 "Copy checkpoints/encoder_pretrained.pt to "
                 "checkpoints/archive_169k/ first."),
              fatal=False)

    print()
    print("-" * 78)
    if FAILS:
        print(f"  {len(FAILS)} BLOCKER(S). Do not start the run.")
        for f in FAILS:
            print(f"    - {f}")
        if WARNS:
            print(f"  {len(WARNS)} warning(s): {WARNS}")
        print("-" * 78)
        return 1
    print("  ALL BLOCKING CHECKS PASSED.")
    if WARNS:
        print(f"  {len(WARNS)} warning(s), read them before starting:")
        for w in WARNS:
            print(f"    - {w}")
    print("-" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
