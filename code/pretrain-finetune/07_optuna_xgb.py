"""
Optuna re-search, TABULAR branch. 2,048 Morgan bits + the curated 94.
Objective: minimize 5-fold OOF RMSE, AVERAGED OVER TWO SEEDS. Author's,.

WHY THIS IS OVERDUE. the project notes records that
XGB_ENS_PARAMS was never the output of a completed search: reg_alpha=8.65e-07
sits below the 1e-4 floor of every search that finished.

THREE DEFENSES AGAINST OVERFITTING (pf_config.OPTUNA):
  1. The objective averages OOF RMSE over seeds 42 AND 79. Scoring 250 trials
     against one partition would fit that partition's noise.
  2. Seed 137 is HELD OUT of the search entirely and scored afterwards. That
     is the only thing that can reveal hyperparameter overfitting.
  3. The 10% test split is never loaded here. Methodology invariant.

Fold-level pruning: the objective reports after every fold, so a hopeless trial
dies in one fold instead of ten. That is what buys 250 trials.

SCALING MATCHES ARM 29: only the 94 descriptors are standardized, the 2,048
binary bits stay raw. Getting this wrong moves R2 by ~0.016 silently.

Resumable: the study lives in SQLite, so an interrupted run continues.

Outputs: results/optuna_xgb_trials.csv, results/optuna_xgb_best.json
"""
import os
import sys
import time

os.environ.setdefault("ABL_ARM", "optuna_search")

import numpy as np
import pandas as pd

import pf_config as C

STUDY = "xgb_2048_rmse_2seed"


def load_split(regime, seed, featurize, set_seed):
    set_seed(seed)
    from axl_common import get_split
    tr, va, te = get_split(regime, seed)
    full = pd.concat([tr, va], ignore_index=True)
    X, _ = featurize(full["Isomeric_SMILES"])
    return X, full["pIC50"].to_numpy(float), len(te)


def make_scale(nb, StandardScaler, np_):
    def scale(A_, B_):
        sc = StandardScaler().fit(A_[:, nb:])
        return (np_.hstack([A_[:, :nb], sc.transform(A_[:, nb:])]),
                np_.hstack([B_[:, :nb], sc.transform(B_[:, nb:])]))
    return scale


def oof_rmse(params, X, y, seed, n_folds, scale, KFold, xgb, report=None):
    """5-fold OOF RMSE with NESTED early stopping.

    THE LEAK THIS CLOSES. arm 29's fit_tabular early-stops on the SAME fold it
    then predicts (`eval_set=[(Xvl, y_vl)]`, then `oof[vli] = predict(Xvl)`).
    The model picks its stopping point by looking at the rows it is scored on,
    which makes the OOF estimate optimistic. Tolerable when the number is only
    reported; NOT tolerable as a 250-trial search objective, because it rewards
    configurations that exploit it.

    Here the stopping set is carved out of the fold's TRAINING rows, so the
    outer fold is never seen by the model in any capacity before prediction.
    """
    kf = KFold(n_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    iters, seen_idx = [], []
    for tri, vli in kf.split(np.arange(len(y))):
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(tri))
        n_es = max(int(0.12 * len(tri)), 50)
        es, inner = tri[perm[:n_es]], tri[perm[n_es:]]
        Xin, Xes = scale(X[inner], X[es])          # scaler on inner-train only
        _, Xvl = scale(X[inner], X[vli])
        m = xgb.XGBRegressor(random_state=seed, **params)
        m.fit(Xin, y[inner], eval_set=[(Xes, y[es])], verbose=False)
        oof[vli] = m.predict(Xvl)
        iters.append(m.best_iteration)
        seen_idx.append(vli)
        if report is not None:
            idx = np.concatenate(seen_idx)
            report(float(np.sqrt(((oof[idx] - y[idx]) ** 2).mean())))
    return float(np.sqrt(((oof - y) ** 2).mean())), int(np.median(iters)), oof


def main():
    C.banner("Optuna :: tabular, 2048+94, 2-seed OOF RMSE, 250 trials")
    import ablation_config as A
    A.set_arm("optuna_search")
    A.FEATURES["optuna_search"] = dict(C.SEARCH_FEATURES)
    A.features_banner()

    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
    from optuna.exceptions import TrialPruned
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb

    import axl_common
    axl_common.MASTER_CSV = C.MASTER_CSV
    from axl_common import featurize_tabular, n_morgan

    O = C.OPTUNA
    regime = O["search_regime"]
    nb = n_morgan()
    scale = make_scale(nb, StandardScaler, np)

    data = {}
    for s in O["search_seeds"] + [O["holdout_seed"]]:
        X, y, n_te = load_split(regime, s, featurize_tabular, axl_common.set_seed)
        assert X.shape[1] == nb + 94 == 2142, f"got {X.shape[1]} columns"
        data[s] = (X, y)
        tag = "SEARCH " if s in O["search_seeds"] else "HELD OUT"
        print(f"  {tag} {regime} seed {s:>3}: {X.shape[0]} rows x {X.shape[1]:,} cols "
              f"(test {n_te} rows not loaded)")
    Xp, yp, _ = load_split(O["probe_regime"], O["search_seeds"][0],
                           featurize_tabular, axl_common.set_seed)
    print(f"  PROBE    {O['probe_regime']} seed {O['search_seeds'][0]}: "
          f"{Xp.shape[0]} rows, scored only for the winner\n", flush=True)

    def objective(trial):
        p = dict(
            n_estimators=3000,
            learning_rate=trial.suggest_float("learning_rate", 3e-3, 0.15, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.2, 1.0),
            colsample_bylevel=trial.suggest_float("colsample_bylevel", 0.3, 1.0),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 15),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 20.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 200.0, log=True),
            gamma=trial.suggest_float("gamma", 1e-8, 5.0, log=True),
            max_delta_step=trial.suggest_int("max_delta_step", 0, 5),
            tree_method="hist", eval_metric="rmse",
            early_stopping_rounds=50, n_jobs=-1, verbosity=0,
        )
        step = [0]
        t_trial = time.time()

        def report(v):
            trial.report(v, step[0]); step[0] += 1
            if trial.should_prune():
                raise TrialPruned()
            # A single trial must not eat the budget. Deep/slow configurations
            # that are not already winning get abandoned at 6 minutes.
            if time.time() - t_trial > 360:
                try:
                    ref = study.best_value          # raises until one completes
                except Exception:                                   # noqa: BLE001
                    ref = None
                if ref is not None and v > ref * 1.02:
                    raise TrialPruned()

        vals, its = [], []
        for s in O["search_seeds"]:
            X, y = data[s]
            r, it, _ = oof_rmse(p, X, y, s, C.N_FOLDS, scale, KFold, xgb, report)
            vals.append(r); its.append(it)
        trial.set_user_attr("median_best_iteration", int(np.median(its)))
        trial.set_user_attr("per_seed_rmse", [round(v, 5) for v in vals])
        trial.set_user_attr("spread", round(float(max(vals) - min(vals)), 5))
        return float(np.mean(vals))

    study = optuna.create_study(
        direction="minimize", study_name=STUDY, storage=O["storage"],
        load_if_exists=True, sampler=TPESampler(seed=42, multivariate=True,
                                                n_startup_trials=25),
        # Tightened: a hopeless trial now dies after 2 of its 10
        # folds instead of 4, and pruning begins at trial 10 instead of 15.
        # This changes only HOW EARLY a bad trial is abandoned. The
        # objective, the 2-seed averaging, the held-out seed and the nested
        # early stopping are untouched, so nothing about rigour changes.
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=2))

    if not study.trials:
        from axl_ensemble import XGB_ENS_PARAMS as INC
        study.enqueue_trial({
            "learning_rate": INC["learning_rate"], "max_depth": INC["max_depth"],
            "subsample": INC["subsample"], "colsample_bytree": INC["colsample_bytree"],
            "colsample_bylevel": 1.0, "min_child_weight": INC["min_child_weight"],
            "reg_alpha": INC["reg_alpha"], "reg_lambda": INC["reg_lambda"],
            "gamma": max(INC["gamma"], 1e-8), "max_delta_step": 0})
        print("  trial 0 = the incumbent XGB_ENS_PARAMS, so the search can "
              "never end up worse than what we already run\n", flush=True)

    t0 = time.time()
    n_left = max(O["xgb_trials"] - len(study.trials), 0)

    def cb(s, t):
        st = "PRUNED" if t.state.name == "PRUNED" else f"{t.value:.4f}"
        print(f"    trial {t.number:>3}  {st:>8}  best {s.best_value:.4f}  "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)

    study.optimize(objective, n_trials=n_left, callbacks=[cb],
                   show_progress_bar=False)

    # ---------------- the honest part: score the winner off-search ----------
    bp = dict(study.best_params)
    p = dict(bp, n_estimators=3000, tree_method="hist", eval_metric="rmse",
             early_stopping_rounds=50, n_jobs=-1, verbosity=0)
    ho = O["holdout_seed"]
    r_ho, _, _ = oof_rmse(p, *data[ho], ho, C.N_FOLDS, scale, KFold, xgb)
    r_pr, _, _ = oof_rmse(p, Xp, yp, O["search_seeds"][0], C.N_FOLDS, scale, KFold, xgb)

    from axl_ensemble import XGB_ENS_PARAMS as INC
    ip = dict(INC, n_estimators=3000, eval_metric="rmse")
    i_ho, _, _ = oof_rmse(ip, *data[ho], ho, C.N_FOLDS, scale, KFold, xgb)
    i_pr, _, _ = oof_rmse(ip, Xp, yp, O["search_seeds"][0], C.N_FOLDS, scale, KFold, xgb)

    best = dict(bp)
    best.update(search_rmse=study.best_value,
                per_seed_rmse=study.best_trial.user_attrs.get("per_seed_rmse"),
                median_best_iteration=study.best_trial.user_attrs.get("median_best_iteration"),
                holdout_seed=ho, holdout_rmse=r_ho, holdout_rmse_incumbent=i_ho,
                probe_regime=O["probe_regime"], probe_rmse=r_pr,
                probe_rmse_incumbent=i_pr,
                n_trials=len(study.trials), regime=regime,
                morgan_bits=C.SEARCH_FEATURES["morgan_bits"])
    C.atomic_save(best, os.path.join(C.RESULTS_DIR, "optuna_xgb_best.json"))
    study.trials_dataframe().to_csv(
        os.path.join(C.RESULTS_DIR, "optuna_xgb_trials.csv"), index=False)

    print("\n" + "-" * 78)
    print(f"  search objective (mean OOF RMSE, seeds {O['search_seeds']}): "
          f"{study.best_value:.4f}")
    print(f"  per-seed: {best['per_seed_rmse']}")
    print()
    print(f"  {'':<26}{'tuned':>10}{'incumbent':>12}{'delta':>10}")
    print(f"  {'HELD-OUT seed '+str(ho):<26}{r_ho:>10.4f}{i_ho:>12.4f}{r_ho-i_ho:>+10.4f}")
    print(f"  {'PROBE '+O['probe_regime']:<26}{r_pr:>10.4f}{i_pr:>12.4f}{r_pr-i_pr:>+10.4f}")
    print()
    print("  A tuned model that wins the search but loses on the held-out seed")
    print("  has overfitted the search. Both deltas must be negative to trust it.")
    print(f"\n  {len(study.trials)} trials in {(time.time()-t0)/60:.1f} min")
    for k, v in bp.items():
        print(f"    {k:<20} {v}")
    print("-" * 78, flush=True)
    C.write_manifest("optuna_xgb", extra=best)


if __name__ == "__main__":
    sys.exit(main())
