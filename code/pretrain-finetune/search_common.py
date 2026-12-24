"""
Shared machinery for the hyperparameter searches,.

Three things neither original search had, each of which exists because the
GATv2 search failed its held-out check by chasing noise.

1. `rmse_se` -- the standard error of the objective itself. A search that
   cannot state the noise of its own objective cannot tell a real improvement
   from a lucky draw. The GAT search's "gain" of 0.026 was 1.7 SE, selected as
   the best of 79 trials; the maximum of that many noisy draws sits 2 to 2.5 SE
   above the mean when there is no effect at all.

2. `select_one_se` -- the ONE-STANDARD-ERROR RULE. Do not take
   the trial with the lowest objective. Take the SIMPLEST trial whose objective
   is within one standard error of the lowest. This is the classical
   anti-overfitting device from CART and glmnet, and it exists precisely
   because the argmin of a noisy objective is biased toward configurations that
   were lucky. Picking the argmin is what both original searches did.

3. `complexity` -- the ordering "simplest" needs. More capacity and less
   regularization score higher; the rule then prefers the configuration that
   achieves near-best performance with the least of both.
"""
import math


def rmse_se(rmse, n, n_repeats=1):
    """Standard error of an RMSE estimated on n points, averaged over
    n_repeats independent estimates.

    SE(RMSE) ~ RMSE / sqrt(2n) for roughly normal errors. Averaging k
    independent estimates divides it by sqrt(k).

    Worked example, which is why this module exists:
        332 validation compounds, RMSE 0.55, 2 seeds
        -> 0.55 / sqrt(664) / sqrt(2) = 0.015
        A search chasing 0.026 differences here is chasing its own noise.
        2,988 compounds out-of-fold gives 0.007, and 0.005 over 2 seeds.
    """
    return rmse / math.sqrt(2.0 * n) / math.sqrt(max(n_repeats, 1))


def complexity_xgb(p):
    """Higher means more capacity or less regularization. Used only for
    ordering candidates that are statistically indistinguishable."""
    depth = float(p.get("max_depth", 6))
    sub = float(p.get("subsample", 1.0))
    col = float(p.get("colsample_bytree", 1.0))
    a = float(p.get("reg_alpha", 1e-8))
    l = float(p.get("reg_lambda", 1.0))
    g = float(p.get("gamma", 1e-8))
    mcw = float(p.get("min_child_weight", 1))
    # capacity up with depth and column/row fraction; down with every penalty
    return (depth * sub * col
            - 0.5 * math.log10(max(a, 1e-8))
            - 0.5 * math.log10(max(l, 1e-8))
            - 0.3 * math.log10(max(g, 1e-8))
            - 0.3 * mcw)


def complexity_gat(p):
    """Higher means a bigger network or weaker regularization."""
    hid = float(p.get("hidden_dim", 256))
    nl = float(p.get("num_layers", 3))
    do = float(p.get("dropout", 0.0))
    wd = float(p.get("weight_decay", 1e-6))
    return (hid * nl / 256.0
            - 4.0 * do
            - 0.4 * math.log10(max(wd, 1e-9)))


def spearman_se(rho, n, n_repeats=1):
    """Standard error of a Spearman correlation estimated on n points.

    For the ranking objective. `rmse_se` is the wrong formula for a
    correlation and, worse, would be handed a NEGATIVE value
    (the study minimizes, so it sees -rho) and return a negative SE, which
    makes the one-SE band nonsense rather than merely inaccurate.

    Via the Fisher transform, SE(rho) ~ (1 - rho^2) / sqrt(n - 3).

    Worked example: 3,417 compounds out-of-fold at rho 0.75
        -> (1 - 0.5625) / sqrt(3414) = 0.0075
    which is about the same width as the RMSE objective's 0.0064, so the
    one-SE rule stays comparably strict across the two searches.
    """
    rho = abs(float(rho))
    return (1.0 - rho ** 2) / math.sqrt(max(n - 3, 1)) / math.sqrt(max(n_repeats, 1))


def select_one_se(trials, n_points, n_repeats, complexity_fn, verbose=True,
                  se=None):
    """The one-standard-error rule.

    `trials` is a list of (number, value, params). Returns
    (chosen_number, chosen_params, info).

    Among every trial whose objective is within one SE of the best, choose the
    one with the LOWEST complexity. When the objective is noisy, the argmin is
    biased toward whichever configuration got lucky; the simplest candidate
    inside the noise band is the one most likely to survive contact with data
    the search never saw.
    """
    ok = [t for t in trials if t[1] is not None]
    if not ok:
        return None, None, {"reason": "no completed trials"}
    best_n, best_v, best_p = min(ok, key=lambda t: t[1])
    # `se` added. Default None keeps the RMSE behaviour byte for
    # byte; a caller optimizing a different metric passes its own SE, because
    # rmse_se is only correct for an RMSE.
    if se is None:
        se = rmse_se(best_v, n_points, n_repeats)
    band = [t for t in ok if t[1] <= best_v + se]
    chosen = min(band, key=lambda t: complexity_fn(t[2]))
    info = {
        "best_trial": best_n, "best_value": best_v,
        "se": se, "band_width": se, "n_in_band": len(band),
        "chosen_trial": chosen[0], "chosen_value": chosen[1],
        "value_penalty": chosen[1] - best_v,
        "complexity_best": complexity_fn(best_p),
        "complexity_chosen": complexity_fn(chosen[2]),
    }
    if verbose:
        print(f"  one-SE rule: best {best_v:.4f} (trial {best_n}), "
              f"SE {se:.4f}, {len(band)} trials within one SE")
        print(f"    -> chose trial {chosen[0]} at {chosen[1]:.4f} "
              f"(+{chosen[1]-best_v:.4f}), complexity "
              f"{complexity_fn(best_p):.2f} -> {complexity_fn(chosen[2]):.2f}")
    return chosen[0], chosen[2], info
