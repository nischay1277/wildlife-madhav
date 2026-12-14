"""Learn stopping and review thresholds using validation errors only."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

BUDGETS = (1, 3, 6, 10)


def calibrate(draws, y):
    # One scalar temperature per prefix of stochastic predictions.
    temps = []
    for m in BUDGETS:
        z = np.log(draws[:m].mean(0).clip(1e-12))

        def objective(t):
            return -log_softmax(z / t, axis=1)[np.arange(len(y)), y].mean()

        temps.append(minimize_scalar(objective, bounds=(0.2, 5), method="bounded").x)
    return np.array(temps)


def probabilities(draws, temps):
    return np.stack(
        [
            softmax(np.log(draws[:m].mean(0).clip(1e-12)) / t, axis=1)
            for m, t in zip(BUDGETS, temps)
        ]
    )


def fit_policy(draws, y, review_cost=0.10, pass_cost=0.001):
    """Validation-only backward induction, costs relative to one incorrect label."""
    if not (0 < review_cost < 1 and pass_cost >= 0):
        raise ValueError("Invalid cost ratio")
    temps = calibrate(draws, y)
    probs = probabilities(draws, temps)
    # At the final pass compare calibrated error probability with human review cost.
    cut = [None, None, None, 1 - review_cost]
    stop_error = (probs.argmax(2) != y).astype(float)
    risk = np.where(probs[-1].max(1) >= cut[-1], stop_error[-1], review_cost)
    for j in [2, 1, 0]:
        cont = risk + pass_cost * (BUDGETS[j + 1] - BUDGETS[j])
        confidence = probs[j].max(1)
        # Only allow an early automatic label when estimated error is affordable.
        # Select the cutoff that minimizes validation cost of stopping vs continuing.
        candidates = np.unique(
            np.r_[
                1 - review_cost,
                confidence[confidence >= 1 - review_cost],
                np.nextafter(1.0, 2.0),
            ]
        )
        losses = [
            np.where(confidence >= h, stop_error[j], cont).mean() for h in candidates
        ]
        cut[j] = candidates[np.argmin(losses)]
        risk = np.where(confidence >= cut[j], stop_error[j], cont)
    return temps, np.array(cut)


def route(next_draw, n, k, policy):
    """Request a new pass only for active rows. No labels or future draws are consulted."""
    temps, cut = policy
    total = np.zeros((n, k))
    active = np.arange(n)
    pred = np.zeros_like(total)
    count = np.zeros(n, dtype=int)
    review = np.zeros(n, dtype=bool)
    for m in range(1, BUDGETS[-1] + 1):
        if len(active) == 0:
            break
        total[active] += next_draw(m, active)
        if m not in BUDGETS:
            continue
        j = BUDGETS.index(m)
        p = softmax(np.log((total[active] / m).clip(1e-12)) / temps[j], axis=1)
        done = p.max(1) >= cut[j]
        if m == BUDGETS[-1]:
            review[active] = ~done
            done[:] = True
        pred[active[done]] = p[done]
        count[active[done]] = m
        active = active[~done]
    return pred, count, review
