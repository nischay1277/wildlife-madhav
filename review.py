"""Audit review decisions and compare risk at matched review capacities."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta


def upper95(errors, n):
    return 1.0 if errors == n or not n else beta.ppf(0.95, errors + 1, n - errors)


def decision(passes, threshold, weight=0.5):
    """Rows of normalized class probabilities for one image, plus a locked threshold."""
    p = np.asarray(passes, dtype=float)
    if (
        p.ndim != 2
        or not len(p)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1)
    ):
        raise ValueError("Expected one probability vector per pass")
    if not 0 <= weight <= 1 or not np.isfinite(threshold):
        raise ValueError("Invalid score settings")

    def h(v):
        return -(v * np.log(np.maximum(v, 1e-12))).sum(-1)

    mean = p.mean(0)
    entropy = h(mean)
    mi = max(0.0, entropy - h(p).mean())
    u = weight * entropy + (1 - weight) * mi
    return dict(
        prediction=int(mean.argmax()),
        mean=mean,
        entropy=entropy,
        mi=mi,
        score=u,
        review=bool(u > threshold),
    )


def audit():
    root = Path("results/pilot")
    out = Path("results/extension")
    out.mkdir(exist_ok=True, parents=True)
    preds = pd.read_csv(root / "predictions.csv")
    thresholds = (
        pd.read_csv(root / "scores.csv")
        .query("slice=='all' and shots==0 and passes==6")
        .set_index(["seed", "model"])
    )
    rows = []
    budgets = []
    for (seed, name), df in preds.groupby(["seed", "model"]):
        tau = thresholds.loc[(seed, name), "threshold"]
        assert np.array_equal(df.uncertainty > tau, df.abstain)
        assert np.allclose(df.uncertainty, (df.entropy + df.mi) / 2)
        empty = df.target < 0
        known = df.loc[~empty]
        probs = known[["elephant", "lionfemale", "reedbuck"]].to_numpy()
        wrong = probs.argmax(1) != known.target.to_numpy()
        accepted = ~known.abstain.to_numpy()
        n = int(accepted.sum())
        errors = int(wrong[accepted].sum())
        rows.append(
            dict(
                seed=seed,
                model=name,
                threshold=tau,
                accepted=n,
                wrong_accepted=errors,
                review_known=len(known) - n,
                review_empty=int(df[empty].abstain.sum()),
                missed_empty=int((~df[empty].abstain).sum()),
                upper95_iid=upper95(errors, n),
            )
        )
        for key, u in [
            ("combined", known.uncertainty),
            ("entropy", known.entropy),
            ("mi", known.mi),
            ("confidence", 1 - probs.max(1)),
        ]:
            rank = np.argsort(np.asarray(u), kind="stable")
            cumulative = wrong[rank].cumsum()
            for count in range(1, len(known) + 1):
                budgets.append(
                    dict(
                        seed=seed,
                        model=name,
                        score=key,
                        accepted=count,
                        review=len(known) - count,
                        errors=cumulative[count - 1],
                        risk=cumulative[count - 1] / count,
                    )
                )
    pd.DataFrame(rows).to_csv(out / "review.csv", index=False)
    pd.DataFrame(budgets).to_csv(out / "capacity.csv", index=False)
    print(pd.DataFrame(rows).groupby("model").sum(numeric_only=True).to_string())
    print(
        pd.DataFrame(budgets)
        .query("accepted==32")
        .groupby(["model", "score"])
        .errors.sum()
    )


if __name__ == "__main__":
    audit()
