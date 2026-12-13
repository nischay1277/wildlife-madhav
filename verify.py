"""Check saved tables without loading checkpoints or downloading images."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path("results/pilot")
manifest = json.loads(Path("manifest.json").read_bytes())
assert len({x["seq"] for x in manifest}) == len(manifest) == 260
folds = pd.read_csv(root / "splits.csv")
pred = pd.read_csv(root / "predictions.csv")
scores = pd.read_csv(root / "scores.csv")
training = pd.read_csv(root / "training.csv")
assert len(training) == 36 and training.epoch.between(1, 25).all()
assert not scores.duplicated(["seed", "model", "shots", "passes", "slice"]).any()
assert len(scores) == 451, len(scores)
assert len(pred) == 5 * 5 * 56
assert (
    np.isfinite(
        scores[["accuracy", "macro_f1", "balanced", "ece", "brier", "nll", "aurc"]]
    )
    .all()
    .all()
)
for seed, group in folds.groupby("seed"):
    assert group["index"].nunique() == len(group) == 240
    assert group.split.value_counts().to_dict() == {
        "train": 168,
        "validation": 36,
        "test": 36,
    }
    test = set(group.query("split=='test'")["index"])
    for model, rows in pred[pred.seed == seed].groupby("model"):
        known = rows[rows.target >= 0]
        assert set(known["index"]) == test
        assert len(rows) == 56 and len(known) == 36
        p = known[["elephant", "lionfemale", "reedbuck"]].to_numpy()
        assert np.allclose(p.sum(1), 1)
        row = scores.query(
            "seed==@seed and model==@model and slice=='all' and shots==0 and passes==6"
        ).iloc[0]
        assert np.isclose((p.argmax(1) == known.target).mean(), row.accuracy)
        assert np.isclose((~known.abstain).mean(), row.coverage)
        assert np.array_equal(rows.abstain, rows.uncertainty > row.threshold)
    q = scores.query("seed==@seed and model=='quantum' and slice=='all'")
    assert (
        set(q.shots) == {0, 64, 256, 1024}
        and set(q.passes) == {1, 3, 6, 10}
        and len(q) == 16
    )
assert len(pd.read_csv(root / "noise.csv")) == 10
assert len(pd.read_csv(root / "noisy_slices.csv")) == 27
print(
    "Verified splits, predictions, metrics, shot/pass grid, training and noise tables."
)
