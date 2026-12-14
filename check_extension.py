"""Recalculate headline metrics from row-level evidence and check the experiment design."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import permutation_test

out = Path("results/extension")
names = {
    "resnet": "ResNet-50",
    "s": "DINOv2-S",
    "b": "DINOv2-B",
    "md": "Serengeti MDv5a",
    "iwild": "iWildCam v4",
}


def table(stem):
    return pd.read_csv(out / (stem + ".csv"))


def compare(a, b, test, metric):
    x = a.sort_values("seed")[metric].to_numpy()
    y = b.sort_values("seed")[metric].to_numpy()
    assert x.shape == y.shape == (5,)
    p = permutation_test(
        (x, y),
        lambda u, v: np.mean(u - v),
        permutation_type="samples",
        n_resamples=np.inf,
    ).pvalue
    return dict(comparison=test, metric=metric, difference=(x - y).mean(), p=p)


def validate():
    manifest = json.loads(Path("manifest.json").read_bytes())
    iwild = json.loads(Path("results/iwildcam/sample.json").read_bytes())
    md = json.loads((out / "md5a.json").read_bytes())
    assert len(md) == len(manifest) == 260 and len(iwild) == 280
    assert len({i["seq"] for i in iwild}) == 280
    assert all((i["confidence"] >= 0.60) == (i["crop"] is not None) for i in md)
    assert all(
        i["index"] == j and i["label"] == manifest[j]["label"] for j, i in enumerate(md)
    )
    all_scores = []
    tests = []
    for key, name in names.items():
        scores = table(key + "_scores")
        dec = table(key + "_decisions")
        splits = table(key + "_splits")
        settings = table(key + "_settings")
        assert (
            len(scores) == 165
            and len(settings) == 180
            and not scores.duplicated(["seed", "model", "policy"]).any()
        )
        assert settings.temperature.between(0.199, 5.001).all()
        assert (
            scores.passes.between(1, 10).all()
            and (scores.auto_errors <= scores.accepted).all()
        )
        assert scores.accuracy.between(0, 1).all()
        if key in ("s", "b"):
            pd.testing.assert_frame_equal(splits, table("resnet_splits"))
        for seed, fold in splits.groupby("seed"):
            assert fold["index"].is_unique
            if key == "iwild":
                assert len(fold) == 240 and fold.target.nunique() == 3
            if key == "md":
                assert all(md[i]["confidence"] >= 0.6 for i in fold["index"])
            lookup = fold[fold.split == "test"].set_index("index").target
            for (model, policy), group in dec[dec.seed == seed].groupby(
                ["model", "policy"]
            ):
                assert group["index"].is_unique
                assert np.allclose(group[["p0", "p1", "p2"]].sum(1), 1)
                assert np.array_equal(
                    group[["p0", "p1", "p2"]].to_numpy().argmax(1), group.prediction
                )
                assert group.passes.isin([1, 3, 6, 10]).all()
                if policy == "adaptive":
                    assert (group.loc[group.review, "passes"] == 10).all()
                known = group[group.target >= 0]
                assert len(known) == len(lookup) and np.array_equal(
                    lookup.loc[known["index"]], known.target
                )
                correct = known.target == known.prediction
                row = scores.query(
                    "seed==@seed and model==@model and policy==@policy"
                ).iloc[0]
                assert np.isclose(row.accuracy, correct.mean())
                assert row.auto_errors == sum(~correct & ~known.review)
                assert row.accepted == sum(~known.review)
                assert np.isclose(row.passes, known.passes.mean())
                assert np.isclose(
                    row.empty_review, group[group.target == -1].review.mean()
                )
                assert row.fixed_errors == sum(
                    ~correct.loc[known.nsmallest(row.fixed_n, "score").index]
                )
        scores["cohort"] = name
        all_scores.append(scores)
        fixed = scores[scores.policy == "fixed6"]
        for metric in ["accuracy", "ece", "brier", "aurc", "fixed_errors"]:
            tests.append(
                compare(
                    fixed[fixed.model == "quantum"],
                    fixed[fixed.model == "classical"],
                    name + " quantum minus classical",
                    metric,
                )
            )
    d = pd.concat(all_scores)
    grouped = d.groupby(["cohort", "model", "policy"])
    agg = grouped.agg(
        accuracy=("accuracy", "mean"),
        sd=("accuracy", "std"),
        macro_f1=("macro_f1", "mean"),
        balanced=("balanced", "mean"),
        ece=("ece", "mean"),
        brier=("brier", "mean"),
        aurc=("aurc", "mean"),
        passes=("passes", "mean"),
        coverage=("coverage", "mean"),
        accepted=("accepted", "sum"),
        errors=("auto_errors", "sum"),
        reviews=("review_count", "sum"),
        capacity_errors=("fixed_errors", "sum"),
        mean_cost=("cost", "mean"),
        empty_review=("empty_review", "mean"),
        empty_auc=("empty_auc", "mean"),
        ambiguous_review=("ambiguous_review", "mean"),
    )
    agg.to_csv(out / "comparison.csv")
    probes = pd.concat([table("backbones"), table("probe_b")])
    pd.testing.assert_frame_equal(
        table("probe_s"),
        probes[probes.encoder == "DINOv2-S14"].reset_index(drop=True),
        atol=1e-5,
        rtol=1e-4,
    )
    for metric in ["accuracy", "ece", "brier"]:
        tests.append(
            compare(
                probes[probes.encoder == "DINOv2-B14"],
                probes[probes.encoder == "ResNet50"],
                "Base minus ResNet probe",
                metric,
            )
        )
    pd.DataFrame(tests).to_csv(out / "paired.csv", index=False)
    assert (
        len(table("interventions")) == 30
        and table("interventions").final_rz_max_delta.max() < 1e-10
    )
    assert len(table("mitigation")) == 65 and len(table("review")) == 25
    assert len(table("sets")) == 45
    assert len(table("components")) == 45
    original = table("components").query("model=='quantum'")
    reference = table("b_scores").query("model=='quantum' and policy=='fixed6'")
    assert np.allclose(original.accuracy, reference.accuracy)
    pipeline = table("detected_sets")
    assert not pipeline.duplicated(["seed", "index", "alpha"]).any()
    for seed, part in table("md_splits").groupby("seed"):
        for alpha in [0.05, 0.10, 0.20]:
            sample = pipeline.query("seed==@seed and alpha==@alpha")
            assert set(sample.query("detected and target>=0")["index"]) == set(
                part.query("split=='test'")["index"]
            )
            assert (
                sample.accepted == (sample.detected & (sample.candidates == 1))
            ).all()
            assert sum(sample.target == -1) == 20
    fine = table("finetune")
    assert (
        set(fine.model) == {"classical", "quantum"}
        and fine.selected_epoch.between(1, 25).all()
    )
    print(
        "Validated 825 score rows across five cohorts, splits, thresholds, saved decisions, interventions, noise and fine-tuning."
    )


if __name__ == "__main__":
    validate()
