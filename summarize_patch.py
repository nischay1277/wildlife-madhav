"""Verify fixed test indices and summarize paired accuracy and review-budget changes."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import permutation_test

from patch_study import OUT

ENCODERS = ("dino2", "dino3", "dino3b", "bioclip", "fusion")
METHODS = (
    "global",
    "global_mean",
    "classical",
    "classical_route",
    "quantum",
    "quantum_route",
    "classical_multiscale",
    "classical_multiscale_route",
    "quantum_multiscale",
    "quantum_multiscale_route",
)


def aggregate():
    totals, paired = [], []
    for dataset in ("serengeti", "iwild"):
        original = Path("results/extension") / (
            "resnet_splits.csv" if dataset == "serengeti" else "iwild_splits.csv"
        )
        folds = (
            pd.read_csv(original)
            .query("split=='test'")
            .rename(columns={"index": "frame"})
        )
        for encoder in ENCODERS:
            prefix = OUT / f"{encoder}_{dataset}"
            metrics = pd.read_csv(prefix.with_suffix(".csv")).set_index(
                ["seed", "method"]
            )
            pred = pd.read_csv(prefix.with_name(prefix.name + "_pred.csv")).rename(
                columns={"index": "frame"}
            )
            assert len(pred) == 1800 and len(metrics) == 50
            assert not pred.duplicated(["seed", "method", "frame"]).any()
            assert set(pred.method) == set(METHODS)
            assert np.allclose(pred[["p0", "p1", "p2"]].sum(1), 1)
            pred["correct"] = pred.pred == pred.target
            invariant = ["seed", "frame", "target"]
            baseline = pred.query("method=='global'").set_index(["seed", "frame"])
            for name, group in pred.groupby("method"):
                pd.testing.assert_frame_equal(
                    group[invariant].sort_values(invariant).reset_index(drop=True),
                    folds[invariant].sort_values(invariant).reset_index(drop=True),
                )
                old = baseline.loc[
                    pd.MultiIndex.from_frame(group[["seed", "frame"]])
                ].correct.to_numpy()
                fixed = group.groupby("seed").apply(
                    lambda g: int(
                        (
                            ~g.loc[
                                g[["p0", "p1", "p2"]].max(1).nlargest(32).index,
                                "correct",
                            ]
                        ).sum()
                    ),
                    include_groups=False,
                )
                values = metrics.xs(name, level="method")
                np.testing.assert_allclose(
                    values.accuracy, group.groupby("seed").correct.mean(), atol=1e-7
                )
                assert values.routed.sum() == group.active.sum()
                if name.endswith("_route"):
                    skipped = group[group.active == 0].set_index(["seed", "frame"])
                    pd.testing.assert_frame_equal(
                        skipped[["p0", "p1", "p2"]],
                        baseline.loc[skipped.index, ["p0", "p1", "p2"]],
                    )
                totals.append(
                    dict(
                        dataset=dataset,
                        encoder=encoder,
                        method=name,
                        accuracy=values.accuracy.mean(),
                        sd=values.accuracy.std(),
                        macro_f1=values.macro_f1.mean(),
                        brier=values.brier.mean(),
                        ece=values.ece.mean(),
                        nll=values.nll.mean(),
                        aurc=values.aurc.mean(),
                        correct=int(group.correct.sum()),
                        routed=int(group.active.sum()),
                        circuit_evaluations=int(group.active.sum())
                        * (14 if "multiscale" in name else 9)
                        if name.startswith("quantum")
                        else 0,
                        corrected=int((group.correct & ~old).sum()),
                        regressed=int((~group.correct & old).sum()),
                        errors_at_32_per_split=int(fixed.sum()),
                    )
                )
            for q, c in [
                ("quantum", "classical"),
                ("quantum_route", "classical_route"),
                ("quantum_multiscale", "classical_multiscale"),
                ("quantum_multiscale_route", "classical_multiscale_route"),
            ]:
                for metric in ("accuracy", "brier", "nll"):
                    a, b = [
                        metrics.xs(m, level="method")[metric].sort_index().to_numpy()
                        for m in (q, c)
                    ]
                    test = permutation_test(
                        (a, b),
                        lambda x, y: (x - y).mean(),
                        permutation_type="samples",
                        n_resamples=np.inf,
                    )
                    paired.append(
                        dict(
                            dataset=dataset,
                            encoder=encoder,
                            method=q,
                            control=c,
                            metric=metric,
                            delta=test.statistic,
                            p=test.pvalue,
                        )
                    )
    summary = pd.DataFrame(totals)
    summary.to_csv(OUT / "summary.csv", index=False)
    plot(summary)
    pd.DataFrame(paired).to_csv(OUT / "paired.csv", index=False)
    print(
        f"Verified {len(ENCODERS) * 3600:,} probability rows, {len(ENCODERS) * 100:,} score rows, fixed test folds and conditional routing."
    )


def plot(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [
        "DINOv2-Base",
        "DINOv3-Small",
        "DINOv3-Base",
        "BioCLIP",
        "BioCLIP + DINOv3",
    ]
    styles = [
        ("global", "Global classifier", "#34495e", "o"),
        ("classical", "Classical patch", "#008474", "s"),
        ("quantum", "Quantum patch", "#af3d2b", "^"),
        ("quantum_multiscale_route", "Routed quantum multi-scale", "#7154a1", "D"),
    ]
    fig, panels = plt.subplots(
        1, 2, figsize=(11.5, 4.5), sharey=True, layout="constrained"
    )
    y = np.arange(len(names))
    for ax, key, title in zip(
        panels, ("serengeti", "iwild"), ("Snapshot Serengeti", "iWildCam")
    ):
        for j, (method, label, color, marker) in enumerate(styles):
            rows = (
                summary.query("dataset==@key and method==@method")
                .set_index("encoder")
                .loc[list(ENCODERS)]
            )
            ax.scatter(
                rows.accuracy * 100,
                y + (j - 1.5) * 0.15,
                c=color,
                marker=marker,
                label=label,
                s=43,
            )
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlabel("Mean accuracy across five splits (%)")
        ax.set_yticks(y, names)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    panels[0].invert_yaxis()
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle(
        "Regional refinement on the same wildlife test splits",
        fontsize=16,
        weight="bold",
    )
    fig.savefig(OUT / "accuracy.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    aggregate()
