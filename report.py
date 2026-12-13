from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

root = Path("results/pilot")
df = pd.read_csv(root / "scores.csv")
names = ["plain", "classical", "mps", "ensemble", "quantum"]
clean = df.query("passes==6 and shots==0 and model in @names")
main = clean.query("slice=='all'")
assert main.groupby("model").size().eq(5).all() and len(main) == 25
metrics = [
    "accuracy",
    "macro_f1",
    "balanced",
    "ece",
    "brier",
    "nll",
    "aurc",
    "auroc",
    "aupr",
    "coverage",
    "retained_accuracy",
    "aurc80",
    "aurc90",
    "risk80",
    "risk90",
    "ms_image",
]
summary = main.groupby("model")[metrics].agg(["mean", "std"])
summary.columns = ["_".join(key) for key in summary.columns]
summary.to_csv(root / "summary.csv")
clean.groupby(["slice", "model"])[
    ["accuracy", "macro_f1", "balanced", "ece", "aurc"]
].agg(["mean", "std"]).to_csv(root / "slices.csv")
tests = []
for metric in metrics[:9]:
    values = main.pivot(index="seed", columns="model", values=metric)
    for name in names[:-1]:
        delta = (values.quantum - values[name]).round(8)
        nz = delta[delta != 0]
        p = wilcoxon(nz, method="exact").pvalue if len(nz) else 1.0
        tests.append(
            {
                "metric": metric,
                "control": name,
                "difference": delta.mean(),
                "nonzero": len(nz),
                "p": p,
            }
        )
pd.DataFrame(tests).to_csv(root / "paired.csv", index=False)
print(summary.iloc[:, :14].round(4).to_string())

plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "font.size": 9,
        "axes.prop_cycle": plt.cycler(
            color=["#546475", "#008880", "#aa6729", "#815ca0", "#cc3850"]
        ),
    }
)


def finish(fig, title, file):
    fig.suptitle(title, fontsize=14, fontweight="bold", x=0.06, ha="left")
    for a in fig.axes:
        a.grid(axis="y", alpha=0.2)
    fig.tight_layout(pad=1.5)
    fig.savefig(root / file, dpi=160, bbox_inches="tight")
    plt.close(fig)


pred = pd.read_csv(root / "predictions.csv").query("target>=0")
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot([0.3, 1], [0.3, 1], ls=":", color="gray")
for name in names:
    sub = pred[pred.model == name].copy()
    probs = sub[["elephant", "lionfemale", "reedbuck"]].to_numpy()
    sub["confidence"] = probs.max(1)
    sub["correct"] = probs.argmax(1) == sub.target
    bins = sub.groupby(np.minimum(9, (sub.confidence * 10).astype(int)))[
        ["confidence", "correct"]
    ].mean()
    ax[0].plot(bins.confidence, bins.correct, "o-", label=name, ms=4)
    risk = np.mean(
        [
            (~s.sort_values("uncertainty").correct).expanding().mean().values
            for _, s in sub.groupby("seed")
        ],
        0,
    )
    ax[1].plot(np.arange(1, 37) / 36, risk, label=name)
ax[0].set(xlabel="Mean confidence in bin", ylabel="Observed accuracy")
ax[1].set(xlabel="Fraction retained", ylabel="Error among retained images")
ax[1].legend(frameon=False)
finish(
    fig,
    "Calibration and selective risk   /   six passes, five splits",
    "calibration.png",
)

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
order = [
    "all",
    "day",
    "night",
    "head",
    "tail",
    "blur1",
    "blur2",
    "gamma1",
    "gamma2",
    "haze1",
    "haze2",
    "occlusion1",
    "occlusion2",
]
for name in names:
    means = (
        clean[clean.model == name].groupby("slice").mean(numeric_only=True).loc[order]
    )
    for ax, key in zip(axes[0], ["accuracy", "macro_f1"]):
        ax.plot(order, means[key], "o-", ms=3, label=name)
        ax.tick_params(axis="x", rotation=60)
        ax.set_ylabel(key.replace("_", " "))
    grid = (
        df.query("model==@name and slice=='all' and shots==0")
        .groupby("passes")
        .mean(numeric_only=True)
    )
    for ax, key in zip(axes[1], ["ece", "ms_image"]):
        ax.plot(grid.index, grid[key], "o-", label=name)
        ax.set(
            xlabel="Passes", ylabel="ECE" if key == "ece" else "Head latency (ms/image)"
        )
axes[1, 1].legend(frameon=False)
finish(
    fig, "Slice performance and inference cost   /   exact expectations", "slices.png"
)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
for shots in [64, 256, 1024, 0]:
    grid = (
        df.query("model=='quantum' and slice=='all' and shots==@shots")
        .groupby("passes")
        .mean(numeric_only=True)
    )
    for ax, key in zip(axes, ["accuracy", "ece", "ms_image"]):
        ax.plot(grid.index, grid[key], "o-", label=str(shots) if shots else "exact")
        ax.set(xlabel="Passes", ylabel=key.replace("_", " "))
axes[-1].legend(title="Shots", frameon=False)
finish(fig, "Quantum shot budgets   /   five splits", "shots.png")
