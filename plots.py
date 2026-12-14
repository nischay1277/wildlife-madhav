from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path("results/extension")
ink = "#152b41"
teal = "#047e7a"
red = "#a53f32"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "font.size": 10,
        "axes.titleweight": "bold",
    }
)


def save(fig, name):
    fig.savefig(out / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def gate_diagram():
    fig, ax = plt.subplots(figsize=(13, 4.4))
    ax.set_xlim(-1.6, 19)
    ax.set_ylim(-1.65, 4.8)
    ax.axis("off")
    ax.text(
        -1.55,
        4.5,
        "How four angles become four feature controls",
        weight="bold",
        size=18,
    )
    for x, label in [
        (0, "Input"),
        (4.45, "Layer 1"),
        (11.45, "Layer 2"),
        (15.9, "Readout"),
    ]:
        ax.text(x, 3.75, label, ha="center", weight="bold", color=teal)
    for i in range(4):
        y = 3 - i
        ax.plot([-0.45, 16.7], [y, y], lw=1, color="#9caebc", zorder=0)
        ax.text(-1.5, y, f"q{i}   |0⟩", va="center")
        ax.text(
            0,
            y,
            "RY",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=.3", fc="#d5eeeb", ec=teal),
        )
        for j in [1.5, 8.5]:
            for x, label in [(j, "RY"), (j + 1, "RZ")]:
                color = red if x == 9.5 else ink
                ax.text(
                    x,
                    y,
                    label,
                    ha="center",
                    va="center",
                    color=color,
                    bbox=dict(boxstyle="round,pad=.3", fc="white", ec=color),
                )
            x = j + 2 + i
            target = 3 - ((i + 1) % 4)
            ax.plot([x, x], [y, target], color=ink, lw=1.2)
            ax.scatter([x], [y], s=38, c=ink, zorder=3)
            ax.scatter([x], [target], s=150, facecolor="white", edgecolor=ink, zorder=3)
            ax.scatter([x], [target], marker="+", color=ink, s=90, zorder=4)
        ax.text(
            15.9,
            y,
            "⟨Z⟩",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=.3", fc="#d5eeeb", ec=teal),
        )
        ax.text(17, y, f"→  e{i}", va="center")
    ax.text(
        -1.5,
        -0.83,
        "The last RZ rotations change phase only. The final CNOT ring permutes outcomes, leaving that phase invisible to Z readout.",
        color=red,
    )
    ax.text(
        -1.5,
        -1.35,
        "The classifier uses the four expectations to scale feature channels and spatial locations. A separate ablation rotates the measurement basis.",
    )
    save(fig, "circuit.png")


def comparison():
    d = pd.read_csv(out / "comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    x = np.arange(3)
    cohorts = ["ResNet-50", "DINOv2-S", "DINOv2-B"]
    for model, style, label in [
        ("plain", "#778da0", "Plain"),
        ("classical", teal, "Classical gate"),
        ("quantum", red, "Quantum gate"),
    ]:
        v = (
            d.query("policy=='fixed6' and model==@model")
            .set_index("cohort")
            .loc[cohorts]
        )
        axes[0].plot(x, 100 * v.accuracy, "o-", label=label, color=style)
        axes[1].plot(x, v.brier, "o-", label=label, color=style)
    for ax, title in zip(axes, ["Top-1 accuracy (%)   ↑", "Brier score   ↓"]):
        ax.set_xticks(x, cohorts)
        ax.grid(axis="y", alpha=0.2)
        ax.set_title(title, loc="left")
        ax.margins(x=0.15, y=0.18)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(
        "Spatial feature maps with six passes  /  mean of five splits",
        fontsize=15,
        fontweight="bold",
    )
    save(fig, "spatial.png")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True, layout="constrained")
    for ax, c in zip(axes, cohorts):
        v = d.query("cohort==@c and model=='quantum'").set_index("policy")
        for prefix, label, color in [
            ("fixed", "Original rule", ink),
            ("calibrated", "Calibrated", teal),
        ]:
            part = v.loc[[prefix + str(j) for j in (1, 3, 6, 10)]]
            ax.plot(part.passes, part.mean_cost, "o-", label=label, color=color)
        row = v.loc["adaptive"]
        ax.scatter(
            row.passes,
            row.mean_cost,
            marker="D",
            s=70,
            color=red,
            label="Adaptive",
            zorder=5,
        )
        ax.set_xticks([1, 3, 6, 10])
        ax.set_xlabel("Mean passes")
        ax.set_title(c)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Mean cost per animal image  ↓")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Quantum head  /  one review costs 0.1 errors and one pass costs 0.001 errors",
        weight="bold",
        size=13,
    )
    save(fig, "policies.png")


if __name__ == "__main__":
    gate_diagram()
    if (out / "comparison.csv").exists():
        comparison()
