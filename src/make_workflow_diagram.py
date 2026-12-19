"""Draw the plain-English workflow diagram used at the top of the README.

Run from the repository root:
    python src/make_workflow_diagram.py
Writes figures/workflow.svg.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

STEPS = [
    "Start with past\nstar ratings",
    "Hold back some\nratings to test on",
    "Try 4 ways to\nsuggest films",
    "Score accuracy\nand top-10 lists",
    "Pick by goal:\npredict / recommend",
]

COLOURS = ["#e8f1ec", "#e8f1ec", "#e3edf7", "#e3edf7", "#fdf0dd"]
EDGE = "#0b6e4f"


def main() -> None:
    fig, ax = plt.subplots(figsize=(12, 2.6))
    ax.set_xlim(-0.18, 10.18)
    ax.set_ylim(0, 2.2)
    ax.axis("off")

    box_w, box_h, y = 1.72, 1.35, 0.45
    gap = (10 - len(STEPS) * box_w) / (len(STEPS) - 1)

    for i, (step, colour) in enumerate(zip(STEPS, COLOURS)):
        x = i * (box_w + gap)
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                box_w,
                box_h,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                facecolor=colour,
                edgecolor=EDGE,
                linewidth=1.4,
            )
        )
        ax.text(
            x + box_w / 2,
            y + box_h - 0.22,
            f"Step {i + 1}",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=EDGE,
        )
        ax.text(
            x + box_w / 2,
            y + box_h / 2 - 0.18,
            step,
            ha="center",
            va="center",
            fontsize=10,
            color="#1a1a1a",
            linespacing=1.35,
        )
        if i < len(STEPS) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + box_w + 0.03, y + box_h / 2),
                    (x + box_w + gap - 0.03, y + box_h / 2),
                    arrowstyle="-|>",
                    mutation_scale=16,
                    linewidth=1.6,
                    color=EDGE,
                )
            )

    out = Path(__file__).resolve().parents[1] / "figures" / "workflow.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
