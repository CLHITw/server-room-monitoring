"""Bar chart of the activity-detection accuracy measured in the thesis
(5 videos with different staff activity, 20 evaluation rounds)."""
import os

import matplotlib.pyplot as plt

CATEGORIES = ["Person enters room", "Operating server", "Using server"]
ACCURACY = [100, 86, 77]


def main() -> None:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(CATEGORIES, ACCURACY, color=["#2e7d32", "#1565c0", "#ef6c00"])
    ax.bar_label(bars, labels=[f"{a}%" for a in ACCURACY])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("YOLOv8 activity detection accuracy (thesis evaluation)")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "..", "docs", "figures", "activity_accuracy.png")
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
