from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support
)

PLOTS_DIR = Path("results/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

def plot_model_results(y_true, y_pred, model_name, model_id):

    classes = sorted(set(y_true) | set(y_pred))

    cm = confusion_matrix(
        y_true, y_pred, labels=classes
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=classes,
        zero_division=0
    )

    #1Normalized Confusion Matrix
    cm_normalized = cm.astype(float) / cm.sum(
        axis=1, keepdims=True
    ).clip(min=1)

    fig, ax = plt.subplots(figsize=(12, 9))

    im = ax.imshow(
        cm_normalized,
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    fig.colorbar(im, ax=ax, label="Proportion")

    ax.set_xticks(
        range(len(classes)),
        classes,
        rotation=45,
        ha="right"
    )

    ax.set_yticks(range(len(classes)), classes)

    ax.set_xlabel("Predicted Attack Class")
    ax.set_ylabel("Actual Attack Class")

    ax.set_title(
        f"{model_name} | Normalized Confusion Matrix",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    for i in range(len(classes)):
        for j in range(len(classes)):
            value = cm_normalized[i, j]

            ax.text(
                j, i, f"{value:.1%}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > 0.55 else "black"
            )

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / f"{model_id}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # 2. Per-Class Performance
    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 7))

    ax.bar(x - width, precision, width, label="Precision")
    ax.bar(x, recall, width, label="Recall")
    ax.bar(x + width, f1, width, label="F1-score")

    ax.set_xticks(x, classes, rotation=40, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")

    ax.set_title(
        f"{model_name} | Per-Class Performance",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / f"{model_id}_per_class_metrics.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Plots saved: {model_name}")
