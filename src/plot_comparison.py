import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap
df = pd.read_csv("results/baseline_comparison.csv")
plots_dir = Path("results/plots")
plots_dir.mkdir(parents=True, exist_ok=True)

BACKGROUND = "#FDF2F8"
PLUM = "#701A75"
GRID = "#E9D5FF"
COLORS = {
    "Logistic Regression": "#F9A8D4",
    "Random Forest": "#C4B5FD",
    "XGBoost": "#F472B6",
    "MLP": "#A78BFA"
}
df = df[df["feature_set"] == "full"].copy()
df = df.drop_duplicates(
    subset=["model"],
    keep="last"
)
def style_plot(fig, ax, title):
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    ax.set_title(title,fontsize=18,fontweight="bold",color=PLUM,pad=20)
    ax.tick_params(colors=PLUM)
    ax.xaxis.label.set_color(PLUM)
    ax.yaxis.label.set_color(PLUM)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#C084FC")
    ax.spines["bottom"].set_color("#C084FC")

    ax.grid(
        axis="y",
        color=GRID,
        linestyle="--",
        alpha=0.8
    )
    ax.set_axisbelow(True)

def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(plots_dir / filename,dpi=300,bbox_inches="tight",facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {filename}")

def plot_overall_performance():
    metrics = ["accuracy","precision","recall","macro_f1"]
    labels = ["Accuracy","Macro Precision","Macro Recall","Macro F1"]
    x = np.arange(len(metrics))
    width = 0.18
    fig, ax = plt.subplots(figsize=(13, 7))
    for i, (_, row) in enumerate(df.iterrows()):
        values = row[metrics].astype(float).values * 100
        bars = ax.bar(
            x +(i -(len(df)-1)/2) *width,
            values,
            width,
            label=row["model"],
            color=COLORS[row["model"]],
            edgecolor="white"
        )
        ax.bar_label(
            bars,
            fmt="%.1f",
            fontsize=8,
            color=PLUM,
            padding=3
        )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    style_plot(fig, ax, "Overall Model Performance")

    ax.legend(
        facecolor="white",
        edgecolor=GRID,
        labelcolor=PLUM
    )

    save_plot(fig, "overall_performance.png")
def plot_f1_ranking():

    ranked = df.sort_values("macro_f1")

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.barh(
        ranked["model"],
        ranked["macro_f1"] * 100,
        color=[COLORS[m] for m in ranked["model"]],
        edgecolor="white",
        height=0.6
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=6,
        color=PLUM,
        fontweight="bold"
    )

    ax.set_xlim(0, 100)
    ax.set_xlabel("Macro F1-score (%)")

    style_plot(fig, ax, "Macro F1-score Ranking")

    ax.grid(False)
    ax.grid(axis="x", color=GRID, linestyle="--")

    save_plot(fig, "macro_f1_ranking.png")
def plot_training_time():

    ranked = df.sort_values(
        "training_time_s",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.barh(
        ranked["model"],
        ranked["training_time_s"],
        color=[COLORS[m] for m in ranked["model"]],
        edgecolor="white",
        height=0.6
    )

    ax.bar_label(
        bars,
        fmt="%.3f s",
        padding=6,
        color=PLUM,
        fontweight="bold"
    )

    ax.set_xlim(
        0,
        ranked["training_time_s"].max() * 1.2
    )

    ax.set_xlabel("Training Time (seconds)")

    style_plot(fig, ax, "Training Time Comparison")

    ax.grid(False)
    ax.grid(axis="x", color=GRID, linestyle="--")

    save_plot(fig, "training_time_comparison.png")
def plot_per_class_recall():

    results = pd.read_csv("results/results.csv")

    results = results[
        results["scenario"] == "baseline_full_features"
    ]

    results = results.drop_duplicates(
        subset=["model"],
        keep="last"
    )

    results = results.set_index("model")
    results = results.loc[df["model"].tolist()]

    recall_cols = [
        c for c in results.columns
        if c.startswith("recall_")
    ]

    recall_data = results[recall_cols].T
    recall_data = recall_data.dropna(how="all")

    recall_data.index = [
        c.replace("recall_", "", 1)
        for c in recall_data.index
    ]

    cmap = LinearSegmentedColormap.from_list(
        "pink_lavender",
        [
            "#FDF2F8",
            "#F9A8D4",
            "#C084FC",
            "#701A75"
        ]
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(
        recall_data.values,
        cmap=cmap,
        vmin=0,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(
        range(len(recall_data.columns)),
        recall_data.columns,
        rotation=25,
        ha="right"
    )

    ax.set_yticks(
        range(len(recall_data.index)),
        recall_data.index
    )

    for i in range(recall_data.shape[0]):

        for j in range(recall_data.shape[1]):

            value = recall_data.iloc[i, j]

            label = (
                "N/A" if pd.isna(value)
                else f"{value:.1%}"
            )

            ax.text(
                j, i,
                label,
                ha="center",
                va="center",
                color="white" if value > 0.65 else PLUM,
                fontweight="bold"
            )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Recall", color=PLUM)
    cbar.ax.tick_params(colors=PLUM)

    ax.set_xlabel("Classification Model")
    ax.set_ylabel("Attack Class")

    style_plot(fig, ax, "Per-Class Recall Heatmap")

    ax.grid(False)

    save_plot(fig, "per_class_recall_heatmap.png")
def plot_pareto_front():

    fig, ax = plt.subplots(figsize=(11, 7))

    pareto_points = []

    for i, row in df.iterrows():

        dominated = False

        for j, other in df.iterrows():

            if i == j:
                continue

            better_or_equal = (
                other["training_time_s"]
                <= row["training_time_s"]
                and
                other["macro_f1"]
                >= row["macro_f1"]
            )

            strictly_better = (
                other["training_time_s"]
                < row["training_time_s"]
                or
                other["macro_f1"]
                > row["macro_f1"]
            )

            if better_or_equal and strictly_better:
                dominated = True
                break

        if not dominated:
            pareto_points.append(row)

        ax.scatter(
            row["training_time_s"],
            row["macro_f1"] * 100,
            s=220,
            color=COLORS[row["model"]],
            edgecolor=PLUM,
            linewidth=1.2,
            zorder=3
        )

        ax.annotate(
            row["model"],
            (
                row["training_time_s"],
                row["macro_f1"] * 100
            ),
            xytext=(8, 10),
            textcoords="offset points",
            color=PLUM,
            fontweight="bold"
        )

    pareto = pd.DataFrame(pareto_points)

    pareto = pareto.sort_values("training_time_s")

    ax.plot(
        pareto["training_time_s"],
        pareto["macro_f1"] * 100,
        color=PLUM,
        linestyle="--",
        linewidth=2,
        label="Pareto Front"
    )

    ax.set_xlabel("Training Time (seconds)")
    ax.set_ylabel("Macro F1-score (%)")

    ax.margins(x=0.18, y=0.2)

    style_plot(
        fig,
        ax,
        "Performance vs. Computational Cost"
    )

    ax.legend(
        facecolor="white",
        edgecolor=GRID,
        labelcolor=PLUM
    )
    save_plot(fig, "pareto_front.png")
    print("\nPareto Optimal Models:")
    print(
        pareto[
            ["model", "macro_f1", "training_time_s"]
        ].to_string(index=False)
    )
if __name__=="__main__":
    plot_overall_performance()
    plot_f1_ranking()
    plot_training_time()
    plot_per_class_recall()
    plot_pareto_front()
    print("\nAll comparison plots saved successfully!")