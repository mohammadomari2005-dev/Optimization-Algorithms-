from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "improved_xgb" / "plots"
OUT.mkdir(parents=True, exist_ok=True)

LAVENDER = "#B7A7E9"
PURPLE = "#8062B4"
PINK = "#E8A8C8"
MAGENTA = "#C12475"
DARK = "#443353"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelcolor": DARK,
    "text.color": DARK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "grid.alpha": 0.18
})

MODELS = [
    "XGBoost Baseline",
    "XGBoost GA",
    "Team Optimized XGBoost",
    "Improved XGBoost"
]

COLORS = [LAVENDER, PINK, PURPLE, MAGENTA]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(
        OUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)
    print("Saved:", name)


def read(filename):
    return pd.read_csv(RESULTS / filename)


def best_score(df, experiment):
    return df.loc[
        df["experiment"].eq(experiment),
        "macro_f1"
    ].max()


details = read("improved_xgb/scenario_results.csv")
stability = read("pso_stability/best_runs.csv")

selected = read("joint_pso_full_experiment.csv")
full = read("all_features_pso_experiment.csv")

pivot = details.pivot(
    index="scenario",
    columns="model",
    values="macro_f1"
).reindex(columns=MODELS)


# ==========================================
# 1. Optimization Performance
# ==========================================

labels = [
    "Baseline XGBoost",
    "GA + XGBoost",
    "Team PSO (local refit)",
    "GA + Joint PSO (seed 42)",
    "Weighted GA + Joint PSO (seed 42)",
    "Weighted GA + Expanded PSO (best of 3)"
]

values = [
    pivot.loc["val", "XGBoost Baseline"],
    pivot.loc["val", "XGBoost GA"],
    pivot.loc["val", "Team Optimized XGBoost"],
    best_score(selected, "Joint PSO"),
    stability.loc[
        stability["method"].eq("Joint PSO")
        & stability["seed"].eq(42),
        "macro_f1"
    ].iloc[0],
    stability.loc[
        stability["method"].eq("Expanded PSO"),
        "macro_f1"
    ].max()
]

fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.barh(
    labels,
    np.array(values) * 100,
    color=[
        "#DDD6FE",
        LAVENDER,
        PURPLE,
        PINK,
        "#E879B0",
        MAGENTA
    ],
    height=0.6
)

ax.bar_label(bars, fmt="%.2f%%", padding=5)
ax.invert_yaxis()
ax.set_xlim(0, 75)
ax.set_title("Optimization Performance")
ax.set_xlabel("Validation Macro-F1 (%)")
ax.grid(axis="x")

save(fig, "01_optimization_performance")


# ==========================================
# 2. Ablation Study
# ==========================================

fig, ax = plt.subplots(figsize=(9, 6))

x = np.arange(2)
width = 0.32

original = [
    best_score(full, "Original PSO"),
    best_score(selected, "Original PSO")
]

joint = [
    best_score(full, "Joint PSO"),
    best_score(selected, "Joint PSO")
]

bars1 = ax.bar(
    x - width / 2,
    np.array(original) * 100,
    width,
    color=LAVENDER,
    label="Original PSO"
)

bars2 = ax.bar(
    x + width / 2,
    np.array(joint) * 100,
    width,
    color=MAGENTA,
    label="Joint PSO"
)

ax.bar_label(bars1, fmt="%.2f%%", padding=4)
ax.bar_label(bars2, fmt="%.2f%%", padding=4)

ax.set_xticks(x, [
    "All 41 Features",
    "GA-selected 13 Features"
])

ax.set_ylim(0, 75)
ax.set_ylabel("Validation Macro-F1 (%)")
ax.set_title("Ablation Study: Feature Selection and Class Weighting")
ax.legend(frameon=False)
ax.grid(axis="y")

save(fig, "02_ablation_study")


# ==========================================
# 3. GA Convergence Across Three Seeds
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

for mode, color, label in [
    ("original", PURPLE, "Original GA"),
    ("weighted", MAGENTA, "Weighted GA")
]:

    history = read(
        f"ga_weighting/{mode}/ga_history.csv"
    )

    group = history.groupby("generation")[
        "best_fitness"
    ].agg(["mean", "std"])

    generations = group.index.to_numpy()
    mean = group["mean"].to_numpy()
    std = group["std"].fillna(0).to_numpy()

    ax.plot(
        generations,
        mean,
        color=color,
        linewidth=2.5,
        label=label
    )

    ax.fill_between(
        generations,
        mean - std,
        mean + std,
        color=color,
        alpha=0.13
    )

ax.set_title("GA Convergence Across Three Seeds")
ax.set_xlabel("Generation")
ax.set_ylabel("Best Fitness (Mean ± SD)")
ax.legend(frameon=False)
ax.grid()

save(fig, "03_ga_convergence")


# ==========================================
# 4. PSO Stability
# ==========================================

fig, ax = plt.subplots(figsize=(9, 6))

for method, color in [
    ("Joint PSO", PURPLE),
    ("Expanded PSO", MAGENTA)
]:

    d = stability[
        stability["method"].eq(method)
    ].sort_values("seed")

    mean = d["macro_f1"].mean() * 100
    std = d["macro_f1"].std() * 100

    ax.plot(
        d["seed"],
        d["macro_f1"] * 100,
        marker="o",
        markersize=9,
        linewidth=2.5,
        color=color,
        label=f"{method}: {mean:.2f} ± {std:.2f}"
    )

ax.set_xticks([42, 43, 44])
ax.set_xlabel("PSO Random Seed")
ax.set_ylabel("Validation Macro-F1 (%)")
ax.set_title("PSO Stability Analysis")
ax.legend(frameon=False)
ax.grid()

save(fig, "04_pso_stability")


# ==========================================
# 5. Scenario Performance Heatmap
# ==========================================

scenario_order = [
    "test_old_full",
    "covariate_shift",
    "label_shift_20",
    "label_shift_40",
    "concept_drift_normalattack_15",
    "concept_drift_normalattack_30",
    "concept_drift_normalattack_45",
    "concept_drift_randomclass_15",
    "concept_drift_randomclass_30",
    "concept_drift_randomclass_45",
    "emerging_class",
    "emerging_class_january_control"
]

scenario_labels = [
    "Historical Test",
    "Covariate Shift",
    "Label Shift 20%",
    "Label Shift 40%",
    "Normal-Attack Drift 15%",
    "Normal-Attack Drift 30%",
    "Normal-Attack Drift 45%",
    "Random-Class Drift 15%",
    "Random-Class Drift 30%",
    "Random-Class Drift 45%",
    "Emerging Class",
    "Emerging Class Control"
]

matrix = pivot.reindex(scenario_order).to_numpy() * 100

cmap = LinearSegmentedColormap.from_list(
    "pink_purple",
    ["#FFF5FA", "#E8B8DD", "#B786D6", "#981B70"]
)

fig, ax = plt.subplots(figsize=(10, 9))

im = ax.imshow(
    matrix,
    cmap=cmap,
    aspect="auto",
    vmin=0,
    vmax=70
)

ax.set_xticks(
    range(4),
    ["Baseline", "GA", "Team PSO", "Improved"]
)

ax.set_yticks(range(12), scenario_labels)

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):

        value = matrix[i, j]

        ax.text(
            j, i,
            f"{value:.2f}",
            ha="center",
            va="center",
            color="white" if value > 45 else DARK,
            fontweight="bold" if j == 3 else "normal"
        )

fig.colorbar(im, ax=ax, label="Macro-F1 (%)")
ax.set_title("Performance Across Distribution Shift Scenarios")

save(fig, "05_scenario_heatmap")


# ==========================================
# 6. Concept Drift Robustness
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5),
    sharey=True
)

for ax, drift, title in [
    (axes[0], "randomclass", "Random-Class Drift"),
    (axes[1], "normalattack", "Normal-Attack Drift")
]:

    severity = [15, 30, 45]

    for model, color in zip(MODELS, COLORS):

        scores = [
            pivot.loc[
                f"concept_drift_{drift}_{level}",
                model
            ] * 100
            for level in severity
        ]

        ax.plot(
            severity,
            scores,
            marker="o",
            color=color,
            linewidth=2.2,
            label=model
        )

    ax.set_title(title)
    ax.set_xlabel("Drift Severity (%)")
    ax.set_xticks(severity)
    ax.grid()

axes[0].set_ylabel("Macro-F1 (%)")

axes[1].legend(
    fontsize=9,
    frameon=False
)

save(fig, "06_concept_drift_robustness")


# ==========================================
# 7. Historical Per-Class Recall
# ==========================================

historical = details[
    details["scenario"].eq("test_old_full")
].set_index("model")

classes = [
    "Analysis", "Backdoors", "DoS",
    "Exploits", "Fuzzers", "Generic",
    "Normal", "Shellcode", "Worms"
]

fig, ax = plt.subplots(figsize=(12, 7))

y = np.arange(len(classes))
height = 0.18

for i, (model, color) in enumerate(zip(MODELS, COLORS)):

    recalls = [
        historical.loc[model, f"recall_{c}"] * 100
        for c in classes
    ]

    ax.barh(
        y + (i - 1.5) * height,
        recalls,
        height,
        color=color,
        label=model
    )

ax.set_yticks(y, classes)
ax.invert_yaxis()
ax.set_xlim(0, 105)
ax.set_xlabel("Recall (%)")
ax.set_title("Historical Test: Per-Class Recall")
ax.legend(frameon=False, loc="lower right")
ax.grid(axis="x")

save(fig, "07_per_class_recall")

print("\nAll seven plots generated successfully.")