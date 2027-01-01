"""Create three discussion-ready figures from the completed five-class runs.

Place this file in check-2/src. It reads CSV/JSON inputs only and writes three
PNG files under results/experiments_5class/discussion_plots.

Example:
    python src/plot_final_5class.py --ga-f1 0.7847959706648747
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MultipleLocator
import numpy as np
import pandas as pd


PINK = "#C34F83"
LAVENDER = "#8577BE"
TEAL = "#357C79"
INK = "#292534"
MUTED = "#6E6979"
GRID = "#E9E5EC"
BG = "#FCFAFD"


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "savefig.facecolor": BG,
    })


def read_csv(path: Path, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{path}: empty table")
    return frame


def percent_axis(ax, axis="x"):
    getattr(ax, f"{axis}axis").set_major_formatter(PercentFormatter(1, decimals=0))


def panel(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10)


def heading(fig, title, subtitle):
    fig.text(0.055, 0.95, title, fontweight="bold", fontsize=20, va="top")
    fig.text(0.055, 0.893, subtitle, color=MUTED, fontsize=10.5, va="top")


def save(fig, out, name):
    path = out / name
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)
    print(f"Saved: {path}")


def dot_ranking(ax, entries, highlight, limits):
    names = [e[0] for e in entries]
    vals = [e[1] for e in entries]
    ys = np.arange(len(entries))[::-1]
    ax.grid(axis="y", visible=False)
    for y, name, value in zip(ys, names, vals):
        color = PINK if name == highlight else LAVENDER
        ax.hlines(y, limits[0], value, color=color, lw=2, alpha=0.32)
        ax.scatter(value, y, color=color, s=94 if name == highlight else 68,
                   zorder=3, edgecolor=BG, linewidth=0.9)
        ax.annotate(f"{100 * value:.2f}%", (value, y),
                    xytext=(9, 0), textcoords="offset points", va="center",
                    fontsize=10, color=INK, fontweight="bold" if name == highlight else "normal")
    ax.set_yticks(ys, names)
    ax.set_xlim(*limits)
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.set_ylim(-0.6, len(entries) - 0.4)
    ax.tick_params(axis="y", length=0)
    percent_axis(ax)


def model_selection(base, best, ga_f1, team_f1, out):
    old = float(best.loc["Original PSO", "macro_f1"])
    joint = float(best.loc["Joint PSO", "macro_f1"])
    xgb = float(base.loc["XGBoost", "macro_f1"])
    baseline = sorted(
        [(str(name), float(row.macro_f1)) for name, row in base.iterrows()],
        key=lambda x: x[1], reverse=True
    )
    best_baseline = baseline[0][0]
    stages = [
        ("Full XGBoost", xgb),
        ("GA + XGBoost", ga_f1),
        ("Team PSO (saved)", team_f1),
        ("Original PSO (refit)", old),
        ("Joint PSO (refit)", joint),
    ]
    values = [x[1] for x in baseline + stages]
    low = max(0, np.floor(min(values) * 20) / 20 - 0.01)
    high = min(1.08, np.ceil(max(values) * 20) / 20 + 0.025)

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6.2))
    fig.subplots_adjust(left=.17, right=.94, bottom=.17, top=.75, wspace=.67)
    heading(fig, "From baseline models to Joint PSO",
            "Five-class validation | matched main library versions | Macro-F1")
    panel(a, "Baseline model comparison", "Validation Macro-F1")
    dot_ranking(a, baseline, best_baseline, (low, high))
    panel(b, "XGBoost optimization", "Validation Macro-F1")
    dot_ranking(b, stages, "Joint PSO (refit)", (low, high))
    delta = 100 * (joint - old)
    fig.text(.055, .055,
             f"Joint vs Original PSO: {delta:+.2f} percentage points. "
             "Saved team score is a reference; the two refits share the search budget.",
             fontsize=10, color=MUTED)
    save(fig, out, "01_model_selection.png")


def pso_effect(trials, best, out):
    names = ["Original PSO", "Joint PSO"]
    colors = [LAVENDER, PINK]
    classes = ["DoS", "Exploits", "Fuzzers", "Generic", "Normal"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6.25))
    fig.subplots_adjust(left=.09, right=.95, bottom=.17, top=.75, wspace=.40)
    heading(fig, "What Joint PSO changed",
            "Same validation split, selected features and PSO evaluation budget | single search seed")
    panel(a, "Convergence", "Objective evaluations", "Best-so-far Macro-F1")
    counts = []
    for label, color in zip(names, colors):
        scores = trials.loc[trials.experiment.eq(label), "macro_f1"].to_numpy(dtype=float)
        if len(scores) == 0:
            raise ValueError(f"Missing evaluations for {label}")
        counts.append(len(scores))
        x = np.arange(1, len(scores) + 1)
        a.step(x, np.maximum.accumulate(scores), where="post", color=color,
               lw=2.5, label=f"{label} ({len(scores)} evals)")
    percent_axis(a, "y")
    a.legend(loc="lower right", fontsize=9)

    panel(b, "Recall by class", "Validation recall")
    y = np.arange(len(classes))[::-1]
    for yi, name in zip(y, classes):
        original = float(best.loc[names[0], f"recall_{name}"])
        joint = float(best.loc[names[1], f"recall_{name}"])
        b.hlines(yi, min(original, joint), max(original, joint),
                 color=PINK if name == "DoS" else "#C9C1D2",
                 lw=3 if name == "DoS" else 2)
        b.scatter(original, yi, color=LAVENDER, s=65, zorder=3,
                  edgecolor=BG, linewidth=.7, label=names[0] if name == "DoS" else None)
        b.scatter(joint, yi, color=PINK, s=65, zorder=3,
                  marker="D", edgecolor=BG, linewidth=.7, label=names[1] if name == "DoS" else None)
        if name == "DoS":
            b.annotate(f"{100*original:.1f}% → {100*joint:.1f}%",
                       (max(original,joint), yi), xytext=(9, 0),
                       textcoords="offset points", va="center",
                       fontsize=10, color=PINK, fontweight="bold")
    b.set_yticks(y, classes)
    b.set_xlim(0, 1.04)
    b.set_ylim(-.63, len(classes)-.35)
    b.tick_params(axis="y", length=0)
    b.grid(axis="y", visible=False)
    percent_axis(b)
    b.legend(loc="lower left", fontsize=9)
    d = 100 * (float(best.loc["Joint PSO", "recall_DoS"]) -
               float(best.loc["Original PSO", "recall_DoS"]))
    budget = "Matched" if counts[0] == counts[1] else "Unequal"
    fig.text(.055, .055,
             f"DoS recall: {d:+.2f} pp | {budget} objective-evaluation counts: {counts[0]} vs {counts[1]}. "
             "Search stability across seeds is not yet established.",
             fontsize=10, color=MUTED)
    save(fig, out, "02_joint_pso_effect.png")


def ablation_curve(ax, frame, x, title, anchor, note):
    frame = frame.sort_values(x)
    xx = frame[x].to_numpy(dtype=float)
    yy = frame.macro_f1.to_numpy(dtype=float)
    i = int(np.argmax(yy))
    ax.plot(xx, yy, marker="o", color=LAVENDER, lw=2, markersize=5, zorder=2)
    ax.axhline(anchor, color=MUTED, lw=1.2, linestyle="--", alpha=.85,
               label="Unchanged reference")
    ax.scatter(xx[i], yy[i], color=PINK, s=90, zorder=4, edgecolor=BG)
    ax.annotate(f"Best: {100*yy[i]:.2f}%", (xx[i], yy[i]),
                xytext=(6, 10), textcoords="offset points", fontsize=9,
                color=PINK, fontweight="bold")
    panel(ax, title, note, "Macro-F1")
    percent_axis(ax, "y")


def ablations(weighted, decision, dos, out):
    ref_w = float(weighted.loc[np.isclose(weighted.alpha, 0), "macro_f1"].iloc[0])
    ref_j = float(decision.loc[np.isclose(decision.beta, 1), "macro_f1"].iloc[0])
    ref_d = float(dos.loc[np.isclose(dos.beta, 1), "macro_f1"].iloc[0])
    scores = pd.concat([weighted.macro_f1, decision.macro_f1, dos.macro_f1])
    lo = float(scores.min()) - .008
    hi = float(scores.max()) + .012
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))
    fig.subplots_adjust(left=.10, right=.95, bottom=.10, top=.77,
                        hspace=.65, wspace=.29)
    heading(fig, "Ablation studies: what we kept and what we rejected",
            "Fixed model settings within each experiment | all selections made on validation")
    ablation_curve(axes[0,0], weighted, "alpha", "Class weighting alone",
                   ref_w, "Alpha (training weights)")
    ablation_curve(axes[0,1], decision, "beta", "Decision multiplier",
                   ref_j, "Beta (post-training)")
    ablation_curve(axes[1,0], dos, "beta", "DoS-specific weight adjustment",
                   ref_d, "Beta (training weights)")
    for ax in (axes[0,0], axes[0,1], axes[1,0]):
        ax.set_ylim(lo, hi)
    axes[0,0].legend(loc="lower right", fontsize=8.5)

    ax = axes[1,1]
    panel(ax, "DoS precision–recall trade-off", "DoS recall", "DoS precision")
    for frame, label, color, marker in [
        (decision, "Decision multiplier", LAVENDER, "o"),
        (dos, "Training weight", TEAL, "^"),
    ]:
        frame = frame.sort_values("beta")
        ax.plot(frame.DoS_recall, frame.DoS_precision, color=color,
                marker=marker, lw=1.7, ms=5, label=label)
        last = frame.iloc[-1]
        ax.annotate(f"β={last.beta:g}", (last.DoS_recall, last.DoS_precision),
                    xytext=(-5, -12), textcoords="offset points", ha="right", fontsize=8, color=color)
    fixed = decision.loc[np.isclose(decision.beta, 1)].iloc[0]
    ax.scatter(fixed.DoS_recall, fixed.DoS_precision, color=PINK, s=105,
               zorder=4, label="Joint PSO, unchanged")
    ax.margins(x=.10, y=.13)
    ax.legend(fontsize=8.3, loc="upper right")
    percent_axis(ax, "x")
    percent_axis(ax, "y")
    fig.text(.055, .028,
             "Dashed lines show the relevant unchanged reference scores. "
             "Higher recall alone is not sufficient if precision and overall Macro-F1 fall.",
             fontsize=9.6, color=MUTED)
    save(fig, out, "03_ablation_tradeoffs.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root (defaults to parent of src).")
    parser.add_argument("--ga-f1", type=float, required=True,
                        help="Verified five-class GA validation Macro-F1 from the same environment.")
    args = parser.parse_args()
    if not 0 <= args.ga_f1 <= 1:
        parser.error("--ga-f1 must be a proportion between 0 and 1")

    results = args.root.resolve() / "results"
    exp = results / "experiments_5class"
    out = exp / "discussion_plots"
    base = read_csv(results / "baseline_comparison.csv", ["model", "macro_f1"])
    if "feature_set" in base:
        base = base.loc[base.feature_set.eq("full")]
    base = base.drop_duplicates("model", keep="last").set_index("model")
    required_models = {"XGBoost", "Logistic Regression", "Random Forest", "MLP"}
    if not required_models.issubset(base.index):
        raise ValueError("Baseline comparison must contain the four full-feature classifiers.")
    base = base.loc[["Logistic Regression", "Random Forest", "XGBoost", "MLP"]]

    best = read_csv(exp / "joint_pso_best_runs.csv",
                    ["experiment", "macro_f1"] + [
                        f"recall_{c}" for c in ["DoS","Exploits","Fuzzers","Generic","Normal"]
                    ]).set_index("experiment")
    trials = read_csv(exp / "joint_pso_experiment.csv", ["experiment", "macro_f1"])
    names = ["Original PSO", "Joint PSO"]
    if set(best.index) != set(names) or best.index.duplicated().any():
        raise ValueError("Expected one best-run row for each PSO method.")
    for name in names:
        recorded = trials.loc[trials.experiment.eq(name), "macro_f1"]
        if recorded.empty or not np.isclose(recorded.max(), best.loc[name, "macro_f1"], atol=1e-6):
            raise ValueError(f"Best-run and evaluation history mismatch for {name}")

    with (results / "pso_xgb_best_params.json").open(encoding="utf-8") as f:
        team_f1 = float(json.load(f)["val_macro_f1"])

    weighted = read_csv(exp / "weighted_xgb_validation.csv", ["alpha", "macro_f1"])
    decision = read_csv(exp / "decision_multiplier_validation.csv",
                        ["beta", "macro_f1", "DoS_precision", "DoS_recall"])
    dos = read_csv(exp / "dos_weight_validation.csv",
                   ["beta", "macro_f1", "DoS_precision", "DoS_recall"])
    for table, x, ref in [(weighted, "alpha", 0), (decision, "beta", 1), (dos, "beta", 1)]:
        if not np.isclose(table[x], ref).any():
            raise ValueError(f"Missing reference {x}={ref}")
    for table in [decision, dos]:
        score = float(table.loc[np.isclose(table.beta, 1), "macro_f1"].iloc[0])
        if not np.isclose(score, best.loc["Joint PSO", "macro_f1"], atol=1e-6):
            raise ValueError("Ablation unchanged reference does not reproduce Joint PSO.")

    setup()
    out.mkdir(parents=True, exist_ok=True)
    model_selection(base, best, args.ga_f1, team_f1, out)
    pso_effect(trials, best, out)
    ablations(weighted, decision, dos, out)
    print("Done. No model, dataset, source CSV, or team plot was changed.")


if __name__ == "__main__":
    main()
