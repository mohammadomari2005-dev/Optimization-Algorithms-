"""How the GA settings affect feature selection.

One setting is changed at a time; the others stay at the original values
(population 20, crossover 0.8, mutation 0.05). Every run tries the same number
of feature subsets, so no setting gets extra chances. The setting with the
highest mean fitness on validation is saved for ga_run.py. Test data is not used.

Run:  python src/ga_experiments.py         (21 runs; finished runs are kept if it stops)
      python src/ga_experiments.py quick   (fast check, saves to results/quick/)

Outputs in results/: ga_experiments_runs.csv, ga_experiments_summary.csv,
                     ga_experiments.png, ga_best_settings.json
"""
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ga_run import run_ga, RESULTS, SEEDS, BUDGET, N   # "quick" is handled there
from ga_feature_selection import evaluate_subset

ORIGINAL = {"pop_size": 20, "crossover": 0.8, "mutation": 0.05}
CHANGES = {"mutation": [0.01, 0.10], "crossover": [0.6, 0.95], "pop_size": [10, 40]}
TITLES = {"mutation": "Mutation rate", "crossover": "Crossover rate", "pop_size": "Population size"}

experiments = {"original": ORIGINAL}
for name, values in CHANGES.items():
    for v in values:
        experiments[f"{name} = {v}"] = {**ORIGINAL, name: v}


def load_runs(path):
    return pd.read_csv(path).to_dict("records") if path.exists() else []


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    runs_path = RESULTS / "ga_experiments_runs.csv"
    rows = load_runs(runs_path)
    done = {(r["experiment"], r["seed"]) for r in rows}

    for name, setting in experiments.items():
        for seed in SEEDS:
            if (name, seed) in done:
                print(f"already done: {name}, seed {seed}")
                continue
            start = time.time()
            best, (f1, fitness), _ = run_ga(seed, **setting, budget=BUDGET)
            rows.append({"experiment": name, **setting, "seed": seed, "fitness": fitness,
                         "macro_f1_val": f1, "n_features": int(sum(best)),
                         "minutes": (time.time() - start) / 60})
            pd.DataFrame(rows).to_csv(runs_path, index=False)   # saved after every run
            print(f"--> {name}, seed {seed}: fitness={fitness:.4f}, F1={f1:.4f}\n", flush=True)

    runs = pd.DataFrame(rows)
    summary = (runs.groupby(["experiment", "pop_size", "crossover", "mutation"], sort=False)
               .agg(runs=("seed", "count"), fitness_mean=("fitness", "mean"),
                    fitness_std=("fitness", "std"), f1_mean=("macro_f1_val", "mean"),
                    features_mean=("n_features", "mean")).reset_index())

    f1_all, fit_all = evaluate_subset(np.ones(N, dtype=int))    # no feature selection
    top = summary.sort_values("fitness_mean", ascending=False).iloc[0]
    settings = {"pop_size": int(top["pop_size"]), "crossover": float(top["crossover"]),
                "mutation": float(top["mutation"])}
    (RESULTS / "ga_best_settings.json").write_text(json.dumps(settings), encoding="utf-8")

    none = pd.DataFrame([{"experiment": "no GA (all features)", "runs": 1, "fitness_mean": fit_all,
                          "f1_mean": f1_all, "features_mean": N}])
    table = pd.concat([summary, none], ignore_index=True)
    table.to_csv(RESULTS / "ga_experiments_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, key in zip(axes, CHANGES):
        others = [k for k in ORIGINAL if k != key]
        part = summary[(summary[others] == pd.Series(ORIGINAL)[others]).all(axis=1)].sort_values(key)
        x = np.arange(len(part))
        ax.errorbar(x, part["fitness_mean"], yerr=part["fitness_std"].fillna(0),
                    marker="o", capsize=4, label="mean and std")
        for i, exp in enumerate(part["experiment"]):
            dots = runs[runs["experiment"] == exp]["fitness"]
            ax.scatter([i] * len(dots), dots, s=16, color="gray", zorder=3,
                       label="single runs" if i == 0 else None)
        ax.axhline(fit_all, color="k", ls="--", lw=1, label="all features, no GA")
        ax.set_xticks(x, [f"{v:g}" for v in part[key]])
        ax.set_xlabel(TITLES[key])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("fitness on validation")
    axes[0].legend(fontsize=8)
    fig.suptitle("GA settings, one changed at a time")
    fig.tight_layout()
    fig.savefig(RESULTS / "ga_experiments.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 180)
    print(table.round(4).to_string(index=False))
    print("\nbest settings, used by ga_run.py:", settings)
