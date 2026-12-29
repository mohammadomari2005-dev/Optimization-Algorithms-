import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

RESULTS = Path(config.DATA_DIR).parent / "results"

hist = pd.read_csv(RESULTS / "ga_history.csv")
freq = pd.read_csv(RESULTS / "ga_feature_frequency.csv")

fig, axes = plt.subplots(1, 2, figsize=(14, 9))

# Plot 1: best fitness per generation, one line per seed
for seed, g in hist.groupby("seed"):
    axes[0].plot(g["generation"], g["best_fitness"], marker="o", markersize=3,
                 label=f"seed {seed}")
summary = pd.read_csv(RESULTS / "ga_experiments_summary.csv").set_index("experiment")
no_ga = summary.loc["no GA (all features)", "fitness_mean"]
axes[0].axhline(no_ga, color="gray", linestyle="--", label="all 41 features")
axes[0].set_xlabel("generation")
axes[0].set_ylabel("best fitness")
axes[0].set_title("GA progress")
axes[0].legend()

# Plot 2: how many runs (out of 3) selected each feature
freq = freq.sort_values("times_selected")
axes[1].barh(freq["feature"], freq["times_selected"])
axes[1].set_xlabel("times selected (out of 3 runs)")
axes[1].set_xticks([0, 1, 2, 3])
axes[1].set_title("Feature stability")

fig.tight_layout()
out = RESULTS / "ga_plots.png"
fig.savefig(out, dpi=150)
print("saved:", out)