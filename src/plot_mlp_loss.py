import joblib
import matplotlib.pyplot as plt
from pathlib import Path
model = joblib.load("models/mlp.joblib")

loss = model.loss_curve_
epochs = range(1, len(loss) + 1)

plots_dir = Path("results/plots")
plots_dir.mkdir(parents=True, exist_ok=True)

#Pastel color palette
BACKGROUND = "#FDF2F8"
LAVENDER = "#C084FC"
PINK = "#EC4899"
PLUM = "#701A75"
GRID = "#E9D5FF"

fig, ax=plt.subplots(figsize=(11, 6))

fig.patch.set_facecolor(BACKGROUND)
ax.set_facecolor(BACKGROUND)

# Loss curve
ax.plot(
    epochs,
    loss,
    color=LAVENDER,
    linewidth=3,
    label="Training Loss"
)
# Soft shaded area
ax.fill_between(
    epochs,
    loss,
    color=LAVENDER,
    alpha=0.15
)
# final epoch
ax.scatter(
    len(loss),
    loss[-1],
    color=PINK,
    edgecolor="white",
    linewidth=1.5,
    s=100,
    zorder=3,
    label="Final Epoch"
)
ax.set_title(
    "MLP | Training Loss Curve",
    fontsize=18,
    fontweight="bold",
    color=PLUM,
    pad=20
)

ax.set_xlabel("Epoch", fontsize=12, color=PLUM)
ax.set_ylabel("Training Loss", fontsize=12, color=PLUM)

ax.tick_params(colors=PLUM)

ax.grid(
    color=GRID,
    linestyle="--",
    alpha=0.8
)

ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(LAVENDER)
ax.spines["bottom"].set_color(LAVENDER)

ax.legend(
    facecolor="white",
    edgecolor=GRID,
    labelcolor=PLUM
)

fig.tight_layout()

fig.savefig(
    plots_dir/"mlp_loss_curve.png",
    dpi=300,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)

plt.close(fig)

print("Total Epochs:", model.n_iter_)
print("Initial Loss:", loss[0])
print("Final Loss:", loss[-1])
print("Best Loss:", min(loss))
print("Best Epoch:", loss.index(min(loss)) + 1)
print("Loss Reduction (%):",
      (loss[0] - loss[-1]) / loss[0] * 100)
print("Last 10 Epochs Loss:", loss[-10:])
print("Loss curve saved successfully")
