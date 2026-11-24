
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.evaluate import evaluate
from src.optimizers import gradient_descent, sgd, newton, predict

try:
    from config import SEED          
except Exception:
    SEED = 42

os.makedirs("results", exist_ok=True)


X, y = make_classification(n_samples=5000, n_features=20, n_informative=10,
                           random_state=SEED)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=SEED)
scaler = StandardScaler().fit(X_tr)          # fit on train only
X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)

runs = []  

for lr in [0.001, 0.01, 0.1]:
    runs.append((f"GD_lr{lr}", gradient_descent(X_tr, y_tr, lr=lr, n_iter=200)))

for lr in [0.01, 0.1]:
    for bs in [32, 128, 512]:
        runs.append((f"SGD_lr{lr}_bs{bs}",
                     sgd(X_tr, y_tr, lr=lr, batch_size=bs, n_epochs=20, seed=SEED)))

for damping in [1e-4, 1e-2]:
    runs.append((f"Newton_damp{damping}", newton(X_tr, y_tr, n_iter=20, damping=damping)))

# evaluate + timing table 
rows = []
for name, res in runs:
    y_pred = predict(res["w"], X_te)
    row, _ = evaluate(y_te, y_pred, model=name, scenario="optimizer_test")
    rows.append({"method": name,
                 "iterations": len(res["losses"]),
                 "final_loss": res["losses"][-1],
                 "time_sec": res["time"],
                 "accuracy": row["accuracy"],
                 "macro_f1": row["macro_f1"]})
timing = pd.DataFrame(rows)
timing.to_csv("results/optimizer_timing.csv", index=False)
print(timing.to_string(index=False))

# ---- loss curves ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, prefix, xlabel in zip(axes, ["GD", "SGD", "Newton"],
                              ["iteration", "epoch", "iteration"]):
    for name, res in runs:
        if name.startswith(prefix):
            ax.plot(res["losses"], label=name)
    ax.set_title(prefix)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("loss")
    ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig("results/loss_curves.png", dpi=150)
print("saved results/optimizer_timing.csv and results/loss_curves.png")