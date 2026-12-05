"""Tasks 9-10: tune XGBoost hyperparameters with PSO.

Objective = 1 - macro-F1 on the validation set.
Uses the GA-selected features. Never touches test or scenario data.

Run from anywhere:  python src/tune_xgb_pso.py         (full run)
                    python src/tune_xgb_pso.py quick   (fast check, saves to results/quick/)
"""
import json
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import f1_score

import xgb_common as xc   # first: it puts the project folder on the path
import config
from pso import pso

N_PARTICLES, N_ITER = 10, 15          # 10 * (15 + 1) = 160 model trainings
OUT = xc.RESULTS
if len(sys.argv) > 1 and sys.argv[1] == "quick":
    N_PARTICLES, N_ITER = 4, 2
    OUT = xc.RESULTS / "quick"

train = xc.read_split("train")
val = xc.read_split("val")
features = xc.SELECTED_FEATURES
print(len(features), "GA features:", features)

# preprocessing and labels fitted on train only, done once
pre = xc.build_pre(features).fit(train[features])
X_train, X_val = pre.transform(train[features]), pre.transform(val[features])
encoder = xc.LabelEncoder().fit(train[xc.LABEL])
y_train = encoder.transform(train[xc.LABEL])
y_val = val[xc.LABEL].to_numpy()

evaluations = []
cache = {}


def objective(x):
    params = xc.decode(x)
    key = tuple(params.values())
    if key not in cache:                      # same settings: reuse the score
        start = time.perf_counter()
        model = xc.make_xgb(params).fit(X_train, y_train)
        pred = encoder.inverse_transform(model.predict(X_val))
        f1 = f1_score(y_val, pred, average="macro", zero_division=0)
        cache[key] = 1 - f1
        evaluations.append({**params, "val_macro_f1": f1,
                            "train_seconds": time.perf_counter() - start})
    return cache[key]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    result = pso(objective, xc.LOWER, xc.UPPER, n_particles=N_PARTICLES,
                 n_iter=N_ITER, seed=config.SEED)
    best = xc.decode(result["best_x"])
    best_f1 = 1 - result["best_score"]
    print("\nbest hyperparameters:", best)
    print(f"best val macro-F1: {best_f1:.4f} | unique trainings: {len(cache)} "
          f"| time: {result['time'] / 60:.1f} min")

    pd.DataFrame(result["history"]).to_csv(OUT / "pso_xgb_history.csv", index=False)
    pd.DataFrame(evaluations).to_csv(OUT / "pso_xgb_evaluations.csv", index=False)
    with open(OUT / "xgb_best_params.json", "w") as f:
        json.dump({"params": best, "val_macro_f1": best_f1, "features": features,
                   "pso": {"particles": N_PARTICLES, "iterations": N_ITER,
                           "w": 0.7, "c1": 1.5, "c2": 1.5, "seed": config.SEED},
                   "search_space": {n: [lo, hi] for n, lo, hi, _ in xc.SEARCH_SPACE},
                   "seconds": result["time"]}, f, indent=2)

    hist = pd.DataFrame(result["history"])
    plt.figure(figsize=(8, 5))
    plt.plot(hist["iteration"], 1 - hist["best_score"], marker="o", label="best so far")
    plt.plot(hist["iteration"], 1 - hist["mean_score"], marker=".", alpha=0.6, label="swarm mean")
    plt.xlabel("PSO iteration")
    plt.ylabel("validation macro-F1")
    plt.title("PSO tuning of XGBoost (GA features)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "pso_xgb_convergence.png", dpi=150)
    plt.close()

    if OUT == xc.RESULTS:   # only the full run saves the final model
        bundle = xc.train_bundle(train, features, best)
        xc.MODELS.mkdir(exist_ok=True)
        joblib.dump(bundle, xc.MODELS / "xgb_optimized.joblib")
        print("saved models/xgb_optimized.joblib")
