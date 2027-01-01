"""Random Forest tuned with the same PSO as XGBoost (Task 8 follow-up).

With default settings Random Forest and XGBoost were almost equal on validation,
but only XGBoost was tuned. Here Random Forest gets the same 12 GA features, the
same PSO (10 particles, 15 iterations, w=0.7, c1=c2=1.5) and the same objective
(1 - validation macro-F1), then it is tested on the old test set and every scenario.

Outputs (results/): pso_rf_best_params.json, pso_rf_history.csv, pso_rf_convergence.png,
rf_scenario_summary.csv, and rows "Random Forest default / optimized" in results.csv.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

import xgb_common as xc   # first: it puts the project folder on the path
from evaluate import evaluate
from pso import pso

SEARCH_SPACE = [   # name, lower, upper, PSO number -> value
    ("n_estimators", 50, 500, lambda v: int(round(v))),
    ("max_depth", 5, 40, lambda v: int(round(v))),
    ("min_samples_leaf", 1, 10, lambda v: int(round(v))),
    ("max_features", 0.2, 1.0, lambda v: round(float(v), 3)),
]


def decode(x):
    return {name: fn(v) for (name, _, _, fn), v in zip(SEARCH_SPACE, x)}


def make_rf(params):
    return RandomForestClassifier(random_state=xc.config.SEED, n_jobs=-1, **params)


if __name__ == "__main__":
    train, val = xc.read_split("train"), xc.read_split("val")
    features = xc.SELECTED_FEATURES
    pre = xc.build_pre(features).fit(train[features])          # fitted on train only
    X_train, y_train = pre.transform(train[features]), train[xc.LABEL]
    X_val, y_val = pre.transform(val[features]), val[xc.LABEL]

    cache = {}

    def objective(x):
        params = decode(x)
        key = tuple(params.values())
        if key not in cache:                                    # same settings: reuse the score
            pred = make_rf(params).fit(X_train, y_train).predict(X_val)
            cache[key] = 1 - f1_score(y_val, pred, average="macro", zero_division=0)
        return cache[key]

    result = pso(objective, [lo for _, lo, _, _ in SEARCH_SPACE], [hi for _, _, hi, _ in SEARCH_SPACE],
                 n_particles=10, n_iter=15, seed=xc.config.SEED)
    best = decode(result["best_x"])
    print("best Random Forest settings:", best, "| val macro-F1:", round(1 - result["best_score"], 4))

    hist = pd.DataFrame(result["history"])
    hist.to_csv(xc.RESULTS / "pso_rf_history.csv", index=False)
    (xc.RESULTS / "pso_rf_best_params.json").write_text(json.dumps(
        {"params": best, "val_macro_f1": 1 - result["best_score"], "unique_trainings": len(cache),
         "search_space": {n: [lo, hi] for n, lo, hi, _ in SEARCH_SPACE}}, indent=2))
    plt.figure(figsize=(8, 5))
    plt.plot(hist["iteration"], 1 - hist["best_score"], marker="o", label="best so far")
    plt.plot(hist["iteration"], 1 - hist["mean_score"], marker=".", alpha=0.6, label="swarm mean")
    plt.xlabel("PSO iteration")
    plt.ylabel("validation macro-F1")
    plt.title("PSO tuning of Random Forest (GA features)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(xc.RESULTS / "pso_rf_convergence.png", dpi=150)
    plt.close()

    # default and tuned Random Forest, trained on train only, scored on every set
    models = {"Random Forest default": make_rf({"n_estimators": 50}).fit(X_train, y_train),
              "Random Forest optimized": make_rf(best).fit(X_train, y_train)}
    rare = xc.rare_classes(train[xc.LABEL])
    rows = []
    for set_name, path in {"val": xc.SPLITS / "val.parquet", **xc.eval_sets()}.items():
        df = pd.read_parquet(path)
        y = df[xc.LABEL].to_numpy()
        for name, model in models.items():
            row, _ = evaluate(y, model.predict(pre.transform(df[features])), name, set_name)
            rows.append(xc.summary_row(row, y, set_name, name, rare))
    table = pd.DataFrame(rows)
    table.to_csv(xc.RESULTS / "rf_scenario_summary.csv", index=False)
    print(table.pivot(index="scenario", columns="model", values="macro_f1").round(4).to_string())
