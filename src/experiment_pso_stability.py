import time
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

import xgb_common as xc
from pso import pso

# Load train and validation only
train = xc.read_split("train")
val = xc.read_split("val")

features = pd.read_csv(
    xc.RESULTS / "ga_weighting"
    / "weighted" / "ga_best_features.csv"
)["feature"].tolist()

pre = xc.build_pre(features)

X_train = pre.fit_transform(train[features])
X_val = pre.transform(val[features])

y_train = train[xc.LABEL]
y_val = val[xc.LABEL]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y_train)

counts = y_train.value_counts()

OUT = xc.RESULTS / "pso_stability"
OUT.mkdir(parents=True, exist_ok=True)

best_rows = []

# Reuse completed seed 42 experiments
previous = {
    "Joint PSO": "weighted_ga_pso_experiment.csv",
    "Expanded PSO": "expanded_pso_experiment.csv"
}

for method, filename in previous.items():

    df = pd.read_csv(xc.RESULTS / filename)
    best = df.loc[df["macro_f1"].idxmax()].to_dict()

    best.update({"method": method, "seed": 42})
    best_rows.append(best)


# Run additional seeds
for expanded in [False, True]:

    method = "Expanded PSO" if expanded else "Joint PSO"

    if expanded:
        lower = np.concatenate([
            xc.LOWER, [0.0, 0.0, 0.0, 0.1]
        ])

        upper = np.concatenate([
            xc.UPPER, [1.0, 5.0, 5.0, 10.0]
        ])

    else:
        lower = np.append(xc.LOWER, 0.0)
        upper = np.append(xc.UPPER, 1.0)

    for seed in [43, 44]:

        print(f"\n{method} | Seed {seed}")

        trial_file = OUT / (
            f"{method.replace(' ', '_')}_{seed}.csv"
        )

        if trial_file.exists():

            df = pd.read_csv(trial_file)

        else:

            trials = []

            def objective(x):

                params = xc.decode(x[:6])
                alpha = round(float(x[6]), 3)

                if expanded:
                    params.update({
                        "gamma": round(float(x[7]), 4),
                        "reg_alpha": round(float(x[8]), 4),
                        "reg_lambda": round(float(x[9]), 4)
                    })

                model = xc.make_xgb(params)

                weights = (
                    len(y_train) / (len(counts) * counts)
                ) ** alpha

                weights = y_train.map(weights).to_numpy(
                    dtype=float
                )

                weights /= weights.mean()

                start = time.perf_counter()

                if alpha == 0:
                    model.fit(X_train, y_encoded)
                else:
                    model.fit(
                        X_train,
                        y_encoded,
                        sample_weight=weights
                    )

                training_time = (
                    time.perf_counter() - start
                )

                pred = encoder.inverse_transform(
                    model.predict(X_val).astype(int)
                )

                f1 = f1_score(
                    y_val, pred,
                    average="macro",
                    zero_division=0
                )

                trials.append({
                    "method": method,
                    "seed": seed,
                    **params,
                    "alpha": alpha,
                    "macro_f1": f1,
                    "accuracy": accuracy_score(y_val, pred),
                    "training_time_s": training_time
                })

                return 1 - f1

            pso(
                objective,
                lower,
                upper,
                n_particles=10,
                n_iter=15,
                seed=seed
            )

            df = pd.DataFrame(trials)
            df.to_csv(trial_file, index=False)

        best = df.loc[df["macro_f1"].idxmax()].to_dict()

        best_rows.append(best)

        pd.DataFrame(best_rows).to_csv(
            OUT / "best_runs.csv", index=False
        )

        print("Best Macro-F1:", best["macro_f1"])


# Stability summary
best_df = pd.DataFrame(best_rows)

summary = best_df.groupby("method").agg(
    mean_f1=("macro_f1", "mean"),
    std_f1=("macro_f1", "std"),
    best_f1=("macro_f1", "max"),
    worst_f1=("macro_f1", "min"),
    mean_accuracy=("accuracy", "mean"),
    mean_training_time=("training_time_s", "mean")
)

summary.to_csv(OUT / "stability_summary.csv")

print("\nBest Runs:")
print(best_df[[
    "method", "seed", "macro_f1",
    "accuracy", "training_time_s"
]].to_string(index=False))

print("\nStability Summary:")
print(summary.to_string())