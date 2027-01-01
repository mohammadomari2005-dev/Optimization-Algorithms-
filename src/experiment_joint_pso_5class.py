import time
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, recall_score

import xgb_common as xc
from pso import pso


# Load the official data
train = xc.read_split("train")
val = xc.read_split("val")

features = xc.SELECTED_FEATURES

pre = xc.build_pre(features)

X_train = pre.fit_transform(train[features])
X_val = pre.transform(val[features])

y_train = train[xc.LABEL]
y_val = val[xc.LABEL]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y_train)

counts = y_train.value_counts()
assert len(counts) == 5, "Expected 5 classes"

print("Class distribution:")
print(counts)

print("Selected features:", len(features))
print(features)

results = []


def objective(x, weighted):
    params = xc.decode(x[:6])
    alpha = round(float(x[6]), 3) if weighted else 0.0

    model = xc.make_xgb(params)

    start = time.perf_counter()

    if alpha == 0:
        model.fit(X_train, y_encoded)
    else:
        class_weights = (
            len(y_train) / (len(counts) * counts)
        ) ** alpha

        weights = y_train.map(class_weights).to_numpy(dtype=float)
        weights /= weights.mean()

        model.fit(
            X_train,
            y_encoded,
            sample_weight=weights
        )

    training_time = time.perf_counter() - start

    pred = encoder.inverse_transform(
        model.predict(X_val).astype(int)
    )

    f1 = f1_score(
        y_val,
        pred,
        average="macro",
        zero_division=0
    )

    row = {
        "experiment": "Joint PSO" if weighted else "Original PSO",
        **params,
        "alpha": alpha,
        "macro_f1": f1,
        "accuracy": accuracy_score(y_val, pred),
        "training_time_s": training_time
    }

    recalls = recall_score(
        y_val,
        pred,
        labels=encoder.classes_,
        average=None,
        zero_division=0
    )

    for name, value in zip(encoder.classes_, recalls):
        row[f"recall_{name}"] = value

    results.append(row)

    print(
        f"Alpha={alpha:.3f} | F1={f1:.4f}",
        flush=True
    )

    return 1 - f1


# Same computational budget for both experiments
for weighted in [False, True]:

    lower = (
        np.append(xc.LOWER, 0.0)
        if weighted else xc.LOWER
    )

    upper = (
        np.append(xc.UPPER, 1.0)
        if weighted else xc.UPPER
    )

    print("\nExperiment:",
          "Joint PSO" if weighted else "Original PSO")

    result = pso(
        lambda x: objective(x, weighted),
        lower,
        upper,
        n_particles=10,
        n_iter=15,
        seed=42
    )

    print("Best Macro F1:", 1 - result["best_score"])


df = pd.DataFrame(results)

output_dir = xc.RESULTS / "experiments_5class"
output_dir.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output_dir / "joint_pso_experiment.csv",
    index=False
)

best = df.loc[
    df.groupby("experiment")["macro_f1"].idxmax()
]

best.to_csv(
    output_dir / "joint_pso_best_runs.csv",
    index=False
)

print("\nBest Results:")
print(best.to_string(index=False))