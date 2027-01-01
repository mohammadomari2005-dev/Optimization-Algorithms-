import json
import time
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, recall_score

import xgb_common as xc


# Load official train and validation splits
train = xc.read_split("train")
val = xc.read_split("val")

features = xc.SELECTED_FEATURES

# Load optimized XGBoost parameters
with open(xc.RESULTS / "pso_xgb_best_params.json") as f:
    params = json.load(f)["params"]

# Preprocessing: train only
pre = xc.build_pre(features)
X_train = pre.fit_transform(train[features])
X_val = pre.transform(val[features])

y_train = train[xc.LABEL]
y_val = val[xc.LABEL]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y_train)

counts = y_train.value_counts()
n_classes = len(counts)
assert n_classes == 5, "Expected exactly 5 training classes"

print("Training class distribution:")
print(counts)

print("\nSelected features:", len(features))
print(features)

print("\nXGBoost parameters:")
print(params)

results = []

for alpha in [0, 0.15, 0.30, 0.45, 0.60, 0.75, 1.0]:

    print(f"\nTesting alpha = {alpha}")

    class_weights = (
        len(y_train) / (n_classes * counts)
    ) ** alpha

    weights = y_train.map(class_weights).to_numpy()

    # Keep average sample weight equal to 1
    weights = weights / weights.mean()

    model = xc.make_xgb(params)

    start = time.perf_counter()

    if alpha == 0:
        model.fit(X_train, y_encoded)
    else:
        model.fit(
            X_train,
            y_encoded,
            sample_weight=weights
        )

    training_time = time.perf_counter() - start

    pred = encoder.inverse_transform(
        model.predict(X_val).astype(int)
    )

    accuracy = accuracy_score(y_val, pred)

    f1 = f1_score(
        y_val, pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_val, pred,
        average=None,
        labels=encoder.classes_,
        zero_division=0
    )

    row = {
        "alpha": alpha,
        "accuracy": accuracy,
        "macro_f1": f1,
        "training_time_s": training_time
    }

    for name, value in zip(encoder.classes_, recall):
        row[f"recall_{name}"] = value

    results.append(row)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {f1:.4f}")

df = pd.DataFrame(results)

output_dir = xc.RESULTS / "experiments_5class"
output_dir.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output_dir / "weighted_xgb_validation.csv",
    index=False
)

print("\nComparison:")

print(df[
    ["alpha", "accuracy", "macro_f1", "training_time_s"]
].sort_values("macro_f1", ascending=False).to_string(index=False))
