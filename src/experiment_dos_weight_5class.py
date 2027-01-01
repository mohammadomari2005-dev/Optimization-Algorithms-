import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

import xgb_common as xc

output_dir = xc.RESULTS / "experiments_5class"

best = pd.read_csv(
    output_dir / "joint_pso_best_runs.csv"
)

best = best.loc[best["experiment"] == "Joint PSO"].iloc[0]

params = {
    "n_estimators": int(best["n_estimators"]),
    "max_depth": int(best["max_depth"]),
    "learning_rate": float(best["learning_rate"]),
    "subsample": float(best["subsample"]),
    "colsample_bytree": float(best["colsample_bytree"]),
    "min_child_weight": float(best["min_child_weight"])
}

alpha = float(best["alpha"])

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

class_weights = (
    len(y_train) / (len(counts) * counts)
) ** alpha

weights = y_train.map(class_weights).to_numpy(dtype=float)
weights /= weights.mean()

dos_mask = y_train.eq("DoS").to_numpy()

results = []

for beta in [0.5, 0.75, 1, 1.25, 1.5, 2, 3]:

    adjusted_weights = weights.copy()

    adjusted_weights[dos_mask] *= beta

    adjusted_weights /= adjusted_weights.mean()

    model = xc.make_xgb(params)

    model.fit(
        X_train,
        y_encoded,
        sample_weight=adjusted_weights
    )

    pred = encoder.inverse_transform(
        model.predict(X_val).astype(int)
    )

    row = {
        "beta": beta,
        "accuracy": accuracy_score(y_val, pred),
        "macro_f1": f1_score(
            y_val, pred,
            average="macro",
            zero_division=0
        ),
        "DoS_precision": precision_score(
            y_val, pred,
            labels=["DoS"],
            average="macro",
            zero_division=0
        ),
        "DoS_recall": recall_score(
            y_val, pred,
            labels=["DoS"],
            average="macro",
            zero_division=0
        ),
        "DoS_f1": f1_score(
            y_val, pred,
            labels=["DoS"],
            average="macro",
            zero_division=0
        )
    }

    results.append(row)

    print(row, flush=True)

df = pd.DataFrame(results)

df.to_csv(
    output_dir / "dos_weight_validation.csv",
    index=False
)

print(df.sort_values(
    "macro_f1",
    ascending=False
).to_string(index=False))