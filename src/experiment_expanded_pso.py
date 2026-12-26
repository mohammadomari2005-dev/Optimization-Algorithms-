import time
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

import xgb_common as xc
from pso import pso


# Load the official data
train = xc.read_split("train")
val = xc.read_split("val")

features = pd.read_csv(
    xc.RESULTS / "ga_weighting"
    / "weighted" / "ga_best_features.csv"
)["feature"].tolist()

print("Selected features:", features)
print("Number of features:", len(features))

pre = xc.build_pre(features)

X_train = pre.fit_transform(train[features])
X_val = pre.transform(val[features])

y_train = train[xc.LABEL]
y_val = val[xc.LABEL]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y_train)

counts = y_train.value_counts()

results = []


def objective(x, weighted):

    params = xc.decode(x[:6])
    
    params.update({
    "gamma": round(float(x[7]), 4),
    "reg_alpha": round(float(x[8]), 4),
    "reg_lambda": round(float(x[9]), 4)
})

    alpha = round(float(x[6]), 3) if weighted else 0.0

    model = xc.make_xgb(params)

    start = time.perf_counter()

    if alpha == 0:
        model.fit(X_train, y_encoded)
    else:
        class_weights = (
            len(y_train) / (len(counts) * counts)
        ) ** alpha

        weights = y_train.map(
            class_weights
        ).to_numpy(dtype=float)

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

    results.append({
        "experiment": "Joint PSO" if weighted else "Original PSO",
        **params,
        "alpha": alpha,
        "macro_f1": f1,
        "accuracy": accuracy_score(y_val, pred),
        "training_time_s": training_time
    })

    print(
        f"Alpha={alpha:.3f} | F1={f1:.4f}",
        flush=True
    )

    return 1 - f1


# Same computational budget for both experiments
for weighted in [True]:

    lower = np.concatenate([
        xc.LOWER, [0.0, 0.0, 0.0, 0.1]
    ])

    upper = np.concatenate([
        xc.UPPER, [1.0, 5.0, 5.0, 10.0]
    ])

    print("\nExperiment: Expanded Joint PSO")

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

df.to_csv(
    xc.RESULTS / "expanded_pso_experiment.csv",
    index=False
)

best = df.loc[
    df.groupby("experiment")["macro_f1"].idxmax()
]

print("\nBest Results:")
print(best.to_string(index=False))
