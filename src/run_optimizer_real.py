import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score

import m5_common
import config
import optimizers

try:
    from evaluate import evaluate
except ImportError:
    from src.evaluate import evaluate


# ---------------------------------------------------------
# Use GA-selected features ONLY
# ---------------------------------------------------------
ga_file = m5_common.RESULTS_DIR / "ga_best_features.csv"
pre_file = m5_common.MODELS_DIR / "preprocessor_selected.joblib"

if not ga_file.exists():
    raise FileNotFoundError(
        f"{ga_file} not found. Run the GA feature-selection task first."
    )
if not pre_file.exists():
    raise FileNotFoundError(
        f"{pre_file} not found. Run src/build_selected_dataset.py first."
    )

selected_features = (
    pd.read_csv(ga_file)["feature"].dropna().astype(str).tolist()
)
if not selected_features:
    raise ValueError("ga_best_features.csv contains no selected features.")

pre = __import__("joblib").load(pre_file)
train = m5_common.read_split("train")
val = m5_common.read_split("val")

missing = [c for c in selected_features if c not in train.columns]
if missing:
    raise ValueError(f"Selected features missing from training data: {missing}")


def transform_selected(df):
    missing_cols = [c for c in selected_features if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Selected features missing from evaluation data: {missing_cols}")
    X = pre.transform(df[selected_features])
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=float)
    y = df[m5_common.TARGET].astype(str).str.strip().to_numpy()
    return X, y


X_train, y_train = transform_selected(train)
X_val, y_val = transform_selected(val)

class_names = m5_common.get_class_names(y_train)
y_train_index = m5_common.to_indices(y_train, class_names)
n_classes = len(class_names)

print("GA selected raw features:", selected_features)
print("Number of GA raw features:", len(selected_features))
print("Training shape after preprocessing:", X_train.shape)
print("Validation shape after preprocessing:", X_val.shape)
print("Classes:", class_names)


# ---------------------------------------------------------
# Compare GD, SGD and Newton using the SAME GA features
# ---------------------------------------------------------
experiments = []

for lr in [0.001, 0.01, 0.1]:
    experiments.append({
        "name": f"GD_lr{lr}",
        "family": "GD",
        "function": optimizers.gradient_descent,
        "settings": {"lr": lr, "n_iter": 200},
        "iterations": 200,
    })

for lr in [0.01, 0.1]:
    for batch_size in [32, 128, 512]:
        experiments.append({
            "name": f"SGD_lr{lr}_bs{batch_size}",
            "family": "SGD",
            "function": optimizers.sgd,
            "settings": {
                "lr": lr,
                "batch_size": batch_size,
                "n_epochs": 20,
                "seed": config.SEED,
            },
            "iterations": 20,
        })

for damping in [1e-4, 1e-2]:
    experiments.append({
        "name": f"Newton_damp{damping}",
        "family": "Newton",
        "function": optimizers.newton,
        "settings": {"n_iter": 20, "damping": damping},
        "iterations": 20,
    })

rows = []
models = {}

for exp in experiments:
    print("Training GA_Selected:", exp["name"])
    model = exp["function"](
        X_train, y_train_index, n_classes, **exp["settings"]
    )
    pred_val = optimizers.predict(model["w"], X_val, class_names)

    model_name = f"GA_Selected_{exp['name']}"
    evaluate(y_val, pred_val, model_name, "val")
    models[exp["name"]] = model

    rows.append({
        "method": exp["name"],
        "family": exp["family"],
        "iterations": exp["iterations"],
        "n_raw_features": len(selected_features),
        "n_transformed_features": X_train.shape[1],
        "final_train_loss": float(model["losses"][-1]),
        "time_sec": model["time"],
        "val_accuracy": accuracy_score(y_val, pred_val),
        "val_macro_f1": f1_score(
            y_val, pred_val, average="macro", zero_division=0
        ),
        "selected_on_val": False,
    })

table = pd.DataFrame(rows)

# Select the best hyperparameter setting within each optimizer family
# using validation Macro-F1. The final test/scenario sets are not used here.
best_names = []
for family in ["GD", "SGD", "Newton"]:
    family_rows = table[table["family"] == family]
    best_row = family_rows.loc[family_rows["val_macro_f1"].idxmax()]
    best_names.append(best_row["method"])
    table.loc[table["method"] == best_row["method"], "selected_on_val"] = True

print("\nGA Selected validation results:")
print(table[[
    "method", "time_sec", "val_accuracy", "val_macro_f1", "selected_on_val"
]])
print("Best settings selected on validation:", best_names)


# Evaluate the best setting from each optimizer family on all held-out sets
for set_name, path in m5_common.eval_sets().items():
    df = pd.read_parquet(path)
    X_set, y_set = transform_selected(df)
    for name in best_names:
        pred = optimizers.predict(models[name]["w"], X_set, class_names)
        evaluate(y_set, pred, f"GA_Selected_{name}", set_name)
    print("Evaluated GA_Selected", set_name, X_set.shape)


# Save GA-only outputs (separate from the previous original-feature results)
m5_common.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
table.drop(columns=["family"]).to_csv(
    m5_common.RESULTS_DIR / "optimizer_comparison_ga_selected.csv",
    index=False,
)

plt.figure(figsize=(8, 5))
for name in best_names:
    curve = models[name]["losses"]
    plt.plot(range(1, len(curve) + 1), curve, label=name)
plt.xlabel("iteration / epoch")
plt.ylabel("train loss (softmax cross-entropy)")
plt.yscale("log")
plt.legend()
plt.tight_layout()
plt.savefig(
    m5_common.RESULTS_DIR / "loss_curves_ga_selected.png", dpi=150
)
plt.close()

print("\nDone. GA-selected-only outputs:")
print("results/optimizer_comparison_ga_selected.csv")
print("results/loss_curves_ga_selected.png")
