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

pre = m5_common.load_preprocessor()
train = m5_common.read_split("train")
val = m5_common.read_split("val")

X_train, y_train = m5_common.make_xy(train, pre)
X_val, y_val = m5_common.make_xy(val, pre)

class_names = m5_common.get_class_names(y_train)
# تعديل: أرقام الفئات للتدريب
y_train_index = m5_common.to_indices(y_train, class_names)
n_classes = len(class_names)
print("train", X_train.shape, "classes", n_classes)
print(class_names)
print("val", X_val.shape)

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
            "settings": {"lr": lr, "batch_size": batch_size, "n_epochs": 20, "seed": config.SEED},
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
    print("training", exp["name"])
    model = exp["function"](X_train, y_train_index, n_classes, **exp["settings"])
    pred_val = optimizers.predict(model["w"], X_val, class_names)
    evaluate(y_val, pred_val, exp["name"], "val")
    models[exp["name"]] = model
    rows.append({
        "method": exp["name"],
        "family": exp["family"],
        "iterations": exp["iterations"],
        "final_train_loss": float(model["losses"][-1]),
        "time_sec": model["time"],
        "val_accuracy": accuracy_score(y_val, pred_val),
        "val_macro_f1": f1_score(y_val, pred_val, average="macro", zero_division=0),
        "selected_on_val": False,
    })

table = pd.DataFrame(rows)

best_names = []
for family in ["GD", "SGD", "Newton"]:
    part = table[table["family"] == family]
    best_row = part.loc[part["val_macro_f1"].idxmax()]
    best_names.append(best_row["method"])
    table.loc[table["method"] == best_row["method"], "selected_on_val"] = True

print(table[["method", "final_train_loss", "time_sec", "val_accuracy", "val_macro_f1", "selected_on_val"]])
print("selected on val:", best_names)

for set_name, path in m5_common.eval_sets().items():
    df = pd.read_parquet(path)
    X_set, y_set = m5_common.make_xy(df, pre)
    for name in best_names:
        pred = optimizers.predict(models[name]["w"], X_set, class_names)
        evaluate(y_set, pred, name, set_name)
    print("evaluated", set_name, X_set.shape)

m5_common.RESULTS_DIR.mkdir(exist_ok=True)

table = table.drop(columns=["family"])
table.to_csv(m5_common.RESULTS_DIR / "optimizer_comparison_real.csv", index=False)

plt.figure(figsize=(8, 5))
for name in best_names:
    curve = models[name]["losses"]
    plt.plot(range(1, len(curve) + 1), curve, label=name)
plt.xlabel("iteration / epoch")
plt.ylabel("train loss (softmax cross-entropy)")
plt.yscale("log")
plt.legend()
plt.tight_layout()
plt.savefig(m5_common.RESULTS_DIR / "loss_curves_real.png", dpi=150)
plt.close()

print("done")