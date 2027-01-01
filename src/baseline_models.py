"""Task 8: four baseline models on all 41 features, compared on validation."""
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from evaluate import evaluate
from plot_baselines import plot_model_results

SEED = config.SEED

train = pd.read_parquet("data/splits/train.parquet")
val = pd.read_parquet("data/splits/val.parquet")
pre = joblib.load("models/preprocessor.joblib")      # fitted on train only
x_train, y_train = pre.transform(train), train["attack_cat"]
x_val, y_val = pre.transform(val), val["attack_cat"]


def save_baseline_results(model_name, row, training_time):
    comparison_file = Path("results/baseline_comparison.csv")
    comparison_file.parent.mkdir(parents=True, exist_ok=True)
    baseline_result = {
        "model": model_name,
        "feature_set": "full",
        "original_features": 41,
        "processed_features": x_train.shape[1],
        "accuracy": row["accuracy"],
        "precision": row["precision"],
        "recall": row["recall"],
        "macro_f1": row["macro_f1"],
        "training_time_s": training_time,
    }
    results = pd.DataFrame([baseline_result])
    if comparison_file.exists():
        results = pd.concat([pd.read_csv(comparison_file), results], ignore_index=True)
    results = results.drop_duplicates(subset=["model", "feature_set"], keep="last")
    results.to_csv(comparison_file, index=False)
    print(f"\nBaseline saved: {model_name}")


def train_and_evaluate(model, model_name, model_id):
    if isinstance(model, XGBClassifier):            # XGBoost needs numeric class labels
        encoder = LabelEncoder()
        y_train_encoded = encoder.fit_transform(y_train)
        start = time.perf_counter()
        model.fit(x_train, y_train_encoded)
        training_time = time.perf_counter() - start
        y_pred = encoder.inverse_transform(model.predict(x_val).astype(int))
        joblib.dump(encoder, f"models/{model_id}_encoder.joblib")
    else:
        start = time.perf_counter()
        model.fit(x_train, y_train)
        training_time = time.perf_counter() - start
        y_pred = model.predict(x_val)

    row, cm = evaluate(y_val, y_pred, model=model_name, scenario="baseline_full_features")
    joblib.dump(model, f"models/{model_id}.joblib")
    print(f"\n{model_name}: accuracy {row['accuracy']:.4f}, macro precision {row['precision']:.4f}, "
          f"macro recall {row['recall']:.4f}, macro-F1 {row['macro_f1']:.4f}, "
          f"training time {training_time:.1f} s")
    print("Confusion matrix:\n", cm)
    save_baseline_results(model_name, row, training_time)
    plot_model_results(y_val, y_pred, model_name, model_id)
    return row, cm, training_time


MODELS = {   # report name -> (file name in models/, model)
    "Logistic Regression": ("logistic_regression", LogisticRegression(
        max_iter=1000,
        random_state=SEED,
    )),
    "Random Forest": ("random_forest", RandomForestClassifier(
        n_estimators=50,
        random_state=SEED,
        n_jobs=-1,
    )),
    "XGBoost": ("xgboost", XGBClassifier(
        n_estimators=50,
        max_depth=6,
        learning_rate=0.1,
        objective="multi:softprob",
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
    )),
    "MLP": ("mlp", MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        batch_size=256,
        max_iter=100,
        random_state=SEED,
    )),
}

if __name__ == "__main__":
    results = {name: train_and_evaluate(model, name, model_id)
               for name, (model_id, model) in MODELS.items()}
