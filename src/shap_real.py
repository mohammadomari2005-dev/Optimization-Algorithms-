import time
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

import m5_common
import config
from ga_feature_selection import build_pre

# Use only the features selected by the Genetic Algorithm.
features = pd.read_csv(m5_common.RESULTS_DIR / "ga_best_features.csv")["feature"].tolist()
train = m5_common.read_split("train")
val = m5_common.read_split("val")

pre = build_pre(features)
X_train = pre.fit_transform(train[features])
X_val = pre.transform(val[features])
y_train = train[m5_common.TARGET].astype(str).str.strip().to_numpy()
y_val = val[m5_common.TARGET].astype(str).str.strip().to_numpy()

names = [str(n) for n in pre.get_feature_names_out()]
print("GA selected raw features:", features)
print("Number of GA raw features:", len(features))
print("Training shape after preprocessing:", X_train.shape)
print("Validation shape after preprocessing:", X_val.shape)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    n_jobs=2,
    random_state=config.SEED
)
model.fit(X_train, y_train)

pred_val = model.predict(X_val)
print("GA-selected SHAP prototype val macro-F1:",
      f1_score(y_val, pred_val, average="macro", zero_division=0))

explainer = shap.TreeExplainer(model)
sample_ids = np.random.default_rng(config.SEED).choice(
    len(X_val), size=min(1000, len(X_val)), replace=False
)
X_sample = X_val[sample_ids]
y_sample = y_val[sample_ids]

start = time.perf_counter()
shap_values = explainer.shap_values(X_sample, check_additivity=False)
print("SHAP sample records:", len(sample_ids),
      "| seconds:", time.perf_counter() - start)

predicted_index = np.argmax(model.predict_proba(X_sample), axis=1)
shap_matrix = m5_common.shap_of_predicted_class(shap_values, predicted_index)

table = pd.DataFrame(shap_matrix, columns=["shap_" + n for n in names])
table["original_label"] = y_sample
table["label_binary"] = m5_common.to_binary(y_sample)
table["predicted_class"] = model.classes_[predicted_index]

m5_common.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(m5_common.RESULTS_DIR / "shap_prototype_ga_selected.csv", index=False)
print("saved SHAP prototype:", table.shape)

timing_rows = []
for n_records in [1000, 2000, 5000]:
    if n_records > len(X_val):
        print(f"Skipping timing sample {n_records}: validation has only {len(X_val)} rows.")
        continue
    ids = np.random.default_rng(config.SEED).choice(
        len(X_val), size=n_records, replace=False
    )
    start = time.perf_counter()
    explainer.shap_values(X_val[ids], check_additivity=False)
    seconds = time.perf_counter() - start
    timing_rows.append({
        "n_records": n_records,
        "seconds": seconds,
        "seconds_per_1000": seconds / (n_records / 1000),
    })
    print(n_records, seconds)

pd.DataFrame(timing_rows).to_csv(
    m5_common.RESULTS_DIR / "shap_timing_ga_selected.csv", index=False
)
print("done: SHAP prototype uses GA-selected features only")
