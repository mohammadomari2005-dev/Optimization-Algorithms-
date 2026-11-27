import time
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

import m5_common
import config

pre = m5_common.load_preprocessor()
train = m5_common.read_split("train")
val = m5_common.read_split("val")

X_train, y_train = m5_common.make_xy(train, pre)
X_val, y_val = m5_common.make_xy(val, pre)
names = m5_common.feature_names(pre, X_train.shape[1])

# تعديل: الـ Random Forest بيتدرب على الفئات (multi-class)
model = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=2, random_state=config.SEED)
model.fit(X_train, y_train)

pred_val = model.predict(X_val)
print("val macro-F1:", f1_score(y_val, pred_val, average="macro", zero_division=0))

explainer = shap.TreeExplainer(model)

sample_ids = np.random.default_rng(config.SEED).choice(len(X_val), size=1000, replace=False)
X_sample = X_val[sample_ids]
y_sample = y_val[sample_ids]

start = time.perf_counter()
shap_values = explainer.shap_values(X_sample, check_additivity=False)
print("shap 1000 records:", time.perf_counter() - start)

# تعديل: ناخد قيم SHAP للفئة اللي تنبأ فيها النموذج لكل سجل
predicted_index = np.argmax(model.predict_proba(X_sample), axis=1)
shap_matrix = m5_common.shap_of_predicted_class(shap_values, predicted_index)

table = pd.DataFrame(shap_matrix, columns=["shap_" + n for n in names])
table["original_label"] = y_sample
table["label_binary"] = m5_common.to_binary(y_sample)
# تعديل: عمود جديد للفئة اللي تنبأ فيها النموذج
table["predicted_class"] = model.classes_[predicted_index]

m5_common.RESULTS_DIR.mkdir(exist_ok=True)
table.to_csv(m5_common.RESULTS_DIR / "shap_prototype_real.csv", index=False)
print("saved", table.shape)

timing_rows = []
for n_records in [1000, 2000, 5000]:
    ids = np.random.default_rng(config.SEED).choice(len(X_val), size=n_records, replace=False)
    start = time.perf_counter()
    explainer.shap_values(X_val[ids], check_additivity=False)
    seconds = time.perf_counter() - start
    timing_rows.append({
        "n_records": n_records,
        "seconds": seconds,
        "seconds_per_1000": seconds / (n_records / 1000),
    })
    print(n_records, seconds)

pd.DataFrame(timing_rows).to_csv(m5_common.RESULTS_DIR / "shap_timing_real.csv", index=False)
print("done")