import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import shap
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

try:
    from config import SEED
except Exception:
    SEED = 42

os.makedirs("results", exist_ok=True)

# ---- synthetic data (replace with the official splits after Nov 23) ----
n_features = 20
X, y = make_classification(n_samples=5000, n_features=n_features,
                           n_informative=10, random_state=SEED)
cols = [f"f{i}" for i in range(n_features)]
X = pd.DataFrame(X, columns=cols)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=SEED)

# ---- temporary model ----
rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=SEED, n_jobs=-1)
rf.fit(X_tr, y_tr)


def shap_for_class1(explainer, data):
    """Return an (n_samples x n_features) array of SHAP values for the
    probability of class 1. Handles old (list) and new (3D array) shap."""
    sv = explainer.shap_values(data)
    if isinstance(sv, list):         
        return sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                 
        return sv[:, :, 1]
    return sv


explainer = shap.TreeExplainer(rf)#إنشاء أداة تفسير للنموذج 

# ---- prototype SHAP table: one row per record, one column per feature + label ----
sample = X_te.iloc[:1000]
sv = shap_for_class1(explainer, sample)
shap_table = pd.DataFrame(sv, columns=[f"shap_{c}" for c in cols], index=sample.index)
shap_table["original_label"] = y_te[:1000]
shap_table.to_csv("results/shap_prototype.csv", index=False)
print(shap_table.head())

# ---- timing: seconds per 1,000 records ----
timings = []
for n in [1000, 2000, 5000]:
    data = X.iloc[:n]
    t0 = time.perf_counter()
    shap_for_class1(explainer, data)
    elapsed = time.perf_counter() - t0
    timings.append({"n_records": n, "seconds": elapsed,
                    "seconds_per_1000": elapsed / (n / 1000)})
timing_df = pd.DataFrame(timings)
timing_df.to_csv("results/shap_timing.csv", index=False)
print(timing_df.to_string(index=False))