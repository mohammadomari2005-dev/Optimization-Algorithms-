"""Test the removed rare classes as unseen (emerging) attacks, on February data.

A record is "unknown" when the model's highest class probability is below a
threshold chosen on validation (flags 5% of known validation records).
Run after tune_xgb_pso.py, shap_table.py and tune_xai_pso.py.
"""
import joblib
import numpy as np
import pandas as pd

import xgb_common as xc   # first: it puts the project folder on the path

base = joblib.load(xc.MODELS / "xgb_baseline.joblib")
raw = joblib.load(xc.MODELS / "xgb_optimized.joblib")
xai = joblib.load(xc.MODELS / "xai_optimized.joblib")

rare = pd.read_parquet(xc.config.DATA_DIR / "rare_classes.parquet")
rare = rare[rare["period"] == "new"].reset_index(drop=True)
val = xc.read_split("val")


def base_proba(df):
    return base["model"].predict_proba(base["pre"].transform(df[base["features"]]))


def raw_proba(df):
    return raw["model"].predict_proba(raw["pre"].transform(df[raw["features"]]))


def xai_proba(df):
    values, _ = xc.shap_by_feature(raw, df)   # same SHAP model as the XAI tables
    return xai["model"].predict_proba(values.reshape(len(df), -1).astype("float32"))


rows = []
for name, proba, encoder in [("XGBoost baseline", base_proba, base["encoder"]),
                             ("XGBoost optimized", raw_proba, raw["encoder"]),
                             ("XAI optimized", xai_proba, xai["encoder"])]:
    threshold = np.quantile(proba(val).max(axis=1), 0.05)
    p = proba(rare)
    flagged = p.max(axis=1) < threshold
    predicted = pd.Series(encoder.inverse_transform(p.argmax(axis=1)))
    for cat in sorted(rare[xc.LABEL].unique()):
        m = (rare[xc.LABEL] == cat).to_numpy()
        rows.append({"model": name, "unseen_class": cat, "records": int(m.sum()),
                     "flagged_unknown": flagged[m].mean(),
                     "mostly_predicted_as": predicted[m].mode()[0]})

table = pd.DataFrame(rows).round(3)
table.to_csv(xc.RESULTS / "rare_unseen.csv", index=False)
print(table.to_string(index=False))
