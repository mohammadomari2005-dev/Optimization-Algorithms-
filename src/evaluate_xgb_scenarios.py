"""Task 11: evaluate the XGBoost models on the historical test window and each scenario.

Models:
  XGBoost baseline     all 41 features, default settings  (original model)
  XGBoost GA features  GA-selected features, default settings
  XGBoost optimized    GA-selected features, PSO-tuned settings (run tune_xgb_pso.py first)

All models are trained on train only. Writes every score to results/results.csv
and a short summary to results/xgb_scenario_summary.csv.
"""
import joblib
import pandas as pd

import xgb_common as xc   # first: it puts the project folder on the path
from evaluate import evaluate

optimized_path = xc.MODELS / "xgb_optimized.joblib"
if not optimized_path.exists():
    raise FileNotFoundError(f"{optimized_path} not found. Run src/tune_xgb_pso.py first.")

train = xc.read_split("train")
val = xc.read_split("val")

models = {
    "XGBoost baseline": xc.train_bundle(train, xc.ALL_FEATURES, xc.BASELINE_PARAMS),
    "XGBoost GA features": xc.train_bundle(train, xc.SELECTED_FEATURES, xc.BASELINE_PARAMS),
    "XGBoost optimized": joblib.load(optimized_path),
}
joblib.dump(models["XGBoost baseline"], xc.MODELS / "xgb_baseline.joblib")
joblib.dump(models["XGBoost GA features"], xc.MODELS / "xgb_ga_features.joblib")

RARE = xc.rare_classes(train[xc.LABEL])
print("rare classes:", RARE, "| emerging class:", xc.config.EMERGING_CLASS)

sets = {"val": None, **xc.eval_sets()}
summary = []
for set_name, path in sets.items():
    df = val if path is None else pd.read_parquet(path)
    y = df[xc.LABEL].to_numpy()
    for model_name, bundle in models.items():
        row, _ = evaluate(y, xc.predict(bundle, df), model_name, set_name)
        summary.append(xc.summary_row(row, y, set_name, model_name, RARE))
    print(f"evaluated {set_name} ({len(df)} rows)")

table = pd.DataFrame(summary)
table.to_csv(xc.RESULTS / "xgb_scenario_summary.csv", index=False)
pd.set_option("display.width", 160)
print(table.pivot(index="scenario", columns="model", values="macro_f1").round(4))
