"""Task 20: evaluate the SHAP-based models on the historical test window and each scenario.

Models (run tune_xai_pso.py first):
  XAI retrained   XGBoost on SHAP values, default settings
  XAI optimized   XGBoost on SHAP values, PSO-tuned settings

SHAP values of every set come from the same January model (shap_table.py),
so nothing is refitted on later data. Writes scores to results/results.csv,
results/xai_scenario_summary.csv, and the combined five-model table
results/scenario_table.csv used for the report (Task 22).
"""
import joblib
import pandas as pd

import xgb_common as xc   # first: it puts the project folder on the path
from evaluate import evaluate

models = {}
for name, file in [("XAI retrained", "xai_retrained.joblib"),
                   ("XAI optimized", "xai_optimized.joblib")]:
    path = xc.MODELS / file
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run src/tune_xai_pso.py first.")
    models[name] = joblib.load(path)

_, y_train = xc.read_xai("train")
RARE = xc.rare_classes(y_train)

summary = []
for set_name in ["val", *xc.eval_sets()]:
    X, y = xc.read_xai(set_name)
    for model_name, bundle in models.items():
        row, _ = evaluate(y, xc.predict_xai(bundle, X), model_name, set_name)
        summary.append(xc.summary_row(row, y, set_name, model_name, RARE))
    print(f"evaluated {set_name} ({len(y)} rows)")

xai = pd.DataFrame(summary)
xai.to_csv(xc.RESULTS / "xai_scenario_summary.csv", index=False)

# combined table: original, GA, optimized, XAI retrained, XAI optimized
xgb_path = xc.RESULTS / "xgb_scenario_summary.csv"
both = pd.concat([pd.read_csv(xgb_path), xai], ignore_index=True) if xgb_path.exists() else xai
order = ["XGBoost baseline", "XGBoost GA features", "XGBoost optimized",
         "XAI retrained", "XAI optimized"]
both["model"] = pd.Categorical(both["model"], [m for m in order if m in set(both["model"])])
both = both.sort_values(["scenario", "model"])
both.to_csv(xc.RESULTS / "scenario_table.csv", index=False)

pd.set_option("display.width", 200)
print(both.pivot(index="scenario", columns="model", values="macro_f1").round(3))
