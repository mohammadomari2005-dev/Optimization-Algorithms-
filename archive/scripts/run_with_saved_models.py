"""Update all drift and emerging class results without repeating GA or PSO.

Needs: the teammate's results folder (from origin/menna-work) and her
models/xgb_optimized.joblib. Run from the main project folder:

    python run_with_saved_models.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS, MODELS = ROOT / "results", ROOT / "models"
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def run(step):
    print(f"\n=== {step}", flush=True)
    if subprocess.run([sys.executable, str(ROOT / "src" / f"{step}.py")], cwd=ROOT).returncode:
        sys.exit(f"\nSTOPPED at {step}. Send the whole message above.")


needed = [MODELS / "xgb_optimized.joblib", RESULTS / "ga_best_features.csv",
          RESULTS / "pso_xgb_best_params.json", RESULTS / "pso_xai_best_params.json",
          RESULTS / "ga_experiments_summary.csv", RESULTS / "fs_compare_summary.csv",
          RESULTS / "optimizer_comparison_ga_selected.csv"]
missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
if missing:
    sys.exit(f"missing files: {missing}")

backup = ROOT / "results_before_update"
if not backup.exists():
    shutil.copytree(RESULTS, backup)

for step in ["sample_data", "preprocess", "scenario_covariate", "scenario_label_shift",
             "scenario_concept_drift", "scenario_emerging"]:
    run(step)

# does her model belong to this data? it must give the score her search saved
import joblib
from sklearn.metrics import f1_score
import xgb_common as xc

model = joblib.load(MODELS / "xgb_optimized.joblib")
classes = list(model["encoder"].classes_)
if len(classes) != 5:
    sys.exit(f"STOPPED: this is an old model, it has {len(classes)} classes.")
if list(model["features"]) != list(xc.SELECTED_FEATURES):
    sys.exit("STOPPED: the model and the GA features in results/ are different.")
val = xc.read_split("val")
got = f1_score(val[xc.LABEL], xc.predict(model, val), average="macro", zero_division=0)
saved = json.loads((RESULTS / "pso_xgb_best_params.json").read_text())["val_macro_f1"]
print(f"\nmodel check: val macro-F1 {got:.4f}, her saved value {saved:.4f}")
if abs(got - saved) > 0.005:
    sys.exit("STOPPED: the scores differ, so your data and her model do not match.")

for step in ["scenario_summary", "shift_tests", "build_selected_dataset",
             "evaluate_xgb_scenarios", "shap_table"]:
    run(step)

# the two XAI models, using her saved best settings (no search)
print("\n=== training the XAI models", flush=True)
X, y = xc.read_xai("train")
best = json.loads((RESULTS / "pso_xai_best_params.json").read_text())["params"]
joblib.dump(xc.train_xai_bundle(X, y, xc.BASELINE_PARAMS), MODELS / "xai_retrained.joblib")
joblib.dump(xc.train_xai_bundle(X, y, best), MODELS / "xai_optimized.joblib")

for step in ["evaluate_xai_scenarios", "unknown_detection", "rare_unseen",
             "drift_retrain", "make_tables", "basic_plots"]:
    run(step)

print("\nALL DONE. Tables: results/tables/report_tables.md")