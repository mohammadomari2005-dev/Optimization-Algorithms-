"""Run the whole project in order and stop at the first error.

python run_all.py            from the beginning
python run_all.py ga_run     continue from this step
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS, BACKUP = ROOT / "results", ROOT / "results_9classes"
STEPS = ["sample_data", "preprocess", "scenario_covariate", "scenario_label_shift",
         "scenario_concept_drift", "scenario_emerging",
         "scenario_summary", "shift_tests",
         "ga_experiments", "ga_run", "build_selected_dataset", "baseline_models",
         "tune_xgb_pso", "evaluate_xgb_scenarios", "tune_rf_pso", "run_optimizer_real",
         "shap_table", "tune_xai_pso", "evaluate_xai_scenarios", "unknown_detection","rare_unseen",
         "drift_retrain", "fs_compare", "make_tables",
         "basic_plots", "plot_comparison", "plot_mlp_loss", "plot_ga"]   # figures

if not pd.__version__.startswith("2."):
    sys.exit(f"pandas {pd.__version__} found, but this project needs version 2.")
if not (ROOT / "data" / "clean_full.parquet").exists():
    sys.exit("data/clean_full.parquet is missing. Run src/data_loading.py first.")
missing = [s for s in STEPS if not (ROOT / "src" / f"{s}.py").exists()]
if missing:
    sys.exit(f"missing files in src: {missing}")

start = sys.argv[1] if len(sys.argv) > 1 else STEPS[0]
if start not in STEPS:
    sys.exit(f"unknown step: {start}. Choose from: {STEPS}")

if start == STEPS[0]:
    if not BACKUP.exists():
        shutil.copytree(RESULTS, BACKUP)
        print("old results copied to", BACKUP.name)
    # these files are added to, so old nine-class rows must not stay in them
    for name in ["results.csv", "ga_experiments_runs.csv", "ga_best_settings.json"]:
        (RESULTS / name).unlink(missing_ok=True)

t0 = time.time()
for step in STEPS[STEPS.index(start):]:
    print(f"\n=== {step}  ({(time.time() - t0) / 60:.0f} min so far)", flush=True)
    code = subprocess.run([sys.executable, str(ROOT / "src" / f"{step}.py")], cwd=ROOT).returncode
    if code != 0:
        sys.exit(f"\nSTOPPED at {step}. After fixing it: python run_all.py {step}")
print(f"\nALL DONE in {(time.time() - t0) / 60:.0f} min")
