"""Tasks 18-19: train XGBoost on the SHAP table, then tune it with PSO.

Input features = SHAP values (117 columns) from the tuned XGBoost model,
built by shap_table.py from January data only. Same PSO settings, search
space and budget as tune_xgb_pso.py, so the two tunings are comparable.

Run from anywhere:  python src/tune_xai_pso.py         (full run)
                    python src/tune_xai_pso.py quick   (fast check, saves to results/quick/)
"""
import sys
import time

import joblib
from sklearn.metrics import f1_score

import xgb_common as xc   # first: it puts the project folder on the path

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"

if __name__ == "__main__":
    X_train, y_train = xc.read_xai("train")
    X_val, y_val = xc.read_xai("val")
    print("SHAP train:", X_train.shape, "| SHAP val:", X_val.shape)

    # Task 18: XAI retrained model, default settings
    start = time.perf_counter()
    retrained = xc.train_xai_bundle(X_train, y_train, xc.BASELINE_PARAMS)
    f1 = f1_score(y_val, xc.predict_xai(retrained, X_val), average="macro", zero_division=0)
    print(f"XAI retrained (default settings): val macro-F1 {f1:.4f} "
          f"in {time.perf_counter() - start:.1f}s")

    # Task 19: XAI optimized model, PSO-tuned settings
    best = xc.tune_with_pso(
        X_train, y_train, X_val, y_val,
        out_dir=xc.RESULTS / "quick" if QUICK else xc.RESULTS, prefix="pso_xai",
        title="PSO tuning of XGBoost on SHAP values",
        **({"n_particles": 4, "n_iter": 2} if QUICK else {}))

    if not QUICK:
        xc.MODELS.mkdir(exist_ok=True)
        joblib.dump(retrained, xc.MODELS / "xai_retrained.joblib")
        joblib.dump(xc.train_xai_bundle(X_train, y_train, best), xc.MODELS / "xai_optimized.joblib")
        print("saved models/xai_retrained.joblib and models/xai_optimized.joblib")
