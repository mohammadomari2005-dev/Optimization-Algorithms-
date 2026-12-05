"""Tasks 9-10: tune XGBoost hyperparameters with PSO.

Objective = 1 - macro-F1 on the validation set.
Uses the GA-selected features. Never touches test or scenario data.

Run from anywhere:  python src/tune_xgb_pso.py         (full run)
                    python src/tune_xgb_pso.py quick   (fast check, saves to results/quick/)
"""
import sys

import joblib

import xgb_common as xc   # first: it puts the project folder on the path

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"

if __name__ == "__main__":
    train = xc.read_split("train")
    val = xc.read_split("val")
    features = xc.SELECTED_FEATURES
    print(len(features), "GA features:", features)

    # preprocessing fitted on train only
    pre = xc.build_pre(features).fit(train[features])
    best = xc.tune_with_pso(
        pre.transform(train[features]), train[xc.LABEL].to_numpy(),
        pre.transform(val[features]), val[xc.LABEL].to_numpy(),
        out_dir=xc.RESULTS / "quick" if QUICK else xc.RESULTS, prefix="pso_xgb",
        title="PSO tuning of XGBoost (GA features)",
        **({"n_particles": 4, "n_iter": 2} if QUICK else {}))

    if not QUICK:   # only the full run saves the final model
        bundle = xc.train_bundle(train, features, best)
        xc.MODELS.mkdir(exist_ok=True)
        joblib.dump(bundle, xc.MODELS / "xgb_optimized.joblib")
        print("saved models/xgb_optimized.joblib")
