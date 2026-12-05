"""Shared helpers for the final XGBoost models (baseline, GA features, optimized)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

import config
from ga_feature_selection import build_pre, FEATURES as ALL_FEATURES
from preprocess import CATEGORICAL

LABEL = config.LABEL_COL
SPLITS = Path(config.DATA_DIR) / "splits"
SCENARIOS = Path(config.DATA_DIR) / "scenarios"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

# features chosen by the GA (Task 6), best of the three runs
SELECTED_FEATURES = pd.read_csv(RESULTS / "ga_best_features.csv")["feature"].tolist()

# Ghadeer's baseline settings (Task 8)
BASELINE_PARAMS = {"n_estimators": 50, "max_depth": 6, "learning_rate": 0.1}

# PSO search space: name, lower, upper, how to turn the PSO number into a value
SEARCH_SPACE = [
    ("n_estimators", 50, 500, lambda v: int(round(v))),
    ("max_depth", 3, 12, lambda v: int(round(v))),
    ("learning_rate", -2.0, -0.5, lambda v: round(float(10 ** v), 4)),  # 0.01 to 0.32, log scale
    ("subsample", 0.5, 1.0, lambda v: round(float(v), 3)),
    ("colsample_bytree", 0.5, 1.0, lambda v: round(float(v), 3)),
    ("min_child_weight", 1, 10, lambda v: round(float(v), 2)),
]
LOWER = np.array([s[1] for s in SEARCH_SPACE], dtype=float)
UPPER = np.array([s[2] for s in SEARCH_SPACE], dtype=float)


def decode(x):
    """PSO position (numbers) -> XGBoost hyperparameters (dict)."""
    return {name: fn(v) for (name, _, _, fn), v in zip(SEARCH_SPACE, x)}


def read_split(name):
    return pd.read_parquet(SPLITS / f"{name}.parquet")


def make_xgb(params):
    return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                         tree_method="hist", random_state=config.SEED,
                         n_jobs=-1, **params)


def train_bundle(train, features, params):
    """Fit preprocessing and XGBoost on train only. Returns everything needed to predict."""
    pre = build_pre(features).fit(train[features])
    encoder = LabelEncoder().fit(train[LABEL])
    model = make_xgb(params)
    model.fit(pre.transform(train[features]), encoder.transform(train[LABEL]))
    return {"features": features, "pre": pre, "encoder": encoder,
            "model": model, "params": params}


def predict(bundle, df):
    X = bundle["pre"].transform(df[bundle["features"]])
    return bundle["encoder"].inverse_transform(bundle["model"].predict(X))


def eval_sets():
    """Final evaluation files: historical test window, then every scenario."""
    sets = {"test_old_full": SPLITS / "test_old_full.parquet"}
    scenario_files = sorted(SCENARIOS.glob("*.parquet"))
    if not scenario_files:
        raise FileNotFoundError(f"No scenario files in {SCENARIOS}. Run the scenario scripts first.")
    for path in scenario_files:
        sets[path.stem] = path
    return sets
