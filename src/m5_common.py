import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

import config

DATA_DIR = Path(config.DATA_DIR)
SPLITS_DIR = DATA_DIR / "splits"
SCENARIOS_DIR = DATA_DIR / "scenarios"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

TARGET = "attack_cat"
NORMAL = "Normal"


def load_preprocessor():
    path = MODELS_DIR / "preprocessor.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run src/preprocess.py first.")
    return joblib.load(path)


def feature_names(pre, n_features):
    try:
        return [str(n) for n in pre.get_feature_names_out()]
    except Exception:
        return [f"f{i}" for i in range(n_features)]


def make_xy(df, pre):
    X = pre.transform(df)
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=float)
    y = df[TARGET].astype(str).str.strip().to_numpy()
    return X, y


def read_split(name):
    return pd.read_parquet(SPLITS_DIR / f"{name}.parquet")


def eval_sets():
    sets = {}
    for name in ["test_old_full", "new"]:
        sets[name] = SPLITS_DIR / f"{name}.parquet"
    for path in sorted(SCENARIOS_DIR.glob("*.parquet")):
        sets[path.stem] = path
    return sets


def get_class_names(y_train):
    return [str(name) for name in np.unique(y_train)]


def to_indices(y, class_names):
    lookup = {}
    for i, name in enumerate(class_names):
        lookup[name] = i
    return np.array([lookup[value] for value in y])


def to_binary(y):
    return (y != NORMAL).astype(int)


def shap_of_predicted_class(shap_values, predicted_index):
    if isinstance(shap_values, list):
        stacked = np.stack(shap_values, axis=2)
    else:
        stacked = np.asarray(shap_values)
    rows = np.arange(stacked.shape[0])
    return stacked[rows, :, predicted_index]