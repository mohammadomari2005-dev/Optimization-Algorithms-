import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from preprocess import build_preprocessor, MODELS_DIR

SELECTED = Path(config.DATA_DIR) / "selected"

if __name__ == "__main__":
    train = pd.read_parquet(SELECTED / "train.parquet")
    val = pd.read_parquet(SELECTED / "val.parquet")

    pre = build_preprocessor(train)
    X_train = pre.fit_transform(train)   # learns from train ONLY
    X_val = pre.transform(val)

    print("train:", X_train.shape, "val:", X_val.shape)
    print("NaN in val:", pd.DataFrame(X_val).isna().sum().sum())
    print(list(pre.get_feature_names_out()))

    for name in ["test_old_full", "new", "covariate_shift", "emerging_class",
                 "concept_drift_randomclass_15", "held_out"]:
        d = pd.read_parquet(SELECTED / f"{name}.parquet")
        X = pre.transform(d)
        print(name, X.shape, "NaN:", pd.DataFrame(X).isna().sum().sum())

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pre, MODELS_DIR / "preprocessor_selected.joblib")
    print("saved preprocessor_selected")