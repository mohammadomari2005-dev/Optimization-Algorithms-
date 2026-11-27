import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

SPLITS = Path(config.DATA_DIR) / "splits"
MODELS_DIR = Path(config.DATA_DIR).parent / "models"
NOT_FEATURES = ["label", "stime", "ltime", "attack_cat", "period"]
CATEGORICAL = ["proto", "state", "service"]


def build_preprocessor(df):
    numeric = [c for c in df.columns if c not in NOT_FEATURES + CATEGORICAL]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=0.01, sparse_output=False),
         CATEGORICAL),
    ])


if __name__ == "__main__":
    train = pd.read_parquet(SPLITS / "train.parquet")
    val = pd.read_parquet(SPLITS / "val.parquet")

    pre = build_preprocessor(train)
    X_train = pre.fit_transform(train)   # learns from train ONLY
    X_val = pre.transform(val)           # only applies what train taught it

    print("train:", X_train.shape, "val:", X_val.shape)
    print("NaN in val:", pd.DataFrame(X_val).isna().sum().sum())
    print(list(pre.get_feature_names_out())[-25:])

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pre, MODELS_DIR / "preprocessor.joblib")
    print("saved preprocessor")