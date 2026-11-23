import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

SPLITS_DIR = Path(config.DATA_DIR) / "splits"
CAT_COLS = ["proto", "state", "service"]
DROP_COLS = ["label", "stime", "ltime", "period"]


def get_xy(df):
    y = df[config.LABEL_COL]
    X = df.drop(columns=[config.LABEL_COL] + DROP_COLS, errors="ignore")
    return X, y


def build_preprocessor(X):
    num_cols = [c for c in X.columns if c not in CAT_COLS]
    num = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ])
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist",
                        min_frequency=50, sparse_output=False)
    pre = ColumnTransformer([("num", num, num_cols), ("cat", cat, CAT_COLS)])
    pre.set_output(transform="pandas")
    return pre


if __name__ == "__main__":
    train = pd.read_parquet(SPLITS_DIR / "train.parquet")
    X_train, y_train = get_xy(train)
    pre = build_preprocessor(X_train).fit(X_train)   # fit على التدريب فقط
    print("features after preprocessing:", pre.transform(X_train).shape[1])

    for name in ["train", "val", "test_old", "new", "held_out"]:
        d = pd.read_parquet(SPLITS_DIR / f"{name}.parquet")
        X, y = get_xy(d)
        Xp = pre.transform(X)                         # transform فقط
        print(f"{name}: {Xp.shape}, NaN = {int(Xp.isna().sum().sum())}")