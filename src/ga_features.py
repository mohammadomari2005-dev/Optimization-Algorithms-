import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from preprocess import NOT_FEATURES, CATEGORICAL, MODELS_DIR

SPLITS = Path(config.DATA_DIR) / "splits"
LAMBDA = 0.02


def load_data():
    train = pd.read_parquet(SPLITS / "train.parquet")
    val = pd.read_parquet(SPLITS / "val.parquet")
    pre = joblib.load(MODELS_DIR / "preprocessor.joblib")

    X_train, X_val = pre.transform(train), pre.transform(val)
    names = list(pre.get_feature_names_out())
    original = [c for c in train.columns if c not in NOT_FEATURES]

    groups = []
    for f in original:
        if f in CATEGORICAL:
            idx = [i for i, n in enumerate(names) if n.startswith(f"cat__{f}_")]
        else:
            idx = [i for i, n in enumerate(names) if n == f"num__{f}"]
        groups.append(np.array(idx))

    assert sum(len(g) for g in groups) == len(names)
    return X_train, train["attack_cat"], X_val, val["attack_cat"], original, groups


def fitness(chrom, data):
    X_train, y_train, X_val, y_val, original, groups = data
    if chrom.sum() == 0:
        return -1.0, 0.0
    cols = np.concatenate([groups[i] for i in np.flatnonzero(chrom)])
    clf = RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=config.SEED)
    clf.fit(X_train[:, cols], y_train)
    f1 = f1_score(y_val, clf.predict(X_val[:, cols]), average="macro")
    return f1 - LAMBDA * chrom.sum() / len(original), f1


if __name__ == "__main__":
    data = load_data()
    n = len(data[4])
    print("original features:", n)

    start = time.time()
    fit, f1 = fitness(np.ones(n, dtype=int), data)
    print("all features -> macro-F1:", round(f1, 4), "fitness:", round(fit, 4))
    print("seconds for one evaluation:", round(time.time() - start, 1))