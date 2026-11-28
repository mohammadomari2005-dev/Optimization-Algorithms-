import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from preprocess import NOT_FEATURES, CATEGORICAL

SPLITS = Path(config.DATA_DIR) / "splits"
LABEL = config.LABEL_COL
LAMBDA = 0.05  # penalty for using many features

train = pd.read_parquet(SPLITS / "train.parquet")
val = pd.read_parquet(SPLITS / "val.parquet")
FEATURES = [c for c in train.columns if c not in NOT_FEATURES]


def build_pre(cols):
    """Same settings as preprocess.py, but only for the selected columns."""
    cat = [c for c in cols if c in CATEGORICAL]
    num = [c for c in cols if c not in CATEGORICAL]
    parts = []
    if num:
        parts.append(("num", StandardScaler(), num))
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                           min_frequency=0.01,
                                           sparse_output=False), cat))
    return ColumnTransformer(parts)


def evaluate_subset(mask, n_trees=50):
    """mask = list of 41 values (0 or 1). Returns (macro-F1 on val, fitness)."""
    cols = [f for f, m in zip(FEATURES, mask) if m]
    if not cols:
        return 0.0, 0.0
    pre = build_pre(cols)
    X_tr = pre.fit_transform(train[cols])  # fit on train only
    X_va = pre.transform(val[cols])
    clf = RandomForestClassifier(n_estimators=n_trees, n_jobs=-1,
                                 random_state=config.SEED)
    clf.fit(X_tr, train[LABEL])
    f1 = f1_score(val[LABEL], clf.predict(X_va), average="macro", zero_division=0)
    fitness = f1 - LAMBDA * len(cols) / len(FEATURES)
    return f1, fitness


if __name__ == "__main__":
    rng = np.random.default_rng(config.SEED)
    tests = {"all 41": np.ones(41, dtype=int)}
    for k in range(3):
        tests[f"random {k + 1}"] = rng.integers(0, 2, size=41)

    for name, m in tests.items():
        t0 = time.time()
        f1, fit = evaluate_subset(m)
        print(f"{name}: features={int(m.sum())}, macroF1={f1:.4f}, "
              f"fitness={fit:.4f}, time={time.time() - t0:.1f}s")
