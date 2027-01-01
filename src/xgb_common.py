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


# XGBoost's hist method builds slightly different trees for different thread counts
# when subsample or colsample_bytree is below 1, so the count is fixed: the same
# settings gave validation macro-F1 from 0.585 to 0.625 on 1 to 12 threads.
N_THREADS = 12


def make_xgb(params):
    return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                         tree_method="hist", random_state=config.SEED,
                         n_jobs=N_THREADS, **params)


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


def tune_with_pso(X_train, y_train, X_val, y_val, out_dir, prefix, title,
                  n_particles=10, n_iter=15):
    """Tasks 9-10 and 19: PSO search over SEARCH_SPACE, minimizing 1 - val macro-F1.

    y_train and y_val are class names. Writes <prefix>_history.csv,
    <prefix>_evaluations.csv, <prefix>_convergence.png and <prefix>_best_params.json.
    Returns the best hyperparameters.
    """
    import json
    import time
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import f1_score
    from pso import pso

    encoder = LabelEncoder().fit(y_train)
    y_train_enc = encoder.transform(y_train)
    evaluations, cache = [], {}

    def objective(x):
        params = decode(x)
        key = tuple(params.values())
        if key not in cache:                      # same settings: reuse the score
            start = time.perf_counter()
            model = make_xgb(params).fit(X_train, y_train_enc)
            pred = encoder.inverse_transform(model.predict(X_val))
            f1 = f1_score(y_val, pred, average="macro", zero_division=0)
            cache[key] = 1 - f1
            evaluations.append({**params, "val_macro_f1": f1,
                                "train_seconds": time.perf_counter() - start})
        return cache[key]

    out_dir.mkdir(parents=True, exist_ok=True)
    result = pso(objective, LOWER, UPPER, n_particles=n_particles,
                 n_iter=n_iter, seed=config.SEED)
    best = decode(result["best_x"])
    best_f1 = 1 - result["best_score"]
    print("\nbest hyperparameters:", best)
    print(f"best val macro-F1: {best_f1:.4f} | unique trainings: {len(cache)} "
          f"| time: {result['time'] / 60:.1f} min")

    hist = pd.DataFrame(result["history"])
    hist.to_csv(out_dir / f"{prefix}_history.csv", index=False)
    pd.DataFrame(evaluations).to_csv(out_dir / f"{prefix}_evaluations.csv", index=False)
    with open(out_dir / f"{prefix}_best_params.json", "w") as f:
        json.dump({"params": best, "val_macro_f1": best_f1,
                   "pso": {"particles": n_particles, "iterations": n_iter,
                           "w": 0.7, "c1": 1.5, "c2": 1.5, "seed": config.SEED},
                   "search_space": {n: [lo, hi] for n, lo, hi, _ in SEARCH_SPACE},
                   "seconds": result["time"]}, f, indent=2)

    plt.figure(figsize=(8, 5))
    plt.plot(hist["iteration"], 1 - hist["best_score"], marker="o", label="best so far")
    plt.plot(hist["iteration"], 1 - hist["mean_score"], marker=".", alpha=0.6, label="swarm mean")
    plt.xlabel("PSO iteration")
    plt.ylabel("validation macro-F1")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_convergence.png", dpi=150)
    plt.close()
    return best


def rare_classes(train_labels, limit=0.01):
    """Attack types under 1% of the training data."""
    shares = pd.Series(train_labels).value_counts(normalize=True)
    return sorted(c for c, s in shares.items() if s < limit)


def summary_row(row, y, set_name, model_name, rare):
    """One line of the scenario table: accuracy, macro-F1 and the special recall.

    Sets containing the emerging class report its recall; the others report
    mean recall over the rare classes present.
    """
    present = set(y)
    emerging = config.EMERGING_CLASS
    if emerging in present:
        special, which = row.get(f"recall_{emerging}", 0.0), f"{emerging} recall"
    else:
        rec = [row[f"recall_{c}"] for c in rare if c in present and f"recall_{c}" in row]
        special = sum(rec) / len(rec) if rec else float("nan")
        which = "mean rare-class recall"
    return {"scenario": set_name, "model": model_name, "accuracy": row["accuracy"],
            "macro_f1": row["macro_f1"], "rare_or_emerging_recall": special,
            "which_recall": which, "rows": len(y)}


def shap_by_feature(bundle, df):
    """Exact TreeSHAP values of a train_bundle model, per original feature.

    One-hot columns of proto, state and service are summed back into one value.
    Returns (values with shape (records, classes, features), class names).
    """
    import xgboost as xgb
    pre, features = bundle["pre"], bundle["features"]
    categorical = [f for f in features if f in CATEGORICAL]

    def owner(col):
        kind, name = col.split("__", 1)
        if kind == "cat":
            return next(f for f in categorical if name.startswith(f + "_"))
        return name

    encoded = list(pre.get_feature_names_out())
    group = np.zeros((len(encoded), len(features)))
    group[np.arange(len(encoded)), [features.index(owner(c)) for c in encoded]] = 1
    X = pre.transform(df[features])
    contrib = bundle["model"].get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return contrib[:, :, :-1] @ group, list(bundle["encoder"].classes_)   # drop bias column


# ---- models trained on the SHAP tables (Tasks 18-20) ----
XAI_DIR = ROOT / "xai_datasets"


def read_xai(name):
    """SHAP table -> (X, labels). Built by shap_table.py."""
    path = XAI_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run src/shap_table.py first.")
    df = pd.read_parquet(path)
    cols = [c for c in df.columns if c.startswith("shap_")]
    return df[cols].to_numpy(), df[LABEL].to_numpy()


def train_xai_bundle(X, y, params):
    encoder = LabelEncoder().fit(y)
    model = make_xgb(params).fit(X, encoder.transform(y))
    return {"encoder": encoder, "model": model, "params": params}


def predict_xai(bundle, X):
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
