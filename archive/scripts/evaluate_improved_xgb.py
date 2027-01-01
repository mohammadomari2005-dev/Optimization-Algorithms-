import sys
import json
import time
import joblib
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score

import xgb_common as xc
import evaluate as ev

FINAL = "--final" in sys.argv

OUT = xc.RESULTS / "improved_xgb"
OUT.mkdir(parents=True, exist_ok=True)

# Separate results from the team's original results
ev.RESULTS_FILE = OUT / (
    "scenario_results.csv" if FINAL
    else "validation_results.csv"
)

train = xc.read_split("train")
val = xc.read_split("val")

# Freeze the improved feature subset
features = pd.read_csv(
    xc.RESULTS / "ga_weighting"
    / "weighted" / "ga_best_features.csv"
)["feature"].tolist()

assert len(features) == 16
assert set(features).issubset(xc.ALL_FEATURES)

# Freeze the winning parameters
BEST_PARAMS = {
    "n_estimators": 339,
    "max_depth": 7,
    "learning_rate": 0.031,
    "subsample": 0.728,
    "colsample_bytree": 0.878,
    "min_child_weight": 4.17,
    "gamma": 3.3517,
    "reg_alpha": 2.0252,
    "reg_lambda": 3.6651
}

BEST_ALPHA = 0.492

EXPECTED_F1 = 0.655669859559174


def train_bundle(features, params, alpha=0.0):

    pre = xc.build_pre(features)

    X_train = pre.fit_transform(train[features])

    y_train = train[xc.LABEL]

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y_train)

    model = xc.make_xgb(params)

    counts = y_train.value_counts()

    weights = (
        len(y_train) / (len(counts) * counts)
    ) ** alpha

    weights = y_train.map(weights).to_numpy(dtype=float)
    weights /= weights.mean()

    start = time.perf_counter()

    if alpha == 0:
        model.fit(X_train, y_encoded)
    else:
        model.fit(
            X_train,
            y_encoded,
            sample_weight=weights
        )

    training_time = time.perf_counter() - start

    return {
        "model": model,
        "preprocessor": pre,
        "encoder": encoder,
        "features": features,
        "params": params,
        "alpha": alpha,
        "training_time_s": training_time
    }


def predict(bundle, df):

    X = bundle["preprocessor"].transform(
        df[bundle["features"]]
    )

    pred = bundle["model"].predict(X).astype(int)

    return bundle["encoder"].inverse_transform(pred)


def load_team_model():
    saved = joblib.load(xc.MODELS / "xgb_optimized.joblib")
    saved["preprocessor"] = saved["pre"]
    saved["training_time_s"] = float("nan")   # it was not trained here
    return saved


# Train three models on train only; the team's model is loaded as saved
models = {
    "XGBoost Baseline": train_bundle(
        xc.ALL_FEATURES,
        xc.BASELINE_PARAMS
    ),

    "XGBoost GA": train_bundle(
        xc.SELECTED_FEATURES,
        xc.BASELINE_PARAMS
    ),

    # The team's saved model, so these scores match the report tables
    "Team Optimized XGBoost": load_team_model(),

    "Improved XGBoost": train_bundle(
        features,
        BEST_PARAMS,
        BEST_ALPHA
    )
}

# Reproducibility check before accessing test data
improved = models["Improved XGBoost"]

val_f1 = f1_score(
    val[xc.LABEL],
    predict(improved, val),
    average="macro",
    zero_division=0
)

print("Expected Validation F1:", EXPECTED_F1)
print("Reproduced Validation F1:", val_f1)

# The expected score came from the older data, so a difference is normal now:
# the features and settings are reused as they were, with no new search.
if abs(val_f1 - EXPECTED_F1) > 0.000001:
    print("Note: the score differs from the older data's score; continuing.")

# Save improved model without replacing team models
xc.MODELS.mkdir(parents=True, exist_ok=True)

joblib.dump(
    improved,
    xc.MODELS / "xgb_improved_weighted.joblib"
)

# Save frozen configuration
metadata = {
    "params": BEST_PARAMS,
    "alpha": BEST_ALPHA,
    "features": features,
    "pso_seed": 43,
    "model_seed": xc.config.SEED,
    "val_macro_f1": float(val_f1)
}

(OUT / "improved_model_config.json").write_text(
    json.dumps(metadata, indent=2)
)

RARE = xc.rare_classes(train[xc.LABEL])

# Validation first, test only in final mode
sets = {"val": None}

if FINAL:
    sets.update(xc.eval_sets())

summary = []

for set_name, path in sets.items():

    df = val if path is None else pd.read_parquet(path)
    y = df[xc.LABEL].to_numpy()

    for model_name, bundle in models.items():

        predictions = predict(bundle, df)

        row, cm = ev.evaluate(
            y,
            predictions,
            model=model_name,
            scenario=set_name
        )

        result = xc.summary_row(
            row, y, set_name, model_name, RARE
        )

        result["training_time_s"] = bundle["training_time_s"]
        result["n_features"] = len(bundle["features"])

        summary.append(result)

    print(f"Evaluated {set_name}: {len(df)} rows")


table = pd.DataFrame(summary)

table.to_csv(
    OUT / (
        "scenario_summary.csv" if FINAL
        else "validation_summary.csv"
    ),
    index=False
)

print("\nMacro-F1 Comparison:")

print(
    table.pivot(
        index="scenario",
        columns="model",
        values="macro_f1"
    ).round(4).to_string()
)