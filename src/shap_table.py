"""Tasks 14-17: SHAP values of the tuned XGBoost model, saved as XAI datasets.

For every record and every class, the SHAP value of each original feature
(one-hot columns of proto, state and service are summed back into one value).
Columns: shap_<feature>__<class>  (13 features x 9 classes = 117), then the label.

All values come from the same model, trained on January train data only.
Nothing is refitted on later data.

Outputs:
  xai_datasets/<set>.parquet          one table per split and scenario
  results/shap_importance.csv         mean |SHAP| per feature for each set (Task 15)
  results/shap_importance_stability.csv  is the feature ranking stable under shift?
  results/shap_importance.png         ranking on the old test set
  results/shap_example_records.csv    contributions behind individual predictions (Task 15)
"""
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

import xgb_common as xc   # first: it puts the project folder on the path

XAI_DIR = xc.ROOT / "xai_datasets"
bundle = joblib.load(xc.MODELS / "xgb_optimized.joblib")
pre, model, features = bundle["pre"], bundle["model"], bundle["features"]
CLASSES = list(bundle["encoder"].classes_)

# which original feature each encoded column belongs to
encoded = list(pre.get_feature_names_out())
categorical = [f for f in features if f in xc.CATEGORICAL]


def original_feature(col):
    kind, name = col.split("__", 1)
    if kind == "cat":
        return next(f for f in categorical if name.startswith(f + "_"))
    return name


owner = np.array([features.index(original_feature(c)) for c in encoded])
GROUP = np.zeros((len(encoded), len(features)))      # encoded column -> original feature
GROUP[np.arange(len(encoded)), owner] = 1
SHAP_COLS = [f"shap_{f}__{c}" for c in CLASSES for f in features]


def shap_values(df):
    """Exact TreeSHAP from XGBoost. Returns (records, classes, original features)."""
    X = pre.transform(df[features])
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    contrib = contrib[:, :, :-1]                     # drop the bias column
    return contrib @ GROUP, X                        # sum one-hot columns per feature


def check_against_shap_library(df, n=300):
    """XGBoost's SHAP must add up to the model output and match the shap library."""
    values, X = shap_values(df.iloc[:n])
    margin = model.get_booster().predict(xgb.DMatrix(X), output_margin=True)
    bias = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :, -1]
    print(f"check additivity: max difference {np.abs(values.sum(2) + bias - margin).max():.2e}")

    # second opinion; older shap releases cannot read models from newer XGBoost
    try:
        import shap
        lib = np.asarray(shap.TreeExplainer(model).shap_values(X[:n]))   # (n, cols, classes)
    except ValueError as err:
        print("check vs shap library: skipped, it cannot read this model:", err)
        return
    lib = np.transpose(lib, (0, 2, 1)) @ GROUP
    print(f"check vs shap library: max difference {np.abs(values - lib).max():.2e}")


if __name__ == "__main__":
    XAI_DIR.mkdir(exist_ok=True)
    sets = {"train": xc.SPLITS / "train.parquet", "val": xc.SPLITS / "val.parquet",
            **xc.eval_sets()}

    check_against_shap_library(xc.read_split("val"))

    importance, timing = {}, []
    for name, path in sets.items():
        df = pd.read_parquet(path)
        start = time.perf_counter()
        values, _ = shap_values(df)
        seconds = time.perf_counter() - start
        timing.append({"set": name, "records": len(df), "seconds": seconds,
                       "seconds_per_1000": seconds / len(df) * 1000})

        table = pd.DataFrame(values.reshape(len(df), -1).astype("float32"), columns=SHAP_COLS)
        table[xc.LABEL] = df[xc.LABEL].to_numpy()
        if "attack_cat_orig" in df.columns:              # concept drift: true label too
            table["attack_cat_orig"] = df["attack_cat_orig"].to_numpy()
        table.to_parquet(XAI_DIR / f"{name}.parquet", index=False)

        # Task 15: influence of a feature = mean over records of |SHAP| summed over classes
        importance[name] = np.abs(values).sum(axis=1).mean(axis=0)
        print(f"{name}: {len(df)} records -> {table.shape[1]} columns in {seconds:.1f}s", flush=True)

    imp = pd.DataFrame(importance, index=features)
    imp = imp.sort_values("test_old_full", ascending=False)
    imp.to_csv(xc.RESULTS / "shap_importance.csv", index_label="feature")
    pd.DataFrame(timing).to_csv(xc.RESULTS / "shap_timing.csv", index=False)

    # project hypothesis: do the most influential features stay the same under shift?
    ref = imp["test_old_full"]
    top5 = set(ref.nlargest(5).index)
    stability = []
    for name in imp.columns:
        stability.append({"set": name,
                          "spearman_vs_old_test": spearmanr(ref, imp[name]).statistic,
                          "top5_overlap": len(top5 & set(imp[name].nlargest(5).index)),
                          "top5": " ".join(imp[name].nlargest(5).index)})
    stab = pd.DataFrame(stability)
    stab.to_csv(xc.RESULTS / "shap_importance_stability.csv", index=False)
    print("\nfeature ranking compared with the old test set:")
    print(stab[["set", "spearman_vs_old_test", "top5_overlap"]].round(3).to_string(index=False))

    # Task 15: individual predictions, three old-test records with different predictions
    test = xc.read_split("test_old_full")
    pred = xc.predict(bundle, test)
    examples = []
    for cls in ["Normal", "Exploits", "Generic"]:
        i = int(np.flatnonzero((pred == cls) & (test[xc.LABEL].to_numpy() == cls))[0])
        values, _ = shap_values(test.iloc[[i]])
        k = CLASSES.index(cls)
        for f, v in sorted(zip(features, values[0, k]), key=lambda t: -abs(t[1])):
            examples.append({"record": i, "true_label": test[xc.LABEL].iloc[i],
                             "predicted": cls, "feature": f,
                             "value": test[f].iloc[i], "shap_toward_predicted": v})
    pd.DataFrame(examples).to_csv(xc.RESULTS / "shap_example_records.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp.index[::-1], imp["test_old_full"][::-1])
    ax.set_xlabel("mean |SHAP| (summed over classes)")
    ax.set_title("Feature influence, tuned XGBoost, old test set")
    fig.tight_layout()
    fig.savefig(xc.RESULTS / "shap_importance.png", dpi=150)
    plt.close(fig)
    print("\nsaved tables to", XAI_DIR)