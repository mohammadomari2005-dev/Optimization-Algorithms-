
"""Task 5 / brief hint on concept drift: retrain on swapped labels and compare SHAP.

The concept-drift files are the same February records with changed labels:
swapped (15/30/45% of the attack records exchange labels with Normal records)
or flipped (15/30/45% of all labels, to a random class or Normal <-> attack). Every file is
split the same way: 70% to train, 30% held out. The "before" model is trained on
the true labels (attack_cat_orig); each "after" model on one swapped file. All
use the GA features and the PSO-tuned XGBoost settings.

On the held-out records we compare:
  - scores against the swapped labels and against the true labels
  - SHAP feature ranking (Spearman, top-5 overlap) against the "before" model
  - per-record explanations: correlation of each record's SHAP vector

Outputs (results/): drift_retrain.csv, drift_shap_importance.csv, drift_shap_change.png
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score

import xgb_common as xc   # first: it puts the project folder on the path

MODES = ["swap", "randomclass", "normalattack"]
RATES = [15, 30, 45]
SHAP_SAMPLE = 5000
params = joblib.load(xc.MODELS / "xgb_optimized.joblib")["params"]
features = xc.SELECTED_FEATURES

files = {(m, r): pd.read_parquet(xc.SCENARIOS / f"concept_drift_{m}_{r}.parquet")
         for m in MODES for r in RATES}
first = files[(MODES[0], RATES[0])]
for df in files.values():           # same records in the same order in every file
    assert (df["attack_cat_orig"].to_numpy() == first["attack_cat_orig"].to_numpy()).all()

rng = np.random.default_rng(xc.config.SEED)
order = rng.permutation(len(first))
train_idx, test_idx = order[:int(0.7 * len(first))], order[int(0.7 * len(first)):]
shap_idx = test_idx[:SHAP_SAMPLE]
y_true_test = first["attack_cat_orig"].to_numpy()[test_idx]


def importance(values, classes):
    """mean |SHAP| per feature, summed over classes."""
    return pd.Series(np.abs(values).sum(axis=1).mean(axis=0), index=features)


def run(name, df, label_col):
    train = df.iloc[train_idx].assign(**{xc.LABEL: df[label_col].iloc[train_idx].to_numpy()})
    bundle = xc.train_bundle(train, features, params)
    test = df.iloc[test_idx]
    pred = xc.predict(bundle, test)
    values, classes = xc.shap_by_feature(bundle, df.iloc[shap_idx])
    print(f"trained {name}", flush=True)
    return {"pred": pred, "values": values, "classes": classes,
            "y_used": df[label_col].to_numpy()[test_idx]}


if __name__ == "__main__":
    models = {"before (true labels)": run("before", first, "attack_cat_orig")}
    for (m, r), df in files.items():
        models[f"{m}_{r}"] = run(f"{m}_{r}", df, xc.LABEL)

    ref = models["before (true labels)"]
    ref_imp = importance(ref["values"], ref["classes"])
    top5 = set(ref_imp.nlargest(5).index)
    rows, imps = [], {}
    for name, m in models.items():
        imp = importance(m["values"], m["classes"])
        imps[name] = imp
        # per record: SHAP vectors over the classes both models know, compared record by record
        common = [c for c in ref["classes"] if c in m["classes"]]
        a = ref["values"][:, [ref["classes"].index(c) for c in common], :].reshape(SHAP_SAMPLE, -1)
        b = m["values"][:, [m["classes"].index(c) for c in common], :].reshape(SHAP_SAMPLE, -1)
        a_c, b_c = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
        record_corr = (a_c * b_c).sum(1) / np.sqrt((a_c ** 2).sum(1) * (b_c ** 2).sum(1))
        mode, rate = name.rsplit("_", 1) if name != "before (true labels)" else ("none", 0)
        rows.append({
            "model": name, "mode": mode, "flip_rate": int(rate),
            "f1_vs_flipped_labels": f1_score(m["y_used"], m["pred"], average="macro", zero_division=0),
            "f1_vs_true_labels": f1_score(y_true_test, m["pred"], average="macro", zero_division=0),
            "accuracy_vs_true_labels": accuracy_score(y_true_test, m["pred"]),
            "total_shap_magnitude": imp.sum(),
            "spearman_ranking_vs_before": spearmanr(ref_imp, imp).statistic,
            "top5_overlap": len(top5 & set(imp.nlargest(5).index)),
            "top5": " ".join(imp.nlargest(5).index),
            "mean_record_shap_corr": float(np.nanmean(record_corr)),
        })

    res = pd.DataFrame(rows)
    res.to_csv(xc.RESULTS / "drift_retrain.csv", index=False)
    imps = pd.DataFrame(imps).sort_values("before (true labels)", ascending=False)
    imps.to_csv(xc.RESULTS / "drift_shap_importance.csv", index_label="feature")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    show = ["before (true labels)"] + [f"swap_{r}" for r in RATES]
    imps[show].plot.bar(ax=axes[0], width=0.8)
    axes[0].set_title("Feature influence after retraining (label swaps)")
    axes[0].set_ylabel("mean |SHAP|, summed over classes")
    plt.setp(axes[0].get_xticklabels(), rotation=45, ha="right")
    for mode in MODES:
        part = pd.concat([res[res["mode"] == "none"], res[res["mode"] == mode]])
        axes[1].plot(part["flip_rate"], part["mean_record_shap_corr"], marker="o", label=mode)
        axes[2].plot(part["flip_rate"], part["f1_vs_true_labels"], marker="o", label=f"{mode}, true labels")
        axes[2].plot(part["flip_rate"], part["f1_vs_flipped_labels"], marker="x", ls="--",
                     label=f"{mode}, changed labels")
    axes[1].set_title("Same records: SHAP similarity to the before model")
    axes[1].set_xlabel("rate (%): attacks swapped, or all labels flipped")
    axes[1].set_ylabel("mean correlation per record")
    axes[1].legend()
    axes[2].set_title("Held-out macro-F1")
    axes[2].set_xlabel("rate (%): attacks swapped, or all labels flipped")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(xc.RESULTS / "drift_shap_change.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 220)
    print(res.drop(columns=["top5"]).round(3).to_string(index=False))
    print(imps.round(2).to_string())