"""Task 20, emerging class (Reconnaissance, never seen in training).

(i)  Detection as unknown: a record is "Unknown" when the model's highest
     class probability is below a threshold. The threshold is chosen on the
     validation set only (which has no Reconnaissance): the value that flags
     a chosen share of known validation records (1%, 5% or 10%).
(ii) Update: add the labeled January Reconnaissance records (held_out) to the
     training data, retrain with the same settings, and test on February.

Run after tune_xgb_pso.py, shap_table.py and tune_xai_pso.py.
Outputs: results/unknown_detection.csv, results/emerging_update.csv,
         results/unknown_detection.png, rows in results/results.csv.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import xgb_common as xc   # first: it puts the project folder on the path
from evaluate import evaluate

EMERGING = xc.config.EMERGING_CLASS
FLAG_RATES = [0.01, 0.05, 0.10]       # share of known validation records flagged
MAIN_RATE = 0.05                      # the setting reported in the main tables

raw = joblib.load(xc.MODELS / "xgb_optimized.joblib")
xai = joblib.load(xc.MODELS / "xai_optimized.joblib")


def raw_proba(df):
    return raw["model"].predict_proba(raw["pre"].transform(df[raw["features"]]))


# probabilities on validation and on February (emerging_class), for both models
val = xc.read_split("val")
feb = pd.read_parquet(xc.SCENARIOS / "emerging_class.parquet")
X_val_xai, _ = xc.read_xai("val")
X_feb_xai, y_feb = xc.read_xai("emerging_class")
assert (y_feb == feb[xc.LABEL].to_numpy()).all()

models = {
    "XGBoost optimized": (raw_proba(val), raw_proba(feb), raw["encoder"]),
    "XAI optimized": (xai["model"].predict_proba(X_val_xai),
                      xai["model"].predict_proba(X_feb_xai), xai["encoder"]),
}

is_new = y_feb == EMERGING
rows = []
for name, (p_val, p_feb, encoder) in models.items():
    conf_val, conf_feb = p_val.max(axis=1), p_feb.max(axis=1)
    closed = encoder.inverse_transform(p_feb.argmax(axis=1))
    for rate in FLAG_RATES:
        threshold = np.quantile(conf_val, rate)          # chosen on validation only
        flagged = conf_feb < threshold
        pred = np.where(flagged, "Unknown", closed)
        truth = np.where(is_new, "Unknown", y_feb)       # Reconnaissance should be Unknown
        rows.append({
            "model": name, "val_flag_rate": rate, "threshold": threshold,
            "unknown_recall": flagged[is_new].mean(),    # Reconnaissance flagged
            "known_flagged": flagged[~is_new].mean(),    # false alarms on known classes
            "unknown_precision": is_new[flagged].mean() if flagged.any() else np.nan,
            "macro_f1_with_unknown": evaluate(truth, pred, f"{name} + unknown@{rate:.0%}",
                                              "emerging_class_unknown")[0]["macro_f1"],
        })
    # how confident is the model on the new class compared with known ones?
    print(f"{name}: median confidence, known {np.median(conf_feb[~is_new]):.3f} "
          f"vs {EMERGING} {np.median(conf_feb[is_new]):.3f}")

unknown = pd.DataFrame(rows)
unknown.to_csv(xc.RESULTS / "unknown_detection.csv", index=False)
print(unknown.round(3).to_string(index=False))

# (ii) update: add labeled January Reconnaissance, retrain, test on February
train = xc.read_split("train")
held_out = xc.read_split("held_out")
X_tr_xai, y_tr_xai = xc.read_xai("train")
X_ho_xai, y_ho_xai = xc.read_xai("emerging_class_january_control")   # = held_out

updated = {
    "XGBoost optimized + Recon": xc.predict(
        xc.train_bundle(pd.concat([train, held_out], ignore_index=True),
                        raw["features"], raw["params"]), feb),
    "XAI optimized + Recon": xc.predict_xai(
        xc.train_xai_bundle(np.vstack([X_tr_xai, X_ho_xai]),
                            np.concatenate([y_tr_xai, y_ho_xai]), xai["params"]), X_feb_xai),
}
update_rows = []
for name, pred in updated.items():
    row, _ = evaluate(y_feb, pred, name, "emerging_class")
    update_rows.append({"model": name, "accuracy": row["accuracy"], "macro_f1": row["macro_f1"],
                        f"{EMERGING}_recall": row.get(f"recall_{EMERGING}", 0.0),
                        f"{EMERGING}_precision": row.get(f"precision_{EMERGING}", 0.0)})
update = pd.DataFrame(update_rows)
update.to_csv(xc.RESULTS / "emerging_update.csv", index=False)
print("\nafter adding labeled January Reconnaissance:")
print(update.round(3).to_string(index=False))

# confidence plot for the report
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (name, (p_val, p_feb, _)) in zip(axes, models.items()):
    conf = p_feb.max(axis=1)
    bins = np.linspace(0, 1, 41)
    ax.hist(conf[~is_new], bins=bins, alpha=0.6, density=True, label="known classes")
    ax.hist(conf[is_new], bins=bins, alpha=0.6, density=True, label=EMERGING)
    ax.axvline(np.quantile(p_val.max(axis=1), MAIN_RATE), color="k", ls="--",
               label=f"threshold ({MAIN_RATE:.0%} of val flagged)")
    ax.set_title(name)
    ax.set_xlabel("highest class probability (February)")
axes[0].set_ylabel("density")
axes[0].legend()
fig.tight_layout()
fig.savefig(xc.RESULTS / "unknown_detection.png", dpi=150)
plt.close(fig)
