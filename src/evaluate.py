from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# absolute path, so scripts work from any folder
RESULTS_FILE = Path(__file__).resolve().parents[1] / "results" / "results.csv"


def evaluate(y_true, y_pred, model, scenario):
    labels = sorted(set(y_true) | set(y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_cls, r_cls, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)

    row = {"model": model, "scenario": scenario,
           "accuracy": accuracy_score(y_true, y_pred),
           "precision": p, "recall": r, "macro_f1": f1}
    for lab, pc, rc in zip(labels, p_cls, r_cls):
        row[f"precision_{lab}"] = pc
        row[f"recall_{lab}"] = rc

    df = pd.DataFrame([row])
    if RESULTS_FILE.exists():
        old = pd.read_csv(RESULTS_FILE)
        # rerunning replaces the old row for this model and scenario
        same = (old["model"] == model) & (old["scenario"] == scenario)
        df = pd.concat([old[~same], df], ignore_index=True)
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_FILE, index=False)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return row, cm
