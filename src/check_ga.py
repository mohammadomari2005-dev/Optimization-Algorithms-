import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from ga_features import load_data

if __name__ == "__main__":
    X_train, y_train, X_val, y_val, original, groups = load_data()
    sel = pd.read_csv(Path(config.RESULTS_DIR) / "ga_selected_features.csv")
    sets = {"all 41": np.ones(len(original), dtype=int),
            "GA 17": sel["selected"].to_numpy()}
    labels = sorted(y_val.unique())

    for name, chrom in sets.items():
        cols = np.concatenate([groups[i] for i in np.flatnonzero(chrom)])
        scores = []
        for seed in range(5):
            clf = RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=seed)
            clf.fit(X_train[:, cols], y_train)
            pred = clf.predict(X_val[:, cols])
            scores.append(f1_score(y_val, pred, average="macro"))
        print(name, "macro-F1 over 5 seeds:", np.round(scores, 4),
              "mean", round(np.mean(scores), 4))
        per = f1_score(y_val, pred, average=None, labels=labels)
        print(dict(zip(labels, np.round(per, 3))))