import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

SPLITS_DIR = Path(config.DATA_DIR) / "splits"
FRACTIONS = [0.15, 0.30, 0.45]
LABEL = config.LABEL_COL


def flip_labels(df, frac, seed=config.SEED):
    """بيقلب ليبل نسبة frac من السجلات لكلاس تاني، والميزات بتضل نفسها."""
    rng = np.random.default_rng(seed)
    classes = sorted(df[LABEL].unique())
    labels = df[LABEL].to_numpy().copy()
    idx = rng.choice(len(df), size=int(len(df) * frac), replace=False)
    for i in idx:
        others = [c for c in classes if c != labels[i]]
        labels[i] = rng.choice(others)
    out = df.copy()
    out[LABEL] = labels
    return out


if __name__ == "__main__":
    new = pd.read_parquet(SPLITS_DIR / "new.parquet")
    new = new[new[LABEL] != config.EMERGING_CLASS].reset_index(drop=True)
    print("base rows:", len(new))

    table = {"original": new[LABEL].value_counts()}
    for f in FRACTIONS:
        d = flip_labels(new, f)
        changed = (d[LABEL] != new[LABEL]).mean()
        name = f"new_drift_{int(f * 100)}"
        d.to_parquet(SPLITS_DIR / f"{name}.parquet", index=False)
        print(f"{name}: labels changed = {changed:.3f}")
        table[name] = d[LABEL].value_counts()

    print(pd.DataFrame(table).fillna(0).astype(int))