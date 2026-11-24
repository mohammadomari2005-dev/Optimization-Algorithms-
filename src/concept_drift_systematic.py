import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

SPLITS_DIR = Path(config.DATA_DIR) / "splits"
FRACTIONS = [0.15, 0.30, 0.45]
LABEL = config.LABEL_COL
KEY = "sbytes"
SWAP = {"Normal": "Exploits", "Exploits": "Normal"}


def systematic_drift(df, frac):
    """منطقة = أعلى frac من السجلات حسب KEY. بالمنطقة بنطبق قاعدة SWAP على الكل."""
    out = df.copy()
    rank = out[KEY].rank(method="first", ascending=False)
    region = rank <= int(len(out) * frac)
    out.loc[region, LABEL] = out.loc[region, LABEL].map(lambda x: SWAP.get(x, x))
    return out, region


if __name__ == "__main__":
    new = pd.read_parquet(SPLITS_DIR / "new.parquet")
    new = new[new[LABEL] != config.EMERGING_CLASS].reset_index(drop=True)
    print("base rows:", len(new))

    for f in FRACTIONS:
        d, region = systematic_drift(new, f)
        name = f"new_driftS_{int(f * 100)}"
        d.to_parquet(SPLITS_DIR / f"{name}.parquet", index=False)
        print(f"\n{name}: region = {int(region.sum())} rows, "
              f"labels changed overall = {(d[LABEL] != new[LABEL]).mean():.3f}")
        print("labels inside region BEFORE:")
        print(new.loc[region, LABEL].value_counts().head(4))
        print("labels inside region AFTER:")
        print(d.loc[region, LABEL].value_counts().head(4))