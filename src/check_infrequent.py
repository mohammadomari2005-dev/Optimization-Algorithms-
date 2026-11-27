import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

SPLITS = Path(config.DATA_DIR) / "splits"
train = pd.read_parquet(SPLITS / "train.parquet")
new = pd.read_parquet(SPLITS / "new.parquet")
new = new[new["attack_cat"] != "Reconnaissance"]

for col in ["proto", "state", "service"]:
    share = train[col].value_counts(normalize=True)
    frequent = share[share >= 0.01].index      # same 1% rule as the encoder
    for name, d in [("train (Jan)", train), ("new (Feb)", new)]:
        print(col, name, round((~d[col].isin(frequent)).mean(), 4))