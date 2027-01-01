import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

train = pd.read_parquet(Path(config.DATA_DIR) / "splits" / "train.parquet")
na = train.isna().sum()
print("columns with NaN:\n", na[na > 0])
print("text columns:\n", train.select_dtypes("object").nunique())
print("service values:\n", train["service"].value_counts().head(10))