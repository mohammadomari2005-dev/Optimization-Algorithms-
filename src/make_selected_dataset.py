import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

SPLITS = Path(config.DATA_DIR) / "splits"
SCEN = Path(config.DATA_DIR) / "scenarios"
OUT = Path(config.DATA_DIR) / "selected"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(Path(config.RESULTS_DIR) / "ga_selected_features.csv")
    features = sel.loc[sel["selected"] == 1, "feature"].tolist()
    print("selected features:", len(features))

    files = list(SPLITS.glob("*.parquet")) + list(SCEN.glob("*.parquet"))
    for f in files:
        df = pd.read_parquet(f)
        keep = features + ["attack_cat"]
        if "attack_cat_orig" in df.columns:
            keep.append("attack_cat_orig")
        df[keep].to_parquet(OUT / f.name, index=False)
        print(f.name, df[keep].shape)