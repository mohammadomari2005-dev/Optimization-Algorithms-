import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

SPLITS = Path(config.DATA_DIR) / "splits"
OUT_DIR = Path(config.DATA_DIR) / "scenarios"

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    new = pd.read_parquet(SPLITS / "new.parquet")
    held_out = pd.read_parquet(SPLITS / "held_out.parquet")

    new.to_parquet(OUT_DIR / "emerging_class.parquet", index=False)
    held_out.to_parquet(OUT_DIR / "emerging_class_january_control.parquet", index=False)

    rec = (new["attack_cat"] == "Reconnaissance").sum()
    print("emerging_class.parquet rows:", len(new), "| Reconnaissance rows:", rec)
    print("share of Reconnaissance:", round(rec / len(new), 4))
    print("control (January Reconnaissance) rows:", len(held_out))