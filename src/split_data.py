import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

IN_PATH = Path(config.DATA_DIR) / "clean_full.parquet"


def split_data(df):
    em = config.EMERGING_CLASS
    old = df[df["period"] == "old"]
    new = df[df["period"] == "new"].sort_values("stime").reset_index(drop=True)

    # الكلاس الجديد من الفترة القديمة: نحطه على جنب
    held_out = old[old["attack_cat"] == em]
    old = old[old["attack_cat"] != em]

    # 70% تدريب، 15% validation، 15% test (مع الحفاظ على نسب الكلاسات)
    train, rest = train_test_split(
        old, test_size=0.30, stratify=old["attack_cat"], random_state=config.SEED)
    val, test_old = train_test_split(
        rest, test_size=0.50, stratify=rest["attack_cat"], random_state=config.SEED)
    return train, val, test_old, new, held_out


if __name__ == "__main__":
    df = pd.read_parquet(IN_PATH)
    train, val, test_old, new, held_out = split_data(df)

    splits = {"train": train, "val": val, "test_old": test_old,
              "new": new, "held_out": held_out}
    for name, d in splits.items():
        print(f"{name}: {len(d)} rows")

    table = pd.DataFrame({name: d["attack_cat"].value_counts()
                          for name, d in splits.items()}).fillna(0).astype(int)
    print(table)