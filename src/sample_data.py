import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from split_data import split_data, IN_PATH


OUT_DIR = Path(config.DATA_DIR) / "splits"
NORMAL_TRAIN = 30_000
NORMAL_VAL = 6_500
NEW_SIZE = 150_000

# attack types under 1% of the training data: removed from every split and
# kept in a separate file (data/rare_classes.parquet)
RARE_CLASSES = ["Analysis", "Backdoors", "Shellcode", "Worms"]
RARE_PATH = Path(config.DATA_DIR) / "rare_classes.parquet"


def cap_normal(d, n):
    normal = d[d["attack_cat"] == "Normal"]
    normal = normal.sample(n=min(n, len(normal)), random_state=config.SEED)
    attacks = d[d["attack_cat"] != "Normal"]
    out = pd.concat([normal, attacks])
    return out.sample(frac=1, random_state=config.SEED).reset_index(drop=True)


def sample_new(new, size):
    frac = min(1.0, size / len(new))
    s = new.groupby("attack_cat", group_keys=False).sample(
        frac=frac, random_state=config.SEED)
    return s.sort_values("stime").reset_index(drop=True)


if __name__ == "__main__":
    df = pd.read_parquet(IN_PATH)

    is_rare = df["attack_cat"].isin(RARE_CLASSES)
    df[is_rare].reset_index(drop=True).to_parquet(RARE_PATH, index=False)
    print("rare classes set aside:\n", pd.crosstab(df[is_rare]["attack_cat"], df[is_rare]["period"]))
    df = df[~is_rare]

    train, val, test_old, new, held_out = split_data(df)

    out = {
        "train": cap_normal(train, NORMAL_TRAIN),
        "val": cap_normal(val, NORMAL_VAL),
        "test_old_full": test_old.reset_index(drop=True),
        "new": sample_new(new, NEW_SIZE),
        "held_out": held_out.reset_index(drop=True),
    }
    skip = ["label", "attack_cat", "period", "stime", "ltime"]
    cols = [c for c in out["train"].columns if c not in skip]
    seen = out["train"][cols].drop_duplicates()

    for name in ["val", "test_old_full"]:
        d = out[name]
        match = d[cols].merge(seen, how="left", indicator=True)
        dup = (match["_merge"] == "both").to_numpy()
        print(f"{name}: removed {dup.sum()} rows already in train")
        out[name] = d[~dup].reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in out.items():
        d.to_parquet(OUT_DIR / f"{name}.parquet", index=False)
        print(f"{name}: {len(d)} rows")

    table = pd.DataFrame({n: d["attack_cat"].value_counts()
                          for n, d in out.items()}).fillna(0).astype(int)
    print(table)
