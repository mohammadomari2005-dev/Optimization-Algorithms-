import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

SPLITS = Path(config.DATA_DIR) / "splits"
OUT_DIR = Path(config.DATA_DIR) / "scenarios"
FEATURES = ["ackdat", "ct_dst_src_ltm", "ct_srv_dst"]
N_TARGET = 50_000


def build_covariate_shift(train, new):
    """Return a February subset pushed toward high ct_dst_src_ltm,
    sampled inside each class so class proportions stay the same."""
    new = new[new["attack_cat"] != "Reconnaissance"].reset_index(drop=True)

    mu = train[FEATURES].mean()
    sd = train[FEATURES].std()
    z = (new[FEATURES] - mu) / sd

    new = new.assign(weight=np.exp(z["ct_dst_src_ltm"].clip(-3, 3)))
    frac = N_TARGET / len(new)

    parts = []
    for cat, g in new.groupby("attack_cat"):
        parts.append(g.sample(frac=frac, weights=g["weight"],
                              random_state=config.SEED))
    shifted = pd.concat(parts).drop(columns="weight")
    return new.drop(columns="weight"), shifted, mu, sd


if __name__ == "__main__":
    train = pd.read_parquet(SPLITS / "train.parquet")
    new_raw = pd.read_parquet(SPLITS / "new.parquet")

    new, shifted, mu, sd = build_covariate_shift(train, new_raw)

    print("new rows without Reconnaissance:", len(new))
    print("shifted rows:", len(shifted))

    print("\naverage z-score (new, before):\n", ((new[FEATURES] - mu) / sd).mean())
    print("average z-score (shifted, after):\n", ((shifted[FEATURES] - mu) / sd).mean())

    print("\nclass proportions, new vs shifted:")
    props = pd.DataFrame({
        "new": new["attack_cat"].value_counts(normalize=True),
        "shifted": shifted["attack_cat"].value_counts(normalize=True),
    }).round(4)
    print(props)

    # KS vs training (January): natural shift vs our scenario
    ks = pd.DataFrame({
        "ks_new": {c: ks_2samp(train[c], new[c]).statistic for c in FEATURES},
        "ks_shifted": {c: ks_2samp(train[c], shifted[c]).statistic for c in FEATURES},
    }).round(3)
    print("\nKS distance from train (January):\n", ks)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shifted.reset_index(drop=True).to_parquet(OUT_DIR / "covariate_shift.parquet", index=False)
    print("\nsaved:", OUT_DIR / "covariate_shift.parquet")