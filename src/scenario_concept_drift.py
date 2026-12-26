import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

SPLITS = Path(config.DATA_DIR) / "splits"
OUT_DIR = Path(config.DATA_DIR) / "scenarios"
N_BASE = 50_000


def make_base(new, n_total):
    frac = n_total / len(new)
    parts = []
    for cat, g in new.groupby("attack_cat"):
        parts.append(g.sample(frac=frac, random_state=config.SEED))
    base = pd.concat(parts)
    return base.sample(frac=1, random_state=config.SEED).reset_index(drop=True)


def flip_random_class(df, rate, seed):
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["attack_cat_orig"] = df["attack_cat"]

    classes = np.array(sorted(df["attack_cat"].unique()))
    codes = pd.Categorical(df["attack_cat"], categories=classes).codes.astype(int)
    k = len(classes)

    n_flip = round(rate * len(df))
    idx = rng.choice(len(df), size=n_flip, replace=False)
    offset = rng.integers(1, k, size=n_flip)
    codes[idx] = (codes[idx] + offset) % k

    out["attack_cat"] = classes[codes]
    return out


def flip_normal_attack(df, rate, seed):
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["attack_cat_orig"] = df["attack_cat"]

    labels = df["attack_cat"].to_numpy().copy()
    attack_classes = np.array(sorted(c for c in set(labels) if c != "Normal"))

    n_flip = round(rate * len(df))
    idx = rng.choice(len(df), size=n_flip, replace=False)

    old = labels[idx]
    new_labels = old.copy()
    was_normal = old == "Normal"
    new_labels[~was_normal] = "Normal"
    new_labels[was_normal] = rng.choice(attack_classes, size=was_normal.sum())

    labels[idx] = new_labels
    out["attack_cat"] = labels
    out["label"] = (out["attack_cat"] != "Normal").astype(int)
    return out


MODES = {"randomclass": flip_random_class, "normalattack": flip_normal_attack}


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new_all = pd.read_parquet(SPLITS / "new.parquet")
    new = new_all[new_all["attack_cat"] != "Reconnaissance"].reset_index(drop=True)

    base = make_base(new, N_BASE)
    print("base rows:", len(base),
          "attack share:", round((base["attack_cat"] != "Normal").mean(), 4))

    for mode, func in MODES.items():
        for rate in config.FLIP_RATES:
            seed = config.SEED + round(rate * 100)
            d = func(base, rate, seed)
            name = f"concept_drift_{mode}_{round(rate * 100)}.parquet"
            d.to_parquet(OUT_DIR / name, index=False)
            changed = (d["attack_cat"] != d["attack_cat_orig"]).mean()
            share = (d["attack_cat"] != "Normal").mean()
            print(f"{name}: rows={len(d)} changed={changed:.3f} attack share={share:.3f}")