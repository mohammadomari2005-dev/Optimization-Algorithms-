"""Concept drift P(Y|X): the same February records with changed labels.

Takes 50,000 February records (without Reconnaissance). Features never change;
attack_cat_orig keeps the true label. Three ways, each at 15%, 30% and 45%:

  swap          the main experiment. Among the records with the largest smeansz,
                attack and Normal records exchange labels. The rate is the share of
                ATTACK records that exchange, so class counts P(Y) stay the same and
                only 1.9%, 3.7% and 5.6% of all labels change.
  randomclass   the brief's suggestion: 15/30/45% of ALL labels flipped to a random
                other class. This also changes the class mix P(Y).
  normalattack  15/30/45% of ALL labels flipped between Normal and a random attack.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

SPLITS = Path(config.DATA_DIR) / "splits"
OUT_DIR = Path(config.DATA_DIR) / "scenarios"
N_BASE = 50_000
RULE_FEATURE = "smeansz"


def make_base(new, n_total):
    """Sample inside each class, so class proportions stay the same."""
    frac = n_total / len(new)
    parts = [g.sample(frac=frac, random_state=config.SEED)
             for _, g in new.groupby("attack_cat")]
    base = pd.concat(parts)
    return base.sample(frac=1, random_state=config.SEED).reset_index(drop=True)


def swap_labels(base, rate):
    ordered = base.sort_values(RULE_FEATURE, ascending=False, kind="stable")
    attacks = ordered.index[ordered["attack_cat"] != "Normal"]
    normals = ordered.index[ordered["attack_cat"] == "Normal"]
    n = round(rate * len(attacks))
    a, b = attacks[:n], normals[:n]

    out = base.copy()
    out["attack_cat_orig"] = base["attack_cat"]
    out.loc[b, "attack_cat"] = base.loc[a, "attack_cat"].to_numpy()  # Normal -> attack
    out.loc[a, "attack_cat"] = "Normal"                              # attack -> Normal
    out["label"] = (out["attack_cat"] != "Normal").astype(int)
    return out


def flip_labels(base, rate, mode, seed):
    """Flip rate x ALL labels: to any other class, or between Normal and an attack."""
    rng = np.random.default_rng(seed)
    labels = base["attack_cat"].to_numpy().copy()
    classes = np.array(sorted(set(labels)))
    attacks = classes[classes != "Normal"]
    idx = rng.choice(len(labels), size=round(rate * len(labels)), replace=False)

    for i in idx:
        if mode == "randomclass":
            labels[i] = rng.choice(classes[classes != labels[i]])
        else:   # normalattack
            labels[i] = rng.choice(attacks) if labels[i] == "Normal" else "Normal"

    out = base.copy()
    out["attack_cat_orig"] = base["attack_cat"]
    out["attack_cat"] = labels
    out["label"] = (out["attack_cat"] != "Normal").astype(int)
    return out


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new = pd.read_parquet(SPLITS / "new.parquet")
    new = new[new["attack_cat"] != config.EMERGING_CLASS].reset_index(drop=True)
    base = make_base(new, N_BASE)

    for rate in config.FLIP_RATES:
        pct = round(rate * 100)
        files = {"swap": swap_labels(base, rate),
                 "randomclass": flip_labels(base, rate, "randomclass", config.SEED + pct),
                 "normalattack": flip_labels(base, rate, "normalattack", config.SEED + pct)}
        for mode, d in files.items():
            name = f"concept_drift_{mode}_{pct}.parquet"
            d.to_parquet(OUT_DIR / name, index=False)
            changed = (d["attack_cat"] != d["attack_cat_orig"]).mean()
            share = (d["attack_cat"] != "Normal").mean()
            print(f"{name}: rows={len(d)} labels changed={changed:.3f} attack share={share:.3f}")
