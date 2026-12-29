"""Concept drift P(Y|X) with unchanged class counts P(Y).

Takes 50,000 February records. Among the records with the largest smeansz,
attack records and Normal records exchange labels. Features never change.
The rate (15%, 30%, 45%) is the share of ATTACK records that exchange labels.
"""
import sys
from pathlib import Path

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


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new = pd.read_parquet(SPLITS / "new.parquet")
    new = new[new["attack_cat"] != config.EMERGING_CLASS].reset_index(drop=True)
    base = make_base(new, N_BASE)

    for rate in config.FLIP_RATES:
        d = swap_labels(base, rate)
        name = f"concept_drift_swap_{round(rate * 100)}.parquet"
        d.to_parquet(OUT_DIR / name, index=False)
        changed = (d["attack_cat"] != d["attack_cat_orig"]).mean()
        same = d["attack_cat"].value_counts().sort_index().equals(
            base["attack_cat"].value_counts().sort_index())
        print(f"{name}: rows={len(d)} changed={changed:.3f} same class counts={same}")