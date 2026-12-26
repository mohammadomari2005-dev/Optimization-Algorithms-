"""Concept drift with unchanged class counts.

In the high-smeansz region, attack records and Normal records exchange labels.
The features never change and every class keeps the same number of rows.
The rate is the share of ATTACK records that exchange their label.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

OUT_DIR = Path(config.DATA_DIR) / "scenarios"
RULE_FEATURE = "smeansz"

# same 50,000 February rows as the first experiment, with their true labels
base = pd.read_parquet(OUT_DIR / "concept_drift_normalattack_15.parquet")
base["attack_cat"] = base["attack_cat_orig"]

ordered = base.sort_values(RULE_FEATURE, ascending=False, kind="stable")
attacks = ordered.index[ordered["attack_cat"] != "Normal"]
normals = ordered.index[ordered["attack_cat"] == "Normal"]

for rate in config.FLIP_RATES:
    n = round(rate * len(attacks))
    a, b = attacks[:n], normals[:n]

    d = base.copy()
    d.loc[b, "attack_cat"] = base.loc[a, "attack_cat"].to_numpy()
    d.loc[a, "attack_cat"] = "Normal"
    d["label"] = (d["attack_cat"] != "Normal").astype(int)

    same = d["attack_cat"].value_counts().sort_index().equals(
        base["attack_cat"].value_counts().sort_index())
    changed = (d["attack_cat"] != d["attack_cat_orig"]).mean()

    name = f"concept_drift_swap_{round(rate * 100)}.parquet"
    d.to_parquet(OUT_DIR / name, index=False)
    print(f"{name}: rows={len(d)} changed={changed:.3f} same class counts={same}")
