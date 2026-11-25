import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

SPLITS = Path(config.DATA_DIR) / "splits"
OUT_DIR = Path(config.DATA_DIR) / "scenarios"
ATTACK_SHARES = [0.20, 0.40]
N_TOTAL = 20_000


def label_shift(new, attack_share, n_total):
    normal = new[new["attack_cat"] == "Normal"]
    attacks = new[new["attack_cat"] != "Normal"]

    attack_mix = attacks["attack_cat"].value_counts(normalize=True)
    n_attack = round(attack_share * n_total)
    n_normal = n_total - n_attack

    parts = [normal.sample(n=n_normal, random_state=config.SEED)]
    for cat, share in attack_mix.items():
        rows_of_cat = attacks[attacks["attack_cat"] == cat]
        n_wanted = round(share * n_attack)
        n_take = min(n_wanted, len(rows_of_cat))
        parts.append(rows_of_cat.sample(n=n_take, random_state=config.SEED))

    result = pd.concat(parts)
    result = result.sample(frac=1, random_state=config.SEED).reset_index(drop=True)
    return result


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new_all = pd.read_parquet(SPLITS / "new.parquet")
    new = new_all[new_all["attack_cat"] != "Reconnaissance"].reset_index(drop=True)

    print("original attack share:", round((new["attack_cat"] != "Normal").mean(), 4))
    for share in ATTACK_SHARES:
        scenario = label_shift(new, share, N_TOTAL)
        name = f"label_shift_{round(share * 100)}.parquet"
        scenario.to_parquet(OUT_DIR / name, index=False)
        print(name, len(scenario), round((scenario["attack_cat"] != "Normal").mean(), 4))
        print(scenario["attack_cat"].value_counts())