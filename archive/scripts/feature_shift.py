import sys
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

IN_PATH = Path(config.DATA_DIR) / "clean_full.parquet"
DROP = ["label", "stime", "ltime", "attack_cat", "period"]


def feature_shift(df, n=20000):
    num = [c for c in df.select_dtypes("number").columns if c not in DROP]
    normal = df[df["attack_cat"] == "Normal"]
    old = normal[normal["period"] == "old"].sample(n, random_state=config.SEED)
    new = normal[normal["period"] == "new"].sample(n, random_state=config.SEED)
    ks = {c: ks_2samp(old[c].dropna(), new[c].dropna()).statistic for c in num}
    return pd.Series(ks).sort_values(ascending=False)


if __name__ == "__main__":
    df = pd.read_parquet(IN_PATH)
    ks = feature_shift(df)
    print(ks.head(15))
    out = Path(config.RESULTS_DIR) / "feature_shift_ks.csv"
    ks.to_csv(out, header=["ks_statistic"])
    print("saved:", out)