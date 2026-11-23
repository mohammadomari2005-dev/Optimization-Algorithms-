import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

RAW_DIR = Path(config.DATA_DIR) / "raw"
OUT_PATH = Path(config.DATA_DIR) / "clean_full.parquet"

# قبل هالرقم = يناير (قديم)، بعده = فبراير (جديد)
SPLIT_TIME = 1423000000


def load_raw():
    feat = pd.read_csv(RAW_DIR / "NUSW-NB15_features.csv", encoding="latin-1")
    cols = feat["Name"].str.strip().str.replace(" ", "", regex=False).tolist()
    print(len(cols))
    print(cols[43])   # should print ct_src_ltm
    print(cols[-2:])  # should print ['attack_cat', 'Label']   
    names = feat["Name"].str.strip().str.lower().tolist()
    parts = []
    for i in range(1, 5):
        d = pd.read_csv(RAW_DIR / f"UNSW-NB15_{i}.csv", header=None,
                        names=names, low_memory=False)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def clean(df):
    df = df.copy()
    # الليبل
    df["attack_cat"] = df["attack_cat"].fillna("Normal").str.strip()
    df["attack_cat"] = df["attack_cat"].replace({"Backdoor": "Backdoors"})
    # أعمدة رقمية فيها خانات فاضية نصية
    for c in ["ct_ftp_cmd", "ct_flw_http_mthd", "is_ftp_login"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # قيم لانهائية وتكرار
    df = df.replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.drop_duplicates()
    print("duplicates removed:", before - len(df))
    
    # أعمدة ما بتنفع كميزات
    df = df.drop(columns=["srcip", "dstip", "sport", "dsport"], errors="ignore")
    return df


def add_period(df):
    df = df.copy()
    df["period"] = np.where(df["stime"] < SPLIT_TIME, "old", "new")
    return df


if __name__ == "__main__":
    df = add_period(clean(load_raw()))
    print("shape:", df.shape)
    print(df["period"].value_counts())
    print(pd.crosstab(df["period"], df["attack_cat"]))
    df.to_parquet(OUT_PATH, index=False)
    print("saved:", OUT_PATH)