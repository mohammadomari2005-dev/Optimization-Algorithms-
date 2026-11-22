import pandas as pd

feat = pd.read_csv("data/raw/NUSW-NB15_features.csv", encoding="latin-1")
names = feat["Name"].str.strip().str.lower().tolist()

parts = [pd.read_csv(f"data/raw/UNSW-NB15_{i}.csv", header=None,
                     names=names, low_memory=False) for i in range(1, 5)]
df = pd.concat(parts, ignore_index=True)
df["attack_cat"] = df["attack_cat"].fillna("Normal").str.strip()
df["attack_cat"] = df["attack_cat"].replace({"Backdoor": "Backdoors"})

df["date"] = pd.to_datetime(df["stime"], unit="s").dt.date
print(df["date"].value_counts().sort_index())
print(pd.crosstab(df["date"], df["attack_cat"]))