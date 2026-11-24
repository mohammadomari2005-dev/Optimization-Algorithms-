import pandas as pd

feat = pd.read_csv("data/raw/NUSW-NB15_features.csv", encoding="latin-1")
names = feat["Name"].str.strip().str.lower().tolist()
print("num names:", len(names))

df = pd.read_csv("data/raw/UNSW-NB15_1.csv", header=None, names=names, low_memory=False)
print("shape:", df.shape)

df["attack_cat"] = df["attack_cat"].fillna("Normal").str.strip()
print(df["attack_cat"].value_counts())