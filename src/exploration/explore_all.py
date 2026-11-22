import pandas as pd

feat = pd.read_csv("data/raw/NUSW-NB15_features.csv", encoding="latin-1")
names = feat["Name"].str.strip().str.lower().tolist()

parts = []
for i in range(1, 5):
    d = pd.read_csv(f"data/raw/UNSW-NB15_{i}.csv", header=None, names=names, low_memory=False)
    print(f"file {i}: rows={len(d)}, stime {d['stime'].min()} -> {d['stime'].max()}")
    parts.append(d)

df = pd.concat(parts, ignore_index=True)
df["attack_cat"] = df["attack_cat"].fillna("Normal").str.strip()
df["attack_cat"] = df["attack_cat"].replace({"Backdoor": "Backdoors"})

print("total shape:", df.shape)
print(df["attack_cat"].value_counts())
print("overall stime:", df["stime"].min(), "->", df["stime"].max())