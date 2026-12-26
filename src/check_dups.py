import pandas as pd

train = pd.read_parquet("data/splits/train.parquet")
test = pd.read_parquet("data/splits/test_old_full.parquet")
skip = ["label", "attack_cat", "period", "stime", "ltime"]
cols = [c for c in train.columns if c not in skip]

m = test[cols].merge(train[cols].drop_duplicates(), how="left", indicator=True)
n = (m["_merge"] == "both").sum()
print(f"{n} of {len(test)} test rows also appear in train ({n / len(test):.2%})")

dup = (m["_merge"] == "both").to_numpy()
table = pd.DataFrame({
    "test_rows": test["attack_cat"].value_counts(),
    "also_in_train": test.loc[dup, "attack_cat"].value_counts(),
}).fillna(0).astype(int)
table["percent"] = (table["also_in_train"] / table["test_rows"] * 100).round(2)
print(table)