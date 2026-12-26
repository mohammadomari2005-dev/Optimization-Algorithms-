import sys
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

SPLITS = Path(config.DATA_DIR) / "splits"
SCEN = Path(config.DATA_DIR) / "scenarios"
NOT_FEATURES = ["label", "stime", "ltime", "attack_cat", "attack_cat_orig", "period"]


def numeric_features(df):
    return [c for c in df.select_dtypes("number").columns if c not in NOT_FEATURES]


def summarize(name, df, train, feats):
    ks = {c: ks_2samp(train[c], df[c]).statistic for c in feats}
    ks = pd.Series(ks).sort_values(ascending=False)
    row = {
        "dataset": name,
        "rows": len(df),
        "attack_share": round((df["attack_cat"] != "Normal").mean(), 4),
        "has_reconnaissance": bool((df["attack_cat"] == "Reconnaissance").any()),
        "mean_ks": round(ks.mean(), 4),
        "max_ks": round(ks.iloc[0], 4),
        "top_ks_feature": ks.index[0],
    }
    if "attack_cat_orig" in df.columns:
        row["labels_changed"] = round((df["attack_cat"] != df["attack_cat_orig"]).mean(), 4)

    original = df["attack_cat_orig"] if "attack_cat_orig" in df.columns else df["attack_cat"]
    normal = df[original == "Normal"]
    train_normal = train[train["attack_cat"] == "Normal"]
    if len(normal) > 0:
        ks_normal = [ks_2samp(train_normal[c], normal[c]).statistic for c in feats]
        row["mean_ks_normal"] = round(sum(ks_normal) / len(ks_normal), 4)
    return row


if __name__ == "__main__":
    train = pd.read_parquet(SPLITS / "train.parquet")
    feats = numeric_features(train)

    rows = [summarize("train (Jan, reference)", train, train, feats)]
    rows.append(summarize("test_old_full (Jan)", pd.read_parquet(SPLITS / "test_old_full.parquet"), train, feats))
    rows.append(summarize("new (Feb, all)", pd.read_parquet(SPLITS / "new.parquet"), train, feats))

    for f in sorted(SCEN.glob("*.parquet")):
        rows.append(summarize(f.stem, pd.read_parquet(f), train, feats))

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print(table)

    out = Path(config.RESULTS_DIR) / "scenario_comparison.csv"
    table.to_csv(out, index=False)
    print("saved:", out)

    # class proportions per dataset (P(Y))
    props = {}
    for name, path in [("train", SPLITS / "train.parquet"), ("new", SPLITS / "new.parquet")]:
        props[name] = pd.read_parquet(path)["attack_cat"].value_counts(normalize=True)
    for f in sorted(SCEN.glob("*.parquet")):
        props[f.stem] = pd.read_parquet(f)["attack_cat"].value_counts(normalize=True)
    props = pd.DataFrame(props).fillna(0).round(4)
    props.to_csv(Path(config.RESULTS_DIR) / "scenario_class_proportions.csv")
    print(props)