import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from ga_feature_selection import build_pre, LABEL

ROOT = Path(config.DATA_DIR).parent
OUT_DIR = Path(config.DATA_DIR) / "selected"
MODELS_DIR = ROOT / "models"

best = pd.read_csv(ROOT / "results" / "ga_best_features.csv")
FEATURES = best["feature"].tolist()
print(len(FEATURES), "selected features:", FEATURES)

OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

files = (sorted((Path(config.DATA_DIR) / "splits").glob("*.parquet"))
         + sorted((Path(config.DATA_DIR) / "scenarios").glob("*.parquet")))

for f in files:
    df = pd.read_parquet(f)
    keep = FEATURES + [LABEL] + (["attack_cat_orig"] if "attack_cat_orig" in df.columns else [])
    df[keep].to_parquet(OUT_DIR / f.name, index=False)
    print(f"{f.name}: {len(df)} rows -> {len(keep)} columns")

# preprocessor for the selected features, fitted on train ONLY
train = pd.read_parquet(OUT_DIR / "train.parquet")
pre = build_pre(FEATURES).fit(train[FEATURES])
joblib.dump(pre, MODELS_DIR / "preprocessor_selected.joblib")

val = pd.read_parquet(OUT_DIR / "val.parquet")
X_val = pre.transform(val[FEATURES])
print("train after preprocessing:", pre.transform(train[FEATURES]).shape)
print("val after preprocessing:", X_val.shape, "| NaN:", int(pd.DataFrame(X_val).isna().sum().sum()))
print("saved: models/preprocessor_selected.joblib")