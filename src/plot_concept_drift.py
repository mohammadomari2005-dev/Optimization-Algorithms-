import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from concept_drift_systematic import systematic_drift, SPLITS_DIR, FRACTIONS, LABEL

CLASSES = ["Normal", "Exploits", "Fuzzers", "DoS"]

new = pd.read_parquet(SPLITS_DIR / "new.parquet")
new = new[new[LABEL] != config.EMERGING_CLASS].reset_index(drop=True)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, f in zip(axes, FRACTIONS):
    d, region = systematic_drift(new, f)
    before = new.loc[region, LABEL].value_counts()
    after = d.loc[region, LABEL].value_counts()
    x = range(len(CLASSES))
    w = 0.4
    ax.bar([i - w / 2 for i in x], [before.get(c, 0) for c in CLASSES], w, label="before")
    ax.bar([i + w / 2 for i in x], [after.get(c, 0) for c in CLASSES], w, label="after")
    ax.set_xticks(list(x))
    ax.set_xticklabels(CLASSES)
    ax.set_title(f"{int(f * 100)}% region ({int(region.sum())} rows)")
    ax.set_ylabel("records")
    ax.legend()

fig.suptitle("Systematic concept drift: labels inside the affected region (largest sbytes)")
fig.tight_layout()
out = Path("results") / "concept_drift_region.png"
fig.savefig(out, dpi=150)
print("saved:", out)