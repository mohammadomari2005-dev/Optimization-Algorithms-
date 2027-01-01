import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

DATA = Path(config.DATA_DIR)
SPLITS = DATA / "splits"
SCEN = DATA / "scenarios"
OUT = Path(config.RESULTS_DIR) / "plots"
NOT_FEATURES = ["label", "stime", "ltime", "attack_cat", "attack_cat_orig", "period"]
RATES = [round(r * 100) for r in config.FLIP_RATES]
MODES = ["swap"]


def read(folder, name):
    return pd.read_parquet(folder / f"{name}.parquet")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved:", name)


def heatmap(ax, table, fmt, title):
    values = table.to_numpy(dtype=float)
    ax.imshow(values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=45, ha="right")
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_yticks(range(table.shape[0]), table.index)
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=8,
                color="white" if v > values.max() / 2 else "black")
    ax.set_title(title)


def ecdf(ax, series, label):
    x = np.sort(series.to_numpy())
    ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=label)


def ks_table(a, b):
    feats = [c for c in a.select_dtypes("number").columns if c not in NOT_FEATURES]
    return pd.Series({c: ks_2samp(a[c], b[c]).statistic for c in feats})


# 1 + 2: the full dataset over time
def plot_overview(df):
    t = pd.to_datetime(df["stime"], unit="s").dt.floor("h")
    kind = np.where(df["attack_cat"] == "Normal", "Normal", "Attack")
    hourly = pd.crosstab(t, kind)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    for ax, period, month in zip(axes, ["old", "new"], ["January", "February"]):
        part = hourly[hourly.index.isin(t[df["period"] == period].unique())]
        x = np.arange(len(part))
        for col in part.columns:
            ax.plot(x, part[col], marker=".", label=col)
        step = max(1, len(part) // 8)
        ax.set_xticks(x[::step], part.index[::step].strftime("%d %b %H:00"))
        ax.tick_params(axis="x", labelrotation=45)
        ax.set_title(f"Flows per hour, {month} ({period})")
        ax.legend()
    save(fig, "01_timeline")

    counts = pd.crosstab(df["attack_cat"], df["period"])[["old", "new"]]
    fig, ax = plt.subplots(figsize=(11, 4))
    counts.sort_values("new", ascending=False).plot.bar(ax=ax, logy=True)
    ax.set_title("Class counts by period (log scale)")
    ax.set_xlabel("")
    save(fig, "02_class_counts")


# 3: P(Y) for every dataset
def plot_class_proportions():
    sets = {"train": read(SPLITS, "train"), "test_old": read(SPLITS, "test_old_full")}
    for f in sorted(SCEN.glob("*.parquet")):
        sets[f.stem] = read(SCEN, f.stem)
    props = pd.DataFrame({n: d["attack_cat"].value_counts(normalize=True) * 100
                          for n, d in sets.items()}).fillna(0).T
    fig, ax = plt.subplots(figsize=(12, 7))
    heatmap(ax, props, ".1f", "Class proportions (%) in each dataset")
    save(fig, "03_class_proportions")


# 4 + 5: natural January -> February shift, Normal traffic only
def plot_natural_shift(df):
    normal = df[df["attack_cat"] == "Normal"]
    old = normal[normal["period"] == "old"].sample(20000, random_state=config.SEED)
    new = normal[normal["period"] == "new"].sample(20000, random_state=config.SEED)
    ks = ks_table(old, new).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ks.head(15)[::-1].plot.barh(ax=ax)
    ax.set_title("Top 15 shifted features (Normal traffic, Jan vs Feb)")
    ax.set_xlabel("KS statistic")
    save(fig, "04_ks_natural")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, c in zip(axes.flat, ks.head(6).index):
        ecdf(ax, old[c], "January")
        ecdf(ax, new[c], "February")
        ax.set_xscale("symlog", linthresh=1e-3 if old[c].max() < 10 else 1)
        ax.set_title(f"{c} (KS={ks[c]:.2f})")
        ax.legend()
    save(fig, "05_ecdf_top_features")


# 6: constructed covariate shift
def plot_covariate():
    train = read(SPLITS, "train")
    new = read(SPLITS, "new")
    new = new[new["attack_cat"] != config.EMERGING_CLASS]
    shifted = read(SCEN, "covariate_shift")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, c in zip(axes, ["ct_dst_src_ltm", "ackdat", "ct_srv_dst"]):
        ecdf(ax, train[c], "train (Jan)")
        ecdf(ax, new[c], "February")
        ecdf(ax, shifted[c], "shifted")
        ax.set_xscale("symlog", linthresh=1e-3 if c == "ackdat" else 1)
        ax.set_title(c)
        ax.legend()
    save(fig, "06_covariate_shift")


# 7 + 8: concept drift
def plot_concept_drift(pre):
    share = pd.DataFrame(
        {m: [(read(SCEN, f"concept_drift_{m}_{r}")["attack_cat"] != "Normal").mean()
             for r in RATES] for m in MODES}, index=RATES)

    # "similar records": nearest January training record of each February record
    train = read(SPLITS, "train")
    knn = NearestNeighbors(n_neighbors=1).fit(pre.transform(train))
    agreement = {}
    for m in MODES:
        values = []
        for r in RATES:
            d = read(SCEN, f"concept_drift_{m}_{r}").sample(5000, random_state=config.SEED)
            _, idx = knn.kneighbors(pre.transform(d))
            near = train["attack_cat"].to_numpy()[idx[:, 0]]
            if not values:  # 0% = same rows with their original labels
                values.append((near == d["attack_cat_orig"].to_numpy()).mean())
            values.append((near == d["attack_cat"].to_numpy()).mean())
        agreement[m] = values
    agreement = pd.DataFrame(agreement, index=[0] + RATES)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    share.plot(ax=axes[0], marker="o")
    axes[0].set_title("Attack share (unchanged by swapping)")
    agreement.plot(ax=axes[1], marker="o")
    axes[1].set_title("Label agreement with most similar January record")
    for ax in axes:
        ax.set_xlabel("attack records swapped (%)")
        ax.set_ylim(0, 1)
    save(fig, "07_concept_drift")

    fig, axes = plt.subplots(1, len(MODES), figsize=(8, 6), squeeze=False)
    for ax, m in zip(axes[0], MODES):
        d = read(SCEN, f"concept_drift_{m}_{RATES[-1]}")
        table = pd.crosstab(d["attack_cat_orig"], d["attack_cat"], normalize="index")
        heatmap(ax, table, ".2f", f"{m} {RATES[-1]}%: original (row) to new (column)")
    save(fig, "08_label_transitions")


# 9: emerging class in 2D (PCA fitted on training data only)
def plot_emerging(pre):
    train = read(SPLITS, "train")
    held = read(SPLITS, "held_out")
    new = read(SPLITS, "new")
    recon = new[new["attack_cat"] == config.EMERGING_CLASS]
    pca = PCA(n_components=2, random_state=config.SEED).fit(pre.transform(train))
    groups = [
        ("train Normal", train[train["attack_cat"] == "Normal"].sample(2000, random_state=config.SEED)),
        ("train attacks", train[train["attack_cat"] != "Normal"].sample(2000, random_state=config.SEED)),
        ("Jan Reconnaissance (held out)", held),
        ("Feb Reconnaissance", recon),
    ]
    fig, ax = plt.subplots(figsize=(9, 7))
    for label, d in groups:
        p = pca.transform(pre.transform(d))
        ax.scatter(p[:, 0], p[:, 1], s=8, alpha=0.4, label=label)
    var = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({var[0]:.0f}% variance)")
    ax.set_ylabel(f"PC2 ({var[1]:.0f}% variance)")
    ax.set_title("Emerging class compared with known traffic")
    ax.legend()
    save(fig, "09_emerging_pca")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    full = pd.read_parquet(DATA / "clean_full.parquet")
    pre = joblib.load(DATA.parent / "models" / "preprocessor.joblib")

    plot_overview(full)
    plot_class_proportions()
    plot_natural_shift(full)
    plot_covariate()
    plot_concept_drift(pre)
    plot_emerging(pre)
    print("all plots in:", OUT)