"""Task 5: statistical shift tests, comparing January (old) with February and each scenario.

P(X)    PSI per feature (numeric: 10 quantile bins of January; categorical: per value),
        KS statistic for numeric features, and histograms of the most shifted features.
P(Y)    chi-square test of class counts against January, with Cramer's V as effect size.
P(Y|X)  kNN label check: for each record, the majority label of its 5 most similar
        January training records. Lower agreement than January itself means that
        similar inputs now carry different labels (concept drift).

Reference: test_old_full (January, natural class proportions). Analysis only:
no model is fitted on any of these files.

Outputs (results/): shift_psi.csv, shift_px_summary.csv, shift_py_chi2.csv,
shift_class_proportions.csv, shift_knn_labels.csv, shift_histograms.png
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.neighbors import NearestNeighbors

import xgb_common as xc   # first: it puts the project folder on the path

FEATURES = xc.ALL_FEATURES
NUMERIC = [f for f in FEATURES if f not in xc.CATEGORICAL]
LABEL = xc.LABEL
EPS = 1e-6
K = 5
KNN_SAMPLE = 5000


def psi_numeric(old, new, bins=10):
    edges = np.unique(np.quantile(old, np.linspace(0, 1, bins + 1)))[1:-1]
    a = np.bincount(np.searchsorted(edges, old, side="right"), minlength=len(edges) + 1) / len(old)
    b = np.bincount(np.searchsorted(edges, new, side="right"), minlength=len(edges) + 1) / len(new)
    a, b = a + EPS, b + EPS
    return float(np.sum((b - a) * np.log(b / a)))


def psi_categorical(old, new):
    cats = sorted(set(old) | set(new))
    a = old.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + EPS
    b = new.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + EPS
    return float(np.sum((b - a) * np.log(b / a)))


def cramers_v(table):
    chi2, p, _, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    return chi2, p, float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


if __name__ == "__main__":
    old = xc.read_split("test_old_full")
    sets = {"new (Feb, natural)": xc.SPLITS / "new.parquet", **xc.eval_sets()}
    del sets["test_old_full"]
    del sets["emerging_class"]          # same file as new.parquet

    # ---------- P(X): PSI and KS per feature ----------
    psi, ks, frames = {}, {}, {}
    for name, path in sets.items():
        df = pd.read_parquet(path)
        frames[name] = df
        psi[name] = {f: (psi_categorical(old[f].astype(str), df[f].astype(str))
                         if f in xc.CATEGORICAL else psi_numeric(old[f].to_numpy(), df[f].to_numpy()))
                     for f in FEATURES}
        ks[name] = {f: ks_2samp(old[f], df[f]).statistic for f in NUMERIC}
    psi = pd.DataFrame(psi)
    psi.to_csv(xc.RESULTS / "shift_psi.csv", index_label="feature")

    px = pd.DataFrame({
        "mean_psi": psi.mean(),
        "features_psi_over_0.2": (psi > 0.2).sum(),
        "features_psi_0.1_to_0.2": ((psi > 0.1) & (psi <= 0.2)).sum(),
        "top_psi_feature": psi.idxmax(),
        "top_psi": psi.max(),
        "mean_ks": pd.DataFrame(ks).mean(),
    })
    # P(X) inside one class, so a changed class mix does not count as feature shift
    normal_old = old[old[LABEL] == "Normal"]
    px["mean_psi_normal_only"] = [
        np.mean([psi_numeric(normal_old[f].to_numpy(), d.loc[d[LABEL] == "Normal", f].to_numpy())
                 for f in NUMERIC]) if (d[LABEL] == "Normal").any() else np.nan
        for d in frames.values()]
    px.to_csv(xc.RESULTS / "shift_px_summary.csv", index_label="set")

    # ---------- P(Y): chi-square on class counts ----------
    py_rows, props = [], {"January (test_old_full)": old[LABEL].value_counts(normalize=True)}
    for name, df in frames.items():
        table = pd.concat([old[LABEL].value_counts(), df[LABEL].value_counts()], axis=1).fillna(0)
        chi2, p, v = cramers_v(table)
        props[name] = df[LABEL].value_counts(normalize=True)
        py_rows.append({"set": name, "chi2": chi2, "p_value": p, "cramers_v": v,
                        "attack_share": (df[LABEL] != "Normal").mean(),
                        "classes": df[LABEL].nunique()})
    py = pd.DataFrame(py_rows)
    py.to_csv(xc.RESULTS / "shift_py_chi2.csv", index=False)
    pd.DataFrame(props).fillna(0).to_csv(xc.RESULTS / "shift_class_proportions.csv",
                                         index_label=LABEL)

    # ---------- P(Y|X): labels of similar records ----------
    pre = joblib.load(xc.MODELS / "preprocessor.joblib")      # fitted on train only
    train = xc.read_split("train")
    nn = NearestNeighbors(n_neighbors=K).fit(pre.transform(train))
    y_ref = train[LABEL].to_numpy()

    def knn_check(df, rng):
        df = df[df[LABEL] != xc.config.EMERGING_CLASS]        # no January neighbours exist
        df = df.sample(min(KNN_SAMPLE, len(df)), random_state=rng)
        dist, idx = nn.kneighbors(pre.transform(df))
        votes = pd.DataFrame(y_ref[idx]).mode(axis=1)[0].to_numpy()
        agree = votes == df[LABEL].to_numpy()
        return agree, dist[:, 0]

    # January against itself (validation set) gives the normal level of agreement
    base_agree, base_dist = knn_check(xc.read_split("val"), xc.config.SEED)
    close = np.median(base_dist)                              # "comparable" = this close or closer
    knn_rows = [{"set": "January (val)", "agreement": base_agree.mean(),
                 "agreement_close_pairs": base_agree[base_dist <= close].mean(),
                 "close_share": (base_dist <= close).mean()}]
    for name, df in frames.items():
        if (df[LABEL] != xc.config.EMERGING_CLASS).sum() == 0:   # only the unseen class
            continue
        agree, dist = knn_check(df, xc.config.SEED)
        knn_rows.append({"set": name, "agreement": agree.mean(),
                         "agreement_close_pairs": agree[dist <= close].mean(),
                         "close_share": (dist <= close).mean()})
        if "attack_cat_orig" in df.columns:                   # same records, true labels
            orig = df.assign(**{LABEL: df["attack_cat_orig"]})
            agree_o, _ = knn_check(orig, xc.config.SEED)
            knn_rows[-1]["agreement_before_flip"] = agree_o.mean()
    knn = pd.DataFrame(knn_rows)
    knn["drop_vs_january"] = knn["agreement"].iloc[0] - knn["agreement"]
    knn.to_csv(xc.RESULTS / "shift_knn_labels.csv", index=False)

    # ---------- histograms of the most shifted features ----------
    top = psi["new (Feb, natural)"].drop(xc.CATEGORICAL).nlargest(3).index.tolist()
    top += [f for f in psi["covariate_shift"].drop(xc.CATEGORICAL).nlargest(3).index if f not in top]
    fig, axes = plt.subplots(1, len(top), figsize=(4 * len(top), 3.5))
    for ax, f in zip(axes, top):
        data = [old[f], frames["new (Feb, natural)"][f], frames["covariate_shift"][f]]
        hi = np.quantile(np.concatenate([d.to_numpy() for d in data]), 0.99)
        bins = np.linspace(min(d.min() for d in data), hi, 40)
        for d, lab in zip(data, ["January", "February", "covariate shift"]):
            ax.hist(d.clip(upper=hi), bins=bins, density=True, histtype="step", lw=1.5, label=lab)
        ax.set_title(f"{f} (PSI Feb {psi.loc[f, 'new (Feb, natural)']:.2f}, "
                     f"cov {psi.loc[f, 'covariate_shift']:.2f})", fontsize=9)
        ax.set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(xc.RESULTS / "shift_histograms.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 220)
    print("P(X):\n", px.round(3).to_string())
    print("\nP(Y):\n", py.round(4).to_string(index=False))
    print("\nP(Y|X):\n", knn.round(3).to_string(index=False))
