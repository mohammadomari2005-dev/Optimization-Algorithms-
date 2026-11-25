import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from preprocess import NOT_FEATURES, CATEGORICAL, MODELS_DIR

SPLITS = Path(config.DATA_DIR) / "splits"
LAMBDA = 0.02


def load_data():
    train = pd.read_parquet(SPLITS / "train.parquet")
    val = pd.read_parquet(SPLITS / "val.parquet")
    pre = joblib.load(MODELS_DIR / "preprocessor.joblib")

    X_train, X_val = pre.transform(train), pre.transform(val)
    names = list(pre.get_feature_names_out())
    original = [c for c in train.columns if c not in NOT_FEATURES]

    groups = []
    for f in original:
        if f in CATEGORICAL:
            idx = [i for i, n in enumerate(names) if n.startswith(f"cat__{f}_")]
        else:
            idx = [i for i, n in enumerate(names) if n == f"num__{f}"]
        groups.append(np.array(idx))

    assert sum(len(g) for g in groups) == len(names)
    return X_train, train["attack_cat"], X_val, val["attack_cat"], original, groups


def fitness(chrom, data):
    X_train, y_train, X_val, y_val, original, groups = data
    if chrom.sum() == 0:
        return -1.0, 0.0
    cols = np.concatenate([groups[i] for i in np.flatnonzero(chrom)])
    clf = RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=config.SEED)
    clf.fit(X_train[:, cols], y_train)
    f1 = f1_score(y_val, clf.predict(X_val[:, cols]), average="macro")
    return f1 - LAMBDA * chrom.sum() / len(original), f1

POP_SIZE = 30
GENERATIONS = 30
CX_PROB = 0.8
TOURNAMENT = 3
ELITE = 2


def tournament(pop, fits, rng):
    idx = rng.choice(len(pop), size=TOURNAMENT, replace=False)
    return pop[idx[np.argmax(fits[idx])]]


def crossover(a, b, rng):
    if rng.random() > CX_PROB:
        return a.copy(), b.copy()
    point = rng.integers(1, len(a))
    return (np.concatenate([a[:point], b[point:]]),
            np.concatenate([b[:point], a[point:]]))


def mutate(c, rng, rate):
    out = c.copy()
    flips = rng.random(len(c)) < rate
    out[flips] = 1 - out[flips]
    return out


def run_ga(data, seed):
    rng = np.random.default_rng(seed)
    n = len(data[4])
    mut_rate = 1 / n
    pop = rng.integers(0, 2, size=(POP_SIZE, n))
    cache = {}

    def score(c):
        key = tuple(c)
        if key not in cache:
            cache[key] = fitness(c, data)
        return cache[key]

    history = []
    for gen in range(GENERATIONS):
        res = [score(c) for c in pop]
        fits = np.array([r[0] for r in res])
        f1s = np.array([r[1] for r in res])
        b = fits.argmax()
        history.append({"generation": gen, "best_fitness": fits[b],
                        "best_f1": f1s[b], "n_features": int(pop[b].sum()),
                        "mean_fitness": fits.mean(), "evaluations": len(cache)})
        print(f"gen {gen:2d}  best fitness {fits[b]:.4f}  F1 {f1s[b]:.4f}  "
              f"features {int(pop[b].sum()):2d}  mean {fits.mean():.4f}")
        if gen == GENERATIONS - 1:
            break

        order = np.argsort(-fits)
        new_pop = [pop[i].copy() for i in order[:ELITE]]
        while len(new_pop) < POP_SIZE:
            p1, p2 = tournament(pop, fits, rng), tournament(pop, fits, rng)
            c1, c2 = crossover(p1, p2, rng)
            new_pop.append(mutate(c1, rng, mut_rate))
            if len(new_pop) < POP_SIZE:
                new_pop.append(mutate(c2, rng, mut_rate))
        pop = np.array(new_pop)

    best_key = max(cache, key=lambda k: cache[k][0])
    return np.array(best_key), cache[best_key], history


if __name__ == "__main__":
    data = load_data()
    original = data[4]
    n = len(original)

    start = time.time()
    best, (best_fit, best_f1), history = run_ga(data, config.SEED)
    print("\nGA time (seconds):", round(time.time() - start, 1))

    chosen = [f for f, bit in zip(original, best) if bit]
    print("selected features:", len(chosen), "of", n)
    print(chosen)
    print("best macro-F1:", round(best_f1, 4), "| fitness:", round(best_fit, 4))

    out_dir = Path(config.RESULTS_DIR)
    pd.DataFrame(history).to_csv(out_dir / "ga_history.csv", index=False)
    pd.DataFrame({"feature": original, "selected": best}).to_csv(
        out_dir / "ga_selected_features.csv", index=False)
    print("saved results")