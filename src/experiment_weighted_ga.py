import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from ga_feature_selection import (
    evaluate_subset as evaluate_original,
    FEATURES, LAMBDA, build_pre,
    train, val, LABEL
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

POP_SIZE = 20
GENERATIONS = 25
ELITE = 2              # best chromosomes copied unchanged to the next generation
TOURNAMENT_K = 3
CROSSOVER_PROB = 0.8
MUTATION_PROB = 0.05   # chance to flip each bit
SEEDS = [42, 43, 44]
N = len(FEATURES)
MODE = sys.argv[2] if len(sys.argv) > 2 else "weighted"

if MODE not in ("original", "weighted"):
    raise ValueError("Choose original or weighted")

ALPHA = 0.5

RESULTS = (
    Path(config.DATA_DIR).parent
    / "results"
    / "ga_weighting"
    / MODE
)

if len(sys.argv) > 1 and sys.argv[1] == "quick":
    GENERATIONS = 3
    SEEDS = [42]
    RESULTS = RESULTS / "quick"

print("GA Mode:", MODE)

counts = train[LABEL].value_counts()

class_weights = (
    len(train) / (len(counts) * counts)
) ** ALPHA

sample_weights = train[LABEL].map(class_weights).to_numpy(
    dtype=float
)

sample_weights /= sample_weights.mean()


def evaluate_subset(mask, n_trees=50):

    if MODE == "original":
        return evaluate_original(mask, n_trees=n_trees)

    cols = [f for f, m in zip(FEATURES, mask) if m]

    if not cols:
        return 0.0, 0.0

    pre = build_pre(cols)

    X_tr = pre.fit_transform(train[cols])
    X_va = pre.transform(val[cols])

    clf = RandomForestClassifier(
        n_estimators=n_trees,
        n_jobs=-1,
        random_state=config.SEED
    )

    clf.fit(
        X_tr,
        train[LABEL],
        sample_weight=sample_weights
    )

    predictions = clf.predict(X_va)

    f1 = f1_score(
        val[LABEL],
        predictions,
        average="macro",
        zero_division=0
    )

    fitness = f1 - LAMBDA * len(cols) / len(FEATURES)

    return f1, fitness

def tournament(pop, fits, rng):
    idx = rng.choice(len(pop), size=TOURNAMENT_K, replace=False)
    return pop[idx[np.argmax(fits[idx])]]


def run_ga(seed):
    rng = np.random.default_rng(seed)
    cache = {}

    def fit_of(ch):
        key = tuple(int(x) for x in ch)
        if key not in cache:
            cache[key] = evaluate_subset(key)   # (macro-F1, fitness)
        return cache[key]

    pop = [rng.integers(0, 2, size=N) for _ in range(POP_SIZE - 1)]
    pop.append(np.ones(N, dtype=int))           # include "all features"
    history = []

    for gen in range(GENERATIONS + 1):
        fits = np.array([fit_of(c)[1] for c in pop])
        history.append({"seed": seed, "generation": gen,
                        "best_fitness": fits.max(), "mean_fitness": fits.mean(),
                        "evaluations": len(cache)})
        print(f"seed {seed} gen {gen:2d}: best={fits.max():.4f} "
              f"mean={fits.mean():.4f} evals={len(cache)}", flush=True)
        if gen == GENERATIONS:
            break

        order = np.argsort(-fits)
        new_pop = [pop[i].copy() for i in order[:ELITE]]
        while len(new_pop) < POP_SIZE:
            p1 = tournament(pop, fits, rng)
            p2 = tournament(pop, fits, rng)
            if rng.random() < CROSSOVER_PROB:   # uniform crossover
                mask = rng.integers(0, 2, size=N).astype(bool)
                c1, c2 = np.where(mask, p1, p2), np.where(mask, p2, p1)
            else:
                c1, c2 = p1.copy(), p2.copy()
            for c in (c1, c2):
                flip = rng.random(N) < MUTATION_PROB
                c[flip] = 1 - c[flip]
                new_pop.append(c)
        pop = new_pop[:POP_SIZE]

    best = max(cache, key=lambda k: cache[k][1])
    return best, cache[best], history


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    runs, all_hist = [], []
    t0 = time.time()
    for seed in SEEDS:
        best, (f1, fit), hist = run_ga(seed)
        sel = [f for f, m in zip(FEATURES, best) if m]
        runs.append({"seed": seed, "n_features": len(sel), "macro_f1_val": round(f1, 4),
                     "fitness": round(fit, 4), "features": " ".join(sel)})
        all_hist += hist
        print(f"--> seed {seed}: {len(sel)} features, F1={f1:.4f}, fitness={fit:.4f}\n", flush=True)

    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(RESULTS / "ga_runs.csv", index=False)
    pd.DataFrame(all_hist).to_csv(RESULTS / "ga_history.csv", index=False)

    freq = {f: sum(f in r["features"].split() for r in runs) for f in FEATURES}
    pd.Series(freq, name="times_selected").sort_values(ascending=False).to_csv(
        RESULTS / "ga_feature_frequency.csv", index_label="feature")

    top = runs_df.sort_values("fitness", ascending=False).iloc[0]
    pd.DataFrame({"feature": top["features"].split()}).to_csv(
        RESULTS / "ga_best_features.csv", index=False)

    print(runs_df[["seed", "n_features", "macro_f1_val", "fitness"]])
    print("\nBEST features:", top["features"])
    print(f"total time: {(time.time() - t0) / 60:.1f} min")
# The plot is saved to results/ga_plots.png