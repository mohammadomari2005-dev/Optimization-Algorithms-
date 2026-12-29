import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from ga_feature_selection import evaluate_subset, FEATURES, LAMBDA

POP_SIZE = 20
BUDGET = 450           # different feature subsets tried per run
MAX_GENERATIONS = 200  # safety stop if few new subsets appear
ELITE = 2              # best chromosomes copied unchanged to the next generation
TOURNAMENT_K = 3
CROSSOVER_PROB = 0.8
MUTATION_PROB = 0.05   # chance to flip each bit
SEEDS = [42, 43, 44]
N = len(FEATURES)
RESULTS = Path(config.DATA_DIR).parent / "results"

if len(sys.argv) > 1 and sys.argv[1] == "quick":   # fast test run
    BUDGET = 60
    SEEDS = [42]
    RESULTS = RESULTS / "quick"   # keep the real results untouched


def tournament(pop, fits, rng):
    idx = rng.choice(len(pop), size=TOURNAMENT_K, replace=False)
    return pop[idx[np.argmax(fits[idx])]]


def best_settings():
    """Settings chosen by ga_experiments.py, or the original ones if it was not run."""
    path = Path(config.DATA_DIR).parent / "results" / "ga_best_settings.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"pop_size": POP_SIZE, "crossover": CROSSOVER_PROB, "mutation": MUTATION_PROB}


def run_ga(seed, pop_size=POP_SIZE, crossover=CROSSOVER_PROB, mutation=MUTATION_PROB,
           budget=None):
    budget = budget or BUDGET
    rng = np.random.default_rng(seed)
    cache = {}

    def fit_of(ch):
        key = tuple(int(x) for x in ch)
        if key not in cache:
            cache[key] = evaluate_subset(key)   # (macro-F1, fitness)
        return cache[key]

    pop = [rng.integers(0, 2, size=N) for _ in range(pop_size - 1)]
    pop.append(np.ones(N, dtype=int))           # include "all features"
    history = []

    for gen in range(MAX_GENERATIONS + 1):
        fits = np.array([fit_of(c)[1] for c in pop])
        history.append({"seed": seed, "generation": gen,
                        "best_fitness": fits.max(), "mean_fitness": fits.mean(),
                        "evaluations": len(cache)})
        print(f"seed {seed} gen {gen:2d}: best={fits.max():.4f} "
              f"mean={fits.mean():.4f} evals={len(cache)}", flush=True)
        if len(cache) >= budget:
            break

        order = np.argsort(-fits)
        new_pop = [pop[i].copy() for i in order[:ELITE]]
        while len(new_pop) < pop_size:
            p1 = tournament(pop, fits, rng)
            p2 = tournament(pop, fits, rng)
            if rng.random() < crossover:   # uniform crossover
                mask = rng.integers(0, 2, size=N).astype(bool)
                c1, c2 = np.where(mask, p1, p2), np.where(mask, p2, p1)
            else:
                c1, c2 = p1.copy(), p2.copy()
            for c in (c1, c2):
                flip = rng.random(N) < mutation
                c[flip] = 1 - c[flip]
                new_pop.append(c)
        pop = new_pop[:pop_size]

    tried = list(cache)[:budget]                # same number of tries for every setting
    best = max(tried, key=lambda k: cache[k][1])
    return best, cache[best], history


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    settings = best_settings()
    print("GA settings:", settings)
    runs, all_hist = [], []
    t0 = time.time()
    for seed in SEEDS:
        best, (f1, fit), hist = run_ga(seed, **settings)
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
