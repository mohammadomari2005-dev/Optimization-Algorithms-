"""Task 13: compare GA, binary PSO and SA on the same feature-selection objective.

Objective (from ga_feature_selection.py, Task 6):
    fitness = validation macro-F1 - 0.05 * selected / total   (Random Forest, 50 trees)
Each solution is a binary chromosome of 41 bits (1 = feature kept).

Fair comparison: every run gets the same budget of unique fitness evaluations
(the expensive part), the same seeds, and only train/validation data.

Run from anywhere:  python src/fs_compare.py         (full run, about 35 minutes)
                    python src/fs_compare.py quick   (fast check, saves to results/quick/)
                    python src/fs_compare.py plot    (redraw the plot from saved history)
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ga_feature_selection import evaluate_subset, build_pre, FEATURES, LAMBDA, train, val, LABEL
import config

BUDGET = 450                    # unique fitness evaluations per run (about Menna's GA)
SEEDS = [42, 43, 44, 45, 46]
N = len(FEATURES)
OUT = Path(__file__).resolve().parents[1] / "results"
if len(sys.argv) > 1 and sys.argv[1] == "quick":
    BUDGET, SEEDS, OUT = 40, [42], OUT / "quick"

# settings of each method (reported in the report, Task 13)
GA = {"population": 20, "elite": 2, "tournament": 3, "crossover": 0.8, "mutation": 0.05}
PSO = {"particles": 20, "w": 0.7, "c1": 1.5, "c2": 1.5, "v_max": 4.0}
SA = {"t_start": 0.02, "t_end": 0.0002, "flips": 1}


class BudgetReached(Exception):
    pass


class Objective:
    """Counts unique evaluations, remembers scores, and records the best-so-far curve."""

    def __init__(self, budget):
        self.budget, self.cache, self.curve = budget, {}, []
        self.best_key, self.best_fit = None, -np.inf

    def __call__(self, mask):
        key = tuple(int(b) for b in mask)
        if key not in self.cache:
            if len(self.cache) >= self.budget:
                raise BudgetReached
            self.cache[key] = evaluate_subset(key)          # (F1, fitness)
            if self.cache[key][1] > self.best_fit:
                self.best_key, self.best_fit = key, self.cache[key][1]
            self.curve.append(self.best_fit)
        return self.cache[key][1]


def run_ga(obj, rng):
    pop = [rng.integers(0, 2, N) for _ in range(GA["population"])]
    while True:
        fits = np.array([obj(c) for c in pop])
        order = np.argsort(-fits)
        new = [pop[i].copy() for i in order[:GA["elite"]]]
        while len(new) < GA["population"]:
            parents = []
            for _ in range(2):                                # tournament selection
                idx = rng.choice(len(pop), GA["tournament"], replace=False)
                parents.append(pop[idx[np.argmax(fits[idx])]])
            if rng.random() < GA["crossover"]:                # uniform crossover
                m = rng.integers(0, 2, N).astype(bool)
                kids = [np.where(m, parents[0], parents[1]), np.where(m, parents[1], parents[0])]
            else:
                kids = [parents[0].copy(), parents[1].copy()]
            for k in kids:                                    # bit-flip mutation
                flip = rng.random(N) < GA["mutation"]
                k[flip] = 1 - k[flip]
                new.append(k)
        pop = new[:GA["population"]]


def run_pso(obj, rng):
    """Binary PSO: the chance of a bit being 1 is sigmoid(velocity)."""
    n = PSO["particles"]
    pos = rng.integers(0, 2, (n, N))
    vel = rng.uniform(-1, 1, (n, N))
    fits = np.array([obj(p) for p in pos])
    pbest, pbest_fit = pos.copy(), fits.copy()
    while True:
        g = pbest[np.argmax(pbest_fit)]
        vel = (PSO["w"] * vel + PSO["c1"] * rng.random((n, N)) * (pbest - pos)
               + PSO["c2"] * rng.random((n, N)) * (g - pos))
        vel = np.clip(vel, -PSO["v_max"], PSO["v_max"])
        pos = (rng.random((n, N)) < 1 / (1 + np.exp(-vel))).astype(int)
        fits = np.array([obj(p) for p in pos])
        better = fits > pbest_fit
        pbest[better], pbest_fit[better] = pos[better], fits[better]


def run_sa(obj, rng):
    """Simulated annealing: flip one bit; accept worse moves with probability exp(delta / T)."""
    current = rng.integers(0, 2, N)
    cur_fit = obj(current)
    step = 0
    while True:
        # geometric cooling from t_start to t_end over the budget
        frac = min(len(obj.cache) / obj.budget, 1.0)
        temp = SA["t_start"] * (SA["t_end"] / SA["t_start"]) ** frac
        cand = current.copy()
        cand[rng.choice(N, SA["flips"], replace=False)] ^= 1
        if cand.sum() == 0:
            continue
        cand_fit = obj(cand)
        if cand_fit >= cur_fit or rng.random() < np.exp((cand_fit - cur_fit) / temp):
            current, cur_fit = cand, cand_fit
        step += 1
        if step > 50 * obj.budget:      # safety stop if no new solutions are found
            return


def check_subset(key):
    """Accuracy and F1 on validation for a selected subset (same classifier as the objective)."""
    cols = [f for f, m in zip(FEATURES, key) if m]
    pre = build_pre(cols).fit(train[cols])
    clf = RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=config.SEED)
    pred = clf.fit(pre.transform(train[cols]), train[LABEL]).predict(pre.transform(val[cols]))
    return (accuracy_score(val[LABEL], pred),
            f1_score(val[LABEL], pred, average="macro", zero_division=0))


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def plot_convergence(hist, budget):
    """Best fitness vs evaluations, mean and range over seeds.

    A run that stopped early (SA stuck in a local optimum) keeps its final
    best value up to the budget, so the averages always cover every seed.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    steps = np.arange(1, budget + 1)
    for name, g in hist.groupby("method", sort=False):
        per_run = pd.DataFrame({seed: r.set_index("evaluation")["best_fitness"].reindex(steps).ffill()
                                for seed, r in g.groupby("seed")})
        ax.plot(steps, per_run.mean(axis=1), label=f"{name} (mean of {per_run.shape[1]} seeds)")
        ax.fill_between(steps, per_run.min(axis=1), per_run.max(axis=1), alpha=0.15)
    ax.set_xlabel("unique fitness evaluations")
    ax.set_ylabel("best fitness so far")
    ax.set_title("Feature selection: GA vs PSO vs SA, same budget")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fs_compare_convergence.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "plot":
    plot_convergence(pd.read_csv(OUT / "fs_compare_history.csv"), BUDGET)   # redraw only
elif __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    methods = {"GA": run_ga, "PSO": run_pso, "SA": run_sa}
    runs, curves = [], []
    for name, fn in methods.items():
        for seed in SEEDS:
            obj = Objective(BUDGET)
            start = time.perf_counter()
            try:
                fn(obj, np.random.default_rng(seed))
            except BudgetReached:
                pass
            seconds = time.perf_counter() - start
            acc, f1 = check_subset(obj.best_key)
            feats = [f for f, m in zip(FEATURES, obj.best_key) if m]
            curve = np.array(obj.curve)
            reach = int(np.argmax(curve >= curve[-1] - 0.005)) + 1   # evals to get within 0.005 of final
            runs.append({"method": name, "seed": seed, "best_fitness": obj.best_fit,
                         "val_macro_f1": f1, "val_accuracy": acc, "n_features": len(feats),
                         "evaluations": len(obj.cache), "evals_to_near_best": reach,
                         "seconds": seconds, "features": " ".join(feats)})
            curves += [{"method": name, "seed": seed, "evaluation": i + 1, "best_fitness": v}
                       for i, v in enumerate(curve)]
            print(f"{name} seed {seed}: fitness={obj.best_fit:.4f} F1={f1:.4f} "
                  f"features={len(feats)} evals={len(obj.cache)} time={seconds:.0f}s", flush=True)

    runs = pd.DataFrame(runs)
    runs.to_csv(OUT / "fs_compare_runs.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "fs_compare_history.csv", index=False)

    # summary: mean and spread over seeds; stability = how similar the chosen subsets are
    summary = []
    for name, g in runs.groupby("method", sort=False):
        sets = [s.split() for s in g["features"]]
        pairs = [jaccard(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
        summary.append({"method": name, "runs": len(g),
                        "fitness_mean": g["best_fitness"].mean(), "fitness_std": g["best_fitness"].std(),
                        "f1_mean": g["val_macro_f1"].mean(), "f1_std": g["val_macro_f1"].std(),
                        "accuracy_mean": g["val_accuracy"].mean(),
                        "features_mean": g["n_features"].mean(),
                        "evals_to_near_best_mean": g["evals_to_near_best"].mean(),
                        "seconds_mean": g["seconds"].mean(),
                        "subset_similarity_jaccard": np.mean(pairs) if pairs else np.nan})
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "fs_compare_summary.csv", index=False)
    with open(OUT / "fs_compare_settings.txt", "w") as f:
        f.write(f"budget={BUDGET} unique evaluations per run, seeds={SEEDS}, lambda={LAMBDA}\n"
                f"GA: {GA}\nPSO (binary, sigmoid transfer): {PSO}\nSA (geometric cooling): {SA}\n")

    plot_convergence(pd.DataFrame(curves), BUDGET)
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string(index=False))
