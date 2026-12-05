"""Particle Swarm Optimization (PSO) for minimizing a black-box function.

Each particle is one candidate solution (for example, one set of
hyperparameters). Particles move toward their own best position and the
best position found by the whole swarm.
"""
import time

import numpy as np


def pso(objective, lower, upper, n_particles=10, n_iter=15,
        w=0.7, c1=1.5, c2=1.5, seed=42, verbose=True):
    """Minimize objective(x) where lower <= x <= upper (numpy arrays).

    w  = inertia: how much of its previous velocity a particle keeps
    c1 = pull toward the particle's own best position
    c2 = pull toward the swarm's best position

    Total objective calls = n_particles * (n_iter + 1).
    """
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    span = upper - lower
    v_max = 0.2 * span  # limit step size to 20% of each range

    pos = lower + rng.random((n_particles, len(lower))) * span
    vel = rng.uniform(-v_max, v_max, size=pos.shape)
    scores = np.array([objective(p) for p in pos])

    best_pos = pos.copy()               # each particle's best position
    best_scores = scores.copy()
    g = np.argmin(best_scores)          # swarm's best particle
    g_pos, g_score = best_pos[g].copy(), best_scores[g]

    history = [{"iteration": 0, "best_score": g_score,
                "mean_score": scores.mean(), "evaluations": n_particles}]
    if verbose:
        print(f"iter  0: best={g_score:.4f} mean={scores.mean():.4f}", flush=True)

    for it in range(1, n_iter + 1):
        r1 = rng.random(pos.shape)
        r2 = rng.random(pos.shape)
        vel = (w * vel
               + c1 * r1 * (best_pos - pos)
               + c2 * r2 * (g_pos - pos))
        vel = np.clip(vel, -v_max, v_max)
        pos = np.clip(pos + vel, lower, upper)

        scores = np.array([objective(p) for p in pos])
        improved = scores < best_scores
        best_pos[improved] = pos[improved]
        best_scores[improved] = scores[improved]
        g = np.argmin(best_scores)
        if best_scores[g] < g_score:
            g_pos, g_score = best_pos[g].copy(), best_scores[g]

        history.append({"iteration": it, "best_score": g_score,
                        "mean_score": scores.mean(),
                        "evaluations": n_particles * (it + 1)})
        if verbose:
            print(f"iter {it:2d}: best={g_score:.4f} mean={scores.mean():.4f}", flush=True)

    return {"best_x": g_pos, "best_score": g_score, "history": history,
            "time": time.perf_counter() - start}
