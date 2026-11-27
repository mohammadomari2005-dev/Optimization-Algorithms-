import time
import numpy as np


def add_bias(X):
    ones = np.ones((X.shape[0], 1))
    return np.hstack([X, ones])


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def compute_loss(w, Xb, y):
    p = sigmoid(Xb @ w)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return loss


def compute_gradient(w, Xb, y):
    p = sigmoid(Xb @ w)
    error = p - y
    gradient = Xb.T @ error / len(y)
    return gradient


def compute_hessian(w, Xb, y):
    p = sigmoid(Xb @ w)
    s = p * (1 - p)
    H = Xb.T @ (Xb * s[:, None]) / len(y)
    return H


def gradient_descent(X, y, lr=0.1, n_iter=200):
    Xb = add_bias(X)
    w = np.zeros(Xb.shape[1])
    losses = []

    start = time.perf_counter()
    for i in range(n_iter):
        grad = compute_gradient(w, Xb, y)
        w = w - lr * grad
        losses.append(compute_loss(w, Xb, y))
    elapsed = time.perf_counter() - start

    return {"w": w, "losses": losses, "time": elapsed}


def sgd(X, y, lr=0.1, batch_size=128, n_epochs=20, seed=42):
    Xb = add_bias(X)
    n = Xb.shape[0]
    w = np.zeros(Xb.shape[1])
    losses = []
    rng = np.random.default_rng(seed)

    start = time.perf_counter()
    for epoch in range(n_epochs):
        order = rng.permutation(n)

        for begin in range(0, n, batch_size):
            batch_ids = order[begin:begin + batch_size]
            X_batch = Xb[batch_ids]
            y_batch = y[batch_ids]

            grad = compute_gradient(w, X_batch, y_batch)
            w = w - lr * grad

        losses.append(compute_loss(w, Xb, y))
    elapsed = time.perf_counter() - start

    return {"w": w, "losses": losses, "time": elapsed}


def newton(X, y, n_iter=20, damping=1e-4):
    Xb = add_bias(X)
    n_weights = Xb.shape[1]
    w = np.zeros(n_weights)
    losses = []

    start = time.perf_counter()
    for i in range(n_iter):
        grad = compute_gradient(w, Xb, y)
        H = compute_hessian(w, Xb, y)
        H = H + damping * np.eye(n_weights)

        step = np.linalg.solve(H, grad)
        w = w - step
        losses.append(compute_loss(w, Xb, y))

        if np.linalg.norm(step) < 1e-8:
            break
    elapsed = time.perf_counter() - start

    return {"w": w, "losses": losses, "time": elapsed}


def predict_proba(w, X):
    return sigmoid(add_bias(X) @ w)


def predict(w, X, threshold=0.5):
    probabilities = predict_proba(w, X)
    return (probabilities >= threshold).astype(int)

#gradient_descent, sgd, newton, predict_proba, predict