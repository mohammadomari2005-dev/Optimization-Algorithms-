import time
import numpy as np


def add_bias(X):
    ones = np.ones((X.shape[0], 1))
    return np.hstack([X, ones])


def softmax(Z):
    Z = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)


def one_hot(y, n_classes):
    Y = np.zeros((len(y), n_classes))
    Y[np.arange(len(y)), y] = 1
    return Y


def compute_loss(W, Xb, Y):
    P = softmax(Xb @ W)
    P = np.clip(P, 1e-12, 1)
    loss = -np.mean(np.sum(Y * np.log(P), axis=1))
    return loss


def compute_gradient(W, Xb, Y):
    P = softmax(Xb @ W)
    gradient = Xb.T @ (P - Y) / Xb.shape[0]
    return gradient


def compute_hessian(W, Xb, Y):
    n_samples = Xb.shape[0]
    n_features = Xb.shape[1]
    n_classes = W.shape[1]
    P = softmax(Xb @ W)
    H = np.zeros((n_classes * n_features, n_classes * n_features))
    for a in range(n_classes):
        for b in range(a, n_classes):
            if a == b:
                s = P[:, a] * (1 - P[:, a])
            else:
                s = -P[:, a] * P[:, b]
            block = Xb.T @ (Xb * s[:, None]) / n_samples
            H[a * n_features:(a + 1) * n_features, b * n_features:(b + 1) * n_features] = block
            H[b * n_features:(b + 1) * n_features, a * n_features:(a + 1) * n_features] = block
    return H


def gradient_descent(X, y, n_classes, lr=0.1, n_iter=200):
    Xb = add_bias(X)
    Y = one_hot(y, n_classes)
    W = np.zeros((Xb.shape[1], n_classes))
    losses = []
    start = time.perf_counter()
    for i in range(n_iter):
        grad = compute_gradient(W, Xb, Y)
        W = W - lr * grad
        losses.append(compute_loss(W, Xb, Y))
    elapsed = time.perf_counter() - start
    return {"w": W, "losses": losses, "time": elapsed}


def sgd(X, y, n_classes, lr=0.1, batch_size=128, n_epochs=20, seed=42):
    Xb = add_bias(X)
    Y = one_hot(y, n_classes)
    n = Xb.shape[0]
    W = np.zeros((Xb.shape[1], n_classes))
    losses = []
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    for epoch in range(n_epochs):
        order = rng.permutation(n)
        for begin in range(0, n, batch_size):
            batch_ids = order[begin:begin + batch_size]
            X_batch = Xb[batch_ids]
            Y_batch = Y[batch_ids]
            grad = compute_gradient(W, X_batch, Y_batch)
            W = W - lr * grad
        losses.append(compute_loss(W, Xb, Y))
    elapsed = time.perf_counter() - start
    return {"w": W, "losses": losses, "time": elapsed}


def newton(X, y, n_classes, n_iter=20, damping=1e-4):
    Xb = add_bias(X)
    Y = one_hot(y, n_classes)
    n_features = Xb.shape[1]
    W = np.zeros((n_features, n_classes))
    losses = []
    start = time.perf_counter()
    loss = compute_loss(W, Xb, Y)
    for i in range(n_iter):
        grad = compute_gradient(W, Xb, Y)
        H = compute_hessian(W, Xb, Y)
        H = H + damping * np.eye(n_classes * n_features)
        grad_flat = grad.T.reshape(-1)
        step_flat = np.linalg.solve(H, grad_flat)
        step = step_flat.reshape(n_classes, n_features).T

        # backtracking: halve the step until the loss goes down
        alpha = 1.0
        new_loss = compute_loss(W - step, Xb, Y)
        while new_loss >= loss and alpha > 1e-6:
            alpha /= 2
            new_loss = compute_loss(W - alpha * step, Xb, Y)
        if new_loss >= loss:  # no step size improves the loss
            losses.append(loss)
            break

        W = W - alpha * step
        loss = new_loss
        losses.append(loss)
        if np.linalg.norm(alpha * step) < 1e-8:
            break
    elapsed = time.perf_counter() - start
    return {"w": W, "losses": losses, "time": elapsed}


def predict_proba(W, X):
    return softmax(add_bias(X) @ W)


def predict(W, X, class_names):
    probabilities = predict_proba(W, X)
    best = np.argmax(probabilities, axis=1)
    return np.array(class_names)[best]