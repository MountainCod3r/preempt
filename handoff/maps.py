"""Alignment maps for cross-model hidden-state transfer (pure NumPy, no torch).

This is the mathematical core of the "Platonic representation handoff": given
corresponding hidden states from two models, fit a map that transforms one
model's hidden state into the other's space, so a larger model can "hand off" a
prompt mid-processing to a smaller model.

Two map families are provided, matching the "scale/rotate" language of the
Platonic Representation Hypothesis paper (Huh et al., 2024, which uses the
Kabsch--Umeyama rotation+scale+translation in its color experiment):

  * ``fit_linear``      -- unconstrained least-squares affine map (handles
                          mismatched hidden sizes, e.g. 5376 -> 2560).
  * ``fit_procrustes``  -- orthogonal rotation + uniform scale + translation
                          (Kabsch--Umeyama). Requires equal dimensionality.

For the cross-size handoff the linear map is the default; Procrustes is the
strict "rotation/scale only" option (used for equal-size handoffs, or after a
PCA projection to a common dimension).
"""

from __future__ import annotations

import numpy as np


def fit_linear(X: np.ndarray, Y: np.ndarray, ridge=None):
    """Least-squares affine map Y ~ X @ W.T + b.

    Args:
        X: [n, d_x] source states (big model).
        Y: [n, d_y] target states (small model).
        ridge: L2 regularization on W. Defaults to a scale-adaptive value (the
            mean eigenvalue of X^T X), which stabilizes the near-singular solve
            when there are fewer samples than features (the underdetermined
            cross-size case). Pass 0.0 for no regularization.

    Returns:
        (W [d_y, d_x], b [d_y]) such that apply_linear(X, W, b) ~ Y.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    Xc = X - X.mean(axis=0)
    Yc = Y - Y.mean(axis=0)
    d_x = X.shape[1]
    if ridge is None:
        if X.shape[0] > d_x:
            ridge = 1e-6  # over-determined: minimal regularization
        else:
            ridge = float(np.trace(Xc.T @ Xc) / d_x)  # under-determined: stabilize
    A = Xc.T @ Xc + ridge * np.eye(d_x)
    W = np.linalg.solve(A, Xc.T @ Yc).T  # [d_y, d_x]
    b = Y.mean(axis=0) - W @ X.mean(axis=0)
    return W, b


def apply_linear(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return X @ W.T + b


def fit_procrustes(X: np.ndarray, Y: np.ndarray):
    """Kabsch--Umeyama: best rotation + uniform scale + translation.

    Solves min_{R orthogonal, c, t} || Y - (c * X @ R + t) ||_F^2.

    Requires X and Y to have the same feature dimension. For mismatched
    dimensions, project both to a common rank first (e.g. PCA).

    Returns:
        (R [d, d] orthogonal, c scalar, t [d]).
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    assert X.shape[1] == Y.shape[1], "Procrustes needs equal feature dims"
    Xc = X - X.mean(axis=0)
    Yc = Y - Y.mean(axis=0)
    H = Xc.T @ Yc  # cross-covariance
    U, S, Vt = np.linalg.svd(H)
    # Optimal rotation for min ||Y - c*X@R - t|| is R = U @ Vt, with a sign
    # correction on the last singular vector when det(U@Vt) < 0 (a reflection).
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag(np.r_[np.ones(len(S) - 1), d])
    R = U @ D @ Vt
    c = (D.diagonal() @ S) / np.sum(Xc**2)  # Umeyama scale
    t = Y.mean(axis=0) - c * (X.mean(axis=0) @ R)
    return R, c, t


def apply_procrustes(X: np.ndarray, R: np.ndarray, c: float, t: np.ndarray) -> np.ndarray:
    return c * (X @ R) + t


def fidelity(X_mapped: np.ndarray, Y: np.ndarray) -> float:
    """Normalized reconstruction error: mean ||X_mapped - Y|| / mean ||Y||.

    ~0 means the map recovers the target states well; ~1 means it does no better
    than dropping the source entirely.
    """
    num = np.linalg.norm(X_mapped - Y, axis=1).mean()
    den = np.linalg.norm(Y, axis=1).mean()
    return float(num / den) if den > 0 else float("inf")


def next_token_agreement(logits_a: np.ndarray, logits_b: np.ndarray) -> float:
    """Fraction of rows whose argmax (next token) matches between two logit sets."""
    return float((np.argmax(logits_a, axis=1) == np.argmax(logits_b, axis=1)).mean())


def fit_clusters_emeans(X, k, epochs=15, batch_size=256, seed=0):
    """Mini-batch k-means with exponential-moving-average centroid updates.

    A simplified e-means (Bessa et al., 2026): the EMA mini-batch core with a
    decaying step, plus dead-centroid re-seeding. The full e-means adds
    scaling-law hyperparameter selection and a cosine schedule, which matter at
    the 1e6+ sample scale, not the ~1e4 here.

    Returns (centroids [k, d], assignments [n]).
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    k = min(k, n)
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(n, k, replace=False)].copy()
    sums = np.zeros((k, d))
    counts = np.zeros(k)

    for epoch in range(epochs):
        alpha = 0.5 * (0.1 ** (epoch / max(1, epochs - 1)))  # 0.5 -> 0.05
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            b = perm[start : start + batch_size]
            Xb = X[b]
            d2 = ((Xb[:, None, :] - centroids[None, :, :]) ** 2).sum(2)  # [B, k]
            a = d2.argmin(1)
            for j in range(k):
                m = a == j
                if m.any():
                    counts[j] = (1 - alpha) * counts[j] + alpha * m.sum()
                    sums[j] = (1 - alpha) * sums[j] + alpha * Xb[m].sum(0)
        valid = counts > 0
        centroids[valid] = sums[valid] / counts[valid, None]
        if (~valid).any():  # revive dead centroids
            centroids[~valid] = X[rng.choice(n, (~valid).sum(), replace=False)]

    d2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(2)
    return centroids, d2.argmin(1)
