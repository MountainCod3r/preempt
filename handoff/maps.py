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


def fit_linear(X: np.ndarray, Y: np.ndarray, ridge: float = 1e-6):
    """Least-squares affine map Y ~ X @ W.T + b.

    Args:
        X: [n, d_x] source states (big model).
        Y: [n, d_y] target states (small model).
        ridge: L2 regularization on W for numerical stability.

    Returns:
        (W [d_y, d_x], b [d_y]) such that apply_linear(X, W, b) ~ Y.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    Xc = X - X.mean(axis=0)
    Yc = Y - Y.mean(axis=0)
    d_x = X.shape[1]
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
