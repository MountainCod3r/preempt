#!/usr/bin/env python3
"""Unit tests for handoff/maps.py (pure NumPy -- runs anywhere, no torch).

Validates the *mechanics* of the alignment maps, not the science: we synthesize
data with a known linear / rotation+scale relationship and check the fits recover
it. Run with:  python test_maps.py
"""

import numpy as np

import maps


def _rand_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    # Kabsch-Umeyama recovers *proper* rotations; force det = +1 (a rotation,
    # not a reflection) so the ground-truth map is exactly recoverable.
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def test_linear_recovers_known_map():
    rng = np.random.default_rng(0)
    n, dx, dy = 500, 64, 37
    X = rng.standard_normal((n, dx))
    W_true = rng.standard_normal((dy, dx))
    b_true = rng.standard_normal(dy)
    Y = X @ W_true.T + b_true + 0.01 * rng.standard_normal((n, dy))

    W, b = maps.fit_linear(X, Y)
    assert W.shape == (dy, dx) and b.shape == (dy,)
    assert np.allclose(W, W_true, atol=1e-2), "linear W not recovered"
    assert np.allclose(b, b_true, atol=1e-2), "linear b not recovered"
    print("ok: fit_linear recovers a known affine map")


def test_procrustes_recovers_known_map():
    rng = np.random.default_rng(1)
    n, d = 400, 50
    X = rng.standard_normal((n, d))
    R_true = _rand_orthogonal(d, rng)
    c_true, t_true = 1.7, rng.standard_normal(d)
    Y = c_true * (X @ R_true) + t_true

    R, c, t = maps.fit_procrustes(X, Y)
    assert np.allclose(R, R_true, atol=1e-3), "rotation not recovered"
    assert abs(c - c_true) < 1e-3, "scale not recovered"
    assert np.allclose(t, t_true, atol=1e-2), "translation not recovered"
    # R must be orthogonal.
    assert np.allclose(R.T @ R, np.eye(d), atol=1e-6)
    print("ok: fit_procrustes recovers rotation + scale + translation")


def test_fidelity_semantics():
    rng = np.random.default_rng(2)
    Y = rng.standard_normal((200, 30))
    assert maps.fidelity(Y, Y) < 1e-6, "identity map should have ~0 fidelity"
    junk = rng.standard_normal((200, 30))
    assert maps.fidelity(junk, Y) > 0.5, "random map should have large fidelity"
    print("ok: fidelity is ~0 for a perfect map, large for a useless one")


def test_next_token_agreement():
    rng = np.random.default_rng(3)
    a = rng.standard_normal((100, 10))
    assert maps.next_token_agreement(a, a) == 1.0, "identical logits agree fully"
    b = rng.standard_normal((100, 10))
    assert maps.next_token_agreement(a, b) < 1.0
    print("ok: next-token agreement ranges correctly")


if __name__ == "__main__":
    test_linear_recovers_known_map()
    test_procrustes_recovers_known_map()
    test_fidelity_semantics()
    test_next_token_agreement()
    print("\nall map tests passed")
