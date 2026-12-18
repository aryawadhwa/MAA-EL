"""Tests for pure-NumPy linear algebra primitives (Householder QR and Golub-Kahan SVD)."""

import numpy as np
import pytest

from src.linalg import golub_kahan_svd, householder_qr


@pytest.mark.parametrize("shape", [(20, 6), (8, 8), (6, 12), (1, 1), (10, 1)])
def test_householder_qr_reconstruction_and_orthogonality(shape):
    rng = np.random.default_rng(123)
    A = rng.standard_normal(shape)
    Q, R = householder_qr(A)
    r = min(shape)

    assert Q.shape == (shape[0], r)
    assert R.shape == (r, shape[1])
    np.testing.assert_allclose(Q @ R, A, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(Q.T @ Q, np.eye(r), atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(np.tril(R[:, :r], k=-1), 0.0, atol=1e-11)


def test_householder_qr_handles_rank_deficient_and_zero_columns():
    rng = np.random.default_rng(7)
    base = rng.standard_normal((15, 2))
    A = np.column_stack([np.zeros(15), base[:, 0], 2.5 * base[:, 0], base[:, 1]])
    Q, R = householder_qr(A)

    assert Q.shape == (15, 4)
    assert R.shape == (4, 4)
    np.testing.assert_allclose(Q @ R, A, atol=1e-11)
    np.testing.assert_allclose(Q.T @ Q, np.eye(4), atol=1e-11)


@pytest.mark.parametrize(
    "shape",
    [(40, 8), (8, 40), (16, 16), (1, 5), (5, 1), (1, 1)],
)
def test_golub_kahan_svd_matches_numpy_reference(shape):
    rng = np.random.default_rng(42)
    A = rng.standard_normal(shape)
    U, s, Vt = golub_kahan_svd(A)
    _, s_ref, _ = np.linalg.svd(A, full_matrices=False)
    r = min(shape)

    assert U.shape == (shape[0], r)
    assert s.shape == (r,)
    assert Vt.shape == (r, shape[1])
    assert np.all(s >= 0.0)
    assert np.all(np.diff(s) <= 1e-12)
    np.testing.assert_allclose(s, s_ref, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(U @ np.diag(s) @ Vt, A, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(U.T @ U, np.eye(r), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(Vt @ Vt.T, np.eye(r), atol=1e-10, rtol=1e-10)


def test_golub_kahan_svd_handles_zero_rank_deficient_and_repeated_singular_values():
    # Zero matrix
    Z = np.zeros((6, 4))
    U_z, s_z, Vt_z = golub_kahan_svd(Z)
    np.testing.assert_allclose(s_z, np.zeros(4), atol=1e-12)
    np.testing.assert_allclose(U_z.T @ U_z, np.eye(4), atol=1e-11)
    np.testing.assert_allclose(Vt_z @ Vt_z.T, np.eye(4), atol=1e-11)

    # Repeated singular values + exact zeros
    rng = np.random.default_rng(99)
    Q1, _ = np.linalg.qr(rng.standard_normal((14, 6)))
    Q2, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    s_true = np.array([5.0, 5.0, 5.0, 2.0, 0.0, 0.0])
    A = Q1 @ np.diag(s_true) @ Q2.T

    U, s, Vt = golub_kahan_svd(A)
    np.testing.assert_allclose(s, s_true, atol=1e-10)
    np.testing.assert_allclose(U @ np.diag(s) @ Vt, A, atol=1e-10)
    np.testing.assert_allclose(U.T @ U, np.eye(6), atol=1e-10)
    np.testing.assert_allclose(Vt @ Vt.T, np.eye(6), atol=1e-10)


def test_golub_kahan_svd_ill_conditioned_and_zero_diagonal_bidiagonal():
    # Matrix with decaying singular values across 10 orders of magnitude
    rng = np.random.default_rng(11)
    Q1, _ = np.linalg.qr(rng.standard_normal((24, 8)))
    Q2, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    s_true = 10.0 ** (-np.arange(8, dtype=float))
    A = Q1 @ np.diag(s_true) @ Q2.T

    U, s, Vt = golub_kahan_svd(A)
    np.testing.assert_allclose(s, s_true, atol=1e-11, rtol=1e-9)
    np.testing.assert_allclose(U @ np.diag(s) @ Vt, A, atol=1e-11)

    # Explicit bidiagonal with zero diagonal entries (forces zero-diagonal Givens chase)
    B = np.array(
        [
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 1.5, 0.0],
            [0.0, 0.0, 3.0, 0.5],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    U_b, s_b, Vt_b = golub_kahan_svd(B)
    _, s_b_ref, _ = np.linalg.svd(B, full_matrices=False)
    np.testing.assert_allclose(s_b, s_b_ref, atol=1e-11)
    np.testing.assert_allclose(U_b @ np.diag(s_b) @ Vt_b, B, atol=1e-11)
