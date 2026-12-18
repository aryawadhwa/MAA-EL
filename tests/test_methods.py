"""Tests for full SVD, randomized SVD, and power iteration subspace methods."""

import numpy as np
import pytest
from scipy.linalg import svd as scipy_svd
from sklearn.utils.extmath import randomized_svd as sklearn_randomized_svd

from src.methods import (
    full_svd_subspace,
    power_iteration_subspace,
    randomized_svd_subspace,
    separate_background_foreground,
)


def _projector_distance(U1: np.ndarray, U2: np.ndarray) -> float:
    """Frobenius distance between orthogonal projectors U1 U1^T and U2 U2^T."""
    P1 = U1 @ U1.T
    P2 = U2 @ U2.T
    return float(np.linalg.norm(P1 - P2, ord="fro"))


def _make_gapped_low_rank_matrix(
    m: int = 80, n: int = 24, rank: int = 3, seed: int = 10
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q1, _ = np.linalg.qr(rng.standard_normal((m, rank)))
    Q2, _ = np.linalg.qr(rng.standard_normal((n, rank)))
    bg = Q1 @ np.diag([40.0, 20.0, 10.0][:rank]) @ Q2.T
    noise = 0.05 * rng.standard_normal((m, n))
    return bg + noise


def test_full_svd_subspace_matches_scipy_svd():
    X = _make_gapped_low_rank_matrix(m=60, n=20, rank=3, seed=1)
    k = 3
    res = full_svd_subspace(X, k=k)
    U_ref, s_ref, Vt_ref = scipy_svd(X, full_matrices=False)

    assert res.method == "full_svd"
    assert res.U_k.shape == (60, k)
    assert res.singular_values.shape == (k,)
    assert res.V_k_T.shape == (k, 20)
    assert res.converged is True
    np.testing.assert_allclose(res.singular_values, s_ref[:k], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(res.U_k.T @ res.U_k, np.eye(k), atol=1e-10)
    assert _projector_distance(res.U_k, U_ref[:, :k]) < 1e-10


def test_randomized_svd_subspace_matches_sklearn_and_scipy():
    X = _make_gapped_low_rank_matrix(m=80, n=25, rank=3, seed=2)
    k = 3
    res = randomized_svd_subspace(X, k=k, oversampling=6, n_iter=3, seed=42)
    U_ref, s_ref, _ = scipy_svd(X, full_matrices=False)
    U_sk, s_sk, _ = sklearn_randomized_svd(
        X, n_components=k, n_oversamples=6, n_iter=3, random_state=42
    )

    assert res.method == "randomized_svd"
    assert res.U_k.shape == (80, k)
    assert res.converged is True
    np.testing.assert_allclose(res.U_k.T @ res.U_k, np.eye(k), atol=1e-10)
    np.testing.assert_allclose(res.singular_values, s_ref[:k], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(res.singular_values, s_sk, atol=1e-5, rtol=1e-5)
    assert _projector_distance(res.U_k, U_ref[:, :k]) < 1e-5


def test_power_iteration_subspace_matches_scipy_on_well_gapped_matrix():
    X = _make_gapped_low_rank_matrix(m=70, n=20, rank=3, seed=3)
    k = 3
    res = power_iteration_subspace(X, k=k, max_iter=300, tol=1e-7, seed=42)
    U_ref, s_ref, _ = scipy_svd(X, full_matrices=False)

    assert res.method == "power_iteration"
    assert res.U_k.shape == (70, k)
    assert res.converged is True
    assert len(res.iterations_used) == k
    np.testing.assert_allclose(res.U_k.T @ res.U_k, np.eye(k), atol=1e-10)
    np.testing.assert_allclose(res.singular_values, s_ref[:k], atol=1e-4, rtol=1e-4)
    assert _projector_distance(res.U_k, U_ref[:, :k]) < 1e-4


def test_power_iteration_orthogonal_init_failure_mode():
    # Exact orthogonal initial vector v0 == v2 traps sequential power iteration on v2
    U_true = np.eye(6, 3)
    V_true = np.eye(5, 3)
    X = U_true @ np.diag([10.0, 4.0, 1.0]) @ V_true.T
    bad_init = np.column_stack([V_true[:, 1]])

    res = power_iteration_subspace(
        X, k=1, max_iter=50, tol=1e-8, init_vectors=bad_init
    )
    # Locks onto the 2nd singular value (4.0) instead of dominant (10.0)
    assert res.singular_values[0] == pytest.approx(4.0, abs=1e-6)


def test_separate_background_foreground_recovers_static_and_moving_components():
    # Static background = constant column [1, 1, 1, 1]^T; moving pixel at index 0 in frame 2
    X = np.ones((6, 5), dtype=np.float64) * 0.5
    X[0, 2] = 0.9  # bright moving foreground spike in frame 2

    res = full_svd_subspace(X, k=1)
    B, R, mask = separate_background_foreground(X, res.U_k, threshold=0.15)

    assert B.shape == X.shape
    assert R.shape == X.shape
    assert mask.dtype == bool
    # Frame 2 pixel 0 must be flagged as foreground; static pixels remain background
    assert mask[0, 2]
    assert not np.any(mask[1:, :])
    np.testing.assert_allclose(B + R, X, atol=1e-12)


@pytest.mark.parametrize("k", [0, -1])
def test_methods_reject_non_positive_rank(k):
    X = np.ones((5, 4))
    with pytest.raises(ValueError):
        full_svd_subspace(X, k=k)
    with pytest.raises(ValueError):
        randomized_svd_subspace(X, k=k)
    with pytest.raises(ValueError):
        power_iteration_subspace(X, k=k)
