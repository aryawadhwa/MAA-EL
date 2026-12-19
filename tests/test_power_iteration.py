"""Tests for src/power_iteration.py.

np.linalg.svd is used here ONLY as a validation reference.
"""

import numpy as np
import pytest

from src.power_iteration import power_iteration, power_iteration_subspace


def make_low_rank_matrix(m: int, n: int, rank: int, seed: int = 0) -> np.ndarray:
    """Build an (m, n) matrix with clearly separated singular values plus small noise."""
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((m, rank)))
    V, _ = np.linalg.qr(rng.standard_normal((n, rank)))
    singular_values = np.array([100.0, 50.0, 20.0, 10.0, 5.0])[:rank]
    noise = 0.01 * rng.standard_normal((m, n))
    return U @ np.diag(singular_values) @ V.T + noise


def test_output_dimensions():
    M = make_low_rank_matrix(60, 30, rank=5)
    U_k = power_iteration_subspace(M, k=3)
    assert U_k.shape == (60, 3)


def test_orthonormal_columns():
    M = make_low_rank_matrix(60, 30, rank=5)
    U_k = power_iteration_subspace(M, k=3)
    # U_k^T U_k should be the 3x3 identity.
    assert np.allclose(U_k.T @ U_k, np.eye(3), atol=1e-8)


def test_reconstruction_dimensions():
    M = make_low_rank_matrix(60, 30, rank=5)
    background, foreground = power_iteration(M, k=2)
    assert background.shape == M.shape
    assert foreground.shape == M.shape
    # Background + foreground must give back M exactly.
    assert np.allclose(background + foreground, M)


def test_small_known_matrix():
    # Diagonal matrix: top-2 left singular vectors are e1 and e2.
    M = np.diag([5.0, 3.0, 1.0, 0.5])
    U_k = power_iteration_subspace(M, k=2, max_iter=500, tol=1e-12)
    expected = np.eye(4)[:, :2]
    # Compare projectors, so the sign of each column does not matter.
    assert np.allclose(U_k @ U_k.T, expected @ expected.T, atol=1e-6)

    # A rank-1 matrix is reconstructed exactly with k = 1.
    u = np.array([1.0, 2.0, 3.0])
    v = np.array([1.0, -1.0])
    R = np.outer(u, v)
    background, foreground = power_iteration(R, k=1)
    assert np.allclose(background, R)
    assert np.allclose(foreground, 0.0)


def test_matches_numpy_svd():
    M = make_low_rank_matrix(80, 40, rank=5)
    k = 3
    U_k = power_iteration_subspace(M, k, max_iter=500, tol=1e-10)

    # Reference from NumPy SVD (validation only).
    U_ref, _, _ = np.linalg.svd(M, full_matrices=False)
    U_ref = U_ref[:, :k]

    # Singular values of U_ref^T U_k are cosines of the principal angles
    # between the two subspaces. All close to 1 means the subspaces match.
    cosines = np.linalg.svd(U_ref.T @ U_k, compute_uv=False)
    assert np.allclose(cosines, 1.0, atol=1e-6)

    # Same background as the SVD projection.
    background, _ = power_iteration(M, k, max_iter=500, tol=1e-10)
    background_ref = U_ref @ (U_ref.T @ M)
    assert np.allclose(background, background_ref, atol=1e-6)


def test_same_seed_gives_same_result():
    M = make_low_rank_matrix(60, 30, rank=5)
    U1 = power_iteration_subspace(M, k=2, seed=7)
    U2 = power_iteration_subspace(M, k=2, seed=7)
    assert np.array_equal(U1, U2)


def test_float32_input_like_video_data():
    # src/data.py builds M as float32, so check that case too.
    M = make_low_rank_matrix(60, 30, rank=5).astype(np.float32)
    U_k = power_iteration_subspace(M, k=2)
    assert U_k.dtype == np.float32
    assert np.allclose(U_k.T @ U_k, np.eye(2), atol=1e-5)


@pytest.mark.parametrize("bad_k", [0, -1, 31])
def test_invalid_k_raises(bad_k):
    M = make_low_rank_matrix(60, 30, rank=5)
    with pytest.raises(ValueError):
        power_iteration_subspace(M, k=bad_k)


def test_invalid_inputs_raise():
    M = make_low_rank_matrix(10, 8, rank=2)
    with pytest.raises(ValueError):
        power_iteration_subspace(np.ones(5), k=1)  # not 2D
    with pytest.raises(TypeError):
        power_iteration_subspace(M, k=2.5)  # k not an integer
    with pytest.raises(ValueError):
        power_iteration_subspace(M, k=2, max_iter=0)
    bad = M.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        power_iteration_subspace(bad, k=2)


def test_sweeps_are_reported_and_stop_early():
    M = make_low_rank_matrix(60, 30, rank=5)
    U_k, sweeps = power_iteration_subspace(M, k=2, return_sweeps=True)
    assert U_k.shape == (60, 2)
    # Clear gaps between singular values, so it should stop well before the limit
    assert 1 <= sweeps < 500


def test_max_iter_is_respected():
    M = make_low_rank_matrix(60, 30, rank=5)
    _, sweeps = power_iteration_subspace(M, k=2, max_iter=3, tol=0.0, return_sweeps=True)
    assert sweeps == 3


def test_default_tol_is_reached_with_float32():
    # float32 rounding stops the change from reaching very small tolerances,
    # so the default tol must still be reachable for float32 data like the video.
    M = make_low_rank_matrix(60, 30, rank=5).astype(np.float32)
    _, sweeps = power_iteration_subspace(M, k=3, return_sweeps=True)
    assert sweeps < 500
