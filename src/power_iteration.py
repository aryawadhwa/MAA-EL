"""Block Power Iteration (Subspace Iteration) for background removal.

Idea in one line: if we keep multiplying a set of k vectors by M M^T,
they line up with the k directions in which M is "largest", which are
the top-k left singular vectors U_k of M.

Shapes used below (video example):
    M   : (m, n)  m = pixels (19200), n = frames (300)
    Q   : (m, k)  current guess of U_k, orthonormal columns
    Z   : (n, k)  M^T @ Q
    U_k : (m, k)  final estimate of the top-k left singular subspace

Cost: each sweep does two products, M^T @ Q and M @ Z, so it costs
about O(m n k) per sweep. We never build the large matrix M^T M or M M^T.

No SVD routine is used here. Only matrix multiplication and NumPy QR.
"""

import numpy as np


def power_iteration_subspace(
    M: np.ndarray,
    k: int,
    max_iter: int = 500,
    tol: float = 1e-4,
    seed: int = 42,
    return_sweeps: bool = False,
):
    """Estimate the top-k left singular subspace U_k of M.

    Repeats  Q <- qr(M @ qr(M.T @ Q))  until Q stops changing
    or max_iter sweeps are done.

    Choice of tol: the video matrix is float32, whose rounding error keeps the
    measured change from going much below about 1e-5 (it never reached 1e-6 on
    the Highway video). So tol = 1e-4 is a value float32 can actually reach.

    Args:
        M: Data matrix of shape (m, n). Columns are flattened frames.
        k: Target rank, 1 <= k <= min(m, n).
        max_iter: Maximum number of sweeps (at least 1).
        tol: Stop when the change in the subspace is below this value.
        seed: Random seed for the starting matrix (for reproducibility).
        return_sweeps: If True, also return how many sweeps were done.

    Returns:
        U_k of shape (m, k) with orthonormal columns (U_k.T @ U_k = I).
        If return_sweeps is True: (U_k, sweeps), where sweeps == max_iter
        means the loop stopped at the limit before reaching tol.
    """
    # ---------- Input validation ----------
    M = np.asarray(M)
    if M.ndim != 2:
        raise ValueError("M must be a 2D matrix.")
    if not np.all(np.isfinite(M)):
        raise ValueError("M must not contain NaN or infinite values.")

    m, n = M.shape
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
        raise TypeError("k must be an integer.")
    if k < 1 or k > min(m, n):
        raise ValueError(f"k must be between 1 and min(m, n) = {min(m, n)}.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")
    if tol < 0:
        raise ValueError("tol must be non-negative.")

    # ---------- Step 1: random starting matrix with k columns ----------
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((m, k)).astype(M.dtype)

    # ---------- Step 2: make its columns orthonormal ----------
    Q, _ = np.linalg.qr(Q)

    # ---------- Step 3: repeat the power step ----------
    sweeps = 0
    for _ in range(max_iter):
        sweeps += 1
        Q_old = Q

        # Multiply by M^T: (n, m) @ (m, k) -> (n, k). Then orthonormalise.
        Z = M.T @ Q
        Z, _ = np.linalg.qr(Z)

        # Multiply by M: (m, n) @ (n, k) -> (m, k). Then orthonormalise.
        # Together these two steps apply M M^T to Q without forming M M^T.
        Y = M @ Z
        Q, _ = np.linalg.qr(Y)

        # ---------- Step 4: convergence check ----------
        # Remove from Q the part that already lies in the old subspace.
        # What is left is how much the subspace moved in this sweep.
        # (Comparing subspaces this way ignores sign flips of columns.)
        change = np.linalg.norm(Q - Q_old @ (Q_old.T @ Q))
        if change < tol:
            break

    if return_sweeps:
        return Q, sweeps
    return Q


def power_iteration(
    M: np.ndarray,
    k: int,
    max_iter: int = 500,
    tol: float = 1e-4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split M into a low-rank background and a foreground residual.

    Background = U_k @ (U_k.T @ M)   (projection of every frame onto U_k)
    Foreground = M - Background

    Same return format as full_svd(M, k) in src/full_svd.py.

    Args:
        M: Data matrix of shape (m, n).
        k: Target rank.
        max_iter, tol, seed: Passed to power_iteration_subspace.

    Returns:
        (background, foreground), both of shape (m, n).
    """
    U_k = power_iteration_subspace(M, k, max_iter=max_iter, tol=tol, seed=seed)

    # U_k.T @ M is small (k, n); multiplying in this order avoids
    # building the large (m, m) matrix U_k @ U_k.T.
    background = U_k @ (U_k.T @ M)
    foreground = M - background

    return background, foreground
