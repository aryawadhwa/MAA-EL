"""Top-k singular subspace estimation and background/foreground separation.

All three methods share the same input matrix convention ``X`` of shape
``(m, n)`` (``m = height * width`` pixels, ``n = num_frames``) and return a
``SubspaceResult`` consumed identically by ``separate_background_foreground``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from src.linalg import golub_kahan_svd, householder_qr


@dataclass(frozen=True)
class SubspaceResult:
    """Output of a top-k singular subspace estimator."""

    U_k: np.ndarray
    singular_values: np.ndarray
    V_k_T: np.ndarray
    method: str
    iterations_used: tuple[int, ...]
    converged: bool
    elapsed_seconds: float


def _validate_inputs(X: np.ndarray, k: int) -> tuple[np.ndarray, int]:
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D frame matrix, got shape {X_arr.shape}.")
    if k <= 0:
        raise ValueError(f"Subspace rank k must be positive, got {k}.")
    m, n = X_arr.shape
    if m == 0 or n == 0:
        raise ValueError(f"Input matrix must be non-empty, got shape {X_arr.shape}.")
    return X_arr, min(k, m, n)


def full_svd_subspace(
    X: np.ndarray, k: int, tol: float = 1e-12
) -> SubspaceResult:
    """Compute top-k singular subspace via first-principles Golub-Kahan SVD."""
    X_arr, k_eff = _validate_inputs(X, k)
    t0 = time.perf_counter()
    U, s, Vt = golub_kahan_svd(X_arr, tol=tol)
    elapsed = time.perf_counter() - t0
    return SubspaceResult(
        U_k=U[:, :k_eff],
        singular_values=s[:k_eff],
        V_k_T=Vt[:k_eff, :],
        method="full_svd",
        iterations_used=(),
        converged=True,
        elapsed_seconds=elapsed,
    )


def randomized_svd_subspace(
    X: np.ndarray,
    k: int,
    oversampling: int = 5,
    n_iter: int = 2,
    seed: int = 42,
    tol: float = 1e-12,
) -> SubspaceResult:
    """Compute top-k singular subspace via Halko-Martinsson-Tropp randomized SVD."""
    if oversampling < 0:
        raise ValueError(f"oversampling must be non-negative, got {oversampling}.")
    if n_iter < 0:
        raise ValueError(f"n_iter must be non-negative, got {n_iter}.")

    X_arr, k_eff = _validate_inputs(X, k)
    m, n = X_arr.shape
    ell = min(k_eff + oversampling, m, n)

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((n, ell))
    Y = X_arr @ omega
    Q, _ = householder_qr(Y)

    for _ in range(n_iter):
        Z, _ = householder_qr(X_arr.T @ Q)
        Q, _ = householder_qr(X_arr @ Z)

    B = Q.T @ X_arr
    U_b, s_b, Vt_b = golub_kahan_svd(B, tol=tol)
    U_k = Q @ U_b[:, :k_eff]
    elapsed = time.perf_counter() - t0

    return SubspaceResult(
        U_k=U_k,
        singular_values=s_b[:k_eff],
        V_k_T=Vt_b[:k_eff, :],
        method="randomized_svd",
        iterations_used=(n_iter,),
        converged=True,
        elapsed_seconds=elapsed,
    )


def power_iteration_subspace(
    X: np.ndarray,
    k: int,
    max_iter: int = 200,
    tol: float = 1e-6,
    seed: int = 42,
    init_vectors: np.ndarray | None = None,
) -> SubspaceResult:
    """Compute top-k singular subspace via sequential power iteration + deflation."""
    if max_iter <= 0:
        raise ValueError(f"max_iter must be positive, got {max_iter}.")
    if tol <= 0.0:
        raise ValueError(f"tol must be positive, got {tol}.")

    X_arr, k_eff = _validate_inputs(X, k)
    m, n = X_arr.shape

    if init_vectors is not None:
        init_arr = np.asarray(init_vectors, dtype=np.float64)
        if init_arr.ndim != 2 or init_arr.shape[0] != n or init_arr.shape[1] < k_eff:
            raise ValueError(
                f"init_vectors must have shape ({n}, >= {k_eff}), got {init_arr.shape}."
            )
    else:
        init_arr = None

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    residual = X_arr.copy()

    U_cols = np.zeros((m, k_eff), dtype=np.float64)
    s_vals = np.zeros(k_eff, dtype=np.float64)
    Vt_rows = np.zeros((k_eff, n), dtype=np.float64)
    iters_used: list[int] = []
    all_converged = True

    for j in range(k_eff):
        if init_arr is not None:
            v = init_arr[:, j].copy()
        else:
            v = rng.standard_normal(n)

        v_norm = math.sqrt(float(v @ v))
        if v_norm > 0.0:
            v /= v_norm

        u = np.zeros(m, dtype=np.float64)
        sigma = 0.0
        comp_converged = False
        used = 0

        for it in range(1, max_iter + 1):
            used = it
            w = residual @ v
            norm_w = math.sqrt(float(w @ w))
            if norm_w == 0.0:
                u.fill(0.0)
                sigma = 0.0
                comp_converged = True
                break

            u = w / norm_w
            z = residual.T @ u
            sigma = math.sqrt(float(z @ z))
            if sigma == 0.0:
                comp_converged = True
                break

            v_next = z / sigma
            dot = float(v_next @ v)
            diff = (v_next - v) if dot >= 0.0 else (v_next + v)
            err = math.sqrt(float(diff @ diff))
            v = v_next
            if err <= tol:
                comp_converged = True
                break

        if not comp_converged:
            all_converged = False

        iters_used.append(used)
        U_cols[:, j] = u
        s_vals[j] = sigma
        Vt_rows[j, :] = v if sigma > 0.0 else 0.0

        if sigma > 0.0:
            residual -= sigma * np.outer(u, v)

    # Re-orthonormalize extracted non-zero columns to guarantee orthogonal projection
    nonzero = np.any(U_cols != 0.0, axis=0)
    if np.any(nonzero):
        U_nz, _ = householder_qr(U_cols[:, nonzero])
        U_cols[:, nonzero] = U_nz

    elapsed = time.perf_counter() - t0
    return SubspaceResult(
        U_k=U_cols,
        singular_values=s_vals,
        V_k_T=Vt_rows,
        method="power_iteration",
        iterations_used=tuple(iters_used),
        converged=all_converged,
        elapsed_seconds=elapsed,
    )


def separate_background_foreground(
    X: np.ndarray, U_k: np.ndarray, threshold: float = 0.08
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project columns of ``X`` onto ``span(U_k)`` and threshold the residual.

    Computes ``B = U_k @ (U_k.T @ X)`` without forming the dense ``m x m``
    projector, ``R = X - B``, and ``mask = np.abs(R) > threshold``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    U_arr = np.asarray(U_k, dtype=np.float64)
    if threshold < 0.0:
        raise ValueError(f"threshold must be non-negative, got {threshold}.")

    B = U_arr @ (U_arr.T @ X_arr)
    R = X_arr - B
    mask = np.abs(R) > threshold
    return B, R, mask
