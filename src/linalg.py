"""First-principles linear algebra primitives implemented purely with NumPy array ops.

No calls to ``np.linalg.svd``, ``np.linalg.qr``, ``np.linalg.eigh``, SciPy, or
scikit-learn appear in this module; those libraries are reserved strictly for
validation tests.
"""

from __future__ import annotations

import math
import numpy as np


def _householder_vector(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute a unit-norm Householder vector ``v`` and scale ``beta=2``."""
    n = x.shape[0]
    if n <= 1:
        return np.zeros_like(x, dtype=np.float64), 0.0
    sigma = float(x[1:] @ x[1:])
    if sigma == 0.0:
        return np.zeros_like(x, dtype=np.float64), 0.0

    norm_x = math.sqrt(float(x[0] * x[0]) + sigma)
    v = x.astype(np.float64, copy=True)
    v[0] = x[0] + norm_x if x[0] >= 0.0 else x[0] - norm_x
    norm_v = math.sqrt(float(v[0] * v[0]) + sigma)
    v /= norm_v
    return v, 2.0


def _givens(a: float, b: float) -> tuple[float, float, float]:
    """Return ``(c, s, r)`` so ``[[c, s], [-s, c]] @ [a, b] == [r, 0]``."""
    if b == 0.0:
        return 1.0, 0.0, a
    if a == 0.0:
        return 0.0, 1.0 if b >= 0.0 else -1.0, abs(b)
    if abs(b) > abs(a):
        t = a / b
        u = math.copysign(math.sqrt(1.0 + t * t), b)
        s = 1.0 / u
        c = s * t
        r = b * u
    else:
        t = b / a
        u = math.copysign(math.sqrt(1.0 + t * t), a)
        c = 1.0 / u
        s = c * t
        r = a * u
    return c, s, r


def householder_qr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute thin QR factorization ``A = Q @ R`` via Householder reflections.

    Parameters
    ----------
    A : np.ndarray of shape (m, n)

    Returns
    -------
    Q : np.ndarray of shape (m, r) with orthonormal columns, ``r = min(m, n)``
    R : np.ndarray of shape (r, n) upper trapezoidal/triangular
    """
    A_arr = np.asarray(A, dtype=np.float64)
    if A_arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {A_arr.shape}.")

    m, n = A_arr.shape
    r = min(m, n)
    if r == 0:
        return np.zeros((m, 0), dtype=np.float64), np.zeros((0, n), dtype=np.float64)

    R = A_arr.copy()
    reflectors: list[tuple[int, np.ndarray, float]] = []

    for j in range(r):
        v, beta = _householder_vector(R[j:, j])
        if beta != 0.0:
            R[j:, j:] -= beta * np.outer(v, v @ R[j:, j:])
            R[j + 1 :, j] = 0.0
        reflectors.append((j, v, beta))

    Q = np.eye(m, r, dtype=np.float64)
    for j, v, beta in reversed(reflectors):
        if beta != 0.0:
            Q[j:, j:] -= beta * np.outer(v, v @ Q[j:, j:])

    return Q, R[:r, :]


def _bidiagonalize(
    A: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reduce ``A`` (shape ``(m, n)`` with ``m >= n``) to upper bidiagonal form."""
    m, n = A.shape
    B = A.copy()
    left_h: list[tuple[int, np.ndarray, float]] = []
    right_h: list[tuple[int, np.ndarray, float]] = []

    for j in range(n):
        v_l, b_l = _householder_vector(B[j:, j])
        if b_l != 0.0:
            B[j:, j:] -= b_l * np.outer(v_l, v_l @ B[j:, j:])
            B[j + 1 :, j] = 0.0
        left_h.append((j, v_l, b_l))

        if j < n - 2:
            v_r, b_r = _householder_vector(B[j, j + 1 :])
            if b_r != 0.0:
                B[j:, j + 1 :] -= b_r * np.outer(B[j:, j + 1 :] @ v_r, v_r)
                B[j, j + 2 :] = 0.0
            right_h.append((j, v_r, b_r))

    U = np.eye(m, n, dtype=np.float64)
    for j, v_l, b_l in reversed(left_h):
        if b_l != 0.0:
            U[j:, j:] -= b_l * np.outer(v_l, v_l @ U[j:, j:])

    Vt = np.eye(n, n, dtype=np.float64)
    for j, v_r, b_r in reversed(right_h):
        if b_r != 0.0:
            Vt[:, j + 1 :] -= b_r * np.outer(Vt[:, j + 1 :] @ v_r, v_r)

    d = np.diag(B).copy()
    e = np.diag(B, k=1).copy() if n > 1 else np.zeros(0, dtype=np.float64)
    return U, d, e, Vt


def _chase_zero_end_diagonal(
    d: np.ndarray, e: np.ndarray, Vt: np.ndarray, p: int, q_end: int
) -> None:
    """Zero ``e[q_end - 1]`` when ``d[q_end]`` is numerically zero."""
    f = float(e[q_end - 1])
    e[q_end - 1] = 0.0
    for j in range(q_end - 1, p - 1, -1):
        c, s, r = _givens(float(d[j]), f)
        d[j] = r
        if j > p:
            f = -s * float(e[j - 1])
            e[j - 1] = c * float(e[j - 1])
        vj = Vt[j, :].copy()
        vq = Vt[q_end, :]
        Vt[j, :] = c * vj + s * vq
        Vt[q_end, :] = -s * vj + c * vq


def _chase_zero_mid_diagonal(
    d: np.ndarray, e: np.ndarray, U: np.ndarray, i: int, q_end: int
) -> None:
    """Zero ``e[i]`` when ``d[i]`` (``i < q_end``) is numerically zero."""
    f = float(e[i])
    e[i] = 0.0
    for j in range(i + 1, q_end + 1):
        c, s, r = _givens(float(d[j]), f)
        d[j] = r
        if j < q_end:
            f = -s * float(e[j])
            e[j] = c * float(e[j])
        ui = U[:, i].copy()
        uj = U[:, j]
        U[:, i] = c * ui - s * uj
        U[:, j] = s * ui + c * uj


def _bidiagonal_qr_step(
    d: np.ndarray,
    e: np.ndarray,
    U: np.ndarray,
    Vt: np.ndarray,
    p: int,
    q_end: int,
    use_zero_shift: bool = False,
) -> None:
    """Run one implicit-shift Golub-Kahan QR sweep on unreduced block ``p..q_end``."""
    if use_zero_shift:
        mu = 0.0
    else:
        t_mm = float(d[q_end - 1] ** 2) + (
            float(e[q_end - 2] ** 2) if q_end - 1 > p else 0.0
        )
        t_nn = float(d[q_end] ** 2 + e[q_end - 1] ** 2)
        t_mn = float(d[q_end - 1] * e[q_end - 1])
        delta = 0.5 * (t_mm - t_nn)
        sign_d = 1.0 if delta >= 0.0 else -1.0
        denom = delta + sign_d * math.hypot(delta, t_mn)
        mu = t_nn - (t_mn * t_mn) / denom if denom != 0.0 else t_nn

    y = float(d[p] ** 2) - mu
    z = float(d[p] * e[p])

    for k in range(p, q_end):
        c_r, s_r, r_r = _givens(y, z)
        if k > p:
            e[k - 1] = r_r
        dk = float(d[k])
        ek = float(e[k])
        dk1 = float(d[k + 1])

        y = c_r * dk + s_r * ek
        ek_new = -s_r * dk + c_r * ek
        z = s_r * dk1
        dk1_new = c_r * dk1

        vk = Vt[k, :].copy()
        vk1 = Vt[k + 1, :]
        Vt[k, :] = c_r * vk + s_r * vk1
        Vt[k + 1, :] = -s_r * vk + c_r * vk1

        c_l, s_l, r_l = _givens(y, z)
        d[k] = r_l
        y = c_l * ek_new + s_l * dk1_new
        d[k + 1] = -s_l * ek_new + c_l * dk1_new

        if k < q_end - 1:
            ek1 = float(e[k + 1])
            z = s_l * ek1
            e[k + 1] = c_l * ek1
        else:
            e[k] = y

        uk = U[:, k].copy()
        uk1 = U[:, k + 1]
        U[:, k] = c_l * uk + s_l * uk1
        U[:, k + 1] = -s_l * uk + c_l * uk1


def _bidiagonal_svd(
    A: np.ndarray, tol: float, max_sweeps: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute thin SVD of ``A`` (``m >= n``) via bidiagonalization + implicit QR."""
    _, n = A.shape
    U, d, e, Vt = _bidiagonalize(A)

    if n == 1:
        s = np.abs(d)
        if d[0] < 0.0:
            U[:, 0] = -U[:, 0]
        return U, s, Vt

    b_norm = max(float(np.max(np.abs(d))), float(np.max(np.abs(e))), 1e-30)
    max_iters = max(1, max_sweeps) * n * n
    stagnation_counter = 0
    prev_q_end = n - 1

    for _ in range(max_iters):
        # Deflate converged superdiagonal entries
        for i in range(n - 1):
            scale = abs(float(d[i])) + abs(float(d[i + 1]))
            if abs(float(e[i])) <= max(tol * scale, 1e-15 * b_norm):
                e[i] = 0.0

        # Locate trailing unreduced block [p, q_end]
        q_end = n - 1
        while q_end > 0 and e[q_end - 1] == 0.0:
            q_end -= 1
        if q_end == 0:
            break

        p = q_end - 1
        while p > 0 and e[p - 1] != 0.0:
            p -= 1

        if q_end != prev_q_end:
            prev_q_end = q_end
            stagnation_counter = 0
        else:
            stagnation_counter += 1

        # Handle zero diagonal entries inside [p, q_end]
        zero_tol = tol * b_norm
        if abs(float(d[q_end])) <= zero_tol:
            d[q_end] = 0.0
            _chase_zero_end_diagonal(d, e, Vt, p, q_end)
            continue

        split_zero = False
        for i in range(p, q_end):
            if abs(float(d[i])) <= zero_tol:
                d[i] = 0.0
                _chase_zero_mid_diagonal(d, e, U, i, q_end)
                split_zero = True
                break
        if split_zero:
            continue

        _bidiagonal_qr_step(
            d, e, U, Vt, p, q_end, use_zero_shift=(stagnation_counter % 40 == 39)
        )

    # Ensure non-negative singular values sorted in descending order
    neg_mask = d < 0.0
    if np.any(neg_mask):
        U[:, neg_mask] = -U[:, neg_mask]
        d = np.abs(d)

    order = np.argsort(d)[::-1]
    return U[:, order], d[order], Vt[order, :]


def golub_kahan_svd(
    A: np.ndarray, tol: float = 1e-12, max_sweeps: int = 80
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute thin SVD ``A = U @ np.diag(s) @ Vt`` from first principles.

    Uses Chan's R-SVD (Householder QR pre-reduction when ``m > 1.5 * n``)
    followed by Householder bidiagonalization and implicit-shift Golub-Kahan QR.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    if A_arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {A_arr.shape}.")

    m, n = A_arr.shape
    if m == 0 or n == 0:
        return (
            np.zeros((m, 0), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros((0, n), dtype=np.float64),
        )

    if m < n:
        Ut, s, V = golub_kahan_svd(A_arr.T, tol=tol, max_sweeps=max_sweeps)
        return V.T, s, Ut.T

    if m > 1.5 * n:
        Q, R = householder_qr(A_arr)
        U_r, s, Vt = _bidiagonal_svd(R, tol=tol, max_sweeps=max_sweeps)
        return Q @ U_r, s, Vt

    return _bidiagonal_svd(A_arr, tol=tol, max_sweeps=max_sweeps)
