import numpy as np


def randomized_svd(M, k, seed=42):
    m, n = M.shape
    rng = np.random.default_rng(seed)

    # try random combinations of col M
    random_matrix = rng.standard_normal((n, k)).astype(M.dtype)
    sketch = M @ random_matrix

    # find the main directions in those combinations.
    Q, _ = np.linalg.qr(sketch, mode="reduced")

    # compress M then find it's main directions
    small_matrix = Q.T @ M
    small_U, _, _ = np.linalg.svd(small_matrix, full_matrices=False)
    U = Q @ small_U[:, :k]

    # reconstruct the background from those directions
    background = U @ (U.T @ M)
    foreground = M - background

    return background, foreground