import numpy as np
def  full_svd(M,k):
  U, S, Vt = np.linalg.svd(M, full_matrices=False)
  U_k = U[:, :k]
  S_k = S[:k]
  Vt_k = Vt[:k, :]

  background = U_k @ np.diag(S_k) @ Vt_k
  foreground = M - background
  return background, foreground

