import numpy as np
from src.data import load_sequence
from src.power_iteration import power_iteration_subspace

#load frames 501 to 600 Folder: data/raw/CDnet14/baseline/highway/input
M = load_sequence(folder="data/raw/CDnet14/baseline/highway/input", start=501, end=600)
print(M.shape)

#Apply power iteration
Q = power_iteration_subspace(M, k=2, max_iter=100, tol=1e-6, seed=42)
print(Q.shape)

#Reconstruct the background
L = Q @ (Q.T @ M)
print(L.shape)

#Calculate the residual
F = M - L
print(F.shape)

#Print the dimensions
print(M.shape)
print(Q.shape)
print(L.shape)
print(F.shape)
