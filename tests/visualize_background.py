import numpy as np
import matplotlib.pyplot as plt

from src.data import load_sequence
from src.power_iteration import power_iteration


# 1. Load frames 501..600 (120 rows x 160 cols = 19,200 pixels per column)
M = load_sequence(
    folder="data/raw/CDnet14/baseline/highway/input",
    start=501,
    end=600,
)

# 2. Estimate top-k background subspace and compute background L and residual F
Q = power_iteration(M, k=2, max_iter=100, tolerance=1e-6, seed=42)
L = Q @ (Q.T @ M)
F = M - L

# 3. Extract column 49 and reshape from 1D vector (19200,) back to (120, 160)
col = 49
height, width = 120, 160

original_frame = M[:, col].reshape(height, width)
reconstructed_bg = np.clip(L[:, col], 0, 255).reshape(height, width)
abs_residual = np.abs(F[:, col]).reshape(height, width)

# 4. Plot three side-by-side panels
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

axes[0].imshow(original_frame, cmap="gray", vmin=0, vmax=255)
axes[0].set_title(f"Original Frame (col {col})")
axes[0].axis("off")

axes[1].imshow(reconstructed_bg, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Reconstructed Background (L)")
axes[1].axis("off")

im_res = axes[2].imshow(abs_residual, cmap="inferno")
axes[2].set_title("Absolute Residual (|F|)")
axes[2].axis("off")
fig.colorbar(im_res, ax=axes[2], fraction=0.046, pad=0.04, label="Pixel difference")

plt.tight_layout()
plt.savefig("background_visualization.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved background_visualization.png")

