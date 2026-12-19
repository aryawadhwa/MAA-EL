import numpy as np
from pathlib import Path
from PIL import Image

from src.data import load_sequence
from src.power_iteration import power_iteration
from src.evaluation import f1_score

# Same sequence, frame range, rank, frame and threshold as run_highway.py,
# so the two methods can be compared fairly.

# Load dataset
folder = "data/raw/CDnet14/baseline/highway/input"

start = 470
end = 769

M = load_sequence(folder, start=start, end=end)

print("Matrix shape:", M.shape)


# Perform power iteration
k = 2
max_iter = 500
tol = 1e-4
seed = 42

B, F = power_iteration(M, k, max_iter=max_iter, tol=tol, seed=seed)

print("Background shape:", B.shape)
print("Foreground shape:", F.shape)


# Save matrices (prefix "power_" so the full SVD outputs are not overwritten)
Path("results").mkdir(exist_ok=True)

np.save("results/power_highway_background.npy", B)
np.save("results/power_highway_foreground.npy", F)


# Select a frame
frame_number = 676
i = frame_number - start

original = M[:, i].reshape(120, 160)
background = B[:, i].reshape(120, 160)
foreground = np.abs(F[:, i]).reshape(120, 160)


# Thresholding
threshold = 25

mask = (foreground > threshold).astype(np.uint8) * 255


# Load ground truth
gt_path = (
    "data/raw/CDnet14/baseline/highway/groundtruth/"
    f"gt{frame_number:06d}.png"
)

gt = Image.open(gt_path)
gt = gt.convert("L")
gt = gt.resize((160, 120), Image.Resampling.NEAREST)
gt = np.array(gt)


# Calculate F1-score
score = f1_score(mask, gt)

print("Frame number:", frame_number)
print("Rank:", k)
print("Threshold:", threshold)
print("F1-score:", score)


# Save individual images
original = np.clip(original, 0, 255).astype(np.uint8)
background = np.clip(background, 0, 255).astype(np.uint8)
foreground = np.clip(foreground, 0, 255).astype(np.uint8)

Image.fromarray(original).save("results/power_original.png")
Image.fromarray(background).save("results/power_background.png")
Image.fromarray(foreground).save("results/power_foreground.png")
Image.fromarray(mask).save("results/power_mask.png")
Image.fromarray(gt).save("results/power_groundtruth.png")


# Save side-by-side comparison
comparison = np.hstack((
    original,
    background,
    foreground,
    mask,
    gt
))

Image.fromarray(comparison).save("results/power_comparison.png")

print("Power iteration completed!")
