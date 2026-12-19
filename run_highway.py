import numpy as np
from PIL import Image

from src.data import load_sequence
from src.full_svd import full_svd
from src.evaluation import f1_score


# Load dataset
folder = "data/raw/CDnet14/baseline/highway/input"

start = 470
end = 769

M = load_sequence(folder, start=start, end=end)

print("Matrix shape:", M.shape)


# Perform full SVD
k = 2

B, F = full_svd(M, k)

print("Background shape:", B.shape)
print("Foreground shape:", F.shape)


# Save matrices
np.save("results/highway_background.npy", B)
np.save("results/highway_foreground.npy", F)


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

Image.fromarray(original).save("results/original.png")
Image.fromarray(background).save("results/background.png")
Image.fromarray(foreground).save("results/foreground.png")
Image.fromarray(mask).save("results/mask.png")
Image.fromarray(gt).save("results/groundtruth.png")


# Save side-by-side comparison
comparison = np.hstack((
    original,
    background,
    foreground,
    mask,
    gt
))

Image.fromarray(comparison).save("results/comparison.png")

print("SVD completed!")
