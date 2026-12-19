from src.data import load_sequence
from src.full_svd import full_svd
import numpy as np

folder = "data/raw/CDnet14/baseline/highway/input"

M = load_sequence(folder, start=470, end=769)

print("Matrix shape:", M.shape)

B, F = full_svd(M, k=5)

print("Background shape:", B.shape)
print("Foreground shape:", F.shape)

np.save("results/highway_background.npy", B)
np.save("results/highway_foreground.npy", F)

print("SVD completed")

from PIL import Image

original = M[:, 0].reshape(120, 160)
background = B[:, 0].reshape(120, 160)
foreground = np.abs(F[:, 0]).reshape(120, 160)

Image.fromarray(
    original.astype(np.uint8)
).save("results/original.png")

Image.fromarray(
    np.clip(background, 0, 255).astype(np.uint8)
).save("results/background.png")

Image.fromarray(
    np.clip(foreground, 0, 255).astype(np.uint8)
).save("results/foreground.png")

frames = []

for i in range(F.shape[1]):
    foreground = np.abs(F[:, i]).reshape(120, 160)
    foreground = np.clip(foreground, 0, 255)
    foreground = foreground.astype(np.uint8)

    img = Image.fromarray(foreground)
    frames.append(img)

frames[0].save(
    "results/foreground.gif",
    save_all=True,
    append_images=frames[1:],
    duration=40,
    loop=0
)
