import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # save figures to files without opening a window
import matplotlib.pyplot as plt

from src.data import load_sequence, load_groundtruth
from src.evaluation import count_tp_fp_fn, precision_recall_f1
from src.full_svd import full_svd
from src.random_svd import randomized_svd
from src.power_iteration import power_iteration, power_iteration_subspace


# Same sequence, frames and threshold as run_highway.py.
# Every method gets exactly the same M, ground truth, threshold and evaluation.
input_folder = "data/raw/CDnet14/baseline/highway/input"
gt_folder = "data/raw/CDnet14/baseline/highway/groundtruth"

start = 470
end = 769
threshold = 25
ranks = [2, 5, 10, 20, 30]
seed = 42

methods = {
    "Full SVD": lambda M, k: full_svd(M, k),
    "Randomized SVD": lambda M, k: randomized_svd(M, k, seed=seed),
    "Power Iteration": lambda M, k: power_iteration(M, k, seed=seed),
}


# Load the video matrix and the matching ground-truth matrix
M = load_sequence(input_folder, start=start, end=end)
G = load_groundtruth(gt_folder, start=start, end=end)

print("Matrix shape:", M.shape)
print("Ground truth shape:", G.shape)


# Run every method for every k
rows = []

for name, method in methods.items():
    for k in ranks:
        background, foreground = method(M, k)

        # Same mask rule as run_highway.py: |foreground| > threshold
        mask = (np.abs(foreground) > threshold).astype(np.uint8) * 255

        # Counts are added up over all frames (pixels from every frame together)
        TP, FP, FN = count_tp_fp_fn(mask, G)
        precision, recall, f1 = precision_recall_f1(TP, FP, FN)

        # Record how many sweeps Power Iteration needed (empty for the others)
        sweeps = ""
        if name == "Power Iteration":
            _, sweeps = power_iteration_subspace(M, k, seed=seed, return_sweeps=True)

        print(f"{name:16s} k={k:2d}  precision={precision:.4f}  "
              f"recall={recall:.4f}  F1={f1:.4f}  sweeps={sweeps}")

        rows.append([name, k, TP, FP, FN, precision, recall, f1, sweeps])


# Save results to CSV
Path("results").mkdir(exist_ok=True)

with open("results/f1_vs_k.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["method", "k", "TP", "FP", "FN",
                     "precision", "recall", "f1", "sweeps"])
    writer.writerows(rows)


# One graph comparing all three methods
plt.figure(figsize=(6, 4))

# Different line and marker styles, so lines that lie on top of each other stay visible
styles = {
    "Full SVD": dict(marker="o", linestyle="-", markersize=9),
    "Randomized SVD": dict(marker="s", linestyle="-"),
    "Power Iteration": dict(marker="x", linestyle="--"),
}

for name in methods:
    ks = [row[1] for row in rows if row[0] == name]
    f1s = [row[7] for row in rows if row[0] == name]
    plt.plot(ks, f1s, label=name, **styles[name])

plt.xlabel("Rank k")
plt.ylabel("F1-score")
plt.title(f"F1-score vs k (Highway, frames {start}-{end}, threshold {threshold})")
plt.xticks(ranks)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/f1_vs_k.png", dpi=150)

print("Saved results/f1_vs_k.csv and results/f1_vs_k.png")
