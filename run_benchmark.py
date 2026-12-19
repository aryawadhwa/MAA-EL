import csv
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # save figures to files without opening a window
import matplotlib.pyplot as plt

from src.data import load_sequence
from src.full_svd import full_svd
from src.random_svd import randomized_svd
from src.power_iteration import power_iteration, power_iteration_subspace


# Settings (the same for every method)
input_folder = "data/raw/CDnet14/baseline/highway/input"
start = 470
frame_counts = [50, 100, 150, 200, 300]
k = 2            # same rank as run_highway.py
repeats = 5      # timed runs per method and size; we report the median
seed = 42

methods = {
    "Full SVD": lambda M: full_svd(M, k),
    "Randomized SVD": lambda M: randomized_svd(M, k, seed=seed),
    "Power Iteration": lambda M: power_iteration(M, k, seed=seed),
}


def time_method(method, M, repeats):
    """Run method(M) once to warm up, then time it `repeats` times.

    Returns the list of measured times in seconds.
    """
    method(M)  # warm-up run (not timed)

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        method(M)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    return times


def fit_loglog_slope(sizes, times):
    """Fit log10(time) = slope * log10(size) + c and return the slope."""
    slope, _ = np.polyfit(np.log10(sizes), np.log10(times), 1)
    return slope


# Load the largest input once; smaller inputs are its first n frames
M_full = load_sequence(input_folder, start=start, end=start + max(frame_counts) - 1)
print("Full matrix shape:", M_full.shape)


# Time every method at every size
rows = []

for n in frame_counts:
    # .copy() gives a normal contiguous array, like load_sequence would
    M = M_full[:, :n].copy()

    for name, method in methods.items():
        times = time_method(method, M, repeats)
        median = float(np.median(times))

        # Power Iteration's time depends on how many sweeps it needed,
        # so record that number (outside the timed runs). Empty for the others.
        sweeps = ""
        if name == "Power Iteration":
            _, sweeps = power_iteration_subspace(M, k, seed=seed, return_sweeps=True)

        print(f"{name:16s} frames={n:3d}  median={median:.4f} s  "
              f"min={min(times):.4f}  max={max(times):.4f}  sweeps={sweeps}")

        rows.append([name, n, M.shape[0], median, min(times), max(times),
                     repeats, sweeps])


# Fitted log-log slope for each method
slopes = {}
for name in methods:
    sizes = [row[1] for row in rows if row[0] == name]
    medians = [row[3] for row in rows if row[0] == name]
    slopes[name] = fit_loglog_slope(sizes, medians)
    print(f"{name:16s} fitted slope = {slopes[name]:.3f}")


# Save results to CSV
Path("results").mkdir(exist_ok=True)

with open("results/runtime.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["method", "frames", "pixels", "median_s",
                     "min_s", "max_s", "repeats", "sweeps"])
    writer.writerows(rows)

with open("results/runtime_slopes.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["method", "k", "loglog_slope"])
    for name, slope in slopes.items():
        writer.writerow([name, k, slope])


# Log-log runtime graph
plt.figure(figsize=(6, 4))

for name in methods:
    sizes = [row[1] for row in rows if row[0] == name]
    medians = [row[3] for row in rows if row[0] == name]
    plt.loglog(sizes, medians, marker="o",
               label=f"{name} (slope {slopes[name]:.2f})")

plt.xlabel("Number of frames n (log scale)")
plt.ylabel("Median time in seconds (log scale)")
plt.title(f"Runtime vs frames (19200 pixels, k = {k})")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/runtime_loglog.png", dpi=150)

print("Saved results/runtime.csv, results/runtime_slopes.csv "
      "and results/runtime_loglog.png")
