"""Benchmarking, log-log complexity scaling, stress tests, and figure generation."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import svd as scipy_svd
from sklearn.utils.extmath import randomized_svd as sklearn_randomized_svd

from src.data import VideoSequence, generate_synthetic_sequence, load_cdnet_sequence
from src.metrics import compute_foreground_metrics, compute_subspace_metrics
from src.methods import (
    SubspaceResult,
    full_svd_subspace,
    power_iteration_subspace,
    randomized_svd_subspace,
    separate_background_foreground,
)

THEORETICAL_TIME_COMPLEXITY = {
    "full_svd": r"$\mathcal{O}(mn^2 + n^3)$",
    "randomized_svd": r"$\mathcal{O}(mn(k+p)(q+1))$",
    "power_iteration": r"$\mathcal{O}(k\,r\,mn)$",
}

THEORETICAL_SPACE_COMPLEXITY = {
    "full_svd": r"$\mathcal{O}(mn + n^2)$",
    "randomized_svd": r"$\mathcal{O}(mn + m(k+p))$",
    "power_iteration": r"$\mathcal{O}(mn + (m+n)k)$",
}

THEORETICAL_SLOPES = {
    "frames": {"full_svd": 2.0, "randomized_svd": 1.0, "power_iteration": 1.0},
    "pixels": {"full_svd": 1.0, "randomized_svd": 1.0, "power_iteration": 1.0},
}


def fit_log_log_slope(sizes: np.ndarray | list[float], times: np.ndarray | list[float]) -> float:
    """Fit ordinary least squares slope of log10(times) against log10(sizes)."""
    x = np.log10(np.asarray(sizes, dtype=np.float64))
    y = np.log10(np.maximum(np.asarray(times, dtype=np.float64), 1e-12))
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    denom = float(np.sum((x - x_mean) ** 2))
    if denom == 0.0:
        return 0.0
    return float(np.sum((x - x_mean) * (y - y_mean)) / denom)


def _estimate_working_bytes(method: str, m: int, n: int, k: int, oversampling: int = 5) -> float:
    """Approximate peak float64 working array footprint in megabytes."""
    if method == "full_svd":
        elems = m * n + m * n + 2 * n * n
    elif method == "randomized_svd":
        ell = min(k + oversampling, m, n)
        elems = m * n + 2 * m * ell + ell * n
    else:
        elems = 2 * m * n + (m + n) * k
    return float(elems * 8) / (1024.0 * 1024.0)


def run_validation_suite(seed: int = 42) -> list[dict[str, Any]]:
    """Validate all three first-principles methods against SciPy and scikit-learn."""
    seq = generate_synthetic_sequence(height=16, width=20, n_frames=24, bg_rank=3, seed=seed)
    X = seq.X
    k = 3

    U_scipy, s_scipy, _ = scipy_svd(X, full_matrices=False)
    U_sk, s_sk, _ = sklearn_randomized_svd(
        X, n_components=k, n_oversamples=6, n_iter=3, random_state=seed
    )

    candidates = [
        full_svd_subspace(X, k=k),
        randomized_svd_subspace(X, k=k, oversampling=6, n_iter=3, seed=seed),
        power_iteration_subspace(X, k=k, max_iter=300, tol=1e-7, seed=seed),
    ]

    rows: list[dict[str, Any]] = []
    for res in candidates:
        sub_vs_scipy = compute_subspace_metrics(X, res.U_k, U_ref=U_scipy[:, :k])
        sub_vs_sk = compute_subspace_metrics(X, res.U_k, U_ref=U_sk)
        rows.append(
            {
                "method": res.method,
                "max_singular_val_diff": float(np.max(np.abs(res.singular_values - s_scipy[:k]))),
                "max_sv_diff_vs_sklearn": float(np.max(np.abs(res.singular_values - s_sk))),
                "projector_error_vs_scipy": sub_vs_scipy["projector_error"],
                "projector_error_vs_sklearn": sub_vs_sk["projector_error"],
                "converged": res.converged,
            }
        )
    return rows


def run_method_comparison(
    seq: VideoSequence,
    k: int = 3,
    threshold: float = 0.08,
    seed: int = 42,
    oversampling: int = 5,
    n_iter: int = 2,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run all three methods identically on ``seq`` and collect accuracy + cost."""
    m, n = seq.X.shape
    res_full = full_svd_subspace(seq.X, k=k)
    res_rand = randomized_svd_subspace(
        seq.X, k=k, oversampling=oversampling, n_iter=n_iter, seed=seed
    )
    res_power = power_iteration_subspace(
        seq.X, k=k, max_iter=max_iter, tol=tol, seed=seed
    )

    all_res: list[SubspaceResult] = [res_full, res_rand, res_power]
    rows: list[dict[str, Any]] = []
    outputs: dict[str, dict[str, Any]] = {}

    for res in all_res:
        B, R, mask = separate_background_foreground(seq.X, res.U_k, threshold=threshold)
        sub_metrics = compute_subspace_metrics(seq.X, res.U_k, U_ref=res_full.U_k)

        fg_metrics = {
            "f1": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
        }
        if seq.gt_masks is not None:
            fg_metrics = compute_foreground_metrics(mask, seq.gt_masks, seq.valid_masks)

        row = {
            "method": res.method,
            "m_pixels": m,
            "n_frames": n,
            "k": k,
            "f1": fg_metrics["f1"],
            "precision": fg_metrics["precision"],
            "recall": fg_metrics["recall"],
            "rel_recon_error": sub_metrics["relative_reconstruction_error"],
            "projector_error_vs_full": sub_metrics["projector_error"],
            "elapsed_seconds": res.elapsed_seconds,
            "est_memory_mb": _estimate_working_bytes(res.method, m, n, k, oversampling),
            "power_iters_sum": int(sum(res.iterations_used)) if res.iterations_used else 0,
            "converged": res.converged,
        }
        rows.append(row)
        outputs[res.method] = {
            "result": res,
            "B": B,
            "R": R,
            "mask": mask,
            "metrics": row,
        }

    return rows, outputs


def _get_sequence_slice(
    cdnet_dir: Path | None,
    height: int,
    width: int,
    n_frames: int,
    seed: int,
) -> VideoSequence:
    if cdnet_dir is not None:
        return load_cdnet_sequence(
            cdnet_dir, max_frames=n_frames, stride=1, resize_hw=(height, width)
        )
    return generate_synthetic_sequence(
        height=height, width=width, n_frames=n_frames, bg_rank=2, noise_std=0.01, seed=seed
    )


def _time_method(
    method_name: str,
    X: np.ndarray,
    k: int,
    seed: int,
    repeats: int,
) -> tuple[SubspaceResult, float]:
    best_res: SubspaceResult | None = None
    timings: list[float] = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        if method_name == "full_svd":
            res = full_svd_subspace(X, k=k)
        elif method_name == "randomized_svd":
            res = randomized_svd_subspace(X, k=k, oversampling=5, n_iter=2, seed=seed)
        else:
            res = power_iteration_subspace(X, k=k, max_iter=150, tol=1e-6, seed=seed)
        timings.append(time.perf_counter() - t0)
        best_res = res
    assert best_res is not None
    return best_res, float(np.median(timings))


def run_scaling_study(
    cdnet_dir: Path | None = None,
    frame_counts: tuple[int, ...] = (30, 50, 80, 120, 170, 230),
    resolutions: tuple[tuple[int, int], ...] = (
        (24, 32),
        (36, 48),
        (48, 64),
        (72, 96),
        (96, 128),
        (120, 160),
    ),
    fixed_hw: tuple[int, int] = (48, 64),
    fixed_frames: int = 80,
    k: int = 3,
    threshold: float = 0.08,
    repeats: int = 2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, float], list[dict[str, Any]], dict[str, float]]:
    """Measure runtime and F1-score as frame count and pixel resolution grow."""
    methods = ("full_svd", "randomized_svd", "power_iteration")

    # Ensure requested frame counts fit real CDnet sequence length if provided
    effective_frame_counts = list(frame_counts)
    if cdnet_dir is not None:
        probe = load_cdnet_sequence(cdnet_dir, max_frames=None, resize_hw=(16, 20))
        if probe.n_frames < max(effective_frame_counts):
            effective_frame_counts = sorted(
                {
                    max(10, int(round(probe.n_frames * frac)))
                    for frac in (0.20, 0.35, 0.50, 0.68, 0.84, 1.0)
                }
            )
        fixed_frames = min(fixed_frames, probe.n_frames)

    frame_rows: list[dict[str, Any]] = []
    for n_fr in effective_frame_counts:
        seq = _get_sequence_slice(cdnet_dir, fixed_hw[0], fixed_hw[1], n_fr, seed)
        for m_name in methods:
            res, med_time = _time_method(m_name, seq.X, k=k, seed=seed, repeats=repeats)
            _, _, mask = separate_background_foreground(seq.X, res.U_k, threshold=threshold)
            f1 = (
                compute_foreground_metrics(mask, seq.gt_masks, seq.valid_masks)["f1"]
                if seq.gt_masks is not None
                else float("nan")
            )
            frame_rows.append(
                {
                    "sweep": "frames",
                    "size": n_fr,
                    "m_pixels": seq.X.shape[0],
                    "n_frames": seq.X.shape[1],
                    "method": m_name,
                    "elapsed_seconds": med_time,
                    "f1": f1,
                }
            )

    res_rows: list[dict[str, Any]] = []
    for h, w in resolutions:
        seq = _get_sequence_slice(cdnet_dir, h, w, fixed_frames, seed)
        for m_name in methods:
            res, med_time = _time_method(m_name, seq.X, k=k, seed=seed, repeats=repeats)
            _, _, mask = separate_background_foreground(seq.X, res.U_k, threshold=threshold)
            f1 = (
                compute_foreground_metrics(mask, seq.gt_masks, seq.valid_masks)["f1"]
                if seq.gt_masks is not None
                else float("nan")
            )
            res_rows.append(
                {
                    "sweep": "pixels",
                    "size": h * w,
                    "m_pixels": seq.X.shape[0],
                    "n_frames": seq.X.shape[1],
                    "method": m_name,
                    "elapsed_seconds": med_time,
                    "f1": f1,
                }
            )

    frame_slopes = {
        m_name: fit_log_log_slope(
            [r["size"] for r in frame_rows if r["method"] == m_name],
            [r["elapsed_seconds"] for r in frame_rows if r["method"] == m_name],
        )
        for m_name in methods
    }
    res_slopes = {
        m_name: fit_log_log_slope(
            [r["size"] for r in res_rows if r["method"] == m_name],
            [r["elapsed_seconds"] for r in res_rows if r["method"] == m_name],
        )
        for m_name in methods
    }

    return frame_rows, frame_slopes, res_rows, res_slopes


def run_stress_tests(
    base_seq: VideoSequence | None = None,
    height: int = 36,
    width: int = 48,
    n_frames: int = 50,
    k: int = 3,
    threshold: float = 0.08,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Run four stress tests illustrating conditioning, init, noise, and rank limits."""
    # 1. Slow singular spectrum decay (small spectral gap sigma_{k+1} / sigma_k -> 1)
    spectral_rows: list[dict[str, Any]] = []
    for decay in (0.25, 0.50, 0.70, 0.85, 0.93, 0.98):
        seq = generate_synthetic_sequence(
            height=height,
            width=width,
            n_frames=n_frames,
            bg_rank=2,
            noise_std=0.005,
            seed=seed,
            tail_decay=decay,
        )
        res_full = full_svd_subspace(seq.X, k=k + 1)
        gap_ratio = float(
            res_full.singular_values[min(k, len(res_full.singular_values) - 1)]
            / max(res_full.singular_values[k - 1], 1e-12)
        )
        U_ref = res_full.U_k[:, :k]

        variants = [
            ("full_svd", full_svd_subspace(seq.X, k=k)),
            (
                "randomized_svd_q0",
                randomized_svd_subspace(seq.X, k=k, oversampling=2, n_iter=0, seed=seed),
            ),
            (
                "randomized_svd_q2",
                randomized_svd_subspace(seq.X, k=k, oversampling=5, n_iter=2, seed=seed),
            ),
            (
                "power_iteration_15it",
                power_iteration_subspace(seq.X, k=k, max_iter=15, tol=1e-8, seed=seed),
            ),
        ]
        for label, res in variants:
            _, _, mask = separate_background_foreground(seq.X, res.U_k, threshold=threshold)
            f1 = compute_foreground_metrics(mask, seq.gt_masks, seq.valid_masks)["f1"]
            proj_err = compute_subspace_metrics(seq.X, res.U_k, U_ref=U_ref)["projector_error"]
            spectral_rows.append(
                {
                    "tail_decay": decay,
                    "sigma_ratio": gap_ratio,
                    "variant": label,
                    "f1": f1,
                    "projector_error": proj_err,
                }
            )

    # 2. Adversarial / poor initialization for power iteration
    ref_seq = (
        base_seq
        if base_seq is not None
        else generate_synthetic_sequence(
            height=height, width=width, n_frames=n_frames, bg_rank=2, noise_std=0.01, seed=seed
        )
    )
    res_exact = full_svd_subspace(ref_seq.X, k=min(2 * k, ref_seq.n_frames))
    U_ref_k = res_exact.U_k[:, :k]
    V_all = res_exact.V_k_T.T  # shape (n, 2k)

    poor_init_rows: list[dict[str, Any]] = []
    for eps in (0.0, 1e-6, 1e-4, 1e-2, 1e-1, 1.0):
        init_vecs = np.zeros((ref_seq.n_frames, k), dtype=np.float64)
        for j in range(k):
            tail_idx = min(k + j, V_all.shape[1] - 1)
            vec = eps * V_all[:, j] + V_all[:, tail_idx]
            norm_v = math.sqrt(float(vec @ vec))
            init_vecs[:, j] = vec / norm_v if norm_v > 0.0 else vec

        res_pi = power_iteration_subspace(
            ref_seq.X, k=k, max_iter=40, tol=1e-7, init_vectors=init_vecs
        )
        _, _, mask = separate_background_foreground(ref_seq.X, res_pi.U_k, threshold=threshold)
        f1 = (
            compute_foreground_metrics(mask, ref_seq.gt_masks, ref_seq.valid_masks)["f1"]
            if ref_seq.gt_masks is not None
            else float("nan")
        )
        proj_err = compute_subspace_metrics(ref_seq.X, res_pi.U_k, U_ref=U_ref_k)["projector_error"]
        poor_init_rows.append(
            {"init_eps": eps, "f1": f1, "projector_error": proj_err}
        )

    # 3. Additive Gaussian noise stress test
    noise_rows: list[dict[str, Any]] = []
    for std in (0.0, 0.02, 0.05, 0.10, 0.16, 0.24):
        seq_n = generate_synthetic_sequence(
            height=height, width=width, n_frames=n_frames, bg_rank=2, noise_std=std, seed=seed
        )
        for m_name, fn in (
            ("full_svd", lambda X: full_svd_subspace(X, k=k)),
            ("randomized_svd", lambda X: randomized_svd_subspace(X, k=k, seed=seed)),
            ("power_iteration", lambda X: power_iteration_subspace(X, k=k, seed=seed)),
        ):
            res = fn(seq_n.X)
            _, _, mask = separate_background_foreground(seq_n.X, res.U_k, threshold=threshold)
            f1 = compute_foreground_metrics(mask, seq_n.gt_masks, seq_n.valid_masks)["f1"]
            noise_rows.append({"noise_std": std, "method": m_name, "f1": f1})

    # 4. Extreme rank k hyperparameter sweep (from k=1 up to absorbing foreground)
    rank_rows: list[dict[str, Any]] = []
    max_k = max(2, min(18, ref_seq.n_frames - 2))
    k_grid = sorted({1, 2, 3, 5, min(8, max_k), min(12, max_k), max_k})
    for k_val in k_grid:
        for m_name, fn in (
            ("full_svd", lambda X, kv=k_val: full_svd_subspace(X, k=kv)),
            ("randomized_svd", lambda X, kv=k_val: randomized_svd_subspace(X, k=kv, seed=seed)),
            ("power_iteration", lambda X, kv=k_val: power_iteration_subspace(X, k=kv, seed=seed)),
        ):
            res = fn(ref_seq.X)
            _, _, mask = separate_background_foreground(ref_seq.X, res.U_k, threshold=threshold)
            f1 = (
                compute_foreground_metrics(mask, ref_seq.gt_masks, ref_seq.valid_masks)["f1"]
                if ref_seq.gt_masks is not None
                else float("nan")
            )
            rel_err = compute_subspace_metrics(ref_seq.X, res.U_k)["relative_reconstruction_error"]
            rank_rows.append(
                {
                    "k": k_val,
                    "method": m_name,
                    "f1": f1,
                    "rel_recon_error": rel_err,
                }
            )

    return {
        "spectral_gap": spectral_rows,
        "poor_init": poor_init_rows,
        "gaussian_noise": noise_rows,
        "extreme_rank": rank_rows,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_comparison_tex(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{tabular}{lcccccl}",
        r"\toprule",
        r"Method & F1 & Time (s) & Est.\ Mem (MB) & Proj.\ Err & Time Complexity & Space Complexity \\",
        r"\midrule",
    ]
    for r in rows:
        name = r["method"].replace("_", r"\_")
        f1_s = f"{r['f1']:.4f}" if not math.isnan(r["f1"]) else "--"
        lines.append(
            f"{name} & {f1_s} & {r['elapsed_seconds']:.4f} & {r['est_memory_mb']:.2f} & "
            f"{r['projector_error_vs_full']:.2e} & "
            f"{THEORETICAL_TIME_COMPLEXITY[r['method']]} & "
            f"{THEORETICAL_SPACE_COMPLEXITY[r['method']]} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_slopes_tex(
    path: Path, frame_slopes: dict[str, float], res_slopes: dict[str, float]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Method & Frame Slope (Fit) & Frame Slope (Theory) & Pixel Slope (Fit) & Pixel Slope (Theory) \\",
        r"\midrule",
    ]
    for m_name in ("full_svd", "randomized_svd", "power_iteration"):
        disp = m_name.replace("_", r"\_")
        lines.append(
            f"{disp} & {frame_slopes[m_name]:.2f} & {THEORETICAL_SLOPES['frames'][m_name]:.1f} & "
            f"{res_slopes[m_name]:.2f} & {THEORETICAL_SLOPES['pixels'][m_name]:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_qualitative_comparison(
    path: Path, seq: VideoSequence, outputs: dict[str, dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_idx = seq.n_frames // 2
    h, w = seq.height, seq.width

    fig, axes = plt.subplots(3, 4, figsize=(12, 8), constrained_layout=True)
    methods = ("full_svd", "randomized_svd", "power_iteration")

    for row_idx, m_name in enumerate(methods):
        out = outputs[m_name]
        orig = seq.X[:, frame_idx].reshape(h, w)
        bg = np.clip(out["B"][:, frame_idx].reshape(h, w), 0.0, 1.0)
        res_abs = np.abs(out["R"][:, frame_idx].reshape(h, w))
        mask = out["mask"][:, frame_idx].reshape(h, w).astype(float)

        panels = [
            (orig, "Input Frame" if row_idx == 0 else "", "gray"),
            (bg, "Low-Rank Bg" if row_idx == 0 else "", "gray"),
            (res_abs, "|Residual|" if row_idx == 0 else "", "inferno"),
            (mask, "Foreground Mask" if row_idx == 0 else "", "gray"),
        ]
        for col_idx, (img, title, cmap) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(img, cmap=cmap)
            if title:
                ax.set_title(title)
            if col_idx == 0:
                ax.set_ylabel(f"{m_name}\nF1={out['metrics']['f1']:.3f}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(f"Qualitative Background/Foreground Separation ({seq.source}, frame {frame_idx})")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_scaling_loglog(
    path: Path,
    frame_rows: list[dict[str, Any]],
    frame_slopes: dict[str, float],
    res_rows: list[dict[str, Any]],
    res_slopes: dict[str, float],
    source_label: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    styles = {
        "full_svd": ("o-", "tab:blue"),
        "randomized_svd": ("s--", "tab:orange"),
        "power_iteration": ("^:", "tab:green"),
    }

    for ax, rows, slopes, key, xlabel, title in (
        (
            axes[0],
            frame_rows,
            frame_slopes,
            "frames",
            "Frame count (n = T)",
            "Runtime vs Frame Count (log-log)",
        ),
        (
            axes[1],
            res_rows,
            res_slopes,
            "pixels",
            "Pixels per frame (m = H x W)",
            "Runtime vs Resolution (log-log)",
        ),
    ):
        for m_name, (fmt, color) in styles.items():
            sub = [r for r in rows if r["method"] == m_name]
            xs = [r["size"] for r in sub]
            ys = [r["elapsed_seconds"] for r in sub]
            theo = THEORETICAL_SLOPES[key][m_name]
            ax.loglog(
                xs,
                ys,
                fmt,
                color=color,
                label=f"{m_name} (fit={slopes[m_name]:.2f}, theory={theo:.1f})",
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Wall time (s)")
        ax.set_title(title)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.suptitle(f"Complexity Scaling ({source_label})")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_f1_vs_scale(
    path: Path,
    frame_rows: list[dict[str, Any]],
    res_rows: list[dict[str, Any]],
    source_label: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, rows, xlabel, title in (
        (axes[0], frame_rows, "Frame count (T)", "Foreground F1 vs Frame Count"),
        (axes[1], res_rows, "Pixels per frame (H x W)", "Foreground F1 vs Resolution"),
    ):
        for m_name, fmt in (
            ("full_svd", "o-"),
            ("randomized_svd", "s--"),
            ("power_iteration", "^:"),
        ):
            sub = [r for r in rows if r["method"] == m_name]
            ax.plot([r["size"] for r in sub], [r["f1"] for r in sub], fmt, label=m_name)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Foreground F1-score")
        ax.set_ylim(0.0, 1.05)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.suptitle(f"Foreground F1 Scaling ({source_label})")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_stress_tests(path: Path, stress: dict[str, list[dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)

    # Panel 1: Spectral gap decay
    ax = axes[0, 0]
    for label, fmt in (
        ("full_svd", "o-"),
        ("randomized_svd_q0", "x--"),
        ("randomized_svd_q2", "s-"),
        ("power_iteration_15it", "^:"),
    ):
        sub = [r for r in stress["spectral_gap"] if r["variant"] == label]
        ax.plot([r["sigma_ratio"] for r in sub], [r["projector_error"] for r in sub], fmt, label=label)
    ax.set_xlabel(r"Spectral ratio $\sigma_{k+1}/\sigma_k$")
    ax.set_ylabel("Subspace Projector Error")
    ax.set_title("1. Ill-Conditioned Spectral Gap")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    # Panel 2: Poor initialization in power iteration
    ax = axes[0, 1]
    sub = stress["poor_init"]
    xs = [max(r["init_eps"], 1e-8) for r in sub]
    ax.semilogx(xs, [r["projector_error"] for r in sub], "o-", color="tab:red", label="Projector Error")
    ax.set_xlabel(r"Initial alignment $\varepsilon$ (1e-8 represents $\varepsilon=0$)")
    ax.set_ylabel("Projector Error vs Full SVD")
    ax.set_title("2. Poor Initialization (Power Iteration)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    # Panel 3: Additive Gaussian noise
    ax = axes[1, 0]
    for m_name, fmt in (("full_svd", "o-"), ("randomized_svd", "s--"), ("power_iteration", "^:")):
        sub = [r for r in stress["gaussian_noise"] if r["method"] == m_name]
        ax.plot([r["noise_std"] for r in sub], [r["f1"] for r in sub], fmt, label=m_name)
    ax.set_xlabel(r"Additive Gaussian Noise $\sigma_{\mathrm{noise}}$")
    ax.set_ylabel("Foreground F1-score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("3. Noise Sensitivity")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    # Panel 4: Extreme rank k
    ax = axes[1, 1]
    for m_name, fmt in (("full_svd", "o-"), ("randomized_svd", "s--"), ("power_iteration", "^:")):
        sub = [r for r in stress["extreme_rank"] if r["method"] == m_name]
        ax.plot([r["k"] for r in sub], [r["f1"] for r in sub], fmt, label=m_name)
    ax.set_xlabel("Subspace rank k")
    ax.set_ylabel("Foreground F1-score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("4. Extreme Rank k Hyperparameter")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    fig.suptitle("Stress Tests & Failure Modes")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_all_experiments(
    output_dir: str | Path = "outputs",
    cdnet_dir: str | Path | None = None,
    k: int = 3,
    threshold: float = 0.08,
    seed: int = 42,
    quick: bool = False,
) -> dict[str, Any]:
    """Run validation, comparison, scaling, and stress tests, saving all outputs."""
    out_root = Path(output_dir)
    tables_dir = out_root / "tables"
    figures_dir = out_root / "figures"

    cdnet_path = Path(cdnet_dir) if cdnet_dir is not None else None
    val_rows = run_validation_suite(seed=seed)
    _write_csv(tables_dir / "validation.csv", val_rows)

    if cdnet_path is not None:
        base_seq = load_cdnet_sequence(
            cdnet_path, max_frames=80 if quick else 120, stride=1, resize_hw=(60, 80)
        )
    else:
        base_seq = generate_synthetic_sequence(
            height=48 if quick else 60,
            width=64 if quick else 80,
            n_frames=40 if quick else 80,
            bg_rank=2,
            noise_std=0.01,
            seed=seed,
        )

    comp_rows, comp_outputs = run_method_comparison(
        base_seq, k=k, threshold=threshold, seed=seed
    )
    _write_csv(tables_dir / "comparison.csv", comp_rows)
    _write_comparison_tex(tables_dir / "comparison.tex", comp_rows)
    _plot_qualitative_comparison(
        figures_dir / "qualitative_comparison.png", base_seq, comp_outputs
    )

    if quick:
        frame_counts = (16, 24, 32, 40, 48)
        resolutions = ((16, 20), (20, 24), (24, 32), (32, 40), (36, 48))
        fixed_hw = (20, 24)
        fixed_frames = 20
        repeats = 1
    else:
        frame_counts = (30, 50, 80, 120, 170, 230)
        resolutions = ((24, 32), (36, 48), (48, 64), (72, 96), (96, 128), (120, 160))
        fixed_hw = (48, 64)
        fixed_frames = 80
        repeats = 2

    frame_rows, frame_slopes, res_rows, res_slopes = run_scaling_study(
        cdnet_dir=cdnet_path,
        frame_counts=frame_counts,
        resolutions=resolutions,
        fixed_hw=fixed_hw,
        fixed_frames=fixed_frames,
        k=k,
        threshold=threshold,
        repeats=repeats,
        seed=seed,
    )
    _write_csv(tables_dir / "scaling_frames.csv", frame_rows)
    _write_csv(tables_dir / "scaling_pixels.csv", res_rows)

    slope_summary_rows = [
        {
            "method": m_name,
            "frame_slope_fit": frame_slopes[m_name],
            "frame_slope_theory": THEORETICAL_SLOPES["frames"][m_name],
            "pixel_slope_fit": res_slopes[m_name],
            "pixel_slope_theory": THEORETICAL_SLOPES["pixels"][m_name],
        }
        for m_name in ("full_svd", "randomized_svd", "power_iteration")
    ]
    _write_csv(tables_dir / "scaling_slopes.csv", slope_summary_rows)
    _write_slopes_tex(tables_dir / "scaling_slopes.tex", frame_slopes, res_slopes)

    _plot_scaling_loglog(
        figures_dir / "scaling_loglog.png",
        frame_rows,
        frame_slopes,
        res_rows,
        res_slopes,
        base_seq.source,
    )
    _plot_f1_vs_scale(
        figures_dir / "f1_vs_scale.png", frame_rows, res_rows, base_seq.source
    )

    stress = run_stress_tests(
        base_seq=base_seq if cdnet_path is not None else None,
        height=30 if quick else 36,
        width=40 if quick else 48,
        n_frames=30 if quick else 50,
        k=k,
        threshold=threshold,
        seed=seed,
    )
    for name, s_rows in stress.items():
        _write_csv(tables_dir / f"stress_{name}.csv", s_rows)
    _plot_stress_tests(figures_dir / "stress_tests.png", stress)

    return {
        "data_source": base_seq.source,
        "validation": val_rows,
        "comparison": comp_rows,
        "frame_slopes": frame_slopes,
        "pixel_slopes": res_slopes,
    }
