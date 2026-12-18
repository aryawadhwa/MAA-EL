"""Live background-removal demo on CDnet 2014 sequences or phone video files."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.data import generate_synthetic_sequence, load_cdnet_sequence, load_video_file
from src.metrics import compute_foreground_metrics
from src.methods import (
    full_svd_subspace,
    power_iteration_subspace,
    randomized_svd_subspace,
    separate_background_foreground,
)


def _to_bgr_u8(gray_float: np.ndarray) -> np.ndarray:
    u8 = np.clip(gray_float * 255.0, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def _render_panel_frame(
    orig: np.ndarray,
    bg: np.ndarray,
    res_abs: np.ndarray,
    mask: np.ndarray,
    label: str,
) -> np.ndarray:
    p1 = _to_bgr_u8(orig)
    p2 = _to_bgr_u8(np.clip(bg, 0.0, 1.0))

    res_scale = min(1.0, float(np.max(res_abs)) + 1e-8)
    res_u8 = np.clip((res_abs / res_scale) * 255.0, 0.0, 255.0).astype(np.uint8)
    p3 = cv2.applyColorMap(res_u8, cv2.COLORMAP_INFERNO)

    p4 = _to_bgr_u8(mask.astype(np.float64))

    for panel, title in (
        (p1, "Input"),
        (p2, "Static Bg"),
        (p3, "|Residual|"),
        (p4, "Fg Mask"),
    ):
        cv2.putText(
            panel, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 180), 1
        )

    strip = np.hstack([p1, p2, p3, p4])
    bar_h = 26
    header = np.zeros((bar_h, strip.shape[1], 3), dtype=np.uint8)
    cv2.putText(
        header, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1
    )
    return np.vstack([header, strip])


def run_demo(
    cdnet_dir: str | Path | None = None,
    video_path: str | Path | None = None,
    method: str = "randomized_svd",
    k: int = 3,
    threshold: float = 0.08,
    resize_hw: tuple[int, int] = (120, 160),
    max_frames: int = 120,
    stride: int = 1,
    save_video: str | Path | None = None,
    show_window: bool = True,
    fps: float = 15.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run subspace background removal and stream/export side-by-side results."""
    if cdnet_dir is not None:
        seq = load_cdnet_sequence(
            cdnet_dir, max_frames=max_frames, stride=stride, resize_hw=resize_hw
        )
    elif video_path is not None:
        seq = load_video_file(
            video_path, max_frames=max_frames, stride=stride, resize_hw=resize_hw
        )
    else:
        seq = generate_synthetic_sequence(
            height=resize_hw[0],
            width=resize_hw[1],
            n_frames=max_frames,
            bg_rank=2,
            noise_std=0.01,
            seed=seed,
        )

    if method == "full_svd":
        res = full_svd_subspace(seq.X, k=k)
    elif method == "randomized_svd":
        res = randomized_svd_subspace(seq.X, k=k, oversampling=5, n_iter=2, seed=seed)
    elif method == "power_iteration":
        res = power_iteration_subspace(seq.X, k=k, max_iter=200, tol=1e-6, seed=seed)
    else:
        raise ValueError(f"Unknown method: {method}")

    B, R, mask = separate_background_foreground(seq.X, res.U_k, threshold=threshold)
    f1_val: float | None = None
    if seq.gt_masks is not None:
        f1_val = compute_foreground_metrics(mask, seq.gt_masks, seq.valid_masks)["f1"]

    writer = None
    if save_video is not None:
        out_path = Path(save_video)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc_tag = "MJPG" if out_path.suffix.lower() == ".avi" else "mp4v"
        panel_w = seq.width * 4
        panel_h = seq.height + 26
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*fourcc_tag), fps, (panel_w, panel_h)
        )

    f1_txt = f"F1={f1_val:.3f}" if f1_val is not None else "F1=N/A (no GT)"
    delay_ms = max(1, int(round(1000.0 / max(fps, 1.0))))
    try:
        for t in range(seq.n_frames):
            orig_f = seq.X[:, t].reshape(seq.height, seq.width)
            bg_f = B[:, t].reshape(seq.height, seq.width)
            res_f = np.abs(R[:, t].reshape(seq.height, seq.width))
            mask_f = mask[:, t].reshape(seq.height, seq.width)
            label = (
                f"{seq.source} | {method} (k={k}) | "
                f"frame {t + 1}/{seq.n_frames} | {res.elapsed_seconds:.3f}s | {f1_txt}"
            )
            panel = _render_panel_frame(orig_f, bg_f, res_f, mask_f, label)
            if writer is not None:
                writer.write(panel)
            if show_window:
                cv2.imshow("Low-Rank Background Removal Demo (q to quit)", panel)
                if cv2.waitKey(delay_ms) & 0xFF in (ord("q"), 27):
                    break
    finally:
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()

    return {
        "source": seq.source,
        "method": method,
        "n_frames": seq.n_frames,
        "height": seq.height,
        "width": seq.width,
        "elapsed_seconds": res.elapsed_seconds,
        "f1": f1_val,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live surveillance background removal demo.")
    parser.add_argument("--cdnet-dir", type=Path, default=None, help="CDnet 2014 sequence folder.")
    parser.add_argument("--video", type=Path, default=None, help="Phone/MP4 video file path.")
    parser.add_argument(
        "--method",
        choices=("full_svd", "randomized_svd", "power_iteration"),
        default="randomized_svd",
    )
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.08)
    parser.add_argument("--height", type=int, default=120)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--save-video", type=Path, default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = run_demo(
        cdnet_dir=args.cdnet_dir,
        video_path=args.video,
        method=args.method,
        k=args.k,
        threshold=args.threshold,
        resize_hw=(args.height, args.width),
        max_frames=args.max_frames,
        stride=args.stride,
        save_video=args.save_video,
        show_window=not args.headless,
        seed=args.seed,
    )
    print(f"Demo finished: {stats}")


if __name__ == "__main__":
    main()
