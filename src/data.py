"""Data loaders for CDnet 2014 sequences, video files, and synthetic benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class VideoSequence:
    """Flattened video frame matrix with optional ground-truth masks."""

    X: np.ndarray
    height: int
    width: int
    n_frames: int
    gt_masks: np.ndarray | None
    valid_masks: np.ndarray | None
    source: str


def _extract_frame_index(path: Path) -> int:
    matches = re.findall(r"\d+", path.stem)
    if not matches:
        raise ValueError(f"Could not parse frame index from filename: {path.name}")
    return int(matches[-1])


def _load_gray_array(
    path: Path, resize_hw: tuple[int, int] | None, nearest: bool
) -> np.ndarray:
    with Image.open(path) as img:
        gray = img.convert("L")
        if resize_hw is not None:
            new_h, new_w = resize_hw
            resample = (
                Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
            )
            gray = gray.resize((new_w, new_h), resample=resample)
        return np.asarray(gray)


def load_cdnet_sequence(
    seq_dir: str | Path,
    max_frames: int | None = None,
    stride: int = 1,
    resize_hw: tuple[int, int] | None = None,
    use_temporal_roi: bool = True,
    *,
    start: int | None = None,
    end: int | None = None,
) -> VideoSequence:
    """Load column-stacked frames within the inclusive bounds and temporal ROI."""
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}.")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive, got {max_frames}.")

    root = Path(seq_dir)
    input_dir = root / "input"
    gt_dir = root / "groundtruth"
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Missing CDnet input directory: {input_dir}")

    input_files = sorted(
        (p for p in input_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}),
        key=lambda p: (_extract_frame_index(p), p.name),
    )
    if not input_files:
        raise ValueError(f"No frame images found in {input_dir}")

    gt_by_idx: dict[int, Path] = {}
    if gt_dir.is_dir():
        for p in gt_dir.iterdir():
            if p.suffix.lower() in {".png", ".bmp"}:
                gt_by_idx[_extract_frame_index(p)] = p

    t_start, t_end = None, None
    temporal_roi_path = root / "temporalROI.txt"
    if use_temporal_roi and temporal_roi_path.is_file():
        tokens = temporal_roi_path.read_text(encoding="utf-8").strip().split()
        if len(tokens) >= 2:
            t_start, t_end = int(tokens[0]), int(tokens[1])

    selected_pairs: list[tuple[Path, Path | None]] = []
    for in_path in input_files:
        idx = _extract_frame_index(in_path)
        if (start is not None and idx < start) or (end is not None and idx > end):
            continue
        if t_start is not None and (idx < t_start or idx > t_end):
            continue
        gt_path = gt_by_idx.get(idx)
        if gt_by_idx and gt_path is None:
            continue
        selected_pairs.append((in_path, gt_path))

    selected_pairs = selected_pairs[::stride]
    if max_frames is not None:
        selected_pairs = selected_pairs[:max_frames]
    if not selected_pairs:
        raise ValueError(f"No frames matched selection criteria in {root}")

    first_frame = _load_gray_array(selected_pairs[0][0], resize_hw=resize_hw, nearest=False)
    height, width = first_frame.shape
    n_pixels = height * width
    n_frames = len(selected_pairs)

    roi_mask = np.ones(n_pixels, dtype=bool)
    for roi_name in ("ROI.bmp", "ROI.png"):
        roi_path = root / roi_name
        if roi_path.is_file():
            roi_arr = _load_gray_array(roi_path, resize_hw=(height, width), nearest=True)
            roi_mask = roi_arr.reshape(-1) > 0
            break

    X = np.empty((n_pixels, n_frames), dtype=np.float64)
    has_gt = all(gt_p is not None for _, gt_p in selected_pairs)
    gt_masks = np.empty((n_pixels, n_frames), dtype=bool) if has_gt else None
    valid_masks = np.empty((n_pixels, n_frames), dtype=bool) if has_gt else None

    for col, (in_p, gt_p) in enumerate(selected_pairs):
        frame_arr = _load_gray_array(in_p, resize_hw=(height, width), nearest=False)
        X[:, col] = frame_arr.reshape(-1) / 255.0
        if has_gt and gt_p is not None and gt_masks is not None and valid_masks is not None:
            gt_raw = _load_gray_array(gt_p, resize_hw=(height, width), nearest=True).reshape(-1)
            # CDnet 2014: 0=static, 50=shadow (bg), 85=outside ROI, 170=unknown, 255=motion
            gt_masks[:, col] = gt_raw == 255
            valid_masks[:, col] = roi_mask & (gt_raw != 85) & (gt_raw != 170)

    return VideoSequence(
        X=X,
        height=height,
        width=width,
        n_frames=n_frames,
        gt_masks=gt_masks,
        valid_masks=valid_masks,
        source=f"cdnet2014:{root.name}",
    )


def load_sequence(
    path: str | Path,
    size: tuple[int, int] = (160, 120),
    start: int | None = None,
    end: int | None = None,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Return byte-scale float32 M (pixels, frames) and (height, width)."""
    width, height = size
    sequence = load_cdnet_sequence(path, resize_hw=(height, width), start=start, end=end)
    matrix = (sequence.X * 255.0).astype(np.float32, order="F")
    return matrix, (sequence.height, sequence.width)


def load_ground_truth(
    path: str | Path,
    size: tuple[int, int] = (160, 120),
    start: int | None = None,
    end: int | None = None,
    *,
    return_valid: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Return Boolean masks (frames, height, width), with validity if requested."""
    width, height = size
    sequence = load_cdnet_sequence(path, resize_hw=(height, width), start=start, end=end)
    if sequence.gt_masks is None or sequence.valid_masks is None:
        raise FileNotFoundError(f"No ground-truth masks for the selected frames in {path}")
    shape = (sequence.n_frames, sequence.height, sequence.width)
    moving = sequence.gt_masks.T.reshape(shape)
    return (moving, sequence.valid_masks.T.reshape(shape)) if return_valid else moving


def load_video_file(
    video_path: str | Path,
    max_frames: int | None = 150,
    stride: int = 1,
    resize_hw: tuple[int, int] | None = None,
) -> VideoSequence:
    """Load an MP4/AVI/MOV video file into a column-stacked grayscale matrix."""
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}.")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive, got {max_frames}.")

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {path}")

    frames: list[np.ndarray] = []
    frame_idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % stride == 0:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                if resize_hw is not None:
                    new_h, new_w = resize_hw
                    gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
                frames.append(gray.astype(np.float64) / 255.0)
                if max_frames is not None and len(frames) >= max_frames:
                    break
            frame_idx += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"No frames could be read from {path}")

    height, width = frames[0].shape
    X = np.column_stack([f.reshape(-1) for f in frames])
    return VideoSequence(
        X=X,
        height=height,
        width=width,
        n_frames=len(frames),
        gt_masks=None,
        valid_masks=None,
        source=f"video:{path.name}",
    )


def generate_synthetic_sequence(
    height: int = 48,
    width: int = 64,
    n_frames: int = 60,
    bg_rank: int = 2,
    noise_std: float = 0.01,
    fg_intensity: float = 0.45,
    seed: int = 42,
    tail_decay: float | None = None,
) -> VideoSequence:
    """Generate a synthetic surveillance sequence with exact ground-truth masks."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, height), np.linspace(0.0, 1.0, width), indexing="ij"
    )

    # Smooth static background components (wall gradient + global illumination mode)
    basis_frames = [
        (0.28 + 0.22 * yy + 0.14 * xx).reshape(-1),
        (0.18 * np.sin(2.0 * np.pi * xx) * np.cos(np.pi * yy) + 0.12).reshape(-1),
        (0.14 * np.cos(2.0 * np.pi * yy) + 0.10).reshape(-1),
    ]
    while len(basis_frames) < bg_rank:
        mode = rng.normal(0.0, 0.08, size=height * width)
        basis_frames.append(mode)

    U_bg = np.column_stack(basis_frames[:bg_rank])
    coeffs = np.ones((bg_rank, n_frames), dtype=np.float64)
    for r in range(1, bg_rank):
        coeffs[r, :] = 0.65 * np.sin(np.linspace(0.0, 2.0 * np.pi * r, n_frames) + 0.4 * r)

    X = U_bg @ coeffs

    # Optional dynamic-background tail modes for ill-conditioning / spectral-decay stress tests
    if tail_decay is not None:
        extra_rank = min(10, max(2, n_frames // 4))
        for j in range(extra_rank):
            spatial = np.sin((j + 2) * np.pi * xx) * np.cos((j + 1) * np.pi * yy)
            temporal = np.cos(np.linspace(0.0, (j + 3) * np.pi, n_frames))
            amp = 0.22 * (tail_decay ** j)
            X += amp * np.outer(spatial.reshape(-1), temporal)

    gt_masks = np.zeros((height * width, n_frames), dtype=bool)
    box_h = max(3, height // 7)
    box_w = max(3, width // 8)

    for t in range(n_frames):
        frame = X[:, t].reshape(height, width)
        fg_mask = np.zeros((height, width), dtype=bool)

        # Primary object moving diagonally across the frame so no single row stays occupied
        frac = t / max(1, n_frames - 1)
        cx = int(round((width - box_w) * frac))
        cy = int(round((height - box_h) * (0.15 + 0.70 * frac)))
        fg_mask[cy : min(height, cy + box_h), cx : min(width, cx + box_w)] = True

        # Secondary smaller object moving on the opposite diagonal
        if n_frames >= 10:
            r2 = max(2, box_h // 2)
            cy2 = int(round((height - r2) * (0.80 - 0.65 * frac)))
            cx2 = int(round((width - r2) * (0.85 - 0.70 * frac)))
            fg_mask[cy2 : min(height, cy2 + r2), cx2 : min(width, cx2 + r2)] = True

        frame[fg_mask] += fg_intensity
        gt_masks[:, t] = fg_mask.reshape(-1)

    if noise_std > 0.0:
        X = X + rng.normal(0.0, noise_std, size=X.shape)

    X = np.clip(X, 0.0, 1.0)
    valid_masks = np.ones_like(gt_masks, dtype=bool)

    return VideoSequence(
        X=X,
        height=height,
        width=width,
        n_frames=n_frames,
        gt_masks=gt_masks,
        valid_masks=valid_masks,
        source="synthetic",
    )
