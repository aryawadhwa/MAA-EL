"""Tests for CDnet 2014 loader, synthetic sequence generator, and evaluation metrics."""

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.data import (
    generate_synthetic_sequence,
    load_cdnet_sequence,
    load_ground_truth,
    load_sequence,
    load_video_file,
)
from src.metrics import compute_foreground_metrics, compute_subspace_metrics


def _write_gray_image(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr.astype(np.uint8)).save(path)


def test_load_cdnet_sequence_respects_temporal_roi_and_label_masks(tmp_path):
    seq_dir = tmp_path / "highway"
    in_dir = seq_dir / "input"
    gt_dir = seq_dir / "groundtruth"
    in_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)

    # 4 frames total, but temporalROI.txt restricts to frames 2..3
    (seq_dir / "temporalROI.txt").write_text("2 3\n", encoding="utf-8")

    # 4x4 ROI where top-left pixel (0, 0) is outside ROI (0)
    roi = np.full((4, 4), 255, dtype=np.uint8)
    roi[0, 0] = 0
    _write_gray_image(seq_dir / "ROI.bmp", roi)

    for idx in range(1, 5):
        img = np.full((4, 4), 50 * idx, dtype=np.uint8)
        _write_gray_image(in_dir / f"in{idx:06d}.jpg", img)

        # Labels: 0=static, 50=hard shadow(bg), 85=outside ROI, 170=unknown, 255=fg
        gt = np.zeros((4, 4), dtype=np.uint8)
        gt[0, 1] = 50
        gt[0, 2] = 85
        gt[0, 3] = 170
        gt[2, 2] = 255
        _write_gray_image(gt_dir / f"gt{idx:06d}.png", gt)

    seq = load_cdnet_sequence(seq_dir)
    assert seq.height == 4
    assert seq.width == 4
    assert seq.n_frames == 2  # only frames 2 and 3
    assert seq.X.shape == (16, 2)
    assert seq.gt_masks is not None and seq.valid_masks is not None

    gt_frame0 = seq.gt_masks[:, 0].reshape(4, 4)
    valid_frame0 = seq.valid_masks[:, 0].reshape(4, 4)

    # Pixel (2, 2) is foreground (255), pixel (0, 1) shadow (50) is background
    assert gt_frame0[2, 2]
    assert not gt_frame0[0, 1]

    # Invalid pixels: (0, 0) outside ROI.bmp, (0, 2) label 85, (0, 3) label 170
    assert not valid_frame0[0, 0]
    assert not valid_frame0[0, 2]
    assert not valid_frame0[0, 3]
    assert valid_frame0[0, 1]
    assert valid_frame0[2, 2]

    matrix, shape = load_sequence(seq_dir, size=(4, 4), start=1, end=2)
    moving, valid = load_ground_truth(seq_dir, (4, 4), 1, 2, return_valid=True)
    assert shape == (4, 4)
    assert matrix.dtype == np.float32
    assert matrix.shape == (16, 1)
    np.testing.assert_array_equal(matrix[:, 0], seq.X[:, 0] * 255)
    np.testing.assert_array_equal(moving, gt_frame0[None])
    np.testing.assert_array_equal(valid, valid_frame0[None])


def test_load_cdnet_sequence_resizes_masks_with_nearest_neighbor(tmp_path):
    seq_dir = tmp_path / "mini"
    (seq_dir / "input").mkdir(parents=True)
    (seq_dir / "groundtruth").mkdir(parents=True)
    _write_gray_image(seq_dir / "input" / "in000001.jpg", np.full((8, 8), 100, dtype=np.uint8))
    gt = np.zeros((8, 8), dtype=np.uint8)
    gt[:4, :4] = 255
    gt[4:, 4:] = 170
    _write_gray_image(seq_dir / "groundtruth" / "gt000001.bmp", gt)

    seq = load_cdnet_sequence(seq_dir, resize_hw=(4, 4))
    assert seq.height == 4
    assert seq.width == 4
    assert seq.X.shape == (16, 1)
    assert seq.gt_masks.reshape(4, 4)[:2, :2].all()
    assert (~seq.valid_masks.reshape(4, 4)[2:, 2:]).all()


def test_load_video_file_reads_mp4_frames(tmp_path):
    import cv2

    video_path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (16, 12)
    )
    for t in range(5):
        frame = np.full((12, 16, 3), 30 * (t + 1), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    seq = load_video_file(video_path, max_frames=4, stride=1, resize_hw=(6, 8))
    assert seq.height == 6
    assert seq.width == 8
    assert seq.n_frames == 4
    assert seq.X.shape == (48, 4)
    assert seq.gt_masks is None
    assert seq.valid_masks is None


def test_generate_synthetic_sequence_has_known_moving_foreground():
    seq = generate_synthetic_sequence(
        height=24, width=32, n_frames=20, bg_rank=2, noise_std=0.0, seed=42
    )
    assert seq.X.shape == (24 * 32, 20)
    assert seq.gt_masks is not None
    assert seq.valid_masks is not None
    assert seq.valid_masks.all()
    assert np.any(seq.gt_masks)
    assert 0.0 <= float(seq.X.min()) <= float(seq.X.max()) <= 1.0


def test_compute_foreground_metrics_excludes_invalid_pixels():
    pred = np.array([[True, True, False, True]])
    gt = np.array([[True, False, False, False]])
    valid = np.array([[True, True, True, False]])  # last FP is outside ROI -> ignored

    metrics = compute_foreground_metrics(pred, gt, valid)
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 0
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(2.0 * 0.5 * 1.0 / 1.5)


def test_compute_foreground_metrics_handles_all_negative_and_empty_valid():
    all_false = np.zeros((4, 2), dtype=bool)
    assert compute_foreground_metrics(all_false, all_false)["f1"] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        compute_foreground_metrics(all_false, all_false, valid_mask=all_false)


def test_compute_subspace_metrics_fast_projector_distance():
    rng = np.random.default_rng(5)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 5)))
    U1 = Q[:, :2]
    U2 = Q[:, 1:3]
    X = Q[:, :2] @ rng.standard_normal((2, 10))

    res = compute_subspace_metrics(X, U1, U_ref=U2)
    expected_proj_err = float(np.linalg.norm(U1 @ U1.T - U2 @ U2.T, ord="fro"))
    assert res["relative_reconstruction_error"] < 1e-12
    assert res["projector_error"] == pytest.approx(expected_proj_err, abs=1e-11)
