"""Tests for the live background-removal demo pipeline."""

import numpy as np

from src.demo import run_demo


def test_run_demo_saves_side_by_side_video_on_synthetic_data(tmp_path):
    out_video = tmp_path / "demo_preview.avi"
    stats = run_demo(
        cdnet_dir=None,
        video_path=None,
        method="randomized_svd",
        k=2,
        threshold=0.08,
        resize_hw=(24, 32),
        max_frames=12,
        save_video=out_video,
        show_window=False,
        seed=42,
    )
    assert out_video.is_file()
    assert out_video.stat().st_size > 0
    assert stats["method"] == "randomized_svd"
    assert stats["n_frames"] == 12
    assert 0.0 <= stats["f1"] <= 1.0


def test_run_demo_accepts_video_file_without_ground_truth(tmp_path):
    import cv2

    clip_path = tmp_path / "corridor.avi"
    writer = cv2.VideoWriter(
        str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 24)
    )
    for t in range(8):
        frame = np.full((24, 32, 3), 80, dtype=np.uint8)
        frame[8:14, 2 * t : 2 * t + 6] = 220
        writer.write(frame)
    writer.release()

    out_video = tmp_path / "corridor_out.avi"
    stats = run_demo(
        video_path=clip_path,
        method="power_iteration",
        k=1,
        threshold=0.10,
        resize_hw=(24, 32),
        max_frames=8,
        save_video=out_video,
        show_window=False,
        seed=42,
    )
    assert out_video.is_file()
    assert stats["f1"] is None
