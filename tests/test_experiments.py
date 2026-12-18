"""Tests for validation, log-log complexity slope fitting, and experiment runner."""

import numpy as np
import pytest

from src.data import generate_synthetic_sequence
from src.experiments import (
    fit_log_log_slope,
    run_all_experiments,
    run_method_comparison,
    run_scaling_study,
    run_stress_tests,
    run_validation_suite,
)


def test_fit_log_log_slope_recovers_power_law_exponent():
    sizes = np.array([10.0, 20.0, 40.0, 80.0, 160.0])
    linear_times = 0.002 * sizes
    quad_times = 1e-5 * (sizes ** 2)

    assert fit_log_log_slope(sizes, linear_times) == pytest.approx(1.0, abs=1e-9)
    assert fit_log_log_slope(sizes, quad_times) == pytest.approx(2.0, abs=1e-9)


def test_run_validation_suite_verifies_all_three_methods():
    rows = run_validation_suite(seed=42)
    methods = {r["method"] for r in rows}
    assert methods == {"full_svd", "randomized_svd", "power_iteration"}
    for row in rows:
        assert row["max_singular_val_diff"] < 1e-3
        assert row["projector_error_vs_scipy"] < 1e-3


def test_run_method_comparison_produces_consistent_metrics():
    seq = generate_synthetic_sequence(height=24, width=32, n_frames=20, seed=42)
    rows, results = run_method_comparison(seq, k=2, threshold=0.10, seed=42)
    assert [r["method"] for r in rows] == [
        "full_svd",
        "randomized_svd",
        "power_iteration",
    ]
    assert set(results.keys()) == {"full_svd", "randomized_svd", "power_iteration"}
    for row in rows:
        assert 0.5 <= row["f1"] <= 1.0
        assert row["elapsed_seconds"] > 0.0


def test_run_scaling_study_produces_five_plus_sizes_and_slopes():
    frame_rows, frame_slopes, res_rows, res_slopes = run_scaling_study(
        frame_counts=(12, 18, 24, 30, 36),
        resolutions=((12, 16), (16, 20), (20, 24), (24, 28), (28, 32)),
        fixed_hw=(16, 20),
        fixed_frames=16,
        k=2,
        repeats=1,
        seed=42,
    )
    assert len(frame_rows) == 5 * 3
    assert len(res_rows) == 5 * 3
    assert set(frame_slopes.keys()) == {"full_svd", "randomized_svd", "power_iteration"}
    assert set(res_slopes.keys()) == {"full_svd", "randomized_svd", "power_iteration"}


def test_run_stress_tests_includes_orthogonal_init_and_spectral_gap():
    stress = run_stress_tests(height=20, width=24, n_frames=20, k=2, seed=42)
    assert set(stress.keys()) == {
        "spectral_gap",
        "poor_init",
        "gaussian_noise",
        "extreme_rank",
    }
    # Poor init at eps=0 must show degraded performance vs eps=1.0
    eps_zero = [r for r in stress["poor_init"] if r["init_eps"] == 0.0][0]
    eps_one = [r for r in stress["poor_init"] if r["init_eps"] == 1.0][0]
    assert eps_zero["projector_error"] > eps_one["projector_error"]


def test_run_all_experiments_creates_csv_tex_and_png_artifacts(tmp_path):
    summary = run_all_experiments(
        output_dir=tmp_path,
        cdnet_dir=None,
        k=2,
        threshold=0.10,
        seed=42,
        quick=True,
    )
    assert (tmp_path / "tables" / "validation.csv").is_file()
    assert (tmp_path / "tables" / "comparison.csv").is_file()
    assert (tmp_path / "tables" / "comparison.tex").is_file()
    assert (tmp_path / "tables" / "scaling_slopes.csv").is_file()
    assert (tmp_path / "tables" / "scaling_slopes.tex").is_file()
    assert (tmp_path / "figures" / "qualitative_comparison.png").is_file()
    assert (tmp_path / "figures" / "scaling_loglog.png").is_file()
    assert (tmp_path / "figures" / "f1_vs_scale.png").is_file()
    assert (tmp_path / "figures" / "stress_tests.png").is_file()
    assert summary["data_source"] == "synthetic"
