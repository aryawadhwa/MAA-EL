"""Basic tests for the evaluation helpers and the runtime slope fit."""

import numpy as np

from src.evaluation import count_tp_fp_fn, f1_score, precision_recall_f1


def test_counts_on_known_example():
    gt = np.array([255, 255, 0, 0, 50])
    predicted = np.array([255, 0, 255, 0, 0])
    # pixel 0: TP, pixel 1: FN, pixel 2: FP, pixel 3 and 4: true negatives
    assert count_tp_fp_fn(predicted, gt) == (1, 1, 1)


def test_ignored_labels_are_skipped():
    # 85 (outside ROI) and 170 (unknown) must never count, whatever we predict
    gt = np.array([85, 170, 85, 170])
    predicted = np.array([255, 255, 0, 0])
    assert count_tp_fp_fn(predicted, gt) == (0, 0, 0)


def test_shadow_counts_as_background():
    # Predicting foreground on a shadow pixel (50) is a false positive
    gt = np.array([50])
    predicted = np.array([255])
    assert count_tp_fp_fn(predicted, gt) == (0, 1, 0)


def test_precision_recall_f1_values():
    precision, recall, f1 = precision_recall_f1(TP=6, FP=2, FN=4)
    assert np.isclose(precision, 6 / 8)
    assert np.isclose(recall, 6 / 10)
    assert np.isclose(f1, 12 / 18)


def test_zero_denominators_give_zero():
    assert precision_recall_f1(0, 0, 0) == (0.0, 0.0, 0.0)


def test_f1_matches_existing_f1_score():
    rng = np.random.default_rng(0)
    labels = np.array([0, 50, 85, 170, 255])
    gt = rng.choice(labels, size=(120, 160))
    predicted = rng.choice([0, 255], size=(120, 160))

    TP, FP, FN = count_tp_fp_fn(predicted, gt)
    _, _, f1 = precision_recall_f1(TP, FP, FN)
    assert np.isclose(f1, f1_score(predicted, gt))


def test_loglog_slope_of_power_law():
    # The slope fit used in run_benchmark.py: time = c * n^2 should give slope 2
    sizes = np.array([50, 100, 150, 200, 300])
    times = 0.001 * sizes ** 2.0
    slope, _ = np.polyfit(np.log10(sizes), np.log10(times), 1)
    assert np.isclose(slope, 2.0)
