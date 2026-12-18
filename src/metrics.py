"""Evaluation metrics for foreground detection and subspace approximation."""

from __future__ import annotations

import math
import numpy as np


def compute_foreground_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute TP, FP, FN, TN, precision, recall, F1-score, and accuracy."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}.")

    if valid_mask is not None:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != pred.shape:
            raise ValueError(f"valid_mask shape {valid.shape} != pred shape {pred.shape}.")
        if not np.any(valid):
            raise ValueError("valid_mask contains zero valid pixels.")
        pred_v = pred[valid]
        gt_v = gt[valid]
    else:
        pred_v = pred.reshape(-1)
        gt_v = gt.reshape(-1)
        if pred_v.size == 0:
            raise ValueError("Empty masks passed to compute_foreground_metrics.")

    tp = int(np.sum(pred_v & gt_v))
    fp = int(np.sum(pred_v & ~gt_v))
    fn = int(np.sum(~pred_v & gt_v))
    tn = int(np.sum(~pred_v & ~gt_v))

    if tp == 0 and fp == 0 and fn == 0:
        precision = 1.0
        recall = 1.0
        f1 = 1.0
    else:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    accuracy = (tp + tn) / (tp + fp + fn + tn)
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
    }


def compute_subspace_metrics(
    X: np.ndarray, U_k: np.ndarray, U_ref: np.ndarray | None = None
) -> dict[str, float]:
    """Compute relative projection error and optional projector Frobenius distance."""
    X_arr = np.asarray(X, dtype=np.float64)
    U_arr = np.asarray(U_k, dtype=np.float64)

    residual = X_arr - U_arr @ (U_arr.T @ X_arr)
    x_norm = math.sqrt(float(np.sum(X_arr * X_arr)))
    r_norm = math.sqrt(float(np.sum(residual * residual)))
    rel_err = r_norm / max(x_norm, 1e-12)

    out = {"relative_reconstruction_error": float(rel_err)}
    if U_ref is not None:
        U_ref_arr = np.asarray(U_ref, dtype=np.float64)
        # ||U1 U1^T - U2 U2^T||_F^2 = ||U1^T U1||_F^2 + ||U2^T U2||_F^2 - 2 ||U1^T U2||_F^2
        g1 = U_arr.T @ U_arr
        g2 = U_ref_arr.T @ U_ref_arr
        cross = U_arr.T @ U_ref_arr
        sq_dist = float(np.sum(g1 * g1) + np.sum(g2 * g2) - 2.0 * np.sum(cross * cross))
        out["projector_error"] = math.sqrt(max(0.0, sq_dist))
    return out
