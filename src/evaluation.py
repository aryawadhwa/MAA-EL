import numpy as np


def f1_score(predicted, gt):
    predicted = predicted == 255
    actual = gt == 255

    valid = (gt != 85) & (gt != 170)

    TP = np.sum(predicted & actual & valid)
    FP = np.sum(predicted & ~actual & valid)
    FN = np.sum(~predicted & actual & valid)

    denominator = 2 * TP + FP + FN

    if denominator == 0:
        return 0.0

    return 2 * TP / denominator


# CDnet 2014 ground-truth labels:
#   0   = static background        (negative)
#   50  = hard shadow              (negative, as in the CDnet rules)
#   85  = outside region of interest  -> ignored
#   170 = unknown motion / unsure  -> ignored
#   255 = moving object            (positive)
def count_tp_fp_fn(predicted, gt):
    """Count true positives, false positives and false negatives.

    predicted and gt can be one frame or a whole (pixels x frames) matrix.
    predicted uses 255 for foreground. Pixels labelled 85 or 170 in gt are skipped,
    exactly as in f1_score above.
    """
    predicted = predicted == 255
    actual = gt == 255

    valid = (gt != 85) & (gt != 170)

    TP = int(np.sum(predicted & actual & valid))
    FP = int(np.sum(predicted & ~actual & valid))
    FN = int(np.sum(~predicted & actual & valid))

    return TP, FP, FN


def precision_recall_f1(TP, FP, FN):
    """Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN).

    Returns 0.0 for a value whose denominator is zero.
    """
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0.0

    return precision, recall, f1
