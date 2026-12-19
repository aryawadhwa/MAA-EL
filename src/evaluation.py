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
