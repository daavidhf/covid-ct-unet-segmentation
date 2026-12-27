"""Segmentation metrics for the infection class."""

import numpy as np


def segmentation_metrics(y_true, y_pred):
    """Dice, IoU, precision and recall over all the pixels of the given masks.

    A metric is NaN when it is undefined, for example the recall of a patient
    with no annotated infection.
    """
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = np.sum(y_true & y_pred)
    fp = np.sum(~y_true & y_pred)
    fn = np.sum(y_true & ~y_pred)

    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else float("nan")

    return {
        "dice": ratio(2 * tp, 2 * tp + fp + fn),
        "iou": ratio(tp, tp + fp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
    }


def metrics_by_patient(y_true, y_pred, patients):
    """The same metrics, computed separately for each patient."""
    return {
        str(patient): segmentation_metrics(y_true[patients == patient], y_pred[patients == patient])
        for patient in np.unique(patients)
    }
