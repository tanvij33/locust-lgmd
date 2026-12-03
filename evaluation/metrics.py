"""Classification performance metrics for collision detection evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass
class ClassificationMetrics:
    """Standard binary classification metrics computed from ground truth."""

    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    false_negative_rate: float


def compute_classification_metrics(
    y_true: Iterable[bool], y_pred: Iterable[bool]
) -> ClassificationMetrics:
    """Compute accuracy, precision, recall, F1, FPR, and FNR from boolean labels."""
    yt = [bool(v) for v in y_true]
    yp = [bool(v) for v in y_pred]
    if len(yt) != len(yp):
        raise ValueError(f"Length mismatch: y_true={len(yt)}, y_pred={len(yp)}")
    if not yt:
        return ClassificationMetrics(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    tp = sum(1 for t, p in zip(yt, yp) if t and p)
    fp = sum(1 for t, p in zip(yt, yp) if (not t) and p)
    tn = sum(1 for t, p in zip(yt, yp) if (not t) and (not p))
    fn = sum(1 for t, p in zip(yt, yp) if t and (not p))

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return ClassificationMetrics(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=round(accuracy, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        false_positive_rate=round(fpr, 4),
        false_negative_rate=round(fnr, 4),
    )
