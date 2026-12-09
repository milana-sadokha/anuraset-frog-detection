"""Metryki wieloetykietowe (te same funkcje dla FP32, PTQ, QAT, C++ i urządzenia)"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def average_precision_per_class(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    aps = np.full(y_true.shape[1], np.nan)
    for c in range(y_true.shape[1]):
        if y_true[:, c].sum() > 0:
            aps[c] = average_precision_score(y_true[:, c], y_prob[:, c])
    return aps


def prf_per_class(y_true: np.ndarray, y_prob: np.ndarray, thresholds) -> dict:
    thr = np.broadcast_to(np.asarray(thresholds, dtype=np.float64), (y_true.shape[1],))
    pred = (y_prob >= thr[None, :]).astype(np.int64)
    t = y_true.astype(np.int64)
    tp = (pred * t).sum(0)
    fp = (pred * (1 - t)).sum(0)
    fn = ((1 - pred) * t).sum(0)
    precision = np.divide(tp, tp + fp, out=np.zeros(len(tp)), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(len(tp)), where=(tp + fn) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(tp)), where=(precision + recall) > 0)
    return {"precision": precision, "recall": recall, "f1": f1}


def tune_thresholds(y_true: np.ndarray, y_prob: np.ndarray, grid=None) -> np.ndarray:
    """Dla każdej klasy wybiera próg maksymalizujący F1 (wywołuj na WALIDACJI, nie na teście)."""
    grid = np.linspace(0.05, 0.95, 19) if grid is None else grid
    best = np.full(y_true.shape[1], 0.5)
    for c in range(y_true.shape[1]):
        scores = [prf_per_class(y_true[:, [c]], y_prob[:, [c]], t)["f1"][0] for t in grid]
        best[c] = grid[int(np.argmax(scores))]
    return best


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, classes, thresholds=0.5) -> dict:
    ap = average_precision_per_class(y_true, y_prob)
    prf = prf_per_class(y_true, y_prob, thresholds)
    return {
        "mAP": float(np.nanmean(ap)),
        "macro_f1": float(prf["f1"].mean()),
        "ap_per_class": {c: (None if np.isnan(a) else float(a)) for c, a in zip(classes, ap)},
        "f1_per_class": {c: float(v) for c, v in zip(classes, prf["f1"])},
        "precision_per_class": {c: float(v) for c, v in zip(classes, prf["precision"])},
        "recall_per_class": {c: float(v) for c, v in zip(classes, prf["recall"])},
        "thresholds": np.broadcast_to(np.asarray(thresholds, dtype=np.float64), (y_true.shape[1],)).tolist(),
    }
