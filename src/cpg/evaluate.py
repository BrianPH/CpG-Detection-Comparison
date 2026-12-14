"""Confusion counts, metrics, call-length stats, and timing helpers."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from cpg.regions import Interval


def confusion(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> dict:
    """Per-base confusion counts, restricted to `valid` positions (not N,
    not excluded)."""
    p, t = pred[valid], truth[valid]
    return {
        "TP": int(np.sum(p & t)),
        "FP": int(np.sum(p & ~t)),
        "TN": int(np.sum(~p & ~t)),
        "FN": int(np.sum(~p & t)),
    }


def add_confusions(*counts: dict) -> dict:
    """Sum confusion dicts, e.g. to combine per-window counts across a
    chromosome or across folds."""
    total = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    for c in counts:
        for k in total:
            total[k] += c[k]
    return total


def metrics(c: dict) -> dict:
    """Sensitivity, specificity, precision, F1 from confusion counts.
    Returns float('nan') for any ratio whose denominator is 0."""
    tp, fp, tn, fn = c["TP"], c["FP"], c["TN"], c["FN"]

    def ratio(num: float, den: float) -> float:
        return num / den if den else float("nan")

    sensitivity = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    precision = ratio(tp, tp + fp)
    f1 = ratio(2 * precision * sensitivity, precision + sensitivity) if precision == precision and sensitivity == sensitivity else float("nan")
    return {"sensitivity": sensitivity, "specificity": specificity, "precision": precision, "f1": f1}


def call_lengths(intervals: list[Interval]) -> np.ndarray:
    return np.array([end - start for start, end in intervals], dtype=np.int64)


def time_call(fn: Callable, *args, repeats: int = 3, **kwargs):
    """Call fn(*args, **kwargs) `repeats` times, returning (result,
    median_seconds) using the last result. Times prediction only — pass
    already-loaded data in, not file I/O."""
    durations = []
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        durations.append(time.perf_counter() - t0)
    return result, float(np.median(durations))
