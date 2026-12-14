"""Interval operations: merge, clip, conversion between intervals and boolean masks."""

from __future__ import annotations

import numpy as np

Interval = tuple[int, int]  # half-open [start, end), 0-based


def merge_intervals(intervals: list[Interval]) -> list[Interval]:
    """Merge overlapping or touching half-open intervals, sorted by start."""
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def clip_intervals(intervals: list[Interval], lo: int, hi: int) -> list[Interval]:
    """Clip intervals to [lo, hi), dropping any that fall entirely outside."""
    clipped = []
    for start, end in intervals:
        s, e = max(start, lo), min(end, hi)
        if s < e:
            clipped.append((s, e))
    return clipped


def intervals_to_mask(intervals: list[Interval], length: int) -> np.ndarray:
    """Convert half-open intervals to a boolean mask of the given length."""
    mask = np.zeros(length, dtype=bool)
    for start, end in intervals:
        mask[start:end] = True
    return mask


def mask_to_intervals(mask: np.ndarray) -> list[Interval]:
    """Convert a boolean mask to a list of maximal half-open True-runs."""
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def segments(codes: np.ndarray, min_len: int = 2, excluded: int = 4) -> list[Interval]:
    """Maximal runs of `codes` that contain no excluded base, length >= min_len."""
    valid = codes != excluded
    runs = mask_to_intervals(valid)
    return [(s, e) for s, e in runs if e - s >= min_len]
