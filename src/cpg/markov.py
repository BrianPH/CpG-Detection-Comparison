"""First-order Markov chain transition counting, log-odds scoring, calling."""

from __future__ import annotations

import numpy as np

from cpg.regions import Interval, mask_to_intervals, segments

EXCLUDED = 4


def count_transitions(codes: np.ndarray, intervals: list[Interval]) -> np.ndarray:
    """4x4 dinucleotide counts, restricted to transitions strictly inside
    each interval. Never counts across an interval boundary or an excluded
    base, so results are unaffected by how intervals were concatenated."""
    counts = np.zeros(16, dtype=np.int64)
    for start, end in intervals:
        seg = codes[start:end]
        if seg.size < 2:
            continue
        left, right = seg[:-1], seg[1:]
        valid = (left != EXCLUDED) & (right != EXCLUDED)
        idx = 4 * left[valid].astype(np.int64) + right[valid].astype(np.int64)
        counts += np.bincount(idx, minlength=16)
    return counts.reshape(4, 4)


def estimate_matrix(counts: np.ndarray, pseudocount: float = 1.0) -> np.ndarray:
    """Row-normalised transition matrix with an additive pseudocount, so no
    entry is exactly 0 (needed before taking logs)."""
    c = counts.astype(np.float64) + pseudocount
    return c / c.sum(axis=1, keepdims=True)


def log_odds(a_plus: np.ndarray, a_minus: np.ndarray) -> np.ndarray:
    """beta[i, j] = log2(P(j|i) in islands / P(j|i) in background)."""
    return np.log2(a_plus / a_minus)


def window_scores(codes: np.ndarray, beta: np.ndarray, w: int, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Mean per-transition log-odds score for every window of width `w`
    starting at a multiple of `step` within one excluded-base-free segment.

    `codes` must already be a single contiguous segment with no excluded
    bases (see regions.segments); callers scan a whole chromosome by calling
    this once per segment and offsetting the returned start positions.
    """
    if codes.size < w or w < 2:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    t = beta[codes[:-1], codes[1:]]
    cs = np.concatenate(([0.0], np.cumsum(t)))
    starts = np.arange(0, codes.size - w + 1, step)
    scores = (cs[starts + w - 1] - cs[starts]) / (w - 1)
    return starts, scores


def score_chromosome(codes: np.ndarray, beta: np.ndarray, w: int, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Run window_scores per excluded-base-free segment, concatenating
    results with start positions expressed in whole-chromosome coordinates."""
    all_starts: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    for seg_start, seg_end in segments(codes, min_len=w):
        starts, scores = window_scores(codes[seg_start:seg_end], beta, w, step)
        if starts.size:
            all_starts.append(starts + seg_start)
            all_scores.append(scores)
    if not all_starts:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    return np.concatenate(all_starts), np.concatenate(all_scores)


def calls_from_scores(starts: np.ndarray, scores: np.ndarray, w: int, tau: float, length: int) -> list[Interval]:
    """Union of all windows scoring above `tau`, as merged intervals.

    Implemented as a difference array so this stays O(n + number of windows)
    regardless of how many windows overlap.
    """
    positive = starts[scores > tau]
    if positive.size == 0:
        return []
    diff = np.zeros(length + 1, dtype=np.int64)
    np.add.at(diff, positive, 1)
    ends = np.minimum(positive + w, length)
    np.add.at(diff, ends, -1)
    mask = np.cumsum(diff[:-1]) > 0
    return mask_to_intervals(mask)
