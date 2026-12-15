"""8-state HMM over {A,C,G,T} x {island, background}, decoded with Viterbi.

State order is fixed throughout this module: [A+, C+, G+, T+, A-, C-, G-, T-]
(index < 4 means "island", index >= 4 means "background"). Emissions are
deterministic: at position i, only the two states whose base matches
codes[i] are reachable, so all "emission probability" is folded into a
{0, -inf} mask rather than a real emission matrix.
"""

from __future__ import annotations

import numpy as np

from cpg.regions import Interval, mask_to_intervals

EXCLUDED = 4
N_STATES = 8


def build_hmm(
    a_plus: np.ndarray,
    a_minus: np.ndarray,
    mean_len_plus: float,
    mean_len_minus: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the 8x8 log transition matrix and log initial distribution.

    p_plus / p_minus are the per-base probabilities of leaving the island /
    background state, fixed by the mean island length and mean inter-island
    distance so that island/background segment lengths are geometric with
    the observed means. The initial distribution uses the same renewal
    argument for the strand split (stationary fraction of bases in islands
    = mean_len_plus / (mean_len_plus + mean_len_minus)) and assumes a
    uniform base distribution within each strand, since the actual first
    base only matters through the `allowed` mask applied at position 0.
    """
    # `not (x > 1.0)` (rather than `x <= 1.0`) also rejects NaN: NaN > 1.0
    # is False either way round, so a silently-produced NaN mean length
    # (e.g. np.mean([]) upstream) gets caught here instead of poisoning
    # every log_a entry via log(nan).
    if not (mean_len_plus > 1.0) or not (mean_len_minus > 1.0):
        raise ValueError("mean_len_plus and mean_len_minus must be > 1 (p = 1/mean_len must be < 1)")

    p_plus = 1.0 / mean_len_plus
    p_minus = 1.0 / mean_len_minus

    top = np.hstack([(1 - p_plus) * a_plus, p_plus * a_minus])
    bottom = np.hstack([p_minus * a_plus, (1 - p_minus) * a_minus])
    a = np.vstack([top, bottom])
    assert np.allclose(a.sum(axis=1), 1.0), "HMM transition rows must sum to 1"
    log_a = np.log(a)

    stat_plus = mean_len_plus / (mean_len_plus + mean_len_minus)
    pi = np.concatenate([np.full(4, stat_plus / 4.0), np.full(4, (1 - stat_plus) / 4.0)])
    log_pi = np.log(pi)
    return log_a, log_pi


def _allowed(base: int) -> np.ndarray:
    allowed = np.full(N_STATES, -np.inf)
    allowed[[base, base + 4]] = 0.0
    return allowed


def viterbi(codes: np.ndarray, log_a: np.ndarray, log_pi: np.ndarray) -> np.ndarray:
    """Most likely state path for one excluded-base-free segment.

    `codes` must contain no excluded bases; callers decode one
    regions.segments() interval at a time, the same way the Markov scorer
    scans a chromosome segment by segment.
    """
    n = codes.size
    if n == 0:
        return np.array([], dtype=np.int64)

    ptr = np.zeros((n, N_STATES), dtype=np.int8)  # state index 0-7 fits in a byte
    v = log_pi + _allowed(int(codes[0]))
    for i in range(1, n):
        x = int(codes[i])
        scores = v[:, None] + log_a  # scores[k, l] = best path ending in k, then k->l
        ptr[i] = scores.argmax(axis=0)
        v = scores.max(axis=0) + _allowed(x)

    path = np.zeros(n, dtype=np.int64)
    path[-1] = int(np.argmax(v))
    for i in range(n - 1, 0, -1):
        path[i - 1] = ptr[i, path[i]]
    return path


def collapse_to_calls(path: np.ndarray) -> list[Interval]:
    """state < 4 ("+") -> island; collapse the state path to intervals."""
    return mask_to_intervals(path < 4)


def postprocess(calls: list[Interval], max_gap: int, min_len: int) -> list[Interval]:
    """Merge calls separated by a gap smaller than max_gap, then drop any
    call shorter than min_len."""
    if not calls:
        return []
    ordered = sorted(calls)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start - last_end < max_gap:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return [(s, e) for s, e in merged if e - s >= min_len]
