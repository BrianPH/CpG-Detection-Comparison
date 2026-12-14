"""Synthetic sequence generator with planted islands, for debugging and tests."""

from __future__ import annotations

import numpy as np


def sample_markov(matrix: np.ndarray, length: int, rng: np.random.Generator, start: int | None = None) -> np.ndarray:
    """Sample a length-`length` sequence of base codes (0-3) from a
    first-order Markov chain with the given 4x4 row-stochastic matrix."""
    codes = np.empty(length, dtype=np.uint8)
    if length == 0:
        return codes
    codes[0] = start if start is not None else rng.integers(0, 4)
    for i in range(1, length):
        codes[i] = rng.choice(4, p=matrix[codes[i - 1]])
    return codes


def exaggerated_matrices(p_cg_plus: float = 0.4, p_cg_minus: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """a_plus/a_minus with a strongly exaggerated C->G transition, used to
    debug the pipeline before switching to matrices estimated from real
    data. Recovery should be near-perfect with these."""

    def make(p_cg: float) -> np.ndarray:
        remainder = (1.0 - p_cg) / 3.0
        m = np.full((4, 4), 0.25)
        m[1] = remainder  # row C: A, C, G, T all get `remainder` ...
        m[1, 2] = p_cg  # ... except C->G, which gets the exaggerated rate
        return m

    return make(p_cg_plus), make(p_cg_minus)


def generate_synthetic(
    a_plus: np.ndarray,
    a_minus: np.ndarray,
    total_len: int = 50_000,
    n_islands: int = 5,
    island_len_range: tuple[int, int] = (300, 1500),
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Background sampled from a_minus, with n_islands non-overlapping
    islands sampled from a_plus planted at random positions and lengths
    drawn uniformly from island_len_range. Returns (codes, truth_mask)."""
    rng = np.random.default_rng(seed)
    codes = sample_markov(a_minus, total_len, rng)
    truth = np.zeros(total_len, dtype=bool)

    placements: list[tuple[int, int]] = []
    attempts = 0
    max_attempts = 1000
    while len(placements) < n_islands and attempts < max_attempts:
        attempts += 1
        ilen = int(rng.integers(island_len_range[0], island_len_range[1] + 1))
        if ilen >= total_len:
            continue
        start = int(rng.integers(0, total_len - ilen))
        end = start + ilen
        if all(end <= s or start >= e for s, e in placements):
            placements.append((start, end))
    if len(placements) < n_islands:
        raise ValueError("could not place n_islands non-overlapping islands; reduce n_islands or island_len_range")

    for start, end in placements:
        codes[start:end] = sample_markov(a_plus, end - start, rng)
        truth[start:end] = True
    return codes, truth
