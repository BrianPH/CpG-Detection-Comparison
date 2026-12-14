import numpy as np
import pytest

from cpg.markov import (
    calls_from_scores,
    count_transitions,
    estimate_matrix,
    log_odds,
    score_chromosome,
    window_scores,
)
from cpg.synth import sample_markov


def _row_stochastic(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = rng.uniform(0.1, 1.0, size=(4, 4))
    return m / m.sum(axis=1, keepdims=True)


def test_estimate_matrix_rows_sum_to_one_and_no_zeros():
    counts = np.array([[0, 0, 5, 0], [1, 2, 3, 4], [0, 0, 0, 0], [10, 0, 0, 0]])
    m = estimate_matrix(counts, pseudocount=1.0)
    assert np.allclose(m.sum(axis=1), 1.0)
    assert np.all(m > 0)


def test_count_transitions_ignores_excluded_bases_and_interval_boundaries():
    # "AC" + excluded + "GT": the A-C and G-T transitions count, but not
    # across the excluded base, and not across the boundary between the
    # two intervals passed in (even though they're adjacent in the array).
    codes = np.array([0, 1, 4, 2, 3], dtype=np.uint8)
    counts = count_transitions(codes, [(0, 2), (3, 5)])
    expected = np.zeros((4, 4), dtype=np.int64)
    expected[0, 1] = 1  # A->C
    expected[2, 3] = 1  # G->T
    assert np.array_equal(counts, expected)


def test_count_transitions_does_not_cross_interval_junction():
    # Two concatenated intervals [0,3) and [3,6): the base at the junction
    # (index 2 -> index 3) must not be counted as a transition.
    codes = np.array([0, 0, 1, 2, 2, 3], dtype=np.uint8)
    counts_separate = count_transitions(codes, [(0, 3), (3, 6)])
    counts_whole = count_transitions(codes, [(0, 6)])
    assert counts_separate[1, 2] == 0  # the junction transition C->G
    assert counts_whole[1, 2] == 1  # present if treated as one run


def test_estimate_matrix_recovers_known_matrix_from_long_sample():
    true_matrix = _row_stochastic(seed=1)
    rng = np.random.default_rng(42)
    codes = sample_markov(true_matrix, length=200_000, rng=rng)
    counts = count_transitions(codes, [(0, codes.size)])
    estimated = estimate_matrix(counts, pseudocount=1.0)
    assert np.allclose(estimated, true_matrix, atol=0.02)


def test_log_odds_matches_definition():
    a_plus = _row_stochastic(seed=2)
    a_minus = _row_stochastic(seed=3)
    beta = log_odds(a_plus, a_minus)
    assert np.allclose(beta, np.log2(a_plus / a_minus))


def test_window_score_hand_computed_for_cgcg():
    # C=1, G=2. beta[i, j] = 4*i + j (an arbitrary but known table).
    beta = (4 * np.arange(4)[:, None] + np.arange(4)[None, :]).astype(np.float64)
    codes = np.array([1, 2, 1, 2], dtype=np.uint8)  # "CGCG"
    starts, scores = window_scores(codes, beta, w=4, step=1)
    # transitions: C->G (beta=6), G->C (beta=9), C->G (beta=6); mean = 7.0
    assert starts.tolist() == [0]
    assert scores.tolist() == pytest.approx([7.0])


@pytest.mark.parametrize("w,step", [(3, 1), (5, 1), (7, 3), (4, 2)])
def test_window_score_matches_brute_force(w, step):
    rng = np.random.default_rng(7)
    codes = rng.integers(0, 4, size=60).astype(np.uint8)
    beta = rng.normal(size=(4, 4))

    starts, scores = window_scores(codes, beta, w=w, step=step)

    brute_starts, brute_scores = [], []
    for s in range(0, codes.size - w + 1, step):
        t = beta[codes[s : s + w - 1], codes[s + 1 : s + w]]
        brute_starts.append(s)
        brute_scores.append(t.mean())

    assert starts.tolist() == brute_starts
    assert scores.tolist() == pytest.approx(brute_scores)


def test_score_chromosome_never_crosses_excluded_bases():
    beta = np.ones((4, 4)) * 100.0  # huge score if a window ever spans the gap
    seg1 = np.array([0, 1, 2, 3, 0], dtype=np.uint8)
    gap = np.array([4, 4, 4], dtype=np.uint8)
    seg2 = np.array([1, 2, 3, 0, 1], dtype=np.uint8)
    codes = np.concatenate([seg1, gap, seg2])

    starts, scores = score_chromosome(codes, beta, w=4, step=1)

    expected_starts_seg1, expected_scores_seg1 = window_scores(seg1, beta, w=4, step=1)
    offset = seg1.size + gap.size
    expected_starts_seg2, expected_scores_seg2 = window_scores(seg2, beta, w=4, step=1)

    assert starts.tolist() == (expected_starts_seg1.tolist() + (expected_starts_seg2 + offset).tolist())
    assert scores.tolist() == pytest.approx(expected_scores_seg1.tolist() + expected_scores_seg2.tolist())


def test_calls_from_scores_unions_overlapping_windows():
    # Two windows of width 5 at starts 0 and 3 overlap -> union [0, 8).
    starts = np.array([0, 3, 20])
    scores = np.array([1.0, 1.0, -1.0])
    calls = calls_from_scores(starts, scores, w=5, tau=0.0, length=30)
    assert calls == [(0, 8)]


def test_calls_from_scores_empty_when_nothing_above_threshold():
    starts = np.array([0, 10])
    scores = np.array([-1.0, -2.0])
    assert calls_from_scores(starts, scores, w=5, tau=0.0, length=30) == []
