import itertools

import numpy as np
import pytest

from cpg.hmm import build_hmm, collapse_to_calls, postprocess, viterbi
from cpg.regions import mask_to_intervals
from cpg.synth import exaggerated_matrices, generate_synthetic


def _random_hmm_params(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.1, 1.0, size=(8, 8))
    a /= a.sum(axis=1, keepdims=True)
    pi = rng.uniform(0.1, 1.0, size=8)
    pi /= pi.sum()
    return np.log(a), np.log(pi)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_viterbi_matches_brute_force_enumeration(n):
    log_a, log_pi = _random_hmm_params(seed=n)
    rng = np.random.default_rng(100 + n)
    codes = rng.integers(0, 4, size=n).astype(np.uint8)

    path = viterbi(codes, log_a, log_pi)
    viterbi_score = log_pi[path[0]] + sum(log_a[path[i - 1], path[i]] for i in range(1, n))

    best_score = -np.inf
    for bits in itertools.product((0, 4), repeat=n):
        states = [int(codes[i]) + bits[i] for i in range(n)]
        score = log_pi[states[0]] + sum(log_a[states[i - 1], states[i]] for i in range(1, n))
        best_score = max(best_score, score)

    assert viterbi_score == pytest.approx(best_score)


def test_viterbi_path_only_uses_states_consistent_with_observations():
    log_a, log_pi = _random_hmm_params(seed=99)
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 4, size=6).astype(np.uint8)
    path = viterbi(codes, log_a, log_pi)
    assert np.all((path % 4) == codes)


def test_build_hmm_rows_sum_to_one_and_log_is_finite():
    a_plus, a_minus = exaggerated_matrices()
    log_a, log_pi = build_hmm(a_plus, a_minus, mean_len_plus=500.0, mean_len_minus=5000.0)
    assert np.allclose(np.exp(log_a).sum(axis=1), 1.0)
    assert np.isfinite(log_a).all()
    assert np.isclose(np.exp(log_pi).sum(), 1.0)


@pytest.mark.parametrize(
    "mean_len_plus,mean_len_minus",
    [(1.0, 100.0), (0.5, 100.0), (100.0, 1.0), (float("nan"), 100.0), (100.0, float("nan"))],
)
def test_build_hmm_rejects_degenerate_mean_lengths(mean_len_plus, mean_len_minus):
    a_plus, a_minus = exaggerated_matrices()
    with pytest.raises(ValueError):
        build_hmm(a_plus, a_minus, mean_len_plus, mean_len_minus)


def test_hmm_recovers_planted_islands_with_exaggerated_matrices():
    a_plus, a_minus = exaggerated_matrices()
    codes, truth = generate_synthetic(
        a_plus, a_minus, total_len=50_000, n_islands=5, island_len_range=(300, 1500), seed=0
    )
    island_runs = mask_to_intervals(truth)
    bg_runs = mask_to_intervals(~truth)
    mean_len_plus = float(np.mean([e - s for s, e in island_runs]))
    mean_len_minus = float(np.mean([e - s for s, e in bg_runs]))

    log_a, log_pi = build_hmm(a_plus, a_minus, mean_len_plus, mean_len_minus)
    path = viterbi(codes, log_a, log_pi)
    pred = path < 4

    overlap = (pred & truth).sum() / truth.sum()
    assert overlap > 0.9


def test_collapse_to_calls_matches_island_states():
    path = np.array([0, 1, 5, 6, 2, 0])  # states 0,1 and 2,0 are "+", 5,6 are "-"
    assert collapse_to_calls(path) == [(0, 2), (4, 6)]


def test_postprocess_merges_small_gaps_and_drops_short_calls():
    calls = [(0, 10), (15, 20), (100, 105)]
    # gap between first two is 5 -> merged under max_gap=10; third call stays
    # separate (gap 80) and is dropped by min_len=10 (it's only 5bp long).
    result = postprocess(calls, max_gap=10, min_len=10)
    assert result == [(0, 20)]
